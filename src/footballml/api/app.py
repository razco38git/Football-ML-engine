"""The prediction API.

Read endpoints serve precomputed or cached results. Nothing here scrapes a
source during a request, and nothing retrains -- the model is loaded once at
startup from a versioned artifact.

The fixture cache is what keeps the first half of that true. Scoring upcoming
fixtures needs the season schedule, and fetching that is a scrape; a background
task refills the cache before it expires so no request ever waits on one. See
`_warm_upcoming`.

``POST /predict`` is the one live-inference path: it builds features for an
arbitrary pairing on demand, which is what makes a "what if these two played?"
control possible in the UI.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, TypedDict, TypeVar

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from footballml import monitoring, registry, store
from footballml.achievement import club_histories, expected_points
from footballml.api import advanced_routes, player_routes, security
from footballml.api.player_routes import (  # noqa: F401 - re-exported for callers and tests
    _EA_KEEPER,
    _EA_OUTFIELD,
    _PLAYER_STATS,
    _PLAYER_SUBS,
    _STAT_PERCENTILES,
    MIN_SEASON_SHARE,
    SEASON_COVERAGE,
    SORTABLE,
    _default_season,
    _name_matches,
    _ordering,
    _publishable_seasons,
    _stand_in_source,
    _stat_percentiles,
    _team_rows,
    _to_player,
    elo_ranking,
    league_strength,
    player_history,
    player_similarity,
    players,
    team_elo,
    team_squad,
    teams,
)
from footballml.api.schemas import (
    Accuracy,
    Achievement,
    AchievementPoint,
    AgainstTheRun,
    CalibrationBin,
    ClubAchievement,
    CompetitionAccuracy,
    Driver,
    GemsClaim,
    Health,
    HealthCheck,
    HiddenGem,
    HiddenGems,
    LikelyScore,
    LineValidity,
    MatchResult,
    MatchResultPage,
    ModelInfo,
    OnePlayerInsight,
    Prediction,
    PredictionFamily,
    PredictRequest,
    ProjectedTeam,
    RatingInsights,
    Retrodiction,
    SeasonProjection,
    TeamForm,
)
from footballml.api.state import FIXTURE_CACHE_TTL, State, state  # noqa: F401 - re-exported
from footballml.api.teamnames import canonical_team as _canonical_team
from footballml.atomic import write_json
from footballml.cells import as_float, as_int, as_timestamp
from footballml.data import (
    ODDS_COLUMNS,
    PROCESSED_DIR,
    load_raw_odds,
    load_team_match_history,
    load_team_strength,
)
from footballml.features.build import (
    LEAGUE_CODES,
    _next_season,
    add_team_strength,
    build_match_features,
    build_upcoming_features,
)
from footballml.form import build_index, recent_form
from footballml.ingest.european import SHOWN_COMPETITIONS
from footballml.ingest.matchhistory import LEAGUES, current_season_label, fetch_fixtures
from footballml.labels import humanise
from footballml.league_adjust import adjust as adjust_for_league
from footballml.league_adjust import fitted_model_version
from footballml.league_adjust import load as load_league_adjustment
from footballml.models.dixon_coles import (
    most_likely_score,
    outcome_probs,
    score_matrix,
)
from footballml.models.evaluate import (
    base_rate_probs,
    calibration_table,
    evaluate,
    odds_implied_probs,
    rps_per_match,
)
from footballml.models.match_model import OUTCOMES, TOP_SCORES, feature_columns
from footballml.players.fallback import duel_scores
from footballml.players.gems import (
    INCOMPLETE_SEASONS,
    MIN_MINUTES,
    hidden_gems,
)

logger = logging.getLogger(__name__)


#: How often the warmer checks whether the fixture cache needs refilling.
#:
#: Shorter than `FIXTURE_CACHE_TTL` on purpose, and the gap is the margin: the
#: cache is refilled within a minute of going stale, so the window in which a
#: request could find it empty and pay for the rebuild itself is a minute rather
#: than forever. It also covers `POST /admin/reload`, which drops the cache
#: deliberately -- the warmer notices on its next tick instead of leaving the
#: bill for whoever opens the page first after a weekly run.
FIXTURE_WARM_INTERVAL = timedelta(minutes=1)

#: Serializes rebuilds of the fixture cache.
#:
#: Without it the warmer and a request that arrives just as the cache expires
#: both start a rebuild, and two concurrent scrapes of the same pages is the one
#: thing a rate-limited source should never see. The second caller waits for the
#: first and then finds the cache already full.
_upcoming_lock = threading.Lock()

#: Tries at football-data's fixtures file per warmer pass. Two, not the batch
#: default of six: the warmer comes back every minute, and six attempts meant up to
#: a minute of backoff *inside* one pass -- which is the minute the first visitor
#: after a restart spent looking at "Loading" while the site refused connections.
FIXTURE_FILE_ATTEMPTS = 2

#: The last odds football-data served, reused while it is unreachable. Odds are
#: decoration on a card; a few hours old beats absent, and absent beats waiting.
_last_odds: pd.DataFrame | None = None

#: Where the scored fixture board is kept between runs of this process, so a
#: restart serves the last board at once instead of making the first visitor wait
#: for a rebuild. Git-ignored like every other processed file.
UPCOMING_BOARD = "upcoming_board.json"
#: Overrides the board's location. The test suite points it at a temporary folder
#: (tests/conftest.py): a test that builds the board through the real refresh path
#: once overwrote the live file with a one-fixture test board, and a restart then
#: refused it and made the first visitor wait for a rebuild.
UPCOMING_BOARD_PATH: Path | None = None


def _board_path() -> Path:
    return UPCOMING_BOARD_PATH or PROCESSED_DIR / UPCOMING_BOARD


#: Outcome probability columns, in H/D/A order.
PROB_COLUMNS = ["prob_home_win", "prob_draw", "prob_away_win"]

#: What a stored number is read back as: whichever of `int`/`float` the caller
#: asked for, rather than the union of both.
_NumT = TypeVar("_NumT", int, float)


# `State` and the `state` singleton live in `footballml.api.state`, shared with
# the router modules; re-exported here because the tests and pipelines reach
# them through this module.


class IncompatibleModelError(RuntimeError):
    """A newly trained model needs features this process cannot build.

    Raised only on reload, where there is a working model to keep. See
    `_load_state` for why that distinction matters.
    """

    def __init__(self, version: str, missing: list[str]) -> None:
        self.version = version
        self.missing = missing
        super().__init__(
            f"model {version} expects {len(missing)} feature(s) this process "
            f"cannot build, e.g. {missing[:3]}"
        )


def _load_state(startup: bool = False) -> dict[str, int]:
    """Read every CSV and the model artifact into `state`.

    Shared by startup and `POST /admin/reload`. The weekly job rewrites these
    files underneath a running server, and without a way to re-read them the
    site would serve last week's ratings until someone restarted it by hand --
    which is exactly the staleness the job exists to prevent.

    Args:
        startup: True when there is no previously-loaded state to fall back to.

    Returns:
        What was loaded, so a reload can report it rather than claiming success
        silently.

    Raises:
        IncompatibleModelError: On reload, when the artifact needs features this
            process cannot build. The running state is left untouched.
    """
    # Into locals first. `reload` swaps in a model trained by another process,
    # and that process may be running newer feature code than this one: on
    # 2026-09-24 a server started the previous day loaded a model built with
    # Elo, could not produce `home_elo`, and every /matches call died on a
    # KeyError. Publishing only after the pair is proven consistent means a bad
    # artifact costs a refused reload instead of a broken site.
    model, metadata = registry.load()
    logger.info("Loaded model %s", metadata.version)

    path = PROCESSED_DIR / "team_match_history_all.csv"
    tmh = load_team_match_history(path)
    strength = load_team_strength()
    features = build_match_features(tmh, strength=strength)

    # Bookmaker odds, joined for display only -- never for prediction. They are
    # excluded from the feature set on purpose (`feature_columns` says why), but
    # the site has always meant to show the market beside our own number, and
    # the Bookmaker row on a match card had quietly never rendered: the frame it
    # reads is built from the team-match history, which carries no odds. The
    # backtest has been joining them on the same three keys all along.
    try:
        odds = load_raw_odds()
        if not odds.empty:
            features = features.merge(
                odds, on=["Date", "HomeTeam", "AwayTeam"], how="left", suffixes=("", "_odds")
            )
            priced = features[list(ODDS_COLUMNS)].notna().all(axis=1).sum()
            logger.info("Odds joined to %d of %d matches", int(priced), len(features))
    except Exception:  # noqa: BLE001 - a display extra must not stop the server
        logger.exception("Could not load bookmaker odds; the market row will be absent")

    missing = [c for c in metadata.feature_names if c not in features.columns]
    if missing and not startup:
        # Keep serving what works. The fix is a restart, not a retrain -- the
        # artifact is fine, this process is the stale half.
        logger.error(
            "Refusing to load model %s: it expects %d feature(s) this process "
            "cannot build, e.g. %s. Still serving %s. This usually means the "
            "feature code changed since the server started -- restart it.",
            metadata.version,
            len(missing),
            missing[:3],
            state.metadata.version if state.metadata else "nothing",
        )
        raise IncompatibleModelError(metadata.version, missing)
    if missing:
        # At startup there is nothing to fall back to, so serve what works and
        # say loudly what does not. Half a site beats none.
        logger.error(
            "Model %s expects %d feature(s) the API cannot build, e.g. %s -- "
            "predictions will fail; retrain with `python -m pipelines.train`",
            metadata.version,
            len(missing),
            missing[:3],
        )

    state.model, state.metadata = model, metadata
    state.tmh, state.strength, state.features = tmh, strength, features
    state.columns = feature_columns(state.features)
    state.form_index = build_index(state.tmh)

    players_path = PROCESSED_DIR / "player_ratings.csv"
    if players_path.exists():
        state.players = pd.read_csv(players_path)
        state.players["Season"] = state.players["Season"].astype(str)
        # Display only, and made here rather than stored: it is not a rating.
        state.players["sub_duels"] = duel_scores(state.players)
        logger.info("Loaded %d player-seasons", len(state.players))
    else:
        logger.warning("No player ratings; run `python -m pipelines.build_players`")

    teams_path = PROCESSED_DIR / "team_strength.csv"
    if teams_path.exists():
        state.teams = pd.read_csv(teams_path)
        state.teams["Season"] = state.teams["Season"].astype(str)
        logger.info("Loaded %d team-seasons", len(state.teams))

    squads_path = PROCESSED_DIR / "squad_strength.csv"
    if squads_path.exists():
        state.squads = pd.read_csv(squads_path)
        state.squads["Season"] = state.squads["Season"].astype(str)
        logger.info("Loaded %d pre-season squad ratings", len(state.squads))
    else:
        logger.info("No pre-season squad ratings; run `python -m pipelines.build_squad_strength`")

    european_path = PROCESSED_DIR / "european_predictions.csv"
    if european_path.exists():
        state.european = pd.read_csv(european_path)
        state.european["Date"] = pd.to_datetime(state.european["Date"])
        logger.info("Loaded %d scored European ties", len(state.european))

    offsets = load_league_adjustment()
    # Cleared before every check, so a reload that fixes the mismatch also
    # clears the flag rather than leaving the first bad verdict in place.
    state.league_offsets_stale = False
    if offsets:
        state.league_offsets = offsets
        logger.info(
            "Cross-league correction loaded for %d leagues: %s",
            len(offsets),
            ", ".join(f"{k} {v:+.3f}" for k, v in sorted(offsets.items())),
        )
        fitted_against = fitted_model_version()
        if metadata is not None and fitted_against is None:
            # An unstamped file used to pass this check in silence, because it
            # read `not in (None, version)`. `league_adjust.save` now refuses
            # to write one, so reaching here means a file written before that
            # or edited by hand -- and it cannot be judged, which is worse than
            # being stale rather than better.
            state.league_offsets_stale = True
            logger.warning(
                "Cross-league correction records no model version, so it cannot "
                "be checked against the model being served (%s). Re-run "
                "`pipelines.fit_league_adjustment` to stamp it.",
                metadata.version,
            )
        elif metadata is not None and fitted_against != metadata.version:
            # Not fatal: a stale correction is still closer to right than none,
            # and refusing to serve would be worse. But it is measuring a model
            # that no longer exists, so it should not pass unremarked.
            state.league_offsets_stale = True
            logger.warning(
                "Cross-league correction was fitted against model %s, serving %s. "
                "Re-run `pipelines.validate_european` then "
                "`pipelines.fit_league_adjustment`.",
                fitted_against,
                metadata.version,
            )
    else:
        logger.info("No cross-league correction; run `python -m pipelines.fit_league_adjustment`")

    projection_path = PROCESSED_DIR / "season_projection.csv"
    if projection_path.exists():
        state.projection = pd.read_csv(projection_path)
        state.projection["Season"] = state.projection["Season"].astype(str)
        logger.info("Loaded projections for %d teams", len(state.projection))

    backtest_path = PROCESSED_DIR / "backtest_predictions.csv"
    if backtest_path.exists():
        state.backtest = pd.read_csv(backtest_path)
        state.backtest["Date"] = pd.to_datetime(state.backtest["Date"])
        logger.info("Loaded %d backtest predictions", len(state.backtest))
    state.backtest_evaluated_at, state.backtest_stale = _backtest_freshness()

    state.match_xg = _match_xg_lookup(tmh)
    state.xg_through = _xg_through(state.match_xg)
    logger.info(
        "Loaded own-match xG for %d matches, through %s",
        len(state.match_xg),
        state.xg_through or "nothing",
    )
    state.retrodicted = _retrodict_all(tmh)
    logger.info("Scored %d matches against their own chances", len(state.retrodicted))

    # Scored fixtures are cached for a few minutes; after a reload that cache
    # describes the previous model, so drop it.
    state._upcoming = None
    state._upcoming_at = None
    state._rating_insights = None
    state._gems = None
    state._achievement = None

    advanced = advanced_routes.load(PROCESSED_DIR)

    logger.info("Loaded %d matches, %d teams", len(state.features), len(state.form_index))
    return {
        "advanced_player_seasons": advanced,
        "matches": len(state.features),
        "teams": len(state.form_index),
        "players": len(state.players),
        "team_seasons": len(state.teams),
        "backtest_predictions": len(state.backtest),
    }


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Load the model and history once, at startup; warm the cache after.

    The warmer runs alongside rather than before: its first pass takes a minute
    or two, and holding the port closed for that long would turn a restart from
    "the tab is briefly slow" into "the site is down".
    """
    _load_state(startup=True)
    _load_board()
    if security.settings.public:
        # Serve-only: the board was scored at home and shipped with the data.
        # No scraping from a datacenter address, and nothing to warm.
        logger.info("Public mode: serving the shipped fixture board; no warmer")
        yield
        return
    stop = threading.Event()
    warmer = threading.Thread(
        target=_warm_upcoming, args=(stop,), name="fixture-warmer", daemon=True
    )
    warmer.start()
    try:
        yield
    finally:
        # Flagged, never joined. The thread may be halfway through a scrape
        # rate-limited to seven seconds a page, and waiting for it is what made
        # a graceful stop take minutes. `daemon=True` lets the interpreter exit
        # without it; the cache it is filling does not survive the process.
        stop.set()


app = FastAPI(
    title="Football ML Engine",
    description="Match outcome and expected-goals predictions for the top 5 European leagues.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(advanced_routes.router)
app.include_router(player_routes.router)

# The frontend is served from a different origin in development and from a CDN
# in production, so browser requests are cross-origin either way. The allowed
# origins are configured, never a wildcard: see `footballml.api.security`.
#
# Added after the hardening middleware so it runs *outside* it: a preflight is
# answered before the rate limiter sees it, and a 429 still carries the CORS
# headers the browser needs to read it.
app.add_middleware(security.HardeningMiddleware)
app.add_middleware(CORSMiddleware, **security.settings.cors_kwargs())


def _require_model() -> tuple[Any, registry.ModelMetadata]:
    if state.model is None or state.metadata is None:
        raise HTTPException(503, "Model not loaded")
    return state.model, state.metadata


def _form(team: str, before: pd.Timestamp) -> TeamForm:
    return TeamForm(**vars(recent_form(state.form_index, team, before)))


def _likely_scores(row: pd.Series) -> list[LikelyScore]:
    """The top scorelines off a scored row, if it carries them.

    Stored predictions written before these columns existed simply have none,
    and an empty list is the honest answer -- back-filling them from today's
    model would put numbers the prediction never made into the record.
    """
    out: list[LikelyScore] = []
    for k in range(TOP_SCORES):
        home, away, prob = (row.get(f"score_{k}_{part}") for part in ("home", "away", "prob"))
        if pd.isna(home) or pd.isna(away) or pd.isna(prob):
            continue
        out.append(LikelyScore(home=int(home), away=int(away), probability=round(float(prob), 4)))
    return out


#: How many goals each way the published scoreline grid covers.
#:
#: 0-5 is 36 cells and holds ~99.5% of the mass at typical goal rates. The
#: model's own matrix runs to 10 so the tail is not discarded from any
#: probability; it is only the *picture* that stops at 5, because a 11x11 grid
#: of mostly-zero cells is harder to read and says less.
SCORE_GRID_MAX = 5


def _scoreline_detail(mu_home: float, mu_away: float, modal_home: int, modal_away: int) -> dict:
    """Scoreline grid, likely scores and modal probability from two goal rates.

    For rows that come from the prediction store rather than the scored frame.
    A store row carries the two goal rates and the modal score and nothing
    else, so the expanded card for a European tie had an empty score grid, no
    likely scores and no modal probability, while a domestic tie beside it had
    all three. Same component, same schema, visibly less in it.

    This is a *reconstruction*, not a back-fill from today's model, and the
    distinction is the whole argument for doing it. The two rates are the
    prediction's own output; running them back through the same Dixon-Coles
    matrix recovers the distribution they came from. The only thing borrowed
    from the current model is ``rho_``, a single fitted constant.

    `_likely_scores` deliberately refuses the equivalent for its own columns,
    and that is a different case: it is handed a frame that may simply lack
    them, and inventing scorelines a stored prediction never made would be
    putting words in its mouth. Here the rates *are* the prediction.
    """
    model = state.model
    if model is None or not np.isfinite([mu_home, mu_away]).all():
        return {}

    matrix = score_matrix(
        np.array([mu_home]),
        np.array([mu_away]),
        rho=getattr(model, "rho_", 0.0),
        max_goals=getattr(model, "max_goals", 10),
    )[0]

    size = SCORE_GRID_MAX + 1
    grid = [[round(float(matrix[h][a]), 5) for a in range(size)] for h in range(size)]

    flat = sorted(
        ((float(matrix[h][a]), h, a) for h in range(len(matrix)) for a in range(len(matrix[0]))),
        reverse=True,
    )
    likely = [LikelyScore(home=h, away=a, probability=round(p, 4)) for p, h, a in flat[:TOP_SCORES]]

    modal = None
    if 0 <= modal_home < len(matrix) and 0 <= modal_away < len(matrix[0]):
        modal = round(float(matrix[modal_home][modal_away]), 4)

    return {"score_grid": grid, "likely_scores": likely, "prob_modal_score": modal}


def _with_strength(rows: pd.DataFrame) -> pd.DataFrame:
    """Join squad strength onto store rows the way the model does.

    Through `add_team_strength` rather than a lookup written here, because the
    join has three properties that are easy to miss and expensive to get wrong,
    and all three were wrong in the first attempt at this:

    - Strength carries Understat's club names ("Manchester City", "Paris Saint
      Germain") and the store carries football-data's ("Man City", "Paris SG"),
      so it needs the alias map.
    - It keys on season and team without league, which is what lets a European
      tie between two divisions match on both sides.
    - It joins the *previous* season. That is the leakage guard, and it is also
      the only thing that works: `team_strength.csv` has no 2026/27 rows at all,
      because ratings need a minimum of minutes and the season in progress has
      not accumulated them.

    Reusing it means these rows cannot drift from the features behind the
    prediction, which is the same reason the domestic path reads strength off
    the scored frame rather than the CSV.
    """
    if state.strength is None or state.strength.empty or rows.empty:
        return rows
    seasoned = rows.assign(Season=[current_season_label(d) for d in rows["Date"]])
    return add_team_strength(seasoned, state.strength)


def _score_grid(mu_home: float, mu_away: float) -> list[list[float]]:
    """The scoreline distribution behind one prediction, as a small grid.

    Rebuilt from the two goal rates rather than carried through the frame: the
    rates are what every caller already has, including a prediction stored
    months ago, and 36 numbers in every row of every response would be a lot of
    payload for something only the expanded card draws.
    """
    model = state.model
    if model is None or not np.isfinite([mu_home, mu_away]).all():
        return []
    matrix = score_matrix(
        np.array([mu_home]),
        np.array([mu_away]),
        rho=getattr(model, "rho_", 0.0),
        max_goals=getattr(model, "max_goals", 10),
    )[0]
    size = SCORE_GRID_MAX + 1
    return [[round(float(matrix[h][a]), 5) for a in range(size)] for h in range(size)]


def _to_predictions(
    frame: pd.DataFrame, drivers: list[dict] | None = None, with_form: bool = True
) -> list[Prediction]:
    """Convert a scored feature frame into API responses."""
    out = []
    for i, (_, r) in enumerate(frame.iterrows()):
        entry = Prediction(
            league=r["League"],
            date=pd.Timestamp(r["Date"]).date(),
            league_adjusted=bool(r.get("league_adjusted", False)),
            competition=(r.get("competition") or None),
            home_division=r.get("home_division") or None,
            away_division=r.get("away_division") or None,
            home_team=r["HomeTeam"],
            away_team=r["AwayTeam"],
            expected_goals_home=round(float(r["expected_goals_home"]), 3),
            expected_goals_away=round(float(r["expected_goals_away"]), 3),
            prob_home_win=round(float(r["prob_home_win"]), 4),
            prob_draw=round(float(r["prob_draw"]), 4),
            prob_away_win=round(float(r["prob_away_win"]), 4),
            predicted_outcome=r["predicted_outcome"],
            modal_score_home=int(r["modal_score_home"]),
            modal_score_away=int(r["modal_score_away"]),
            prob_modal_score=(
                round(float(r["prob_modal_score"]), 4)
                if pd.notna(r.get("prob_modal_score"))
                else None
            ),
            likely_scores=_likely_scores(r),
            score_grid=_score_grid(
                float(r["expected_goals_home"]), float(r["expected_goals_away"])
            ),
            prob_over_2_5=round(float(r["prob_over_2_5"]), 4),
            prob_btts=round(float(r["prob_btts"]), 4),
        )
        # Squad strength exactly as the model saw it, straight off the scored
        # frame rather than re-read from the CSV, so the page cannot drift from
        # the features behind the prediction.
        for side in ("home", "away"):
            for metric in ("overall", "attack", "defence"):
                value = r.get(f"{side}_strength_{metric}")
                if pd.notna(value):
                    setattr(entry, f"strength_{side}_{metric}", round(float(value), 1))

        if pd.notna(r.get("FTR")):
            entry.actual_home_goals = int(r["FTHG"])
            entry.actual_away_goals = int(r["FTAG"])
            entry.actual_result = r["FTR"]
            # Gated on the result, not on the date: that makes the block
            # structurally impossible on an unplayed fixture, and stops a
            # `/predict` hypothetical from picking up a real past match that
            # happens to share a date and two club names.
            entry.retrodiction = _retrodiction(r)
        if pd.notna(r.get("B365H")):
            market = odds_implied_probs(pd.DataFrame([r]), ODDS_COLUMNS)[0]
            entry.market_prob_home = round(float(market[0]), 4)
            entry.market_prob_draw = round(float(market[1]), 4)
            entry.market_prob_away = round(float(market[2]), 4)
        if with_form:
            when = pd.Timestamp(r["Date"])
            entry.form_home = _form(r["HomeTeam"], when)
            entry.form_away = _form(r["AwayTeam"], when)
        if drivers:
            for side, target in (("home", "drivers_home"), ("away", "drivers_away")):
                setattr(
                    entry,
                    target,
                    [
                        Driver(feature=n, label=humanise(n), contribution=round(v, 4))
                        for n, v in drivers[i][side]
                    ],
                )
        out.append(entry)
    return out


#: Matches in the form window on the projected table.
#:
#: Five is what a football reader means by "recent form", and it is short
#: enough that a club which has turned a corner shows it. It is also short
#: enough to be mostly noise, which is why the opponent quality beside it is
#: not optional: five wins against the bottom five is a different thing from
#: five wins against the top five, and the points column cannot tell them
#: apart.
FORM_MATCHES = 5


def _match_elo() -> pd.DataFrame:
    """Pre-match Elo for both sides of every match, from the feature table.

    Pre-match, not current: these are the ratings the model was handed before
    kick-off, so a club's recent opponents are described as they stood at the
    time rather than as they stand after the result.
    """
    features = state.features
    needed = {"Date", "HomeTeam", "AwayTeam", "home_elo", "away_elo"}
    if features.empty or not needed <= set(features.columns):
        return pd.DataFrame()
    out = features[list(needed)].copy()
    out["Date"] = pd.to_datetime(out["Date"])
    return out


def _season_form(league: str, season: str) -> pd.DataFrame:
    """Recent form, the quality it was taken against, and results against xG.

    Three columns a league table does not carry, and each one answers a
    question the table provokes:

    - **Form.** Points from the last :data:`FORM_MATCHES`, which is what a
      reader means by a club being on a run.
    - **Who they played.** The mean pre-match Elo of those opponents, against
      the league's own mean. A run against the bottom half is not the same run.
    - **Results against performance.** Points taken, against the points the
      chances in those same matches were worth. Each played match is scored
      against its own xG through the same Poisson-with-rho the match cards use,
      which gives a win, draw and loss probability and so an expected points
      value; summing them says whether a club is ahead of its chances or behind
      them. A side eight points ahead of its xG is usually a side whose next
      ten matches disappoint.

    Returns one row per club, empty if the league-season has no played matches.
    """
    tmh = state.tmh
    if tmh.empty:
        return pd.DataFrame()

    rows = tmh[(tmh["League"] == league) & (tmh["Season"].astype(str) == str(season))].copy()
    rows = rows.dropna(subset=["GoalsFor", "GoalsAgainst"])
    if rows.empty:
        return pd.DataFrame()

    rows["Date"] = pd.to_datetime(rows["Date"])
    won = (rows["GoalsFor"] > rows["GoalsAgainst"]).astype(int) * 3
    drawn = (rows["GoalsFor"] == rows["GoalsAgainst"]).astype(int)
    rows["match_points"] = won + drawn
    at_home = rows["Venue"].astype(str).str.lower() == "home"

    # Opponent's pre-match Elo: the away rating when we were at home.
    elo = _match_elo()
    if not elo.empty:
        home_side = rows[at_home].merge(
            elo.rename(columns={"HomeTeam": "Team", "AwayTeam": "Opponent"}),
            on=["Date", "Team", "Opponent"],
            how="left",
        )
        away_side = rows[~at_home].merge(
            elo.rename(columns={"AwayTeam": "Team", "HomeTeam": "Opponent"}),
            on=["Date", "Team", "Opponent"],
            how="left",
        )
        home_side["opponent_elo"] = home_side["away_elo"]
        away_side["opponent_elo"] = away_side["home_elo"]
        rows = pd.concat([home_side, away_side], ignore_index=True)
    else:
        rows["opponent_elo"] = pd.NA

    # Expected points from the chances in each match.
    scored = state.retrodicted
    if not scored.empty and {"prob_home", "prob_draw", "prob_away"} <= set(scored.columns):
        keyed = scored.assign(Date=pd.to_datetime(scored["Date"]))
        home_xp = keyed.rename(columns={"HomeTeam": "Team", "AwayTeam": "Opponent"})
        home_xp["expected"] = 3 * home_xp["prob_home"] + home_xp["prob_draw"]
        away_xp = keyed.rename(columns={"AwayTeam": "Team", "HomeTeam": "Opponent"})
        away_xp["expected"] = 3 * away_xp["prob_away"] + away_xp["prob_draw"]
        expectations = pd.concat(
            [
                home_xp[["Date", "Team", "Opponent", "expected"]],
                away_xp[["Date", "Team", "Opponent", "expected"]],
            ],
            ignore_index=True,
        )
        rows = rows.merge(expectations, on=["Date", "Team", "Opponent"], how="left")
    else:
        rows["expected"] = pd.NA

    rows = rows.sort_values("Date")
    recent = rows.groupby("Team", observed=True).tail(FORM_MATCHES)

    form = recent.groupby("Team", observed=True).agg(
        form_points=("match_points", "sum"),
        form_matches=("match_points", "size"),
        form_opponent_elo=("opponent_elo", "mean"),
    )
    season_totals = rows.groupby("Team", observed=True).agg(
        expected_points=("expected", "sum"),
        xg_matches=("expected", "count"),
        points_taken=("match_points", "sum"),
    )
    out = form.join(season_totals).reset_index()

    # The league's own mean, so "played hard opponents" is a comparison rather
    # than a bare Elo number nobody can place.
    mean_elo = rows["opponent_elo"].astype("Float64").mean()
    out["league_mean_elo"] = float(mean_elo) if pd.notna(mean_elo) else None
    return out


@app.get("/projections", response_model=SeasonProjection)
def projections(league: str = Query(..., description="Division code, e.g. E0")) -> SeasonProjection:
    """Projected final table, from simulating every remaining fixture.

    Precomputed by `pipelines.project_season` in the weekly job rather than on
    request: the simulation runs thousands of seasons across ~1,500 fixtures,
    and repeating that per visitor would be wasteful for a number that only
    changes when results do.
    """
    if state.projection.empty:
        raise HTTPException(
            404,
            "No projections yet. Run `python -m pipelines.project_season`.",
        )
    rows = state.projection[state.projection["League"] == league]
    if rows.empty:
        raise HTTPException(404, f"No projection for {league}")

    rows = rows.sort_values("projected_points", ascending=False)
    season = str(rows["Season"].iloc[0])

    # Form, opponent quality and results-against-chances, joined on. A left
    # join: a club with no played matches yet simply has no form, and the page
    # shows nothing rather than a zero that reads as five defeats.
    form = _season_form(league, season)
    if not form.empty:
        rows = rows.merge(form, on="Team", how="left")

    def num(row: pd.Series, column: str, places: int = 1) -> float | None:
        value = row.get(column)
        return None if value is None or pd.isna(value) else round(float(value), places)

    def whole(row: pd.Series, column: str) -> int | None:
        value = row.get(column)
        return None if value is None or pd.isna(value) else int(value)

    return SeasonProjection(
        league=league,
        season=season,
        remaining=int(rows["remaining"].iloc[0]),
        played=int(rows["played"].sum() // 2),
        form_matches=FORM_MATCHES,
        teams=[
            ProjectedTeam(
                team=r["Team"],
                played=int(r["played"]),
                points=int(r["points"]),
                goal_difference=int(r["goal_difference"]),
                projected_points=round(float(r["projected_points"]), 1),
                points_low=int(r["points_low"]),
                points_high=int(r["points_high"]),
                projected_position=round(float(r["projected_position"]), 1),
                title_pct=round(float(r["title_pct"]), 4),
                top_four_pct=round(float(r["top_four_pct"]), 4),
                relegation_pct=round(float(r["relegation_pct"]), 4),
                form_points=whole(r, "form_points"),
                form_played=whole(r, "form_matches"),
                form_opponent_elo=num(r, "form_opponent_elo"),
                league_mean_elo=num(r, "league_mean_elo"),
                expected_points=num(r, "expected_points"),
                points_over_expected=(
                    None
                    if num(r, "expected_points") is None
                    else round(float(r["points"]) - float(r["expected_points"]), 1)
                ),
                xg_matches=whole(r, "xg_matches"),
            )
            for _, r in rows.iterrows()
        ],
    )


@app.post("/admin/reload", dependencies=[Depends(security.require_admin)])
def reload_state() -> dict[str, object]:
    """Re-read the data files and model artifact without restarting.

    Called by `pipelines.weekly` after it refreshes results, ratings and the
    model. Without it the weekly job would update the files while the running
    server kept serving the previous week's, which is the staleness the job
    exists to remove.

    Guarded by `security.require_admin`: loopback callers only on a home
    install, a bearer token when one is configured, and refused outright on a
    public deployment without one. The guard is on the request, not on the
    bind address, because behind a reverse proxy every request arrives from
    loopback.
    """
    try:
        loaded = _load_state()
    except IncompatibleModelError as exc:
        # 409, not 500: nothing is broken, the request simply cannot be honoured
        # by a process running older feature code than the artifact it was asked
        # to load. The previous model is still being served.
        raise HTTPException(
            409,
            {
                "reloaded": False,
                "reason": "model needs features this process cannot build",
                "model_version": exc.version,
                "serving": state.metadata.version if state.metadata else None,
                "missing_features": exc.missing[:10],
                "fix": "restart the API so it runs the current feature code",
            },
        ) from exc

    logger.info("Reloaded on request: %s", loaded)
    # Through `_require_model` rather than `state.metadata` directly: the
    # reload above published both halves or raised, and this is the one
    # phrasing that says so instead of assuming it.
    _, meta = _require_model()
    return {"reloaded": True, "model_version": meta.version, **loaded}


@app.get("/health", response_model=Health)
def health() -> Health:
    _, meta = _require_model()
    try:
        checks = _monitoring_checks()
    except Exception:  # noqa: BLE001 - monitoring must never take /health down
        logger.exception("Monitoring checks failed")
        checks = [monitoring.Check("monitoring", monitoring.WARN, "the checks failed to run")]
    return Health(
        status="ok",
        model_version=meta.version,
        trained_through=pd.Timestamp(meta.trained_through).date(),
        n_train=meta.n_train,
        league_adjustment_stale=state.league_offsets_stale,
        xg_through=state.xg_through,
        overall=monitoring.worst(checks),
        checks=[HealthCheck(name=c.name, status=c.status, detail=c.detail) for c in checks],
    )


def _monitoring_checks() -> list[monitoring.Check]:
    """The `footballml.monitoring` checks over what this process is serving.

    Defensive about shape throughout: `/health` is what a load balancer and the
    site's status badge read, and a monitoring bug must never take it down.
    A table missing the columns a check needs simply gives that check nothing.
    """
    _, meta = _require_model()
    results_through = None
    tmh = state.tmh
    if {"Date", "GoalsFor"}.issubset(tmh.columns):
        played = tmh.loc[tmh["GoalsFor"].notna(), "Date"]
        if not played.empty:
            results_through = pd.Timestamp(played.max()).date()

    backtest_rps = None
    cols = ["prob_H", "prob_D", "prob_A"]
    if {"FTR", *cols}.issubset(state.backtest.columns) and not state.backtest.empty:
        probs = state.backtest[cols].to_numpy(dtype="float64")
        backtest_rps = float(rps_per_match(state.backtest["FTR"], probs).mean())

    try:
        settled = store.settled()
    except (OSError, ValueError, KeyError):
        settled = pd.DataFrame()

    return monitoring.run_checks(
        today=datetime.now(UTC).date(),
        results_through=results_through,
        xg_through=state.xg_through,
        trained_through=pd.Timestamp(meta.trained_through).date(),
        settled=settled,
        backtest_rps=backtest_rps,
        backtest_stale=state.backtest_stale,
    )


@app.get("/insights/against-the-run", response_model=list[AgainstTheRun])
def against_the_run(
    league: str | None = Query(None, description="Division code, e.g. E0"),
    limit: int = Query(10, ge=1, le=50),
) -> list[AgainstTheRun]:
    """Results the chances in that match made least likely.

    Every played match since Understat's data starts in 2014/15, scored against
    its own xG and sorted. The method, its calibration and its limitations are
    in `EXPERIMENTS.md`; the one that matters for reading this board is that a
    side which goes two goals up stops needing chances, so a comfortable win
    can appear here on the losing side's shot count.
    """
    if state.retrodicted.empty:
        raise HTTPException(
            404,
            "No matches scored against their own chances yet. This needs "
            "Understat xG in `team_match_history_all.csv`.",
        )

    rows = state.retrodicted
    if league:
        rows = rows[rows["League"] == league]
        if rows.empty:
            raise HTTPException(404, f"No matches for {league}")

    return [
        AgainstTheRun(
            season=str(r.Season),
            league=str(r.League),
            date=as_timestamp(r.Date).date(),
            home_team=str(r.HomeTeam),
            away_team=str(r.AwayTeam),
            home_goals=as_int(r.FTHG),
            away_goals=as_int(r.FTAG),
            xg_home=round(as_float(r.xg_home), 2),
            xg_away=round(as_float(r.xg_away), 2),
            prob_actual=round(as_float(r.prob_actual), 4),
        )
        for r in rows.nsmallest(limit, "prob_actual").itertuples()
    ]


#: The recorded leave-one-family-out result for squad strength: what the model
#: loses when the twelve strength features are taken away entirely.
#:
#: Not recomputed per request -- reproducing it means a full walk-forward run.
#: Positive means the model is worse without it, and the interval includes
#: zero, which is the whole point of publishing it next to a question about
#: whether one player matters.
SQUAD_ABLATION = {
    "delta": 0.00015,
    "low": -0.00001,
    "high": 0.00032,
    "matches": 20013,
}

#: The four input families of the match model, as the recorded walk-forward runs
#: measured them over 20,013 matches (EXPERIMENTS.md: "Shapley attribution over
#: feature families" for ``share``, its singleton coalitions for ``alone``, and the
#: ablation ladder's leave-one-family-out for ``removed``). Fixed numbers, not
#: recomputed per request: each is a full walk-forward run. The squad row's removal
#: figures are :data:`SQUAD_ABLATION`, kept as one source.
PREDICTION_FAMILIES = (
    ("form", "Recent form", 0.2842, 0.9615, 0.00064, 0.00018, 0.00109),
    ("elo", "Elo, long-run club strength", 0.2654, 0.9337, 0.00052, 0.00018, 0.00086),
    ("xg", "Expected goals", 0.2528, 0.9215, -0.00010, -0.00045, 0.00023),
    (
        "squad",
        "Squad rating, built from player OVR",
        0.1976,
        0.7553,
        SQUAD_ABLATION["delta"],
        SQUAD_ABLATION["low"],
        SQUAD_ABLATION["high"],
    ),
)

#: Display names for the lines, so the UI does not have to know them.
_LINE_LABELS = {
    "goalkeeper": "Goalkeeper",
    "defence": "Defence",
    "midfield": "Midfield",
    "attack": "Attack",
    "overall": "The whole squad",
}


def _season_points(tmh: pd.DataFrame) -> pd.DataFrame:
    """Goals for, goals against and points per club-season.

    Points are derived from the goals rather than read from `Result`, so the
    figure does not depend on how that column happens to be encoded. Seasons
    shorter than `MIN_SEASON_MATCHES` are dropped: a points *total* from a
    season still in progress is not comparable with a finished one.
    """
    frame = tmh.assign(Season=tmh["Season"].astype(str))
    won = (frame["GoalsFor"] > frame["GoalsAgainst"]).astype(int) * 3
    drawn = (frame["GoalsFor"] == frame["GoalsAgainst"]).astype(int)
    frame = frame.assign(points=won + drawn)
    grouped = (
        frame.groupby(["League", "Season", "Team"], observed=True)
        .agg(
            gf=("GoalsFor", "mean"),
            ga=("GoalsAgainst", "mean"),
            pts=("points", "sum"),
            played=("GoalsFor", "size"),
        )
        .reset_index()
    )
    return grouped[grouped["played"] >= MIN_SEASON_MATCHES]


#: A club's season must be at least this long before its points total counts.
#: The big five play 34 or 38.
MIN_SEASON_MATCHES = 20

#: Fewest club-seasons behind a published correlation. A number read off a
#: handful of clubs would be worse than no number.
MIN_CORRELATION_ROWS = 50


def _line_validity(strength: pd.DataFrame, outcomes: pd.DataFrame) -> list[LineValidity]:
    """Each line against what the club does the following season."""
    joined = strength.assign(_next=strength["Season"].astype(str).map(_next_season))
    merged = joined.merge(
        outcomes.rename(columns={"Season": "_next"}),
        on=["League", "Team", "_next"],
        how="inner",
    )

    out: list[LineValidity] = []
    for line, label in _LINE_LABELS.items():
        column = f"strength_{line}"
        if column not in merged.columns:
            continue
        block = merged[merged[column].notna()]
        if len(block) < MIN_CORRELATION_ROWS:
            continue
        out.append(
            LineValidity(
                line=line,
                label=label,
                vs_points=round(float(block[column].corr(block["pts"])), 4),
                vs_goals_for=round(float(block[column].corr(block["gf"])), 4),
                vs_goals_against=round(float(block[column].corr(block["ga"])), 4),
                n=len(block),
            )
        )
    return out


def _one_player() -> OnePlayerInsight | None:
    """What a club loses when its single best player is taken out of it.

    Read from `data/processed/rating_insights.json`, written by
    `pipelines.build_squad_strength`. Computing it means aggregating 24,000
    player-seasons **twice** -- 28 seconds, measured -- and the answer changes
    only when the ratings are rebuilt, so it is precomputed for the same reason
    the projected table is: repeating that per visitor is wasteful for a number
    that moves once a week.

    Returns `None` when the file is absent, so the card is left off the page
    rather than the endpoint failing.
    """
    path = PROCESSED_DIR / "rating_insights.json"
    if not path.exists():
        logger.info("No %s; run `python -m pipelines.build_squad_strength`", path.name)
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))["one_player"]
    except (OSError, ValueError, KeyError):
        logger.warning("%s is unreadable; the one-player card is left off", path.name)
        return None

    return OnePlayerInsight(
        **payload,
        squad_rps_delta=SQUAD_ABLATION["delta"],
        squad_rps_low=SQUAD_ABLATION["low"],
        squad_rps_high=SQUAD_ABLATION["high"],
        squad_rps_matches=int(SQUAD_ABLATION["matches"]),
    )


@app.get("/insights/ratings", response_model=RatingInsights)
def rating_insights() -> RatingInsights:
    """Two questions about the ratings, answered with this project's own numbers.

    *Is there a position that matters more?* Each line against what the club
    does the following season. *Can one player decide it?* What a club's rating
    loses when its best player is removed, beside what the model loses when the
    whole squad rating is removed.

    The second pair is the honest answer and is deliberately published
    together: a club's rating moves by about a point when its best player goes,
    and the model barely moves when the entire rating goes.
    """
    if state.teams.empty or state.tmh.empty:
        raise HTTPException(
            404,
            "No team ratings loaded. Run `python -m pipelines.build_players`.",
        )

    if state._rating_insights is None:
        outcomes = _season_points(state.tmh)
        lines = _line_validity(state.teams, outcomes)
        state._rating_insights = RatingInsights(
            lines=[line for line in lines if line.line != "overall"],
            overall=next((line for line in lines if line.line == "overall"), None),
            one_player=_one_player(),
            families=[
                PredictionFamily(
                    family=f,
                    label=label,
                    share=share,
                    alone=alone,
                    removed_delta=delta,
                    removed_low=low,
                    removed_high=high,
                    matches=int(SQUAD_ABLATION["matches"]),
                )
                for f, label, share, alone, delta, low, high in PREDICTION_FAMILIES
            ],
        )
    return state._rating_insights


#: How many rows the hidden-gems board may return.
GEMS_LIMIT = 20


@app.get("/insights/hidden-gems", response_model=HiddenGems)
def hidden_gems_board(
    limit: int = Query(GEMS_LIMIT, ge=1, le=50),
    role: str | None = Query(None, description="Restrict to one role, e.g. CB"),
) -> HiddenGems:
    """Seasons we rated far above EA, with EA's own next edition beside them.

    The board is the easy half. The number that makes it worth publishing is
    `claim`: among players **EA rated identically** -- same season, same role,
    same overall -- the ones we rated higher are the ones EA raises next
    edition. That comparison is what rules out EA simply reverting to its own
    mean, which it does strongly and which would otherwise explain the whole
    pattern.

    Computed on demand and cached, because it is a subtraction of two
    published columns plus one self-join: 0.3 seconds over 24,000 rated
    player-seasons, against a pipeline artifact that would have to be kept in
    step with the ratings.
    """
    if state.players.empty:
        raise HTTPException(
            404,
            "No player ratings loaded. Run `python -m pipelines.build_players`.",
        )

    if state._gems is None:
        board, claim = hidden_gems(state.players, limit=50)
        state._gems = (board, claim)
    board, claim = state._gems

    if board.empty:
        raise HTTPException(404, "No rated player-season carries both halves of a rating.")

    rows = board if role is None else board[board["role"].astype(str) == role]

    def whole(row: pd.Series, column: str) -> int | None:
        value = row.get(column)
        return None if value is None or pd.isna(value) else int(round(float(value)))

    return HiddenGems(
        players=[
            HiddenGem(
                season=str(r["Season"]),
                player=str(r["Player"]),
                team=str(r["Team"]),
                league=str(r["League"]),
                role=str(r["role"]),
                minutes=int(r["minutes"]),
                fifa_overall=whole(r, "fifa_overall") or 0,
                performance_rating=whole(r, "performance_rating") or 0,
                fifa_on_our_scale=whole(r, "fifa_on_our_scale") or 0,
                gap=round(float(r["gap"]), 1),
                ea_next=whole(r, "ea_next"),
                ea_move=whole(r, "ea_move"),
            )
            for _, r in rows.head(limit).iterrows()
        ],
        claim=(
            GemsClaim(
                correlation=round(claim["correlation"], 4),
                players=int(claim["players"]),
                strata=int(claim["strata"]),
                top_fifth_move=round(claim["top_fifth_move"], 2),
                bottom_fifth_move=round(claim["bottom_fifth_move"], 2),
                top_fifth_raised=round(claim["top_fifth_raised"], 4),
                bottom_fifth_raised=round(claim["bottom_fifth_raised"], 4),
            )
            if claim
            else None
        ),
        min_minutes=MIN_MINUTES,
        excluded_seasons=sorted(INCOMPLETE_SEASONS),
    )


#: Rows per end of the achievement board.
ACHIEVEMENT_LIMIT = 8


@app.get("/insights/achievement", response_model=Achievement)
def achievement_board(
    limit: int = Query(ACHIEVEMENT_LIMIT, ge=1, le=25),
) -> Achievement:
    """Clubs that took more -- or fewer -- points than their squad explains.

    The squad rating says how good the players are and the table says what
    happened; this is the gap, fitted inside each league-season so that
    neither a division's scoring level nor a particular year's spread can
    masquerade as a club overachieving.

    Each row carries the club's own history, because the board would otherwise
    invite exactly the wrong reading: Leicester 2015/16 is the largest residual
    of 762 club-seasons, and every other Leicester season is inside eight
    points of its line.
    """
    if state.teams.empty or state.tmh.empty:
        raise HTTPException(
            404,
            "No team ratings loaded. Run `python -m pipelines.build_players`.",
        )

    if state._achievement is None:
        outcomes = _season_points(state.tmh)
        fitted = expected_points(state.teams, outcomes)
        state._achievement = (fitted, club_histories(fitted))
    fitted, histories = state._achievement

    if fitted.empty:
        raise HTTPException(404, "No league-season has enough clubs to compare.")

    def rows(block: pd.DataFrame) -> list[ClubAchievement]:
        return [
            ClubAchievement(
                season=str(r["Season"]),
                league=str(r["League"]),
                team=str(r["Team"]),
                squad_rating=round(float(r["strength_overall"]), 1),
                points=int(round(float(r["pts"]))),
                expected=round(float(r["expected"]), 1),
                over=round(float(r["over"]), 1),
                history=[
                    AchievementPoint(season=season, over=round(value, 1))
                    for season, value in histories.get((str(r["League"]), str(r["Team"])), [])
                ],
            )
            for _, r in block.iterrows()
        ]

    return Achievement(
        over=rows(fitted.nlargest(limit, "over")),
        under=rows(fitted.nsmallest(limit, "over")),
        residual_sd=round(float(fitted["over"].std()), 2),
        club_seasons=int(len(fitted)),
    )


@app.get("/leagues")
def leagues() -> dict[str, str]:
    """Division codes to full names."""
    return LEAGUES


@app.get("/models", response_model=list[ModelInfo])
def models() -> list[ModelInfo]:
    """Every trained version, newest first, with its held-out metrics."""
    return [
        ModelInfo(
            version=m.version,
            trained_at=m.trained_at,
            trained_through=pd.Timestamp(m.trained_through).date(),
            n_train=m.n_train,
            n_features=m.n_features,
            leagues=m.leagues,
            rho=m.rho,
            metrics=m.metrics,
        )
        for m in registry.list_versions()
    ]


@app.get("/fixtures/upcoming", response_model=list[Prediction])
def upcoming(
    league: str | None = Query(None, description="Division code, e.g. E0"),
    explain: bool = Query(False, description="Include SHAP drivers"),
) -> list[Prediction]:
    """Predictions for fixtures that have not been played.

    Always scored with explanations and cached whole, then filtered per request.
    Explanations add little to the cost once features are built, and computing
    them eagerly means toggling "show analysis" in the UI is instant.
    """
    # Only build on the request path when there is nothing at all to serve.
    #
    # `_warm_upcoming` owns freshness: it runs every minute against a 30-minute
    # TTL, so a cache that exists is almost never meaningfully stale. Rebuilding
    # here as well meant that whenever the warmer was failing -- which is exactly
    # when the sources are unreachable -- every request re-attempted the same
    # 25-85s scrape and then failed with it. Serving a slightly old board beats
    # making each visitor wait for the same outage to time out again.
    if state._upcoming is None:
        try:
            _refresh_upcoming()
        except Exception as exc:  # noqa: BLE001 - a 503 says "retry", a 500 says "broken"
            logger.exception("Could not build the fixture cache")
            raise HTTPException(
                503,
                "Fixtures are still being prepared. The scraper is retrying in the "
                "background; try again in a minute.",
            ) from exc

    # Never serve a fixture whose date has passed, however old the cache is.
    #
    # The board is built with `Date >= today` baked in, so it is correct only on
    # the day it was built. On 2026-10-12 the site showed seventeen matches
    # played the previous evening as "upcoming": the warmer had been failing
    # against an unreachable source, the request path -- correctly -- serves
    # whatever is cached rather than re-attempting the same outage, and nothing
    # reconciled the cached board with the fact that midnight had passed.
    #
    # Serving stale fixtures is fine; serving *played* ones as upcoming is not,
    # and this needs no scrape to get right. As the cache ages the board shrinks
    # and eventually empties, which reads as "nothing scheduled" rather than as
    # a confident wrong answer.
    today = datetime.now(UTC).date().isoformat()
    results = [p for p in (state._upcoming or []) if str(p.date) >= today]

    if league:
        # A European tie carries `league` = the home side's division, because the
        # model has no code for a competition. So filtering by "UCL" has to look
        # at `competition`, or it would match nothing at all.
        results = [p for p in results if league in (p.league, p.competition)]
    if not explain:
        # Strip rather than recompute: the caller asked for a lighter payload.
        results = [p.model_copy(update={"drivers_home": [], "drivers_away": []}) for p in results]
    return results


def _refresh_upcoming() -> None:
    """Rebuild the fixture cache if it has expired. Safe to call concurrently.

    The staleness test is repeated inside the lock, which is the point of it:
    whoever was holding the lock has just refilled the cache, so the caller that
    was waiting has nothing left to do.
    """
    if not state.upcoming_is_stale:
        return
    if security.settings.public:
        # Never scrape on a public deployment. A missing board is a deploy
        # mistake, reported as such rather than papered over by a fetch.
        if state._upcoming is None:
            raise RuntimeError("no fixture board was shipped with this deployment")
        return
    with _upcoming_lock:
        if not state.upcoming_is_stale:
            return
        state._upcoming = _score_upcoming()
        state._upcoming_at = datetime.now(UTC)
        _save_board(state._upcoming, state._upcoming_at)


def _save_board(board: list[Prediction], built_at: datetime) -> None:
    """Keep the scored board on disk for the next start. Never fails the caller."""
    if state.metadata is None:
        return
    payload = {
        "model_version": state.metadata.version,
        "built_at": built_at.isoformat(),
        "predictions": [p.model_dump(mode="json") for p in board],
    }
    try:
        write_json(payload, _board_path(), indent=None)
    except OSError:
        logger.warning("Could not save the fixture board; the next start rebuilds it")


def _load_board() -> None:
    """Serve the last saved board straight away after a restart.

    Only a board the *loaded* model scored is used -- after a retrain its numbers
    describe a model that is gone. It keeps its own build time, so if it is older
    than :data:`FIXTURE_CACHE_TTL` the warmer replaces it on its first pass, and
    `upcoming` drops any fixture already played whatever the board's age. So the
    worst a reader sees is the board as it stood a few minutes before the restart.
    """
    path = _board_path()
    if state.metadata is None or not path.exists():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("model_version") != state.metadata.version:
            logger.info("Saved fixture board is for another model; rebuilding instead")
            return
        board = [Prediction(**p) for p in payload["predictions"]]
        built_at = datetime.fromisoformat(payload["built_at"])
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning("Saved fixture board is unreadable; rebuilding instead")
        return
    state._upcoming, state._upcoming_at = board, built_at
    logger.info("Serving the saved fixture board from %s until the warmer refreshes it", built_at)


def _warm_upcoming(stop: threading.Event) -> None:
    """Keep the fixture cache full, so no request pays to build it.

    Scoring upcoming fixtures needs the season schedule, and fetching that goes
    through soccerdata's FBref reader -- a headless browser with a seven-second
    rate limit per page, which measured 71s for the five domestic leagues and
    14s for the Champions League. `SCHEDULE_MAX_AGE` means most calls now read
    those pages off disk, but the first one after the files age out still pays,
    and so does every start of this process. Doing it here means it happens with
    nobody waiting on it.

    Failures are logged and the loop continues. A scraper outage should cost the
    tab its freshness, not the whole process: `upcoming` still serves whatever
    was last cached, and `_score_upcoming` falls back to the published fixture
    file on its own.

    A thread with a stop flag rather than a task that gets cancelled, because
    `asyncio.to_thread` cannot be cancelled. Shutdown used to cancel this task
    and then `await` it, and that await could only return once the scrape
    underneath had finished: 85 seconds of rate-limited fetches on a good day,
    unbounded while soccerdata retries. So every graceful stop of the API hung
    on a web scrape, for a cache that is thrown away on exit anyway.

    `stop.wait` doubles as the sleep, so stopping takes effect at the end of
    the current pass rather than one interval later.
    """
    while not stop.is_set():
        try:
            _refresh_upcoming()
        except Exception:  # noqa: BLE001 - a warmer that dies is worse than one that retries
            logger.exception("Could not warm the fixture cache; will retry")
        stop.wait(FIXTURE_WARM_INTERVAL.total_seconds())


def _score_upcoming() -> list[Prediction]:
    """Fetch and score every published fixture. Expensive; call via the cache.

    Fixtures come from the season schedule rather than football-data's rolling
    file. That file is a snapshot, not a schedule -- on a Monday it routinely
    holds the round that has just been *played* -- and it publishes no UEFA
    divisions at all, so a Champions League tie could never appear through it.
    """
    model, _ = _require_model()

    fixtures = _upcoming_fixture_list()
    if fixtures.empty:
        return []

    scored = build_upcoming_features(state.tmh, fixtures, strength=state.strength)
    if scored.empty:
        logger.warning("No published fixtures matched a known team")
        return []

    carry = ["League", "Date", "HomeTeam", "AwayTeam"]
    extras = [c for c in (*ODDS_COLUMNS, "competition") if c in fixtures.columns]
    if extras:
        scored = scored.merge(
            fixtures[[*carry, *extras]].assign(Date=pd.to_datetime(fixtures["Date"])),
            on=carry,
            how="left",
        )
    scored["competition"] = scored.get("competition", store.DOMESTIC)
    scored["competition"] = scored["competition"].fillna(store.DOMESTIC)

    # A European tie is cross-league by construction, so it needs the same
    # correction `/predict` applies -- the model has never trained on a match
    # between two divisions and cannot judge the gap itself.
    divisions = {
        side: [_division_of(t, lg) for t, lg in zip(scored[col], scored["League"], strict=True)]
        for side, col in (("home", "HomeTeam"), ("away", "AwayTeam"))
    }
    mu_home, mu_away = model.predict_goal_rates(scored[state.columns])
    mu_home, mu_away = adjust_for_league(
        mu_home, mu_away, divisions["home"], divisions["away"], state.league_offsets
    )
    preds = model.frame_from_rates(mu_home, mu_away, index=scored.index)

    frame = pd.concat([scored.reset_index(drop=True), preds.reset_index(drop=True)], axis=1)
    frame["home_division"] = divisions["home"]
    frame["away_division"] = divisions["away"]
    frame["league_adjusted"] = [
        h != a and bool(state.league_offsets)
        for h, a in zip(divisions["home"], divisions["away"], strict=True)
    ]
    drivers = model.explain(scored[state.columns], top_n=5)
    return _to_predictions(frame, drivers)


def _upcoming_fixture_list() -> pd.DataFrame:
    """Scheduled fixtures across the five leagues and the Champions League.

    Odds come from football-data, which is the only source for them and covers
    the domestic leagues only -- a European tie simply has none, and the
    accuracy page's market benchmark is absent for those rows rather than wrong.
    """
    from footballml.ingest.schedule import upcoming_fixtures

    try:
        domestic = upcoming_fixtures()
    except Exception as exc:  # noqa: BLE001 - a scraper outage must not 500
        logger.warning("No schedule available (%s); falling back to the fixture file", exc)
        domestic = fetch_fixtures(attempts=FIXTURE_FILE_ATTEMPTS)
    domestic = domestic.assign(competition=store.DOMESTIC) if not domestic.empty else domestic

    european = _upcoming_european()
    fixtures = pd.concat([f for f in (domestic, european) if not f.empty], ignore_index=True)
    if fixtures.empty:
        return fixtures

    # Odds are decoration here: the fixtures are already built and about to be
    # scored, and this only adds the market number shown beside ours on a card.
    # It was the one unguarded fetch in this function, between two that are
    # guarded, and football-data resetting the connection took the whole
    # endpoint down with a 500 -- a cosmetic enrichment failing the thing it
    # decorates. A card without a market row is the correct degraded state.
    global _last_odds
    try:
        odds = fetch_fixtures(attempts=FIXTURE_FILE_ATTEMPTS)
        _last_odds = odds
    except Exception as exc:  # noqa: BLE001 - no market row beats no fixtures
        if _last_odds is None:
            logger.warning("No odds available (%s); fixtures will have no market row", exc)
            return fixtures
        logger.warning("No fresh odds (%s); reusing the last ones served", exc)
        odds = _last_odds

    odds_cols = [c for c in ODDS_COLUMNS if c in odds.columns]
    if odds_cols and not odds.empty:
        key = ["League", "Date", "HomeTeam", "AwayTeam"]
        odds = odds[[*key, *odds_cols]].assign(Date=pd.to_datetime(odds["Date"]))
        fixtures = fixtures.merge(odds, on=key, how="left")
    return fixtures


def _upcoming_european() -> pd.DataFrame:
    """Upcoming UEFA ties where both clubs are rateable.

    Only Champions League, and only ties between big-five clubs: a match
    against Benfica or Ajax has no form, no xG and no squad rating to predict
    from. That is 41% of a UCL round, which is why the page says so.
    """
    from footballml.ingest.european import big_five_only
    from footballml.ingest.schedule import COMPETITION_HORIZON_DAYS, upcoming_fixtures

    try:
        schedule = upcoming_fixtures(
            list(SHOWN_COMPETITIONS), horizon_days=COMPETITION_HORIZON_DAYS
        )
    except Exception as exc:  # noqa: BLE001 - one missing source is survivable
        logger.warning("No European schedule (%s)", exc)
        return pd.DataFrame()
    if schedule.empty:
        return pd.DataFrame()

    # Named in one place and passed as a mapping: `big_five_only` wants the
    # result columns present and empty, because a fixture has no result yet, and
    # `pd.NA` is not something the stubs will let `assign` take as a keyword.
    unplayed: dict[str, Any] = {"FTHG": pd.NA, "FTAG": pd.NA, "FTR": pd.NA}
    kept, _ = big_five_only(schedule.assign(**unplayed), state.tmh)
    if kept.empty:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            # The home side's division, not the competition: `LEAGUE_CODES` has
            # no UEFA entry and a NaN `league_code` is a value no training row
            # ever carried.
            "League": kept["home_league"],
            "competition": kept["League"],
            "Season": kept["Season"],
            "Date": pd.to_datetime(kept["Date"]),
            "HomeTeam": kept["HomeTeam"],
            "AwayTeam": kept["AwayTeam"],
        }
    )


@app.get("/matches", response_model=list[Prediction])
def matches(
    league: str | None = Query(None),
    limit: int = Query(50, le=500),
    offset: int = Query(0, ge=0),
) -> list[Prediction]:
    """Recent played matches, predicted and compared against what happened.

    Scored with the current model, so these are retrospective rather than a
    track record. The honest track record lives at ``/accuracy``, which reads
    only predictions stored before kickoff.
    """
    if league in SHOWN_COMPETITIONS:
        return _european_matches(league, limit, offset)

    model, _ = _require_model()

    played = state.features[state.features["FTR"].notna()]
    if league:
        played = played[played["League"] == league]

    # Take the same window from every source before merging. Each is sorted by
    # date, so a row beyond this window cannot reach the merged one either.
    take = offset + limit

    window = played.sort_values("Date", ascending=False).iloc[:take]
    scored: list[Prediction] = []
    if not window.empty:
        preds = model.predict_frame(window[state.columns])
        frame = pd.concat([window.reset_index(drop=True), preds.reset_index(drop=True)], axis=1)
        scored = _to_predictions(frame)

    # Anything played since the feature table ends can only come from the store.
    fresher = [] if played.empty else _recent_from_store(played["Date"].max(), league)

    # European ties belong under "All competitions" as well as under their own
    # filter. They were reachable only by selecting Champions League, so a tie
    # appeared on the Upcoming board -- which has always merged both -- and then
    # vanished the moment it was played, unless the reader changed the dropdown.
    # Same page, same dropdown, opposite behaviour.
    #
    # They are merged rather than recomputed because `state.features` holds only
    # domestic matches: European results are kept out of the match history on
    # purpose, so there is nothing here to score them from.
    european = _european_matches(None, take, 0) if league is None else []

    # One row per fixture. The store's copy wins where both have it: it was
    # committed before kickoff, where the others are retrospective.
    merged: dict[tuple, Prediction] = {}
    for entry in [*scored, *european, *fresher]:
        merged[(entry.date, entry.home_team, entry.away_team, entry.competition)] = entry
    ordered = sorted(merged.values(), key=lambda p: p.date, reverse=True)
    return ordered[offset:take]


def _recent_from_store(known_through: pd.Timestamp, league: str | None) -> list[Prediction]:
    """Settled predictions for matches the feature table has not caught up to.

    Recent results are normally re-scored from `state.features`, which advances
    only when football-data publishes a match. That source fell three weeks
    behind in October 2026 -- the table ended 2026-09-20 while the leagues had
    played on -- and the page simply stopped at the last row it had, with no
    way for a reader to tell a stale feed from a quiet fortnight.

    These rows are the forecasts stored before those kickoffs, settled from the
    schedule pages, and flagged `predicted_before_kickoff` so the page can say
    which kind of prediction it is showing.

    They carry a market row wherever the store has one. That is not every row:
    `score_upcoming` takes odds from football-data's fixtures file at the moment
    it predicts, and when that file is unreachable the forecast is stored
    without them. The gap closes on its own -- once football-data publishes the
    match it enters the feature table *with* closing odds, and the branch above
    serves that row instead of this one.
    """
    try:
        rows = store.settled()
    except Exception:  # noqa: BLE001 - a missing store must not break the page
        logger.exception("Could not read the prediction store")
        return []
    if rows.empty:
        return []

    rows = rows.assign(Date=pd.to_datetime(rows["Date"]))
    rows = rows[rows["Date"] > pd.Timestamp(known_through)]
    if league:
        rows = rows[rows["League"] == league]
    if rows.empty:
        return []

    out = []
    rows = _with_strength(rows.sort_values("Date", ascending=False))
    for _, r in rows.iterrows():
        goals_home, goals_away = r.get("actual_home_goals"), r.get("actual_away_goals")
        modal_home, modal_away = int(r["modal_score_home"]), int(r["modal_score_away"])
        entry = Prediction(
            league=str(r["League"]),
            date=as_timestamp(r["Date"]).date(),
            home_team=str(r["HomeTeam"]),
            away_team=str(r["AwayTeam"]),
            competition=str(r.get("competition") or store.DOMESTIC),
            expected_goals_home=float(r["expected_goals_home"]),
            expected_goals_away=float(r["expected_goals_away"]),
            prob_home_win=float(r["prob_home_win"]),
            prob_draw=float(r["prob_draw"]),
            prob_away_win=float(r["prob_away_win"]),
            predicted_outcome=str(r["predicted_outcome"]),
            modal_score_home=modal_home,
            modal_score_away=modal_away,
            prob_over_2_5=float(r["prob_over_2_5"]),
            prob_btts=float(r["prob_btts"]),
            predicted_before_kickoff=True,
            # Rebuilt from the stored goal rates, so the expanded card for
            # a European tie shows the same analysis as a domestic one.
            **_scoreline_detail(
                float(r["expected_goals_home"]),
                float(r["expected_goals_away"]),
                modal_home,
                modal_away,
            ),
            **_stored_market(r),
            actual_home_goals=None if pd.isna(goals_home) else int(goals_home),
            actual_away_goals=None if pd.isna(goals_away) else int(goals_away),
            actual_result=str(r["actual_result"]),
            # Without this the card reads "no prior matches" beside Lille,
            # which is false and reads as a data error rather than as the
            # results feed being behind. The index only reaches as far as
            # the feature table does, so this is the form going into the
            # *last match we have*, not into this one -- which is the same
            # limitation the rest of the row already has.
            form_home=_form_for(str(r["HomeTeam"]), r["Date"]),
            form_away=_form_for(str(r["AwayTeam"]), r["Date"]),
        )

        # Read exactly as the domestic path reads it, off the joined frame.
        for side in ("home", "away"):
            for metric in ("overall", "attack", "defence"):
                value = r.get(f"{side}_strength_{metric}")
                if pd.notna(value):
                    setattr(entry, f"strength_{side}_{metric}", round(float(value), 1))

        # These rows are the newest on the page -- played after the feature
        # table ends -- so this is usually `None`: the xG feed is a day or two
        # behind the schedule pages that settled them. That is the honest
        # answer, and the card says so rather than leaving a gap.
        entry.retrodiction = _retrodiction(r)

        out.append(entry)
    return out


class _Market(TypedDict, total=False):
    """The three keys `_stored_market` may contribute to a `Prediction`.

    A plain `dict[str, float]` splatted with `**` has to be checkable against
    every keyword the model still has open, which it is not. Spelling the keys
    out makes the splat mean something; `total=False` is the "or nothing" the
    function's docstring promises.
    """

    market_prob_home: float
    market_prob_draw: float
    market_prob_away: float


def _stored_market(row: pd.Series) -> _Market:
    """The market's view of a stored prediction, de-vigged, or nothing.

    Discover's "where we disagreed with the bookmakers" filters on these, so a
    row that has odds and does not report them is silently dropped from that
    list. Eight of the fifty-two settled predictions were being discarded this
    way while the odds sat in the store unused.
    """
    cols = list(ODDS_COLUMNS)
    if any(pd.isna(row.get(c)) for c in cols):
        return _Market()
    market = odds_implied_probs(pd.DataFrame([{c: float(row[c]) for c in cols}]), ODDS_COLUMNS)[0]
    return {
        "market_prob_home": round(float(market[0]), 4),
        "market_prob_draw": round(float(market[1]), 4),
        "market_prob_away": round(float(market[2]), 4),
    }


def _form_for(team: str, before: pd.Timestamp) -> TeamForm | None:
    """Recent form for a card served from the store, or None if unknown."""
    try:
        return TeamForm(**vars(recent_form(state.form_index, team, before)))
    except Exception:  # noqa: BLE001 - a missing team costs a strip, not the card
        return None


def _european_matches(competition: str | None, limit: int, offset: int) -> list[Prediction]:
    """Played European ties, already scored.

    ``competition`` of ``None`` means every shown one. Anything outside
    :data:`SHOWN_COMPETITIONS` returns nothing, however explicitly it is asked
    for -- see the comment below.

    Served from `european_predictions.csv` rather than recomputed, because
    `state.features` holds only domestic matches -- European results are kept
    out of the match history on purpose. Without this, selecting a competition
    under "Recent results" is a permanent dead end: the filter would match
    nothing, for ever, with no way for the reader to tell that from "no matches
    have been played yet".
    """
    if state.european.empty:
        return []
    # Clamped to the shown set whatever is asked for. Europa and Conference are
    # scored into this file because they feed the cross-league correction, not
    # because they are fit to display -- we can rate 14% and 6% of their ties,
    # so a page of them would be 86-94% holes. The endpoint already refuses to
    # pass one; this is the second lock on the same door.
    wanted = [
        c for c in ([competition] if competition else SHOWN_COMPETITIONS) if c in SHOWN_COMPETITIONS
    ]
    rows = state.european[state.european["competition"].isin(wanted)]
    rows = rows[rows["FTR"].notna()]
    window = rows.sort_values("Date", ascending=False).iloc[offset : offset + limit]
    if window.empty:
        return []

    frame = window.rename(columns={"home_league": "home_division", "away_league": "away_division"})
    # `_to_predictions` reads the result straight off FTR/FTHG/FTAG, so those
    # stay as they are. `League` becomes the home division for display, matching
    # how these were stored.
    frame = frame.assign(
        League=frame["home_division"],
        league_adjusted=frame["home_division"] != frame["away_division"],
    )
    # Form is attached, unlike before. It is drawn from `state.form_index`,
    # which is built from the *domestic* match history -- and that is exactly
    # the right window for a European tie: the last five league matches each
    # club played before it. Every one of the 72 clubs in this file is in that
    # index, since the ties are filtered to big-five clubs on both sides, so
    # nothing here is reaching for a team it cannot find.
    return _to_predictions(frame)


@app.post("/predict", response_model=Prediction)
def predict(request: PredictRequest) -> Prediction:
    """Predict any pairing, using each side's form as of today.

    The only endpoint that runs the model live rather than serving stored output.
    """
    model, _ = _require_model()

    known = set(state.tmh["Team"].unique())
    home, away = (_canonical_team(t, known) for t in (request.home_team, request.away_team))
    if home == away:
        raise HTTPException(400, "A team cannot play itself")

    league = request.league
    if league is None:
        recent = state.tmh[state.tmh["Team"] == home].nlargest(1, "Date")
        league = str(recent["League"].iloc[0])

    fixture = pd.DataFrame(
        [
            {
                "League": league,
                "Season": str(state.tmh["Season"].max()),
                # Dated a day ahead so it sorts after every played match and
                # therefore picks up each side's complete history.
                "Date": pd.Timestamp.today().normalize() + pd.Timedelta(days=1),
                "HomeTeam": home,
                "AwayTeam": away,
            }
        ]
    )

    scored = build_upcoming_features(state.tmh, fixture, strength=state.strength)
    if scored.empty:
        raise HTTPException(422, "Could not build features for that pairing")

    # The model cannot make this correction for itself: every match it trained
    # on was domestic, so the gap between two leagues is always zero in its
    # training data. See `footballml.league_adjust`. A same-league pairing has a
    # zero gap and passes through untouched.
    home_division = _division_of(home, league)
    away_division = _division_of(away, league)
    mu_home, mu_away = model.predict_goal_rates(scored[state.columns])
    corrected_home, corrected_away = adjust_for_league(
        mu_home, mu_away, home_division, away_division, state.league_offsets
    )
    preds = model.frame_from_rates(corrected_home, corrected_away, index=scored.index)

    frame = pd.concat([scored.reset_index(drop=True), preds.reset_index(drop=True)], axis=1)
    frame["league_adjusted"] = home_division != away_division and bool(state.league_offsets)
    frame["home_division"] = home_division
    frame["away_division"] = away_division
    drivers = model.explain(scored[state.columns], top_n=5) if request.explain else None
    return _to_predictions(frame, drivers)[0]


def _division_of(team: str, fallback: str) -> str:
    """The domestic league a club plays in, for the cross-league correction.

    Taken from the match history rather than the fixture's own label, which for
    a hypothetical pairing is the *home* side's league and so would report both
    clubs as playing in the same one.

    A club we have never seen falls back to the label. If that label is a
    competition rather than a division -- "UCL" -- the correction would look up
    an offset that does not exist, get 0.0, and silently become the identity for
    exactly the match that needs it most. These fixtures are filtered to
    big-five clubs so it should not arise; warn loudly if it ever does.
    """
    rows = state.tmh[state.tmh["Team"] == team]
    if not rows.empty:
        return str(rows.nlargest(1, "Date")["League"].iloc[0])
    if fallback not in LEAGUE_CODES:
        logger.warning(
            "No division known for %r and the fixture is labelled %r, which is not "
            "a division -- the cross-league correction will not apply to it",
            team,
            fallback,
        )
    return fallback


def _by_competition(rows: pd.DataFrame) -> dict[str, CompetitionAccuracy]:
    """Each competition's record on its own, never pooled.

    Skill over a base rate is 12.8% on domestic matches and 6.2% on
    cross-league ones, measured over 822 UEFA ties. Publishing one blended
    figure would overstate the European predictions and flatter the domestic
    ones, which is the kind of claim this project takes trouble to avoid.
    """
    if rows.empty or "competition" not in rows.columns:
        return {}
    return _per_group(
        rows, rows["competition"].fillna(store.DOMESTIC), PROB_COLUMNS, "actual_result"
    )


@app.get("/accuracy", response_model=Accuracy)
def accuracy(league: str | None = Query(None)) -> Accuracy:
    """Track record over predictions stored *before* kickoff and later settled."""
    rows = store.settled()
    if rows.empty:
        raise HTTPException(
            404,
            "No settled predictions yet. Predictions accumulate once "
            "`python -m pipelines.score_upcoming` runs regularly.",
        )
    if league:
        rows = rows[rows["League"] == league]
        if rows.empty:
            raise HTTPException(404, f"No settled predictions for {league}")

    probs = rows[PROB_COLUMNS].to_numpy()
    actual = rows["actual_result"]
    metrics = evaluate(actual, probs)

    result = Accuracy(
        # `evaluate` returns one `dict[str, float]`, so the count comes back as a
        # float and has to be asked for as a count again here.
        n=int(metrics["n"]),
        accuracy=round(metrics["accuracy"], 4),
        rps=round(metrics["rps"], 4),
        log_loss=round(metrics["log_loss"], 4),
        brier=round(metrics["brier"], 4),
        rps_base_rate=round(evaluate(actual, base_rate_probs(actual, len(rows)))["rps"], 4),
        accuracy_base_rate=round(float(actual.value_counts(normalize=True).max()), 4),
        exact_score=_exact_score_rate(rows),
        by_league=_per_group(rows, rows["League"], PROB_COLUMNS, "actual_result"),
        by_competition=_by_competition(rows),
        calibration=_calibration_bins(actual, probs),
    )

    result.rps_market = _market_rps(rows, "actual_result")
    return result


#: Column names differ between the two sources; this maps each onto MatchResult.
_LIVE_COLUMNS = {
    "prob_home_win": "prob_home_win",
    "prob_draw": "prob_draw",
    "prob_away_win": "prob_away_win",
    "predicted_outcome": "predicted_outcome",
    "expected_goals_home": "expected_goals_home",
    "expected_goals_away": "expected_goals_away",
    "actual_home_goals": "actual_home_goals",
    "actual_away_goals": "actual_away_goals",
    "actual_result": "actual_result",
}
_BACKTEST_COLUMNS = {
    "prob_home_win": "prob_H",
    "prob_draw": "prob_D",
    "prob_away_win": "prob_A",
    "expected_goals_home": "mu_home",
    "expected_goals_away": "mu_away",
    "actual_home_goals": "FTHG",
    "actual_away_goals": "FTAG",
    "actual_result": "FTR",
}


def _to_match_result(row: pd.Series, source: str, columns: dict[str, str]) -> MatchResult:
    """Build one settled-match row from whichever source it came from."""
    probs = {
        key: float(row[columns[key]]) for key in ("prob_home_win", "prob_draw", "prob_away_win")
    }
    actual = str(row[columns["actual_result"]])

    predicted = row.get(columns.get("predicted_outcome", ""))
    if pd.isna(predicted):
        # The backtest stores probabilities but not the pick; it is the argmax.
        by_outcome = {
            "H": probs["prob_home_win"],
            "D": probs["prob_draw"],
            "A": probs["prob_away_win"],
        }
        predicted = max(by_outcome, key=lambda k: by_outcome[k])

    chosen = {"H": "prob_home_win", "D": "prob_draw", "A": "prob_away_win"}[str(predicted)]

    def maybe(key: str) -> float | None:
        column = columns.get(key)
        if column is None or column not in row or pd.isna(row[column]):
            return None
        return round(float(row[column]), 3)

    return MatchResult(
        source=source,
        league=str(row["League"]),
        date=pd.Timestamp(row["Date"]).date(),
        home_team=str(row["HomeTeam"]),
        away_team=str(row["AwayTeam"]),
        predicted_outcome=str(predicted),
        prob_home_win=round(probs["prob_home_win"], 4),
        prob_draw=round(probs["prob_draw"], 4),
        prob_away_win=round(probs["prob_away_win"], 4),
        expected_goals_home=maybe("expected_goals_home"),
        expected_goals_away=maybe("expected_goals_away"),
        actual_home_goals=int(row[columns["actual_home_goals"]]),
        actual_away_goals=int(row[columns["actual_away_goals"]]),
        actual_result=actual,
        correct=str(predicted) == actual,
        confidence=round(probs[chosen] * 100, 1),
    )


def _backtest_freshness() -> tuple[str | None, bool | None]:
    """When the walk-forward run happened, and whether its inputs have moved.

    Deliberately **not** a comparison against the serving model's version. Each
    backtest fold fits its own model on the seasons before the one it scores,
    so the metrics have never described the artifact being served; tying the
    verdict to `model_version` would assert exactly the relationship that does
    not hold. What ages them is the data underneath, so that is what is
    compared -- the digests `pipelines.backtest` recorded against the files as
    they stand now.

    Returns ``(None, None)`` when no provenance was recorded, which is every
    file written before this existed. Unknown is reported as unknown rather
    than as fresh.
    """
    meta_path = PROCESSED_DIR / "backtest_meta.json"
    if state.backtest.empty or not meta_path.exists():
        return None, None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):  # pragma: no cover - corrupt sidecar
        logger.warning("Could not read %s; backtest freshness unknown", meta_path.name)
        return None, None

    recorded = meta.get("inputs") or {}
    moved = [
        name
        for name, digest in recorded.items()
        if digest is not None and _digest(PROCESSED_DIR / name) != digest
    ]
    if moved:
        logger.warning(
            "The backtest was evaluated on an older %s; its accuracy figures "
            "describe data that has since changed. Re-run "
            "`python -m pipelines.backtest --all-leagues --save-predictions`.",
            " and ".join(moved),
        )
    return meta.get("evaluated_at"), bool(moved)


def _digest(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.md5(path.read_bytes()).hexdigest()[:12]  # noqa: S324 - a cache key


#: Below this combined xG a match has no chances worth reading a result against.
#:
#: Catches exactly one match in 21,933 -- Bastia 0-3 Lyon, 2017-04-16, abandoned
#: after crowd trouble and awarded, so both sides record 0.00. Without the gate
#: the page would tell a reader that result had a 0.0% chance. The 0.1% quantile
#: of combined match xG is 0.431, so this floor catches the degenerate case and
#: nothing genuine.
MIN_TOTAL_MATCH_XG = 0.1


def _match_xg_lookup(tmh: pd.DataFrame) -> dict[tuple, tuple[float, float]]:
    """Each played match's own xG, keyed `(date, home, away)`.

    Read off the home-perspective row alone: `xGAgainst` there equals the away
    row's `xGFor` on all 29,239 rows with zero mismatches, and
    `(Date, Team, Opponent)` has no duplicates, so there is nothing to merge.
    """
    needed = {"Venue", "Team", "Opponent", "Date", "xGFor", "xGAgainst"}
    if tmh.empty or not needed <= set(tmh.columns):
        return {}
    home = tmh[tmh["Venue"].astype(str).str.lower() == "home"]
    home = home.dropna(subset=["xGFor", "xGAgainst"])
    return {
        (as_timestamp(r.Date).date(), r.Team, r.Opponent): (
            as_float(r.xGFor),
            as_float(r.xGAgainst),
        )
        for r in home.itertuples()
    }


def _xg_through(match_xg: dict[tuple, tuple[float, float]]) -> date | None:
    """The newest match date we hold any xG for.

    Taken from the lookup rather than from the history, so it answers the
    question a reader actually has -- how far does the shot data reach -- and
    not how far the results do. The two part company exactly when this matters:
    `build_dataset` carries forward the xG already on disk when Understat is
    unreachable, so the results run on to today while this stays put on the
    last day the source answered.

    `None` on an empty lookup, which is a first-ever build rather than an
    outage, and is reported as unknown rather than as a date.
    """
    return max((key[0] for key in match_xg), default=None)


def _retrodiction(row: pd.Series) -> Retrodiction | None:
    """How likely the result was, given the chances the match actually produced.

    Returns `None` rather than a placeholder whenever it cannot be computed --
    an unplayed fixture, a European tie (those carry no xG), a match before
    Understat's data starts in 2014/15, or the one abandoned match caught by
    :data:`MIN_TOTAL_MATCH_XG`.

    `rho` comes from the serving model, as it does for every other scoreline
    number here. That it is the *model's* rho, fitted against pre-match rates
    rather than these, turns out not to matter: across the whole plausible
    range the probability of the observed result moves by at most 0.0154
    (rho=0) and 0.0117 (rho=-0.10). Measured, in `EXPERIMENTS.md`.
    """
    actual = row.get("FTR") if "FTR" in row else row.get("actual_result")
    if not isinstance(actual, str) or actual not in OUTCOMES:
        return None
    key = (pd.Timestamp(row["Date"]).date(), row["HomeTeam"], row["AwayTeam"])
    pair = state.match_xg.get(key)
    if pair is None:
        return None
    xg_home, xg_away = pair
    if xg_home + xg_away < MIN_TOTAL_MATCH_XG:
        return None

    rho = state.metadata.rho if state.metadata else 0.0
    probs = outcome_probs(score_matrix(xg_home, xg_away, rho=rho))[0]
    return Retrodiction(
        xg_home=round(xg_home, 2),
        xg_away=round(xg_away, 2),
        prob_home_win=round(float(probs[0]), 4),
        prob_draw=round(float(probs[1]), 4),
        prob_away_win=round(float(probs[2]), 4),
        prob_actual=round(float(probs[OUTCOMES.index(actual)]), 4),
    )


def _retrodict_all(tmh: pd.DataFrame) -> pd.DataFrame:
    """Score every played match against the chances it produced.

    Vectorised over the whole history rather than per request: 22,018 matches
    in about 60ms, against roughly the same cost repeated on every page load if
    it were done lazily.

    Carries the same gate as the per-match version, for the same reason -- the
    one abandoned match with no shots on either side would otherwise sit at the
    top of a board titled "against the run of play", which is exactly the
    confident-but-empty number the site exists not to publish.
    """
    needed = {
        "Venue",
        "Team",
        "Opponent",
        "Date",
        "xGFor",
        "xGAgainst",
        "GoalsFor",
        "GoalsAgainst",
        "League",
        "Season",
    }
    if tmh.empty or not needed <= set(tmh.columns):
        return pd.DataFrame()

    home = tmh[tmh["Venue"].astype(str).str.lower() == "home"]
    home = home.dropna(subset=["xGFor", "xGAgainst", "GoalsFor", "GoalsAgainst"])
    home = home[home["xGFor"] + home["xGAgainst"] >= MIN_TOTAL_MATCH_XG]
    if home.empty:
        return pd.DataFrame()

    rho = state.metadata.rho if state.metadata else 0.0
    probs = outcome_probs(
        score_matrix(
            home["xGFor"].to_numpy(dtype=float),
            home["xGAgainst"].to_numpy(dtype=float),
            rho=rho,
        )
    )
    goals_for = home["GoalsFor"].to_numpy()
    goals_against = home["GoalsAgainst"].to_numpy()
    column = np.where(goals_for > goals_against, 0, np.where(goals_for < goals_against, 2, 1))
    return pd.DataFrame(
        {
            "Season": home["Season"].astype(str).to_numpy(),
            "League": home["League"].to_numpy(),
            "Date": pd.to_datetime(home["Date"]).to_numpy(),
            "HomeTeam": home["Team"].to_numpy(),
            "AwayTeam": home["Opponent"].to_numpy(),
            "FTHG": goals_for.astype(int),
            "FTAG": goals_against.astype(int),
            "xg_home": home["xGFor"].to_numpy(dtype=float),
            "xg_away": home["xGAgainst"].to_numpy(dtype=float),
            "prob_actual": probs[np.arange(len(home)), column],
            # All three, not only the one that happened: the projected table
            # turns these into expected points, which needs the distribution
            # rather than the realised outcome. Free -- `outcome_probs` has
            # already computed them.
            "prob_home": probs[:, 0],
            "prob_draw": probs[:, 1],
            "prob_away": probs[:, 2],
        }
    )


def _exact_score_rate(rows: pd.DataFrame) -> float | None:
    """How often the single likeliest scoreline was exactly right.

    A much harder bar than picking the outcome, and worth publishing precisely
    because it is: the leader in a scoreline distribution usually carries only
    10-13%, so a reader who sees "2-1" on a card should know how often that
    lands. Roughly one in ten.

    The two sources store it differently. Live predictions were committed to
    before kickoff and carry the scoreline they named; backtest rows carry the
    two goal rates, from which the same scoreline is recovered.
    """
    if {"modal_score_home", "modal_score_away"}.issubset(rows.columns):
        predicted = rows[["modal_score_home", "modal_score_away"]].to_numpy()
        actual = rows[["actual_home_goals", "actual_away_goals"]].to_numpy()
    elif {"mu_home", "mu_away"}.issubset(rows.columns):
        # Through the Dixon-Coles matrix, not straight off the two rates. `rho`
        # moves exactly the low-score cells -- 0-0, 1-0, 0-1, 1-1 -- which is
        # where the mode almost always sits, so ignoring it would name a
        # different scoreline from the one the site showed at the time.
        rho = state.metadata.rho if state.metadata else 0.0
        matrix = score_matrix(
            rows["mu_home"].to_numpy(dtype=float),
            rows["mu_away"].to_numpy(dtype=float),
            rho=rho,
        )
        predicted = most_likely_score(matrix)
        actual = rows[["FTHG", "FTAG"]].to_numpy()
    else:
        return None

    usable = ~pd.isna(predicted).any(axis=1) & ~pd.isna(actual).any(axis=1)
    if not usable.any():
        return None
    hit = (predicted[usable] == actual[usable]).all(axis=1)
    return round(float(hit.mean()), 4)


def _market_rps(rows: pd.DataFrame, actual_col: str) -> float | None:
    """The bookmakers' RPS on whichever of these matches carried odds.

    The realistic ceiling rather than a straw man: the market has team news and
    money behind it. Published beside our own so the gap is a number on the
    page rather than something only the commit log knows.
    """
    if not all(c in rows.columns for c in ODDS_COLUMNS):
        return None
    priced = rows[rows[list(ODDS_COLUMNS)].notna().all(axis=1)]
    if priced.empty:
        return None
    market = odds_implied_probs(priced, ODDS_COLUMNS)
    return round(evaluate(priced[actual_col], market)["rps"], 4)


def _calibration_bins(actual: pd.Series, probs: np.ndarray) -> list[CalibrationBin]:
    """Predicted against observed frequency, one row per bin.

    The column names are rebuilt as `str` on the way in: `to_dict("records")`
    hands back `Hashable` keys, which is all a DataFrame promises, and a model
    cannot be constructed from keywords of that shape.
    """
    table = calibration_table(actual, probs).drop(columns=["gap"])
    return [
        CalibrationBin(**{str(name): value for name, value in row.items()})
        for row in table.to_dict("records")
    ]


def _per_group(
    rows: pd.DataFrame, by: pd.Series, prob_cols: list[str], actual_col: str
) -> dict[str, CompetitionAccuracy]:
    """The same metric block for each group, never pooled across them."""
    out = {}
    for name, block in rows.groupby(by):
        actual = block[actual_col]
        metrics = evaluate(actual, block[prob_cols].to_numpy())
        out[str(name)] = CompetitionAccuracy(
            n=int(metrics["n"]),
            accuracy=round(metrics["accuracy"], 4),
            rps=round(metrics["rps"], 4),
            rps_base_rate=round(evaluate(actual, base_rate_probs(actual, len(block)))["rps"], 4),
        )
    return out


def _summarise(rows: pd.DataFrame, prob_cols: list[str], actual_col: str) -> Accuracy:
    """Metric block for a set of settled matches."""
    probs = rows[prob_cols].to_numpy()
    actual = rows[actual_col]
    metrics = evaluate(actual, probs)

    # How often the bookmakers' shortest price won, over whichever rows carry
    # odds. This is the benchmark worth publishing beside our own accuracy: the
    # market has team news and money behind it, so it is the realistic ceiling
    # rather than a straw man.
    accuracy_market = None
    if all(c in rows.columns for c in ODDS_COLUMNS):
        priced = rows[list(ODDS_COLUMNS)].notna().all(axis=1)
        if priced.any():
            sub = rows[priced]
            favourite = np.array(OUTCOMES)[odds_implied_probs(sub, ODDS_COLUMNS).argmax(axis=1)]
            accuracy_market = round(float((favourite == sub[actual_col]).mean()), 4)

    return Accuracy(
        n=int(metrics["n"]),
        accuracy=round(metrics["accuracy"], 4),
        rps=round(metrics["rps"], 4),
        log_loss=round(metrics["log_loss"], 4),
        brier=round(metrics["brier"], 4),
        rps_base_rate=round(evaluate(actual, base_rate_probs(actual, len(rows)))["rps"], 4),
        # Always predicting whichever outcome is most common -- in practice a
        # home win. The floor any real model has to clear.
        accuracy_base_rate=round(float(actual.value_counts(normalize=True).max()), 4),
        accuracy_market=accuracy_market,
        # Never rendered until now, though it has been computed all along: the
        # market's RPS is the comparison that makes ours mean something.
        rps_market=_market_rps(rows, actual_col),
        exact_score=_exact_score_rate(rows),
        by_league=_per_group(rows, rows["League"], prob_cols, actual_col),
        calibration=_calibration_bins(actual, probs),
    )


@app.get("/accuracy/history", response_model=MatchResultPage)
def accuracy_history(
    source: str = Query("backtest", description="live | backtest"),
    league: str | None = Query(None),
    limit: int = Query(50, le=500),
    offset: int = Query(0, ge=0),
) -> MatchResultPage:
    """Settled matches with the prediction beside the real score, newest first.

    ``live`` reads only predictions stored before kickoff -- the honest track
    record, currently very short. ``backtest`` reads the walk-forward run, where
    every match was predicted by a model trained solely on earlier seasons.
    Both are out-of-sample; only the first was committed to in advance, and the
    two are kept apart so the stronger claim is never made for the weaker data.
    """
    if source not in {"live", "backtest"}:
        raise HTTPException(400, "source must be 'live' or 'backtest'")

    if source == "live":
        rows = store.settled()
        columns, prob_cols, actual_col = _LIVE_COLUMNS, PROB_COLUMNS, "actual_result"
    else:
        rows = state.backtest
        columns = _BACKTEST_COLUMNS
        prob_cols, actual_col = ["prob_H", "prob_D", "prob_A"], "FTR"

    if rows.empty:
        hint = (
            "Run `python -m pipelines.score_upcoming` regularly to build one."
            if source == "live"
            else "Run `python -m pipelines.backtest --all-leagues --save-predictions`."
        )
        raise HTTPException(404, f"No {source} results yet. {hint}")

    rows = rows[rows[actual_col].notna()]
    if league:
        rows = rows[rows["League"] == league]
    if rows.empty:
        raise HTTPException(404, f"No {source} results for {league}")

    summary = _summarise(rows, prob_cols, actual_col)
    if source != "live":
        # Only the backtest can go stale. The live record settles continuously,
        # so "when was it evaluated" has no meaning there.
        summary.evaluated_at = state.backtest_evaluated_at
        summary.stale = state.backtest_stale
    window = rows.sort_values("Date", ascending=False).iloc[offset : offset + limit]

    return MatchResultPage(
        source=source,
        total=len(rows),
        summary=summary,
        matches=[_to_match_result(r, source, columns) for _, r in window.iterrows()],
    )
