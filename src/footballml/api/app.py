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
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, TypedDict, TypeVar

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from footballml import registry, store
from footballml.achievement import club_histories, expected_points
from footballml.api import advanced_routes
from footballml.api.schemas import (
    Accuracy,
    Achievement,
    AchievementPoint,
    AgainstTheRun,
    CalibrationBin,
    ClubAchievement,
    CompetitionAccuracy,
    Driver,
    EloHistory,
    EloPoint,
    EloRankEntry,
    EloRanking,
    GemsClaim,
    Health,
    HiddenGem,
    HiddenGems,
    LeagueStrength,
    LikelyScore,
    LineValidity,
    MatchResult,
    MatchResultPage,
    ModelInfo,
    OnePlayerInsight,
    PlayerPage,
    PlayerRating,
    Prediction,
    PredictionFamily,
    PredictRequest,
    ProjectedTeam,
    RatingInsights,
    Retrodiction,
    SeasonProjection,
    SimilarPlayer,
    SimilarPlayers,
    TeamForm,
    TeamStrength,
    TeamStrengthPage,
)
from footballml.atomic import write_json
from footballml.cells import as_float, as_int, as_timestamp
from footballml.data import (
    ODDS_COLUMNS,
    PROCESSED_DIR,
    load_raw_odds,
    load_team_match_history,
    load_team_strength,
)
from footballml.entities import load_aliases
from footballml.features.build import (
    LEAGUE_CODES,
    _next_season,
    add_team_strength,
    build_match_features,
    build_upcoming_features,
)
from footballml.features.elo import START as ELO_START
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
)
from footballml.models.match_model import OUTCOMES, TOP_SCORES, feature_columns
from footballml.players.fallback import STAND_IN_SOURCES, duel_scores
from footballml.players.gems import (
    INCOMPLETE_SEASONS,
    MIN_MINUTES,
    hidden_gems,
)
from footballml.players.similarity import (
    SUB_RATINGS,
    attribute_set,
    similar_players,
    values_for,
)
from footballml.players.team_strength import MIN_RATED_PLAYERS

logger = logging.getLogger(__name__)

#: Upcoming fixtures change at most a few times a day, and predicting them costs
#: a feature build over the full history. Cache rather than recompute per request.
FIXTURE_CACHE_TTL = timedelta(minutes=30)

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


@dataclass
class State:
    """Everything loaded once at startup and shared across requests."""

    model: Any = None
    metadata: registry.ModelMetadata | None = None
    tmh: pd.DataFrame = field(default_factory=pd.DataFrame)
    features: pd.DataFrame = field(default_factory=pd.DataFrame)
    columns: list[str] = field(default_factory=list)
    form_index: dict = field(default_factory=dict)
    players: pd.DataFrame = field(default_factory=pd.DataFrame)
    teams: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: The pre-season squad rating, from `pipelines.build_squad_strength`. A
    #: second column beside `teams`, never a substitute: it is measurably worse
    #: on all three validity correlations and exists because it covers the
    #: season in progress, which the measured rating cannot until about half of
    #: it has been played.
    squads: pd.DataFrame = field(default_factory=pd.DataFrame)
    backtest: pd.DataFrame = field(default_factory=pd.DataFrame)

    #: Each played match's own xG, keyed `(date, home, away)`.
    #:
    #: A dict rather than columns on `state.features`, and that is the whole
    #: point. `feature_columns` is a *denylist* -- "every numeric column that is
    #: not an identifier or target" -- so a `match_xg_home` column there becomes
    #: a model input on the next build. Its own docstring records the last time
    #: this happened: "the moment the API joined them for display, every odds
    #: column silently became a model feature." Same-match xG is a far more
    #: plausible-looking feature than a bookmaker price, so it never goes near
    #: that frame.
    match_xg: dict[tuple, tuple[float, float]] = field(default_factory=dict)

    #: The newest match date in `match_xg`, so `/health` can report how far the
    #: shot data reaches without walking the dict on every request.
    xg_through: date | None = None

    #: Every played match scored against its own chances, newest first. The
    #: same retrodiction a match card shows, computed once so the "against the
    #: run of play" board does not re-run 22,000 Dixon-Coles matrices per
    #: request. 60ms to build; it is derived from `match_xg`, which is why it
    #: is rebuilt beside it.
    retrodicted: pd.DataFrame = field(default_factory=pd.DataFrame)

    #: When the walk-forward run was evaluated, and whether the files it read
    #: have changed since. `None` for both means no provenance was recorded --
    #: reported as unknown rather than quietly as fresh.
    backtest_evaluated_at: str | None = None
    backtest_stale: bool | None = None
    #: Squad strength for the model's features -- distinct from `teams`, which is
    #: the same file presented for display. Every feature build must pass it, or
    #: the artifact's expected columns cannot be produced.
    strength: pd.DataFrame = field(default_factory=pd.DataFrame)
    projection: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: Scored European ties, from `pipelines.validate_european`. These cannot be
    #: produced on demand like domestic ones: `state.features` is built from the
    #: domestic match history, which deliberately excludes European results so
    #: they never reach a rolling window or the Elo walk as history.
    european: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: Per-league goal-rate offsets for cross-league pairings. Empty until
    #: `pipelines.fit_league_adjustment` runs, and empty means every gap is
    #: zero, i.e. the correction is the identity.
    league_offsets: dict[str, float] = field(default_factory=dict)

    #: True when the loaded correction cannot be trusted for the serving model
    #: -- fitted against a different one, or carrying no stamp at all. Surfaced
    #: by `/health` rather than only logged, because a log line nobody reads is
    #: how the European results went four weeks stale unnoticed.
    league_offsets_stale: bool = False
    # Scored predictions, not raw fixtures. Rebuilding features over the full
    # history costs ~6.5s, which is far too slow to repeat per request when the
    # answer only changes when the fixture list does.
    _upcoming: list[Prediction] | None = None
    _upcoming_at: datetime | None = None
    #: Cached on first request, not at load: it aggregates 24,000 player-seasons
    #: twice and nothing on the site needs it until somebody opens Discover.
    _rating_insights: RatingInsights | None = None
    #: The hidden-gems board and the claim behind it, cached together so a
    #: reader filtering by role does not recompute the statistic that
    #: justifies the board.
    _gems: tuple[pd.DataFrame, dict] | None = None
    #: The fitted achievement rows and every club's run, cached together:
    #: the sparklines are the same fit the board is read off, so computing
    #: them twice could only make them disagree.
    _achievement: tuple[pd.DataFrame, dict] | None = None

    @property
    def upcoming_is_stale(self) -> bool:
        if self._upcoming is None or self._upcoming_at is None:
            return True
        return datetime.now(UTC) - self._upcoming_at > FIXTURE_CACHE_TTL


state = State()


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

# The frontend is served from a different origin in development and from a CDN
# in production, so browser requests are cross-origin either way.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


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


@app.post("/admin/reload")
def reload_state() -> dict[str, object]:
    """Re-read the data files and model artifact without restarting.

    Called by `pipelines.weekly` after it refreshes results, ratings and the
    model. Without it the weekly job would update the files while the running
    server kept serving the previous week's, which is the staleness the job
    exists to remove.

    Not authenticated, deliberately: uvicorn binds 127.0.0.1, so this is
    reachable only from this machine. It reads local files and mutates nothing
    on disk. If the API is ever exposed beyond localhost, this needs a guard --
    the permissive CORS policy above does *not* make it remotely reachable, but
    a future bind to 0.0.0.0 would.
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
    return Health(
        status="ok",
        model_version=meta.version,
        trained_through=pd.Timestamp(meta.trained_through).date(),
        n_train=meta.n_train,
        league_adjustment_stale=state.league_offsets_stale,
        xg_through=state.xg_through,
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


def _canonical_team(name: str, known: set[str]) -> str:
    """Accept a team by any name the project knows it under.

    `/predict` is the one endpoint callers hand a team name to, and the obvious
    place to get it from is `/teams` -- which serves the ratings table, spelled
    the way Understat does ("Manchester City"). The match history is spelled the
    way football-data does ("Man City"), so the two do not meet and every such
    request 404'd. `config/team_aliases.yaml` is where naming is reconciled, so
    resolve through it rather than asking callers to know which spelling wins.
    """
    if name in known:
        return name
    for source in ("understat", "fbref"):
        try:
            resolved = load_aliases(source).get(name)
        except FileNotFoundError:  # pragma: no cover - config ships with the repo
            continue
        if resolved in known:
            return resolved
    raise HTTPException(404, f"Unknown team {name!r}")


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


#: Sub-rating and stat columns surfaced by the player endpoints.
_PLAYER_SUBS = (
    "finishing",
    "creation",
    "involvement",
    "volume",
    "defending",
    "team_defence",
    "defensive_work",
    "shot_stopping",
    "reliability",
    "workload",
    "penalties",
    # Not part of any rating. See `footballml.players.fallback.duel_scores`.
    "duels",
)
_PLAYER_STATS = (
    "goals",
    "assists",
    "np_xg",
    "xa",
    "key_passes_per90",
    "interceptions_per90",
    "tackles_won_per90",
    "save_pct",
    "goals_against_per90",
)

#: EA's attributes, without the `fifa_` prefix the CSV carries.
_EA_OUTFIELD = ("pace", "shooting", "passing", "dribbling", "defending", "physical")
_EA_KEEPER = ("gk_diving", "gk_handling", "gk_kicking", "gk_positioning", "gk_reflexes")

#: Per-90 rates worth ranking a player on, and what to call them.
#:
#: Rates, not totals: a substitute with four goals in 600 minutes and a starter
#: with four in 3,000 are not the same player, and a percentile over totals
#: would say they were. `goals_against_per90` is inverted at the point of use --
#: conceding fewer is better, and a raw percentile would rank the worst keeper
#: first.
_STAT_PERCENTILES = {
    "np_goals_per90": "Non-penalty goals",
    "np_xg_per90": "Non-penalty xG",
    "assists_per90": "Assists",
    "xa_per90": "Expected assists",
    "key_passes_per90": "Key passes",
    "shots_per90": "Shots",
    "xg_buildup_per90": "Build-up involvement",
    "interceptions_per90": "Interceptions",
    "tackles_won_per90": "Tackles won",
    "save_pct": "Save percentage",
}


def _stat_percentiles(row: pd.Series) -> dict[str, float]:
    """Rank this player's raw output against his own position and season.

    The sub-ratings already do this and then blend several metrics together
    under a weight from the config. This is the step before that blend: one
    number, one rank, so a reader can see that 0.68 non-penalty xG per 90 is not
    merely a figure but the 96th percentile among that season's wingers.

    Ranked within `(role, Season)` for the same reason everything else here is:
    a centre back's tackle rate against other centre backs, never against the
    whole league.
    """
    pool = state.players
    if pool.empty or pd.isna(row.get("role")):
        return {}
    peers = pool[(pool["role"] == row["role"]) & (pool["Season"] == row["Season"])]
    if len(peers) < 20:  # too thin for a percentile to mean anything
        return {}

    out: dict[str, float] = {}
    for column, label in _STAT_PERCENTILES.items():
        if column not in peers.columns or pd.isna(row.get(column)):
            continue
        values = peers[column].dropna()
        if len(values) < 20:
            continue
        rank = float((values < row[column]).mean())
        # Conceding fewer is better, so the raw rank would put the worst
        # goalkeeper top.
        if column == "goals_against_per90":
            rank = 1.0 - rank
        out[label] = round(rank * 100, 1)
    return out


def _to_player(row: pd.Series, percentiles: dict[str, float] | None = None) -> PlayerRating:
    """Convert one rating row into an API response."""

    def num(column: str, cast: Callable[[Any], _NumT]) -> _NumT | None:
        """Cast a stored value for display, rounding rather than truncating.

        `int` truncates, which published a `fifa_on_our_scale` of 51.99 as 51
        -- and then the player panel's own gap came out a point wider than the
        hidden-gems board, which computes it from the stored floats. One
        quantity, two numbers, and nothing on either page to explain it.
        """
        value = row.get(column)
        if pd.isna(value):
            return None
        return cast(round(float(value)) if cast is int else value)

    # The sub-rating and per-90 fields are named from `_PLAYER_SUBS` and
    # `_PLAYER_STATS` rather than written out, so nothing can line them up with
    # the model's own fields; `Any` says that rather than implying a check.
    computed: dict[str, Any] = {
        **{f"sub_{name}": num(f"sub_{name}", int) for name in _PLAYER_SUBS},
        **{
            stat: num(stat, int if stat in {"goals", "assists"} else float)
            for stat in _PLAYER_STATS
        },
    }

    return PlayerRating(
        player=str(row["Player"]),
        team=str(row["Team"]),
        league=str(row["League"]),
        season=str(row["Season"]),
        # `listed_position` is EA's reading of *this* edition and is what a
        # reader should see; `role` is the same thing stabilised across a
        # career for use as the rating-pool key, which is why it can disagree
        # (see `attach_fifa`: Kimmich is a `DM` listed and an `FB` settled).
        # `position_group` is the coarse Understat fallback behind both.
        position=str(
            row.get("listed_position") or row.get("role") or row.get("position_group") or "?"
        ),
        minutes=int(row["minutes"]),
        rating=num("rating", int),
        rated=bool(row.get("rated", False)),
        unrated_reason=(None if pd.isna(row.get("unrated_reason")) else str(row["unrated_reason"])),
        # Files built before the column existed carry only Understat rows.
        source=row["source"] if row.get("source") in STAND_IN_SOURCES else "understat",
        fifa_overall=num("fifa_overall", int),
        performance_rating=num("performance_rating", int),
        fifa_on_our_scale=num("fifa_on_our_scale", int),
        measured_share=num("measured_share", float),
        fifa_weight_used=num("fifa_weight_used", float),
        fifa_attributes={
            name: float(row[f"fifa_{name}"])
            for name in (_EA_KEEPER if row.get("role") == "GK" else _EA_OUTFIELD)
            if f"fifa_{name}" in row.index and pd.notna(row.get(f"fifa_{name}"))
        },
        stat_percentiles=percentiles or {},
        **computed,
    )


#: A season needs this share of a typical season's rated players before it is
#: shown by default.
#:
#: Ratings need a minutes threshold, so a season in progress fills up slowly.
#: Five matchweeks into 2026/27 only 181 players qualified against ~1,980 in a
#: full season -- and because the default was simply the latest season with any
#: ratings, the page silently switched to those 181 and searching for anyone
#: else returned nothing. The same reasoning as `MIN_RATED_PLAYERS` for teams.
#: Columns the player table may be sorted by.
#:
#: An allowlist rather than "any column that exists": the sort silently did
#: nothing for an unrecognised name, so a typo or a renamed column returned
#: whatever order the file happened to be in, looking every bit as deliberate
#: as a real sort.
#:
#: The sub-ratings are here even though they are position-dependent -- a
#: forward has no `sub_defending` -- because sorting by one is meaningful once
#: the caller has filtered to a position, which is exactly what the page does.
SORTABLE: frozenset[str] = frozenset(
    {
        "rating",
        "minutes",
        "fifa_overall",
        "performance_rating",
        "position_group",
        "role",
        "Player",
        "Team",
        "League",
        "Season",
        "goals",
        "assists",
        "np_xg",
        "xa",
        *(f"sub_{name}" for name in _PLAYER_SUBS),
    }
)

MIN_SEASON_SHARE = 0.5


def _default_season(rows: pd.DataFrame) -> str:
    """Newest season with enough rated players to represent a league."""
    counts = rows.groupby("Season").size()
    if counts.empty:
        return ""
    full = float(counts.max()) * MIN_SEASON_SHARE
    eligible = counts[counts.astype(float) >= full]
    return str((eligible if not eligible.empty else counts).index.max())


@app.get("/players", response_model=PlayerPage)
def players(
    league: str | None = Query(None, description="Division code, e.g. E0"),
    position: str | None = Query(None, description="GK, D, M or F"),
    season: str | None = Query(None, description="Defaults to the latest rated season"),
    search: str | None = Query(None, description="Case-insensitive name match"),
    min_rating: int = Query(0, ge=0, le=99),
    sort: str = Query("rating"),
    descending: bool = Query(True),
    limit: int = Query(100, le=500),
    offset: int = Query(0, ge=0),
) -> PlayerPage:
    """The rated player database, filtered and sorted."""
    if state.players.empty:
        raise HTTPException(
            404, "No player ratings loaded. Run `python -m pipelines.build_players`."
        )

    rows = state.players[state.players["rated"]]
    # Resolve it rather than just applying it: when the caller passes nothing,
    # the page still has to say which season it ended up showing.
    shown = str(season or _default_season(rows))
    rows = rows[rows["Season"].astype(str) == shown]
    # Judged on the whole season, before the filters: an empty search result
    # does not make the season less provisional.
    stand_in = (
        rows[rows["source"].isin(STAND_IN_SOURCES)] if "source" in rows.columns else rows.head(0)
    )
    provisional = not stand_in.empty
    best = None
    if provisional:
        best = "bzzoiro" if (stand_in["source"] == "bzzoiro").any() else "fbref"
    ea_weight = None
    if provisional and "fifa_weight_used" in stand_in.columns:
        median = stand_in["fifa_weight_used"].median()
        ea_weight = None if pd.isna(median) else round(float(median), 2)

    if league:
        rows = rows[rows["League"] == league]
    if position:
        rows = rows[rows["role"] == position]
    if search:
        rows = rows[rows["Player"].str.contains(search, case=False, na=False)]
    if min_rating:
        rows = rows[rows["rating"] >= min_rating]

    if sort not in SORTABLE:
        raise HTTPException(
            400,
            f"Cannot sort by {sort!r}. A silently ignored sort returns rows in "
            f"an arbitrary order that looks deliberate. Sortable: "
            f"{', '.join(sorted(SORTABLE))}",
        )
    if sort in rows.columns:
        # Explicit tie-breakers, and a stable sort under them.
        #
        # Hundreds of players share a rating, and `sort_values` defaults to
        # quicksort, which is not stable -- so the order *within* a rating was
        # whatever the partitioning happened to produce, and changing the
        # minutes filter reshuffled players the filter had not touched. It
        # looked like the filter was reordering the table, which it was, just
        # not deliberately.
        #
        # Minutes then name is a real ordering rather than a tidier accident:
        # among equally rated players the one who played more is the more
        # established answer, and the name settles the rest. Both are present
        # for every row, so the result does not depend on the file's order.
        tie_breaks = [c for c in ("minutes", "Player") if c in rows.columns and c != sort]
        rows = rows.sort_values(
            [sort, *tie_breaks],
            ascending=[not descending, *(c != "Player" for c in tie_breaks)],
            na_position="last",
            kind="stable",
        )

    return PlayerPage(
        total=len(rows),
        players=[_to_player(r) for _, r in rows.iloc[offset : offset + limit].iterrows()],
        seasons=sorted({str(s) for s in state.players["Season"].dropna().unique()}, reverse=True),
        season=shown,
        provisional=provisional,
        provisional_ea_weight=ea_weight,
        provisional_source=best,
    )


@app.get("/players/{name}", response_model=list[PlayerRating])
def player_history(name: str) -> list[PlayerRating]:
    """Every rated season for one player, newest first."""
    if state.players.empty:
        raise HTTPException(404, "No player ratings loaded")

    rows = state.players[state.players["Player"].str.lower() == name.lower()]
    if rows.empty:
        raise HTTPException(404, f"Unknown player {name!r}")

    rows = rows.sort_values("Season", ascending=False)
    return [_to_player(r, percentiles=_stat_percentiles(r)) for _, r in rows.iterrows()]


@app.get("/players/{name}/similar", response_model=SimilarPlayers)
def player_similarity(
    name: str,
    season: str | None = Query(None, description="Defaults to the player's latest"),
    limit: int = Query(10, ge=1, le=50),
    same_role: bool = Query(True, description="False widens the search, EA axis only"),
) -> SimilarPlayers:
    """Players who most resemble this one, on EA's attributes and on ours.

    The two scores answer different questions and are returned separately. EA's
    attributes share a scale across outfield positions, so they survive a
    cross-position search; our sub-ratings are percentiles *within* a position,
    so widening the search drops that axis rather than comparing ranks drawn
    from different populations.
    """
    if state.players.empty:
        raise HTTPException(404, "No player ratings loaded")

    rated = state.players[state.players["rated"]]

    # Default to the same season the player database shows, not simply the
    # player's newest. A season five matchweeks old has a handful of qualifying
    # players, so anchoring there would compare a 450-minute Alisson against a
    # near-empty pool while a team-mate absent from it got a full season.
    if season is None:
        default = _default_season(rated)
        if (rated["Player"].str.lower() == name.lower()).any():
            has_default = rated[
                (rated["Player"].str.lower() == name.lower())
                & (rated["Season"].astype(str) == default)
            ]
            season = default if not has_default.empty else None

    try:
        subject, matches = similar_players(rated, name, season, limit, same_role)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc

    return SimilarPlayers(
        player=_to_player(subject),
        attribute_names=list(attribute_set(str(subject["role"]))),
        player_attributes=values_for(
            subject, [f"fifa_{a}" for a in attribute_set(str(subject["role"]))]
        ),
        player_sub_ratings=values_for(subject, list(SUB_RATINGS)),
        same_role=same_role,
        results=[
            SimilarPlayer(
                player=m.player,
                team=m.team,
                league=m.league,
                season=m.season,
                position=m.role,
                rating=m.rating,
                minutes=m.minutes,
                fifa_similarity=m.fifa_similarity,
                percentile_similarity=m.percentile_similarity,
                combined=m.combined,
                attributes=m.attributes,
                sub_ratings=m.sub_ratings,
            )
            for m in matches
        ],
    )


#: How much of a normal season a season needs before it is offered as a choice.
#:
#: A club gets a rating only once eleven of its players clear the minutes
#: threshold (`MIN_RATED_PLAYERS`), so a season in progress fills up gradually:
#: completed seasons here hold 96-98 clubs, and 2026/27 held **5** nine
#: matchweeks in. Offering that as the newest season -- and defaulting to it --
#: meant the Team Strength page showed five clubs and two leagues, and the
#: What-If tab would pair only those five.
#:
#: Three quarters is high enough that the page is representative and low enough
#: that it opens a few weeks into a season rather than in May. It is a share of
#: a *typical* season rather than a fixed count, so promotion, relegation or a
#: sixth league do not quietly move the bar.
SEASON_COVERAGE = 0.75


def _publishable_seasons(teams: pd.DataFrame) -> list[str]:
    """Seasons complete enough to offer, newest first.

    The season in progress is excluded from its own yardstick -- otherwise a
    season with five clubs would be measured against five clubs and always
    qualify.
    """
    if teams.empty or "Season" not in teams.columns:
        return []
    counts = teams.groupby(teams["Season"].astype(str)).size()
    if counts.empty:
        return []
    settled = counts.drop(index=counts.index.max()) if len(counts) > 1 else counts
    yardstick = float(settled.median())
    return [
        s for s in sorted(counts.index, reverse=True) if counts[s] >= SEASON_COVERAGE * yardstick
    ]


def _team_rows(season: str | None) -> pd.DataFrame:
    """Both ratings for one season, outer-joined on the club.

    An outer join rather than a left one, because the two ratings cover
    different clubs on purpose. The measured rating has no row for a club with
    fewer than eleven players past the minutes gate -- 78 of 96 clubs five
    weeks into a season -- and the pre-season rating has none for a club EA's
    edition does not carry.
    """
    keys = ["League", "Season", "Team"]
    measured = state.teams
    if not measured.empty:
        measured = measured[measured["Season"].astype(str) == str(season)]
    pre = state.squads
    if not pre.empty:
        pre = pre[pre["Season"].astype(str) == str(season)]
        pre = pre.rename(
            columns={"n_from_history": "squad_from_history", "n_players": "squad_n_players"}
        )
        pre = pre.drop(columns=["ea_label"], errors="ignore")

    if measured.empty:
        return pre.rename(columns={"squad_n_players": "n_players"})
    if pre.empty:
        return measured
    joined = measured.merge(pre, on=keys, how="outer")
    if "squad_n_players" in joined.columns:
        # `n_players` describes whichever rating the row is showing, so a club
        # with no measured rating reports the fifteen behind its pre-season one
        # rather than a zero that reads as "no players".
        joined["n_players"] = joined["n_players"].fillna(joined["squad_n_players"])
        joined = joined.drop(columns=["squad_n_players"])
    return joined


def _ordering(rows: pd.DataFrame) -> str:
    """Which rating orders the table: the measured one unless it is too thin.

    Reuses :data:`SEASON_COVERAGE` rather than inventing a second threshold.
    Below it the measured column exists for a handful of clubs and ordering by
    it would bury the rest of the league in arrival order, so the pre-season
    column orders instead -- and the page is told, because a table ordered by
    a projection and presented as a measurement is the one failure here that
    a reader could not detect.
    """
    if "strength_overall" not in rows.columns or rows.empty:
        return "pre-season"
    share = float(rows["strength_overall"].notna().mean())
    return "measured" if share >= SEASON_COVERAGE else "pre-season"


def _stand_in_source(players: pd.DataFrame, season: str | None) -> str | None:
    """The best stand-in behind a season's player ratings, or ``None``.

    Team ratings carry no source of their own: they are provisional exactly when
    the players they are built from are. See `footballml.players.fallback`.
    """
    if season is None or players.empty or "source" not in players.columns:
        return None
    now = players[players["Season"].astype(str) == str(season)]
    found = set(now["source"].dropna()) & set(STAND_IN_SOURCES)
    if not found:
        return None
    return "bzzoiro" if "bzzoiro" in found else "fbref"


@app.get("/teams", response_model=TeamStrengthPage)
def teams(
    league: str | None = Query(None, description="Division code, e.g. E0"),
    season: str | None = Query(None, description="Defaults to the latest available"),
    limit: int = Query(100, le=200),
) -> TeamStrengthPage:
    """Team ratings built from player ratings, strongest first."""
    if state.teams.empty and state.squads.empty:
        raise HTTPException(404, "No team ratings loaded. Run `python -m pipelines.build_players`.")

    # Over both ratings: the season in progress is publishable on the
    # pre-season column alone, which is the case that column exists for.
    offered = (
        state.teams
        if state.squads.empty
        else pd.concat(
            [state.teams[["League", "Season", "Team"]], state.squads[["League", "Season", "Team"]]]
        ).drop_duplicates()
    )
    seasons = _publishable_seasons(offered)
    # An explicit `season=` is still honoured, including one held back below:
    # the rows are real, they are only too thin to put in front of someone who
    # did not ask for them.
    shown = season or (seasons[0] if seasons else None)
    rows = _team_rows(shown)
    if league and not rows.empty:
        rows = rows[rows["League"] == league]

    ordered_by = _ordering(rows)
    sort_on = "strength_overall" if ordered_by == "measured" else "squad_overall"
    if sort_on in rows.columns:
        rows = rows.sort_values(sort_on, ascending=False, na_position="last")
    rows = rows.head(limit)

    def num(row: pd.Series, column: str) -> float | None:
        value = row.get(column)
        return None if value is None or pd.isna(value) else round(float(value), 1)

    def count(row: pd.Series, column: str) -> int | None:
        value = row.get(column)
        return None if value is None or pd.isna(value) else int(value)

    stand_in = _stand_in_source(state.players, shown)

    return TeamStrengthPage(
        provisional=stand_in is not None,
        provisional_source=stand_in,
        teams=[
            TeamStrength(
                team=str(r["Team"]),
                league=str(r["League"]),
                season=str(r["Season"]),
                method=str(r.get("method") if isinstance(r.get("method"), str) else "best_n"),
                n_players=count(r, "n_players") or 0,
                strength_overall=num(r, "strength_overall"),
                strength_goalkeeper=num(r, "strength_goalkeeper"),
                strength_defence=num(r, "strength_defence"),
                strength_midfield=num(r, "strength_midfield"),
                strength_attack=num(r, "strength_attack"),
                squad_overall=num(r, "squad_overall"),
                squad_goalkeeper=num(r, "squad_goalkeeper"),
                squad_defence=num(r, "squad_defence"),
                squad_midfield=num(r, "squad_midfield"),
                squad_attack=num(r, "squad_attack"),
                squad_from_history=count(r, "squad_from_history"),
            )
            for _, r in rows.iterrows()
        ],
        seasons=seasons,
        season=str(shown) if shown is not None else None,
        ordered_by=ordered_by,
    )


@app.get("/leagues/strength", response_model=list[LeagueStrength])
def league_strength(
    season: str | None = Query(None, description="Defaults to the latest available"),
) -> list[LeagueStrength]:
    """How the five leagues compare, averaged over each one's squad ratings.

    Context for a cross-league question: `/predict` will happily score Real
    Madrid against Man City, but the model has never seen the two divisions
    meet, so the honest framing is "here is how far apart these leagues are on
    our own ratings" rather than a fixture forecast.

    The comparison is meaningful because a rating is not league-relative -- see
    `LeagueStrength` -- with one caveat worth stating: the performance half is
    built from per-90 output, which is easier to accumulate against weaker
    opponents. That flatters the weaker leagues, so if anything the real gaps
    are wider than these.
    """
    if state.teams.empty:
        raise HTTPException(404, "No team ratings loaded. Run `python -m pipelines.build_players`.")

    rows = state.teams
    # The same coverage floor `/teams` applies, and for a sharper reason: a
    # league average over a season in progress is taken across whichever clubs
    # happen to be rated yet. Nine matchweeks into 2026/27 that was Ligue 1
    # from one club and LaLiga from four, published as "average squad rating"
    # beside a note about how the leagues compare.
    publishable = _publishable_seasons(state.teams)
    default = publishable[0] if publishable else rows["Season"].max()
    rows = rows[rows["Season"].astype(str) == str(season or default)]
    rows = rows[rows["strength_overall"].notna()]
    if rows.empty:
        raise HTTPException(404, f"No team ratings for season {season!r}")

    out: list[LeagueStrength] = []
    for league, block in rows.groupby("League"):
        # `.loc[idxmax()]` would read better, but `idxmax` answers a bare
        # `Hashable` and `.loc` will not take one. A mask picks out the same row
        # -- the first one at the extreme -- without the detour through a label.
        strength = block["strength_overall"]
        strongest = block[strength == strength.max()].iloc[0]
        weakest = block[strength == strength.min()].iloc[0]
        out.append(
            LeagueStrength(
                league=str(league),
                season=str(block["Season"].iloc[0]),
                n_teams=len(block),
                mean_strength=round(float(block["strength_overall"].mean()), 1),
                median_strength=round(float(block["strength_overall"].median()), 1),
                # Population sd, not sample: these are all the clubs in the
                # league, not a sample drawn from a larger set.
                spread=round(float(block["strength_overall"].std(ddof=0)), 1),
                strongest_team=str(strongest["Team"]),
                strongest_strength=round(float(strongest["strength_overall"]), 1),
                weakest_team=str(weakest["Team"]),
                weakest_strength=round(float(weakest["strength_overall"]), 1),
            )
        )
    return sorted(out, key=lambda x: x.mean_strength, reverse=True)


@app.get("/elo", response_model=EloRanking)
def elo_ranking(limit: int = Query(15, ge=1, le=50)) -> EloRanking:
    """Who Elo rates highest now, and who it has ever rated highest.

    The Team Strength tab publishes a *squad* rating: how good the players are,
    computed once a season from minutes and performance. This is the other
    number, and the two disagree often enough that showing one without the other
    is misleading. Elo knows nothing about who is in the squad -- it moves only
    when a result disagrees with what the rating expected, so it carries form,
    European nights and a decade of accumulated standing, and it updates every
    match rather than every August.

    Both lists are built from the same pre-match ratings the model was given, so
    a "current" rating is the one the side carried *into* its most recent
    fixture and has not seen that result. See `EloRanking`.
    """
    features = state.features
    if features.empty:
        raise HTTPException(503, "Feature table not loaded")

    # One row per (team, match) from both sides, carrying the pre-match rating.
    frames = []
    for side in ("Home", "Away"):
        col = f"{side.lower()}_elo"
        if col not in features.columns:
            continue
        frames.append(
            features[[f"{side}Team", col, "Date", "Season", "League"]]
            .rename(columns={f"{side}Team": "team", col: "elo"})
            .dropna(subset=["elo"])
        )
    if not frames:
        raise HTTPException(503, "No Elo columns in the feature table")

    long = pd.concat(frames, ignore_index=True)
    long["Date"] = pd.to_datetime(long["Date"])

    def entries(rows: pd.DataFrame) -> list[EloRankEntry]:
        return [
            EloRankEntry(
                team=str(r["team"]),
                league=str(r.get("League", "")),
                elo=round(float(r["elo"]), 1),
                season=str(r.get("Season", "")),
                date=str(pd.Timestamp(r["Date"]).date()),
            )
            for _, r in rows.iterrows()
        ]

    latest = long.sort_values("Date").groupby("team", as_index=False).last()
    best = long.sort_values("elo").groupby("team", as_index=False).last()

    return EloRanking(
        current=entries(latest.nlargest(limit, "elo")),
        peak=entries(best.nlargest(limit, "elo")),
        start=ELO_START,
    )


@app.get("/teams/{name}/elo", response_model=EloHistory)
def team_elo(name: str, seasons: int = Query(3, ge=1, le=12)) -> EloHistory:
    """How a team's Elo rating has moved, match by match.

    The only rating in the project that moves *within* a season. Player ratings
    and squad strength are whole-season numbers, fixed from one August to the
    next, so a chart of either would be a staircase with one step a year. Elo
    updates on every result, which is what makes a trend line honest here.

    Each point is the rating the side carried *into* that match, which is the
    same number the model was given -- never one that has seen its own result.
    """
    features = state.features
    if features.empty:
        raise HTTPException(503, "Feature table not loaded")

    # The caller is the team-strength panel, which spells clubs the way the
    # ratings table does ("Paris Saint Germain"). The feature table is spelled
    # the way football-data does ("Paris SG"), so 44 of the 168 rated clubs --
    # Manchester City, Dortmund and Atletico among them -- never matched here
    # and the chart silently vanished for a quarter of the site. Same mismatch
    # `_canonical_team` was written for on `/predict`.
    name = _canonical_team(name, set(features["HomeTeam"].dropna().unique()))

    home = features["HomeTeam"] == name
    away = features["AwayTeam"] == name
    if not (home | away).any():
        raise HTTPException(404, f"No matches found for {name}")

    played = features[home | away].sort_values("Date")
    if "Season" in played.columns:
        wanted = sorted(played["Season"].astype(str).unique())[-seasons:]
        played = played[played["Season"].astype(str).isin(wanted)]

    points = []
    for _, row in played.iterrows():
        at_home = row["HomeTeam"] == name
        rating = row.get("home_elo") if at_home else row.get("away_elo")
        if pd.isna(rating):
            continue
        points.append(
            EloPoint(
                date=str(pd.Timestamp(row["Date"]).date()),
                season=str(row.get("Season", "")),
                elo=round(float(rating), 1),
                opponent=str(row["AwayTeam"] if at_home else row["HomeTeam"]),
                venue="H" if at_home else "A",
            )
        )
    if not points:
        raise HTTPException(404, f"No rated matches for {name}")

    return EloHistory(team=name, current=points[-1].elo, points=points)


@app.get("/teams/{name}/squad", response_model=list[PlayerRating])
def team_squad(
    name: str,
    season: str | None = Query(None),
) -> list[PlayerRating]:
    """The players behind a team's rating, highest minutes first.

    Shows who the eleven was built from, so the team number can be checked
    against the players that produced it.
    """
    if state.players.empty:
        raise HTTPException(404, "No player ratings loaded")

    rows = state.players[
        state.players["rated"] & (state.players["Team"].str.lower() == name.lower())
    ]
    if rows.empty:
        raise HTTPException(404, f"Unknown team {name!r}")

    # Not simply the newest season this player file has. Five matchweeks into a
    # campaign barely anyone has cleared the minutes floor -- 181 rated players
    # across all five leagues in 2026/27 -- so `max()` picked a season in which
    # Liverpool had two rated players, a goalkeeper and a centre back. Team
    # *ratings* already refuse a season that thin (`MIN_RATED_PLAYERS`), so the
    # panel header read 2025/26 while the squad under it was 2026/27 and two
    # names long.
    if season is None:
        counts = rows.groupby("Season").size()
        enough = counts[counts >= MIN_RATED_PLAYERS]
        season = enough.index.max() if not enough.empty else counts.index.max()
    rows = rows[rows["Season"].astype(str) == str(season)]
    return [_to_player(r) for _, r in rows.sort_values("minutes", ascending=False).iterrows()]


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
