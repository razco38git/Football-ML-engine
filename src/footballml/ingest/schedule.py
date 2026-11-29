"""Forward fixtures from FBref's season schedule.

football-data.co.uk publishes a single rolling file of scheduled matches, and
for a long time that was the only forward-looking source here. It has two
problems that only show up in production:

**It is a snapshot, not a schedule.** On 2026-09-24 it held 18-20 September --
fixtures already played. The weekly job runs on a Monday, so it routinely sees
the round that has just finished rather than the one coming, stores nothing, and
reports success.

**Coverage is therefore luck.** Whatever happens to be in that file when the job
runs is what gets predicted. Of the eighteen predictions in the live record at
the time of writing, *all eighteen* were Spanish: four leagues had never once
had a fixture stored, not because anything failed but because the feed never
happened to be ahead of the job for them.

FBref publishes the whole season instead -- every fixture, with its date, months
ahead. That turns "what does this feed happen to hold today" into "what is
actually scheduled between now and next Tuesday", which is a question with a
stable answer.

Cross-checked against :func:`footballml.projection.remaining_fixtures`, which
derives the same thing independently by assuming a double round-robin: both give
330 (E0), 311 (SP1), 261 (F1), 270 (D1) and 330 (I1) unplayed for 2026/27.

One request per league-season, cached by soccerdata under ``~/soccerdata`` --
but soccerdata will not reuse that cache for a season still in progress, so the
age of those files is checked here instead. See :data:`SCHEDULE_MAX_AGE`.
"""

from __future__ import annotations

import logging
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from footballml.browser import headless
from footballml.entities.teams import load_aliases
from footballml.ingest.matchhistory import current_season_label
from footballml.ingest.understat import UNDERSTAT_LEAGUES

logger = logging.getLogger(__name__)

#: How far ahead to look by default. A week and a half covers a normal weekend
#: round plus any midweek fixtures, without predicting matches whose team news
#: is a fortnight from being known.
DEFAULT_HORIZON_DAYS = 10

#: Longer, for UEFA competitions. Their rounds are a fortnight apart rather than
#: weekly, and an international break stretches the gap further -- so a ten-day
#: window leaves the Champions League tab empty most of the time, which reads as
#: a broken page rather than as the calendar. Three weeks covers a European
#: round plus a break. The cost is predicting slightly further from team news,
#: which matters less here: these are cross-league ties the model already judges
#: with about half its usual edge.
COMPETITION_HORIZON_DAYS = 21

#: How long a cached schedule page may be reused before it is re-scraped.
#:
#: soccerdata refuses its own cache for the *current* season -- `read_schedule`
#: passes `no_cache=not self._is_complete(...)` -- so every call re-downloaded
#: all five leagues through a headless browser, 7 seconds of enforced rate
#: limit per page. Measured: 71s for the domestic five, 14s for the Champions
#: League, and the same again on an immediately repeated call.
#:
#: That is the wrong trade for this data. A season schedule is published months
#: ahead; what changes is the odd postponement and the kick-off times for a
#: round once broadcasters pick them. Half a day is well inside the window where
#: a change still reaches the page before the match, and it turns ~90 seconds of
#: scraping into a disk read for every call but two a day.
#:
#: `read_schedule` exposes only `force_cache`, not soccerdata's `max_age`, so
#: the age test is done here against the files soccerdata writes.
SCHEDULE_MAX_AGE = timedelta(hours=12)

#: How young a page must be before a **missing score** on it is believed.
#:
#: The twelve hours above is an argument about fixtures, and `played_results`
#: reads the same pages for something that changes by the hour. On 2026-11-29
#: the pages were scraped at 01:29, before FBref had Saturday's scores -- 553
#: matches played. That copy was then trusted until the afternoon: the daily
#: settled Friday only at 12:39 and again at 13:12, while a scrape of the same
#: pages minutes later held 573. Twenty matches, the whole of Saturday, were
#: missing from the site although the source had them.
#:
#: So when a fixture is overdue a score, the page is re-read if it is older than
#: this. When nothing is overdue the twelve-hour copy stands, and a normal day
#: scrapes no more than before.
RESULTS_MAX_AGE = timedelta(hours=1)

#: How many days back an unscored fixture still counts as owed a result.
#:
#: Bounded because some never get one. A postponed or abandoned match keeps its
#: original row, past and unscored, for the rest of the season, and counting
#: those would re-scrape every hour for good.
RESULTS_OVERDUE_DAYS = 3

#: FBref writes scores with an en-dash. A row with no score is unplayed, which
#: is exactly what this module is for -- but a parse that quietly fails would
#: mark *every* fixture unplayed, so the dash characters are matched explicitly.
_SCORE = r"(\d+)\s*[-‐‑‒–—―]\s*(\d+)"

#: Columns that describe a *result*, stripped from any fixture list. An unplayed
#: fixture carries NaN in all three, and letting them ride along would put
#: empty `FTHG`/`FTAG` next to rows the model is about to predict -- the same
#: column names the training table uses for the truth.
#:
#: Dropped with `errors="ignore"`: a caller may hand in a schedule frame built
#: before the goals were kept, and `window_fixtures` is given frames by tests
#: and by `score_upcoming` as well as by `fetch_schedule`.
_RESULT_ONLY = ["FTHG", "FTAG", "played"]


def _cache_is_fresh(reader, max_age: timedelta | None) -> bool:
    """Whether every schedule page this reader needs is cached and young enough.

    All of them, not any: a partial answer is worse than a slow one. If one
    league's page is stale the whole call re-scrapes, which costs the other four
    nothing -- soccerdata skips a page it considers current, and `force_cache`
    is a single flag for the call rather than per page.

    A missing file is not an error here. soccerdata downloads whatever it has no
    copy of regardless of `force_cache`, so a cold machine still works; it just
    pays the full scrape once, which is the correct behaviour.
    """
    if max_age is None:
        return False
    pages = [
        Path(reader.data_dir) / f"schedule_{league}_{season}.html"
        for league in reader.leagues
        for season in reader.seasons
    ]
    if not pages:
        return False
    cutoff = time.time() - max_age.total_seconds()
    stale = [p for p in pages if not p.exists() or p.stat().st_mtime < cutoff]
    if stale:
        logger.info(
            "Re-scraping the schedule: %d of %d cached page(s) older than %s",
            len(stale),
            len(pages),
            max_age,
        )
        return False
    return True


def fetch_schedule(
    leagues: list[str] | None = None,
    seasons: list[str] | None = None,
    max_age: timedelta | None = SCHEDULE_MAX_AGE,
) -> pd.DataFrame:
    """Every scheduled fixture, played or not, in canonical team names.

    Args:
        leagues: Division codes, e.g. ``["E0"]``. A UEFA competition code from
            :data:`footballml.ingest.european.EUROPEAN_LEAGUES` -- ``"UCL"`` and
            friends -- is accepted too. Defaults to the five domestic divisions.
        seasons: Season labels. Defaults to the current one.
        max_age: Reuse soccerdata's cached pages while they are younger than
            this. ``None`` forces a fresh scrape -- what the weekly job wants,
            and roughly 90 seconds for the five leagues. See
            :data:`SCHEDULE_MAX_AGE` for why the default is not ``None``.

    Returns:
        ``League``, ``Season``, ``Date``, ``HomeTeam``, ``AwayTeam``, ``played``
        and -- for rows that have been played -- ``FTHG`` and ``FTAG``. Empty if
        soccerdata is not installed, so the caller can fall back rather than
        crash: FBref lives in the optional ingest extra.

        The goals used to be thrown away here. ``_SCORE`` has always captured
        both numbers and this function used only group 0, and only to ask
        whether it parsed. That cost nothing while football-data stayed current
        and everything when it stopped: on 2026-10-11 the results table ended
        2026-09-20, while these pages already held 27 played matches after it.
        See :func:`played_results`.
    """
    # Imported here, not at module scope: `european` reads `_SCORE` from this
    # module, so a top-level import would be circular.
    from footballml.ingest.european import EUROPEAN_LEAGUES, _register

    known = {**UNDERSTAT_LEAGUES, **EUROPEAN_LEAGUES}
    codes = list(leagues or UNDERSTAT_LEAGUES)
    unknown = [c for c in codes if c not in known]
    if unknown:
        raise KeyError(f"unknown competition code(s): {unknown}")
    seasons = seasons or [current_season_label(pd.Timestamp.today())]

    try:
        import soccerdata as sd
    except ImportError:  # pragma: no cover - depends on the optional extra
        logger.warning("soccerdata not installed; no schedule available")
        return _empty()

    # soccerdata ships no UEFA club competitions, so they must be registered
    # before the reader will accept their names.
    uefa = [c for c in codes if c in EUROPEAN_LEAGUES]
    if uefa:
        _register(uefa)

    reader = sd.FBref(leagues=[known[c] for c in codes], seasons=list(seasons), headless=headless())
    # `force_cache` is all soccerdata offers; the age test is ours.
    raw = reader.read_schedule(force_cache=_cache_is_fresh(reader, max_age)).reset_index()
    if raw.empty:
        return _empty()

    inverse = {v: k for k, v in known.items()}
    aliases = load_aliases("fbref")
    # Both capture groups, kept as numbers. A row FBref has not scored yet gives
    # NaN in both, which is what `played` is derived from.
    goals = raw["score"].astype(str).str.extract(_SCORE).apply(pd.to_numeric, errors="coerce")

    out = pd.DataFrame(
        {
            "League": raw["league"].map(inverse),
            "Season": raw["season"].astype(str),
            "Date": pd.to_datetime(raw["date"], errors="coerce").dt.normalize(),
            "HomeTeam": raw["home_team"].astype(str).str.strip().replace(aliases),
            "AwayTeam": raw["away_team"].astype(str).str.strip().replace(aliases),
            "FTHG": goals[0],
            "FTAG": goals[1],
            "played": goals[0].notna(),
        }
    )
    out = out.dropna(subset=["Date", "League"])
    logger.info(
        "Schedule: %d fixtures across %d league-season(s), %d already played",
        len(out),
        out.groupby(["League", "Season"]).ngroups,
        int(out["played"].sum()),
    )
    return out.sort_values(["Date", "League", "HomeTeam"]).reset_index(drop=True)


def window_fixtures(
    schedule: pd.DataFrame,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    today: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Unplayed fixtures in ``schedule`` kicking off within ``horizon_days``.

    Separate from :func:`fetch_schedule` so a caller can tell an empty window
    ("nothing is scheduled for the next ten days") from an empty schedule ("the
    source gave us nothing"). Those need opposite responses -- the first is
    normal and the second wants somebody's attention -- and they are
    indistinguishable once both have become an empty frame.
    """
    if schedule.empty:
        return _empty().drop(columns=_RESULT_ONLY, errors="ignore")

    today = (today or pd.Timestamp.today()).normalize()
    horizon = today + pd.Timedelta(days=horizon_days)
    window = schedule[
        (~schedule["played"]) & (schedule["Date"] >= today) & (schedule["Date"] <= horizon)
    ]
    logger.info(
        "%d unplayed fixture(s) between %s and %s",
        len(window),
        today.date(),
        horizon.date(),
    )
    return window.drop(columns=_RESULT_ONLY, errors="ignore").reset_index(drop=True)


def overdue_results(schedule: pd.DataFrame, today: pd.Timestamp | None = None) -> int:
    """Recent fixtures dated before today that the schedule has no score for.

    Today's are not counted: they may not have kicked off, and the schedule
    carries a date rather than a kick-off time. See
    :data:`RESULTS_OVERDUE_DAYS` for the other end.
    """
    if schedule.empty:
        return 0
    today = (today or pd.Timestamp.today()).normalize()
    oldest = today - pd.Timedelta(days=RESULTS_OVERDUE_DAYS)
    owed = (~schedule["played"]) & (schedule["Date"] < today) & (schedule["Date"] >= oldest)
    return int(owed.sum())


def played_results(
    leagues: list[str] | None = None,
    seasons: list[str] | None = None,
    max_age: timedelta | None = SCHEDULE_MAX_AGE,
    today: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Matches FBref has a score for, shaped like the results table.

    A **second** results source, and deliberately not a replacement. football-data
    carries shots, corners and closing odds; this carries the score and nothing
    else. So these rows can settle a stored prediction and be shown as a recent
    result, and they cannot be trained on -- a model fed rows whose shot counts
    are silently missing is exactly the quiet corruption the leak tests exist to
    prevent.

    Returns:
        ``League``, ``Season``, ``Date``, ``HomeTeam``, ``AwayTeam``, ``FTHG``,
        ``FTAG``, ``FTR``. Empty when soccerdata is missing or nothing is
        played, so a caller can treat it as "nothing to add".

    A cached page is re-read when it is more than :data:`RESULTS_MAX_AGE` old
    and still lacks a score for a recent fixture. If that second read fails, the
    first answer is returned: older results are better than none.
    """
    schedule = fetch_schedule(leagues, seasons, max_age=max_age)
    owed = overdue_results(schedule, today)
    if owed and max_age is not None and max_age > RESULTS_MAX_AGE:
        logger.info(
            "%d recent fixture(s) have no score yet; not trusting a schedule page older than %s",
            owed,
            RESULTS_MAX_AGE,
        )
        try:
            fresher = fetch_schedule(leagues, seasons, max_age=RESULTS_MAX_AGE)
        except Exception as exc:  # noqa: BLE001 - keep the results already in hand
            logger.warning("Could not re-read the schedule (%s); using the cached copy", exc)
        else:
            if not fresher.empty:
                schedule = fresher
    if schedule.empty:
        return schedule.drop(columns=["played"], errors="ignore").assign(FTR=[])

    done = schedule[schedule["played"]].copy()
    if done.empty:
        return done.drop(columns=["played"]).assign(FTR=pd.Series(dtype="object"))

    done["FTHG"] = done["FTHG"].astype("int64")
    done["FTAG"] = done["FTAG"].astype("int64")
    done["FTR"] = np.where(
        done["FTHG"] > done["FTAG"], "H", np.where(done["FTHG"] < done["FTAG"], "A", "D")
    )
    logger.info(
        "FBref results: %d played match(es), latest %s",
        len(done),
        done["Date"].max().date(),
    )
    return done.drop(columns=["played"]).reset_index(drop=True)


def upcoming_fixtures(
    leagues: list[str] | None = None,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    today: pd.Timestamp | None = None,
    max_age: timedelta | None = SCHEDULE_MAX_AGE,
) -> pd.DataFrame:
    """Unplayed fixtures kicking off within ``horizon_days``.

    An empty result is a legitimate answer, not a failure: at the time of
    writing the big five had no fixture between 20 September and 9 October
    because of an international break.

    ``max_age=None`` re-scrapes rather than reusing soccerdata's cache; see
    :data:`SCHEDULE_MAX_AGE`.
    """
    return window_fixtures(fetch_schedule(leagues, max_age=max_age), horizon_days, today)


def next_fixture_date(
    leagues: list[str] | None = None, max_age: timedelta | None = SCHEDULE_MAX_AGE
) -> pd.Timestamp | None:
    """When the next unplayed fixture is, or None if the season is over.

    Lets a caller distinguish "nothing scheduled for a fortnight" from "the
    fixture source is broken", which otherwise look identical.
    """
    schedule = fetch_schedule(leagues, max_age=max_age)
    pending = schedule[~schedule["played"]] if not schedule.empty else schedule
    return None if pending.empty else pending["Date"].min()


def _empty() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["League", "Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "played"]
    )
