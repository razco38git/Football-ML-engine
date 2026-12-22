"""Tests for the cache that keeps scraping off the request path.

Scoring upcoming fixtures needs the season schedule, and fetching that goes
through soccerdata's FBref reader: a headless browser with a seven-second rate
limit per page. Measured on 2026-10-04, with the result cached for thirty
minutes, that was 71s for the five domestic leagues and 14s for the Champions
League -- and the same again on an immediately repeated call, because
`read_schedule` refuses its own cache for a season still in progress.

So whoever opened Match Predictor first after the cache expired waited a minute
and a half. What these pin is that the rebuild happens once, off the request
path, and that a concurrent caller waits for it rather than starting a second
scrape of a rate-limited source.
"""

from __future__ import annotations

import asyncio
import importlib
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest

# The module, not the FastAPI instance: `footballml/api/__init__.py` rebinds the
# package attribute `app` to the application object. See `test_reload_guard`.
app_module = importlib.import_module("footballml.api.app")


@pytest.fixture
def stale_cache(monkeypatch, tmp_path):
    """An expired cache, restored afterwards so the suite stays order-independent.

    The board a rebuild saves goes to a temporary folder, never the real one.
    """
    monkeypatch.setattr(app_module, "PROCESSED_DIR", tmp_path)
    state = app_module.state
    before = (state._upcoming, state._upcoming_at)
    state._upcoming, state._upcoming_at = None, None
    yield state
    state._upcoming, state._upcoming_at = before


def test_a_fresh_cache_is_not_rebuilt(stale_cache, monkeypatch):
    calls = []
    monkeypatch.setattr(app_module, "_score_upcoming", lambda: calls.append(1) or [])
    stale_cache._upcoming = []
    stale_cache._upcoming_at = datetime.now(UTC)

    app_module._refresh_upcoming()

    assert calls == []


def test_an_expired_cache_is_rebuilt(stale_cache, monkeypatch):
    calls = []
    monkeypatch.setattr(app_module, "_score_upcoming", lambda: calls.append(1) or [])
    stale_cache._upcoming = []
    expired = app_module.FIXTURE_CACHE_TTL + timedelta(minutes=1)
    stale_cache._upcoming_at = datetime.now(UTC) - expired

    app_module._refresh_upcoming()

    assert calls == [1]


def test_concurrent_callers_scrape_once(stale_cache, monkeypatch):
    """The reason the lock re-checks staleness inside itself.

    Two threads finding an empty cache must not both hit FBref: the source is
    rate-limited, and the second scrape would be of pages the first has just
    fetched.
    """
    calls = []
    started = threading.Event()

    def slow_score():
        calls.append(1)
        started.set()
        # Long enough that the second thread is certainly waiting on the lock.
        threading.Event().wait(0.2)
        return []

    monkeypatch.setattr(app_module, "_score_upcoming", slow_score)

    threads = [threading.Thread(target=app_module._refresh_upcoming) for _ in range(4)]
    for t in threads:
        t.start()
    started.wait(timeout=5)
    for t in threads:
        t.join(timeout=10)

    assert calls == [1]
    assert stale_cache._upcoming_at is not None


def test_the_warmer_keeps_going_after_a_failure(stale_cache, monkeypatch):
    """A scraper outage must cost freshness, not the warmer.

    If the loop died on the first exception the cache would never refill again
    for the life of the process, and the failure would be invisible until
    someone noticed the fixtures had stopped moving.
    """
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("FBref said no")

    monkeypatch.setattr(app_module, "_refresh_upcoming", flaky)
    monkeypatch.setattr(app_module, "FIXTURE_WARM_INTERVAL", timedelta(seconds=0))

    stop = threading.Event()

    def flaky_then_stop():
        flaky()
        if len(calls) >= 3:
            stop.set()

    monkeypatch.setattr(app_module, "_refresh_upcoming", flaky_then_stop)
    warmer = threading.Thread(target=app_module._warm_upcoming, args=(stop,), daemon=True)
    warmer.start()
    warmer.join(timeout=10)

    assert not warmer.is_alive(), "the warmer ignored its stop flag"
    assert len(calls) >= 3


def test_shutting_down_does_not_wait_for_a_scrape_in_flight(monkeypatch):
    """The API must stop promptly while the warmer is mid-fetch.

    `_refresh_upcoming` drives a headless browser at seven seconds a page --
    85s measured for the six competitions, and unbounded while soccerdata
    retries. The warmer used to be an `asyncio.to_thread` task that shutdown
    cancelled and then awaited; `to_thread` cannot be cancelled, so the await
    only returned when the scrape did.

    Every graceful stop therefore hung on a web scrape, for a cache that does
    not survive the process. It also made `uvicorn --reload` useless and sent
    `scripts/start_site.ps1` to `Stop-Process -Force`.

    This drives the real lifespan, not the warmer in isolation, because the
    await that blocked lived in the lifespan rather than in the loop.
    """
    started, release = threading.Event(), threading.Event()

    def slow_scrape():
        started.set()
        release.wait(timeout=30)

    monkeypatch.setattr(app_module, "_refresh_upcoming", slow_scrape)
    monkeypatch.setattr(app_module, "_load_state", lambda startup=False: None)

    async def start_then_stop():
        async with app_module.lifespan(app_module.app):
            # Yield to the loop rather than blocking it. A `threading.Event`
            # wait here would starve a warmer implemented as a task, and this
            # test would then pass for the wrong reason -- reporting "never
            # started" when what it exists to catch is "stopped too slowly".
            deadline = time.monotonic() + 10
            while not started.is_set() and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert started.is_set(), "the warmer never started"

    began = time.monotonic()
    try:
        asyncio.run(asyncio.wait_for(start_then_stop(), timeout=20))
        elapsed = time.monotonic() - began
    finally:
        release.set()

    assert elapsed < 2.0, f"shutdown waited {elapsed:.1f}s for the scrape"


def test_the_warmer_thread_cannot_hold_the_process_open(monkeypatch):
    """A daemon, so a scrape in flight does not delay interpreter exit.

    `stop.set()` ends the loop at the *end* of the current pass, so without
    this a stop during a fetch would still wait out the fetch at exit.
    """
    seen = {}
    real_thread = threading.Thread

    def capture(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        seen["daemon"] = thread.daemon
        seen["name"] = thread.name
        return thread

    monkeypatch.setattr(app_module, "_load_state", lambda startup=False: None)
    monkeypatch.setattr(app_module, "_refresh_upcoming", lambda: None)
    monkeypatch.setattr(app_module.threading, "Thread", capture)

    async def start_then_stop():
        async with app_module.lifespan(app_module.app):
            pass

    asyncio.run(asyncio.wait_for(start_then_stop(), timeout=20))
    assert seen.get("daemon") is True
    assert seen.get("name") == "fixture-warmer"


def test_the_warmer_ticks_sooner_than_the_cache_expires():
    """The margin is the whole design: a stale cache is refilled before anyone
    can ask for it, rather than at the moment somebody does."""
    assert app_module.FIXTURE_WARM_INTERVAL < app_module.FIXTURE_CACHE_TTL


class _Meta:
    def __init__(self, version: str) -> None:
        self.version = version


def _board() -> list:
    from footballml.api.schemas import Prediction

    return [
        Prediction(
            league="E0",
            date="2099-01-01",
            home_team="Reds",
            away_team="Blues",
            expected_goals_home=1.6,
            expected_goals_away=1.0,
            prob_home_win=0.5,
            prob_draw=0.3,
            prob_away_win=0.2,
            predicted_outcome="H",
            modal_score_home=1,
            modal_score_away=0,
            prob_over_2_5=0.5,
            prob_btts=0.5,
        )
    ]


def test_a_restart_serves_the_board_the_same_model_saved(stale_cache, monkeypatch):
    monkeypatch.setattr(stale_cache, "metadata", _Meta("m1"))
    board, built = _board(), datetime.now(UTC) - timedelta(hours=2)
    app_module._save_board(board, built)

    stale_cache._upcoming, stale_cache._upcoming_at = None, None
    app_module._load_board()

    assert [p.home_team for p in stale_cache._upcoming] == ["Reds"]
    # It keeps its own age, so the warmer still replaces a two-hour-old board.
    assert stale_cache._upcoming_at == built
    assert stale_cache.upcoming_is_stale


def test_a_board_from_another_model_is_not_served(stale_cache, monkeypatch):
    monkeypatch.setattr(stale_cache, "metadata", _Meta("old"))
    app_module._save_board(_board(), datetime.now(UTC))
    monkeypatch.setattr(stale_cache, "metadata", _Meta("new"))

    stale_cache._upcoming = None
    app_module._load_board()

    assert stale_cache._upcoming is None


def test_an_unreadable_board_is_ignored(stale_cache, monkeypatch):
    monkeypatch.setattr(stale_cache, "metadata", _Meta("m1"))
    app_module._board_path().write_text("{not json", encoding="utf-8")
    stale_cache._upcoming = None
    app_module._load_board()
    assert stale_cache._upcoming is None


def test_odds_that_fail_reuse_the_last_ones_and_try_only_briefly(monkeypatch):
    """football-data refusing connections used to cost a minute of backoff per pass."""
    import pandas as pd

    fixtures = pd.DataFrame(
        {
            "League": ["E0"],
            "Date": pd.to_datetime(["2099-01-01"]),
            "HomeTeam": ["Reds"],
            "AwayTeam": ["Blues"],
        }
    )
    attempts_seen = []

    def odds_ok(*_a, attempts):
        attempts_seen.append(attempts)
        return fixtures.assign(B365H=2.0, B365D=3.4, B365A=4.0)

    def odds_down(*_a, attempts):
        attempts_seen.append(attempts)
        raise ConnectionError("reset")

    import footballml.ingest.schedule as schedule

    monkeypatch.setattr(schedule, "upcoming_fixtures", lambda: fixtures)
    monkeypatch.setattr(app_module, "_upcoming_european", lambda: pd.DataFrame())
    monkeypatch.setattr(app_module, "_last_odds", None)

    monkeypatch.setattr(app_module, "fetch_fixtures", odds_ok)
    assert app_module._upcoming_fixture_list()["B365H"].tolist() == [2.0]

    monkeypatch.setattr(app_module, "fetch_fixtures", odds_down)
    assert app_module._upcoming_fixture_list()["B365H"].tolist() == [2.0]
    assert attempts_seen == [app_module.FIXTURE_FILE_ATTEMPTS] * 2
    assert app_module.FIXTURE_FILE_ATTEMPTS <= 2


def test_the_suite_never_writes_the_live_board():
    """conftest redirects the board; this pins that the redirect is in force."""
    live = app_module.PROCESSED_DIR / app_module.UPCOMING_BOARD
    assert app_module._board_path() != live
