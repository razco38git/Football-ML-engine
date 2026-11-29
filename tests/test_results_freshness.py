"""A cached schedule page must not hide results that should be on it.

On 2026-11-29 the schedule pages were scraped at 01:29, before FBref had
Saturday's scores. The twelve-hour cache -- an argument about *fixtures* -- then
served that copy to the daily at 12:39 and again at 13:12, which settled Friday
and nothing else, while a scrape minutes later held all twenty of Saturday's
results. The pages were right; they were read too early and trusted too long.
"""

from __future__ import annotations

import pandas as pd
import pytest

from footballml.ingest import schedule as sched

TODAY = pd.Timestamp("2026-11-29")


def pages(*matches: tuple[str, bool]) -> pd.DataFrame:
    """A schedule frame from ``(date, played)`` pairs."""
    return pd.DataFrame(
        {
            "League": "E0",
            "Season": "2627",
            "Date": [pd.Timestamp(d) for d, _ in matches],
            "HomeTeam": [f"Home{i}" for i in range(len(matches))],
            "AwayTeam": [f"Away{i}" for i in range(len(matches))],
            "FTHG": [2.0 if p else float("nan") for _, p in matches],
            "FTAG": [1.0 if p else float("nan") for _, p in matches],
            "played": [p for _, p in matches],
        }
    )


STALE = pages(("2026-11-27", True), ("2026-11-28", False), ("2026-11-29", False))
FRESH = pages(("2026-11-27", True), ("2026-11-28", True), ("2026-11-29", False))


class FakeFetch:
    """Stands in for `fetch_schedule`, recording the age limit each call asked for."""

    def __init__(self, *answers: object) -> None:
        self.answers = list(answers)
        self.asked: list[object] = []

    def __call__(self, leagues=None, seasons=None, max_age=None):
        self.asked.append(max_age)
        answer = self.answers[min(len(self.asked), len(self.answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def fetch(monkeypatch: pytest.MonkeyPatch):
    def install(*answers: object) -> FakeFetch:
        fake = FakeFetch(*answers)
        monkeypatch.setattr(sched, "fetch_schedule", fake)
        return fake

    return install


# --- what counts as owed ------------------------------------------------------


def test_yesterdays_unscored_match_is_owed() -> None:
    assert sched.overdue_results(pages(("2026-11-28", False)), TODAY) == 1


def test_todays_match_is_not_owed_yet() -> None:
    """The schedule has a date, not a kick-off time; it may not have started."""
    assert sched.overdue_results(pages(("2026-11-29", False)), TODAY) == 0


def test_a_scored_match_is_not_owed() -> None:
    assert sched.overdue_results(pages(("2026-11-28", True)), TODAY) == 0


def test_a_long_unscored_match_stops_counting() -> None:
    """A postponed fixture keeps its past, unscored row all season. Counting it
    would re-scrape every hour until May."""
    old = TODAY - pd.Timedelta(days=sched.RESULTS_OVERDUE_DAYS + 1)
    edge = TODAY - pd.Timedelta(days=sched.RESULTS_OVERDUE_DAYS)
    assert sched.overdue_results(pages((str(old.date()), False)), TODAY) == 0
    assert sched.overdue_results(pages((str(edge.date()), False)), TODAY) == 1


def test_an_empty_schedule_owes_nothing() -> None:
    assert sched.overdue_results(pd.DataFrame(), TODAY) == 0


# --- the incident -------------------------------------------------------------


def test_a_page_missing_yesterdays_score_is_read_again(fetch) -> None:
    fake = fetch(STALE, FRESH)

    results = sched.played_results(today=TODAY)

    assert fake.asked == [sched.SCHEDULE_MAX_AGE, sched.RESULTS_MAX_AGE]
    assert pd.Timestamp("2026-11-28") in set(results["Date"])


def test_a_complete_page_is_not_read_twice(fetch) -> None:
    """A normal day must scrape no more than it did before."""
    fake = fetch(FRESH)

    sched.played_results(today=TODAY)

    assert fake.asked == [sched.SCHEDULE_MAX_AGE]


@pytest.mark.parametrize("failure", [RuntimeError("CAPTCHA"), pd.DataFrame()])
def test_a_failed_second_read_keeps_the_results_already_in_hand(fetch, failure) -> None:
    """Older results are better than none: Friday must still settle."""
    fetch(STALE, failure)

    results = sched.played_results(today=TODAY)

    assert list(results["Date"]) == [pd.Timestamp("2026-11-27")]


def test_a_forced_scrape_is_not_repeated(fetch) -> None:
    """`max_age=None` has just read the source; asking again cannot help."""
    fake = fetch(STALE)

    sched.played_results(max_age=None, today=TODAY)

    assert fake.asked == [None]


def test_the_results_age_is_shorter_than_the_fixture_age() -> None:
    """Otherwise the second read is served from the same stale page."""
    assert sched.RESULTS_MAX_AGE < sched.SCHEDULE_MAX_AGE
