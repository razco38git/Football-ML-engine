"""The monitoring thresholds, on hand-built inputs where the answer is known."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from footballml import monitoring

TODAY = date(2026, 11, 20)


def _checks(**overrides: object) -> dict[str, monitoring.Check]:
    kwargs: dict[str, object] = {
        "today": TODAY,
        "results_through": TODAY - timedelta(days=2),
        "xg_through": TODAY - timedelta(days=2),
        "trained_through": TODAY - timedelta(days=3),
        "settled": pd.DataFrame(),
        "backtest_rps": 0.199,
        "backtest_stale": False,
    }
    kwargs.update(overrides)
    return {c.name: c for c in monitoring.run_checks(**kwargs)}  # type: ignore[arg-type]


def test_everything_fresh_is_ok() -> None:
    checks = _checks()
    assert {c.status for c in checks.values()} == {"ok"}
    assert monitoring.worst(list(checks.values())) == "ok"


def test_the_understat_outage_fails_the_xg_check() -> None:
    """2 November to 20 November 2026: nineteen days without a match with xG."""
    checks = _checks(xg_through=date(2026, 11, 1))
    assert checks["xg"].status == "fail"
    assert "19 days ago" in checks["xg"].detail


def test_an_international_break_only_warns() -> None:
    checks = _checks(results_through=TODAY - timedelta(days=12))
    assert checks["results"].status == "warn"


def test_off_season_suspends_freshness() -> None:
    checks = _checks(today=date(2026, 7, 10), results_through=date(2026, 5, 24))
    assert checks["results"].status == "ok"
    assert "off-season" in checks["results"].detail


def test_a_stale_model_is_reported() -> None:
    assert _checks(trained_through=TODAY - timedelta(days=30))["model"].status == "fail"


def test_missing_data_is_a_failure_not_a_pass() -> None:
    assert _checks(results_through=None)["results"].status == "fail"


def _settled(n: int, probs: tuple[float, float, float], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    outcomes = rng.choice(["H", "D", "A"], size=n, p=[0.44, 0.25, 0.31])
    return pd.DataFrame(
        {
            "Date": pd.date_range("2026-08-01", periods=n, freq="D"),
            "HomeTeam": [f"h{i}" for i in range(n)],
            "AwayTeam": [f"a{i}" for i in range(n)],
            "prob_home_win": probs[0],
            "prob_draw": probs[1],
            "prob_away_win": probs[2],
            "actual_result": outcomes,
        }
    )


def test_live_rps_in_line_with_the_backtest_is_ok() -> None:
    settled = _settled(150, (0.44, 0.25, 0.31))
    check = monitoring.live_rps_check(settled, backtest_rps=0.23)
    assert check.status == "ok", check.detail


def test_a_broken_model_fails_the_live_check() -> None:
    """Confidently backing the away side every time: far worse than any backtest."""
    settled = _settled(150, (0.05, 0.05, 0.90))
    check = monitoring.live_rps_check(settled, backtest_rps=0.199)
    assert check.status == "fail", check.detail


def test_too_few_settled_matches_say_nothing() -> None:
    settled = _settled(20, (0.05, 0.05, 0.90))
    assert monitoring.live_rps_check(settled, backtest_rps=0.199).status == "ok"


def test_a_match_forecast_twice_counts_once() -> None:
    settled = _settled(60, (0.44, 0.25, 0.31))
    doubled = pd.concat([settled, settled], ignore_index=True)
    check = monitoring.live_rps_check(doubled, backtest_rps=0.23)
    assert "last 60 settled" in check.detail
