"""Is the site healthy? Five checks, each with a threshold and a reason.

Until this existed, health was something a person checked: the Understat
outage of 2 November 2026 was found by reading a match card, a week in. These
are the questions that outage, and the ones before it, would have answered on
day one:

``results``
    Days since the newest result in the match history. A stalled
    football-data fetch, or a scheduled job that stopped running.
``xg``
    Days since the newest match with xG. The source behind the shot-quality
    features has gone quiet -- the November outage, exactly.
``model``
    Days since the serving model's training cutoff. The weekly retrain has
    stopped landing.
``live_rps``
    The ranked probability score of the most recent settled forecasts against
    the backtest's. A model that has silently started forecasting worse --
    a broken feature, a schema change upstream -- shows here first. Judged by
    a z-score against the sampling noise of that many matches, because a
    hundred matches of football swing by +-0.02 on their own.
``backtest``
    Whether the published accuracy figures describe the data being served.

Each check is ``ok``, ``warn`` or ``fail``. The API publishes them on
``/health`` and the site shows a banner for anything not ``ok``;
``pipelines.healthcheck`` prints them and exits non-zero on a failure, so the
scheduled jobs' logs say so too.

Thresholds are calendar days, and generous on purpose. International breaks
leave the domestic leagues idle for up to two weeks, and an alarm that fires
every September is an alarm nobody reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from footballml.models.evaluate import rps_per_match

OK, WARN, FAIL = "ok", "warn", "fail"

#: (warn, fail) thresholds in days.
RESULTS_DAYS = (9, 16)
XG_DAYS = (5, 14)
MODEL_DAYS = (10, 21)

#: Most recent settled forecasts the live check reads.
LIVE_WINDOW = 150
#: Fewer than this and the live check says nothing: the noise swamps any signal.
LIVE_MIN = 50
#: z-scores of live RPS above the backtest's.
LIVE_Z = (2.0, 3.0)

#: Months with no top-flight football in any of the five leagues. Freshness
#: checks on results and xG are suspended through them.
OFF_SEASON_MONTHS = {6, 7}


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def _by_age(
    name: str, what: str, newest: date | None, today: date, limits: tuple[int, int]
) -> Check:
    if newest is None:
        return Check(name, FAIL, f"no {what} at all")
    age = (today - newest).days
    detail = f"newest {what} {newest.isoformat()}, {age} days ago"
    if today.month in OFF_SEASON_MONTHS and name in {"results", "xg"}:
        return Check(name, OK, detail + " (off-season)")
    warn, fail = limits
    status = FAIL if age > fail else WARN if age > warn else OK
    return Check(name, status, detail)


def live_rps_check(settled: pd.DataFrame, backtest_rps: float | None) -> Check:
    """Recent live RPS against the backtest, scaled by its own sampling noise.

    ``settled`` is the prediction store's settled rows (``prob_home_win``,
    ``prob_draw``, ``prob_away_win``, ``actual_result``, ``Date``); a match
    forecast more than once is counted once, at its last forecast.
    """
    if backtest_rps is None:
        return Check("live_rps", WARN, "no backtest to compare against")
    cols = ["prob_home_win", "prob_draw", "prob_away_win"]
    rows = settled[settled.get("actual_result", pd.Series(dtype=object)).isin(["H", "D", "A"])]
    if rows.empty:
        return Check("live_rps", OK, "no settled forecasts yet")
    key = [c for c in ("Date", "HomeTeam", "AwayTeam") if c in rows.columns]
    if "predicted_at" in rows.columns:
        rows = rows.sort_values("predicted_at")
    rows = rows.drop_duplicates(key, keep="last").sort_values("Date").tail(LIVE_WINDOW)
    if len(rows) < LIVE_MIN:
        return Check("live_rps", OK, f"only {len(rows)} settled forecasts; too few to judge")
    per = rps_per_match(rows["actual_result"], rows[cols].to_numpy(dtype="float64"))
    live = float(per.mean())
    se = float(per.std(ddof=1) / np.sqrt(len(per)))
    z = (live - backtest_rps) / se if se > 0 else 0.0
    warn, fail = LIVE_Z
    status = FAIL if z > fail else WARN if z > warn else OK
    return Check(
        "live_rps",
        status,
        f"last {len(per)} settled: RPS {live:.4f} against backtest {backtest_rps:.4f} (z {z:+.1f})",
    )


def run_checks(
    *,
    today: date,
    results_through: date | None,
    xg_through: date | None,
    trained_through: date | None,
    settled: pd.DataFrame,
    backtest_rps: float | None,
    backtest_stale: bool | None,
) -> list[Check]:
    checks = [
        _by_age("results", "result", results_through, today, RESULTS_DAYS),
        _by_age("xg", "match with xG", xg_through, today, XG_DAYS),
        _by_age("model", "training cutoff", trained_through, today, MODEL_DAYS),
        live_rps_check(settled, backtest_rps),
    ]
    if backtest_stale is None:
        checks.append(Check("backtest", WARN, "no backtest provenance recorded"))
    elif backtest_stale:
        checks.append(
            Check("backtest", WARN, "published accuracy was computed on an older history")
        )
    else:
        checks.append(Check("backtest", OK, "accuracy figures match the served history"))
    return checks


def worst(checks: list[Check]) -> str:
    order = {OK: 0, WARN: 1, FAIL: 2}
    return max((c.status for c in checks), key=order.__getitem__, default=OK)
