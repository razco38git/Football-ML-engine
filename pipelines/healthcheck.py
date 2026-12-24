"""Run the monitoring checks against the files on disk, and say so loudly.

The same five checks the API publishes on ``/health`` (see
`footballml.monitoring`), computed from the data directory rather than a
running server, so they work when the API is down too -- which is one of the
things worth knowing. Run at the end of the daily and weekly jobs::

    python -m pipelines.healthcheck

Writes ``logs/health.json`` and exits 0 when everything is ``ok`` or ``warn``,
1 on any ``fail``, so a scheduled task's last-run result shows red.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from footballml import monitoring, registry, store  # noqa: E402
from footballml.data import PROCESSED_DIR, PROJECT_ROOT  # noqa: E402
from footballml.models.evaluate import rps_per_match  # noqa: E402

LOG = PROJECT_ROOT / "logs" / "health.json"


def _md5(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.md5(path.read_bytes()).hexdigest()[:12]  # noqa: S324 - a cache key


def _date(value: object) -> datetime | None:
    stamp = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(stamp) else stamp


def gather() -> list[monitoring.Check]:
    history = pd.read_csv(
        PROCESSED_DIR / "team_match_history_all.csv",
        usecols=["Date", "GoalsFor", "xGFor"],
        parse_dates=["Date"],
    )
    played = history[history["GoalsFor"].notna()]
    with_xg = history[history["xGFor"].notna()]

    try:
        _, meta = registry.load()
        trained = _date(meta.trained_through)
    except (FileNotFoundError, registry.ModelIntegrityError):
        trained = None

    backtest_rps = None
    stale = None
    path = PROCESSED_DIR / "backtest_predictions.csv"
    if path.exists():
        bt = pd.read_csv(path, usecols=["FTR", "prob_H", "prob_D", "prob_A"])
        backtest_rps = float(
            rps_per_match(bt["FTR"], bt[["prob_H", "prob_D", "prob_A"]].to_numpy()).mean()
        )
        meta_path = PROCESSED_DIR / "backtest_meta.json"
        if meta_path.exists():
            # The same test the API applies: `pipelines.backtest` records an
            # md5 prefix of each input, and any that has moved since means the
            # published figures describe other data.
            recorded = json.loads(meta_path.read_text(encoding="utf-8")).get("inputs") or {}
            stale = any(
                digest is not None and _md5(PROCESSED_DIR / name) != digest
                for name, digest in recorded.items()
            )

    return monitoring.run_checks(
        today=datetime.now(UTC).date(),
        results_through=played["Date"].max().date() if not played.empty else None,
        xg_through=with_xg["Date"].max().date() if not with_xg.empty else None,
        trained_through=trained.date() if trained is not None else None,
        settled=store.settled(),
        backtest_rps=backtest_rps,
        backtest_stale=stale,
    )


def write(checks: list[monitoring.Check]) -> None:
    """Record the checks in ``logs/health.json``."""
    overall = monitoring.worst(checks)
    LOG.parent.mkdir(exist_ok=True)
    LOG.write_text(
        json.dumps(
            {
                "checked_at": datetime.now(UTC).isoformat(),
                "overall": overall,
                "checks": [vars(c) for c in checks],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    checks = gather()
    overall = monitoring.worst(checks)
    for check in checks:
        print(f"  [{check.status:4s}] {check.name:9s} {check.detail}")
    print(f"overall: {overall}")
    write(checks)
    return 1 if overall == monitoring.FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
