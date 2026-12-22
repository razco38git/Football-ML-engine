"""Bring the stored PitchAPI download up to date for the season in progress.

Fetches matches PitchAPI has that we do not, and asks again for matches whose
creation figures arrived as zeros. Needs ``PITCHAPI_KEY``; without it the step
says so and exits 0 -- an absent key means "not configured", not "failed", and the
page built from the last download is still true of that download.

The free plan serves 2025/26 and 2026/27 only; older seasons are refused (403) and
are not requested. Run with::

    python -m pipelines.fetch_pitchapi
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from footballml.data import RAW_DIR  # noqa: E402
from footballml.ingest import pitchapi  # noqa: E402

DATA_DIR = RAW_DIR / "pitchapi"
SEASON = "2026/2027"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("fetch_pitchapi")
    key = pitchapi.saved_key()
    if not key:
        log.warning("%s is not saved; nothing was fetched", pitchapi.ENV_VAR)
        return 0
    leagues_path = DATA_DIR / "leagues.json"
    if not leagues_path.exists():
        log.error("No %s -- the league ids are needed once", leagues_path)
        return 1
    leagues = json.loads(leagues_path.read_text(encoding="utf-8"))
    try:
        stats = pitchapi.refresh_season(pitchapi.Client(key), DATA_DIR, leagues, SEASON)
    except pitchapi.Quota as exc:
        log.error("PitchAPI stopped us (%s); kept what was already stored", exc)
        return 1
    log.info(
        "new files %(new)d, asked again %(retried)d, repaired %(repaired)d, requests %(requests)d",
        stats,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
