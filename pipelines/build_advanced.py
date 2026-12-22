"""Publish the advanced player metrics beside the ratings.

Writes ``player_advanced.csv`` (per-90 values and role percentiles for every
linked rated player) and ``advanced_metrics.json`` (the catalogue, each metric's
season-to-season repeatability and its noisy flag). Reads ``player_ratings.csv``
and the PitchAPI download on disk; touches no rating and nothing the model reads.

Optional by design: with no download it says so and leaves the last files alone.

Run with::

    python -m pipelines.build_advanced
"""

from __future__ import annotations

import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from footballml.atomic import write_csv, write_json  # noqa: E402
from footballml.data import PROCESSED_DIR, RAW_DIR  # noqa: E402
from footballml.ingest import pitchapi  # noqa: E402
from footballml.players import advanced  # noqa: E402

RATINGS = PROCESSED_DIR / "player_ratings.csv"
OUTPUT = PROCESSED_DIR / "player_advanced.csv"
CATALOGUE = PROCESSED_DIR / "advanced_metrics.json"
DATA_DIR = RAW_DIR / "pitchapi"


def _season_code(year: str) -> str:
    """``"2026"`` -> ``"2627"``, the form our ratings use."""
    y = int(year)
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("build_advanced")
    if not RATINGS.exists():
        log.error("No %s -- run `python -m pipelines.build_players` first", RATINGS)
        return 1
    years = sorted(p.name for p in DATA_DIR.glob("20??") if p.is_dir()) if DATA_DIR.exists() else []
    if not years:
        log.warning("No PitchAPI download in %s; advanced metrics left as they were", DATA_DIR)
        return 0

    ratings = pd.read_csv(RATINGS, low_memory=False)
    totals = {_season_code(y): pitchapi.season_totals(DATA_DIR, y) for y in years}
    table, repeat = advanced.build(ratings, totals)
    if table.empty:
        log.error("No player linked to the download; nothing written")
        return 1

    write_csv(table, OUTPUT)
    weights = advanced.score_weights(repeat)
    meta = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seasons": sorted(totals),
        "noisy_below": advanced.NOISY_BELOW,
        "groups": list(advanced.GROUPS),
        "metrics": [
            {
                **m,
                "repeatability": repeat.get(m["slug"]),
                "noisy": repeat.get(m["slug"]) is not None
                and repeat[m["slug"]] < advanced.NOISY_BELOW,
                "weight": round(weights[m["slug"]], 3),
            }
            for m in advanced.catalogue()
        ],
        "what_ea_rewards": advanced.what_ea_rewards(table, repeat),
    }
    write_json(meta, CATALOGUE)
    for season in sorted(totals):
        sub = table[table["Season"] == season]
        log.info("%s: %d linked players", season, len(sub))
    log.info("wrote %s (%d rows) and %s", OUTPUT.name, len(table), CATALOGUE.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
