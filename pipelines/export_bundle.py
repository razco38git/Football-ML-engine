"""Gather exactly what a read-only deployment serves, and nothing else.

The pipelines run at home -- they scrape, hold API keys and write 900 MB of raw
data. A public deployment needs none of that: the processed tables, the
bookmaker CSVs the accuracy page compares against, the team-name config and
one model. This copies those into ``deploy/bundle/`` (gitignored) from an
explicit allowlist, so a new file in ``data/`` -- a cache, a backup, a pickle,
something holding a key -- is never shipped by accident.

It also writes the model's checksum sidecar, which a public deployment
requires before it will unpickle the artifact (see `footballml.registry`), and
a ``MANIFEST.sha256`` over every file, so what was built can be checked
against what was meant::

    python -m pipelines.export_bundle
    docker build -t footballiq-api .
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from footballml import registry  # noqa: E402
from footballml.data import PROCESSED_DIR, PROJECT_ROOT, RAW_DIR  # noqa: E402

BUNDLE = PROJECT_ROOT / "deploy" / "bundle"

#: Every processed file the API reads. Required ones fail the export when
#: missing; optional ones are features the site degrades without.
REQUIRED = [
    "team_match_history_all.csv",
    "team_strength.csv",
    "player_ratings.csv",
    "upcoming_board.json",
]
OPTIONAL = [
    "advanced_metrics.json",
    "player_advanced.csv",
    "backtest_meta.json",
    "backtest_predictions.csv",
    "european_matches.csv",
    "european_predictions.csv",
    "league_adjustment.json",
    "predictions.csv",
    "rating_insights.json",
    "season_projection.csv",
    "squad_strength.csv",
]
CONFIG = ["team_aliases.yaml", "player_rating.yaml"]


def _sha256(path: Path) -> str:
    return registry.file_sha256(path)


def export(out: Path = BUNDLE) -> Path:
    if out.exists():
        shutil.rmtree(out)
    processed = out / "data" / "processed"
    raw = out / "data" / "raw"
    processed.mkdir(parents=True)
    raw.mkdir(parents=True)
    (out / "config").mkdir()

    missing = [name for name in REQUIRED if not (PROCESSED_DIR / name).exists()]
    if missing:
        raise SystemExit(f"cannot export: {missing} not built")
    for name in REQUIRED + OPTIONAL:
        source = PROCESSED_DIR / name
        if source.exists():
            shutil.copy2(source, processed / name)

    # Top level only: the subfolders hold per-source caches (FBref, PitchAPI,
    # Bzzoiro, EA exports) that serving never reads and that are not ours to
    # republish. The top-level CSVs are football-data.co.uk's season files,
    # read for the bookmaker benchmark.
    for source in sorted(RAW_DIR.glob("*.csv")):
        shutil.copy2(source, raw / source.name)

    for name in CONFIG:
        shutil.copy2(PROJECT_ROOT / "config" / name, out / "config" / name)

    # The serving model and its pointer, with a checksum the image verifies.
    version = (registry.MODEL_DIR / f"{registry.LATEST}.txt").read_text(encoding="utf-8").strip()
    models = out / "models"
    shutil.copytree(registry.MODEL_DIR / version, models / version)
    (models / f"{registry.LATEST}.txt").write_text(version, encoding="utf-8")
    registry.write_checksum(models / version)

    board = json.loads((processed / "upcoming_board.json").read_text(encoding="utf-8"))
    if board.get("model_version") != version:
        print(
            f"WARNING: upcoming_board.json was scored by {board.get('model_version')}, "
            f"not {version}; the deployment will show no fixtures until it is rescored"
        )

    lines = []
    total = 0
    for path in sorted(p for p in out.rglob("*") if p.is_file()):
        total += path.stat().st_size
        lines.append(f"{_sha256(path)}  {path.relative_to(out).as_posix()}")
    (out / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Exported {len(lines)} files, {total / 1e6:.0f} MB, model {version}, to {out}")
    return out


def verify(out: Path = BUNDLE) -> None:
    """Check every file against the manifest; used inside the image build."""
    bad = []
    for line in (out / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        path = out / rel
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    if bad:
        raise SystemExit(f"bundle does not match its manifest: {bad[:5]}")
    print(f"bundle verified against MANIFEST.sha256 ({out})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BUNDLE)
    parser.add_argument("--verify", action="store_true", help="Only check an existing bundle.")
    args = parser.parse_args()
    if args.verify:
        verify(args.out)
    else:
        export(args.out)


if __name__ == "__main__":
    main()
