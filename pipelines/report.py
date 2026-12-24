"""Print, and optionally publish, every headline and calibration figure.

Needs nothing but the repository::

    python -m pipelines.report                  # print the figures
    python -m pipelines.report --write          # regenerate docs/RESULTS.md

After a new backtest, publish its output into the committed results file first::

    python -m pipelines.report --publish data/processed/backtest_predictions.csv --write

then update any figure the README quotes; ``tests/test_published_results.py``
names each one that no longer matches.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from footballml import report  # noqa: E402


def publish(source: Path) -> None:
    """Copy a backtest's output into ``results/``, gzipped, with its provenance."""
    report.RESULTS_DIR.mkdir(exist_ok=True)
    # mtime=0: the archive's bytes then depend only on the CSV, so an unchanged
    # backtest produces an unchanged file and no spurious diff.
    with (
        source.open("rb") as src,
        report.RESULTS_FILE.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as dst,
    ):
        shutil.copyfileobj(src, dst)
    meta = source.with_name("backtest_meta.json")
    if meta.exists():
        payload = json.loads(meta.read_text(encoding="utf-8"))
        (report.RESULTS_DIR / "backtest_meta.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    print(f"Published {source} -> {report.RESULTS_FILE.relative_to(report.PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=None, help="Defaults to the committed file."
    )
    parser.add_argument("--publish", type=Path, help="A backtest_predictions.csv to publish first.")
    parser.add_argument("--write", action="store_true", help="Regenerate docs/RESULTS.md.")
    args = parser.parse_args()

    if args.publish:
        publish(args.publish)

    df = report.load(args.results)
    text = report.render(df)
    if args.write:
        report.RESULTS_DOC.write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote {report.RESULTS_DOC.relative_to(report.PROJECT_ROOT)}")
    else:
        print(text)


if __name__ == "__main__":
    main()
