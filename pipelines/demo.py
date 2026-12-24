"""The whole modelling pipeline, end to end, on synthetic data.

The real match history is built from scraped and licensed sources and is not
in the repository. This runs the same code on a generated world with the same
shape (see `footballml.synthetic`), so anyone can watch the pipeline work from
a clean clone, on any OS, in about a minute::

    pip install -e ".[model]"
    python -m pipelines.demo            # five seasons, two leagues
    python -m pipelines.demo --quick    # what CI runs

Steps: generate history, European ties and squad strength; build the
leak-safe feature table; walk forward season by season (train on the past,
predict the next, temperature-calibrate on accumulated out-of-sample
forecasts); report RPS against the base rate.

The figures it prints describe the synthetic world, not football. They are
there to show the pipeline learns signal that exists and that the metrics are
wired correctly: the model must beat the base rate, because the generator puts
real team strength into the goals.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from footballml import synthetic  # noqa: E402
from footballml.features.build import build_match_features  # noqa: E402
from footballml.models.evaluate import rps_per_match  # noqa: E402
from pipelines.backtest import run_backtest  # noqa: E402

FULL = {"seasons": ("2021", "2122", "2223", "2324", "2425"), "n_teams": 16}
QUICK = {"seasons": ("2122", "2223", "2324"), "n_teams": 10}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Smaller world, for CI.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    shape = QUICK if args.quick else FULL
    started = time.perf_counter()

    history = synthetic.team_match_history(
        seasons=shape["seasons"], n_teams=shape["n_teams"], seed=args.seed
    )
    european = synthetic.european_matches(history)
    strength = synthetic.team_strength(history)
    print(
        f"history: {len(history) // 2:,} matches, {history['League'].nunique()} leagues, "
        f"{history['Season'].nunique()} seasons, {len(european)} European ties"
    )

    features = build_match_features(history, european=european, strength=strength)
    # The real file stores seasons as integers (1516); the backtest compares them so.
    features["Season"] = features["Season"].astype(int)
    print(f"features: {features.shape[1]} columns")

    first_test = int(shape["seasons"][1])
    per_season, preds = run_backtest(features, start_season=first_test)

    probs = preds[["prob_H", "prob_D", "prob_A"]].to_numpy()
    base = preds[["base_H", "base_D", "base_A"]].to_numpy()
    model_rps = float(rps_per_match(preds["FTR"], probs).mean())
    base_rps = float(rps_per_match(preds["FTR"], base).mean())

    print("\nwalk-forward, by season:")
    print(
        per_season[["season", "n", "rps", "rps_base_rate", "accuracy"]].to_string(
            index=False, float_format=lambda v: f"{v:.4f}"
        )
    )
    print(f"\npooled RPS {model_rps:.4f} against base rate {base_rps:.4f}")
    print(f"done in {time.perf_counter() - started:.0f}s")

    if not model_rps < base_rps:
        raise SystemExit("the model failed to beat the base rate on data built to be learnable")


if __name__ == "__main__":
    main()
