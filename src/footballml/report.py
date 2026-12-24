"""Every published accuracy and calibration figure, from one committed file.

The walk-forward backtest needs the full match history, which is built from
scraped and licensed sources and is not in the repository. Its *output* is: a
row per match with the forecast, the base-rate baseline it was judged against,
the result and the closing bookmaker prices. Everything the README and
``docs/RESULTS.md`` quote is computed here from that file and nothing else, so
a reader can check every number from a clean clone::

    pip install -e .
    python -m pipelines.report

``tests/test_published_results.py`` recomputes them on every CI run and fails
if a document quotes a figure the file does not support -- which is how the
headline figures are kept from going stale.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from footballml.data import PROJECT_ROOT
from footballml.models.evaluate import accuracy, log_loss, rps_per_match

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_FILE = RESULTS_DIR / "backtest_predictions.csv.gz"
RESULTS_DOC = PROJECT_ROOT / "docs" / "RESULTS.md"

OUTCOMES = ("H", "D", "A")
MODEL = ["prob_H", "prob_D", "prob_A"]
BASE = ["base_H", "base_D", "base_A"]
MARKET = ["mkt_H", "mkt_D", "mkt_A"]
ODDS = ["B365H", "B365D", "B365A"]
OUTCOME_NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}
LEAGUE_NAMES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "F1": "Ligue 1",
}


def load(path: Path | None = None) -> pd.DataFrame:
    """The published walk-forward predictions, with de-vigged market columns added."""
    df = pd.read_csv(path or RESULTS_FILE, low_memory=False)
    df["Season"] = df["Season"].astype(str)
    if set(ODDS).issubset(df.columns):
        inverse = 1.0 / df[ODDS].to_numpy(dtype="float64")
        df[MARKET] = inverse / inverse.sum(axis=1, keepdims=True)
    return df


@dataclass(frozen=True)
class Headline:
    n: int
    seasons: tuple[str, str]
    rps: float
    accuracy: float
    log_loss: float
    base_rps: float
    base_accuracy: float
    n_odds: int
    market_rps: float
    market_accuracy: float
    model_rps_on_odds: float

    @property
    def share_of_gap_closed(self) -> float:
        """How far from the baseline to the market the model gets, by RPS."""
        return (self.base_rps - self.rps) / (self.base_rps - self.market_rps)


def headline(df: pd.DataFrame) -> Headline:
    """The table at the top of the README.

    Model and base rate over every match; the market, and the model beside it,
    over the matches that have a full set of prices -- a like-for-like pair.
    """
    y = df["FTR"]
    probs = df[MODEL].to_numpy()
    base = df[BASE].to_numpy()
    priced = df[MARKET].notna().all(axis=1)
    sub = df[priced]
    seasons = sorted(df["Season"].unique())
    return Headline(
        n=len(df),
        seasons=(seasons[0], seasons[-1]),
        rps=float(rps_per_match(y, probs).mean()),
        accuracy=accuracy(y, probs),
        log_loss=log_loss(y, probs),
        base_rps=float(rps_per_match(y, base).mean()),
        base_accuracy=accuracy(y, base),
        n_odds=int(priced.sum()),
        market_rps=float(rps_per_match(sub["FTR"], sub[MARKET].to_numpy()).mean()),
        market_accuracy=accuracy(sub["FTR"], sub[MARKET].to_numpy()),
        model_rps_on_odds=float(rps_per_match(sub["FTR"], sub[MODEL].to_numpy()).mean()),
    )


def _slope(p: np.ndarray, y: np.ndarray) -> float:
    """Calibration slope: logistic regression of the outcome on logit(p).

    1 is ideal. Above 1 means the probabilities are too timid (spread too
    little); below 1, too bold.
    """
    p = np.clip(p, 1e-4, 1 - 1e-4)
    x = np.log(p / (1 - p)).reshape(-1, 1)
    fit = LogisticRegression(C=1e6).fit(x, y)
    return float(fit.coef_[0][0])


def _ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-count bins of one outcome."""
    q = pd.qcut(p, bins, duplicates="drop")
    g = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q", observed=True)
    return float((g.size() / len(p) * (g["p"].mean() - g["y"].mean()).abs()).sum())


def outcome_calibration(df: pd.DataFrame, columns: list[str] = MODEL) -> pd.DataFrame:
    """Per outcome: mean predicted, observed rate, gap, its z-score, slope, ECE."""
    rows = []
    for outcome, col in zip(OUTCOMES, columns, strict=True):
        y = (df["FTR"] == outcome).to_numpy(dtype="float64")
        p = df[col].to_numpy(dtype="float64")
        gap = p.mean() - y.mean()
        se = np.sqrt(y.mean() * (1 - y.mean()) / len(df))
        rows.append(
            {
                "outcome": outcome,
                "n": len(df),
                "predicted": p.mean(),
                "observed": y.mean(),
                "gap": gap,
                "z": gap / se,
                "slope": _slope(p, y),
                "ece": _ece(p, y),
            }
        )
    return pd.DataFrame(rows)


def league_calibration(df: pd.DataFrame) -> pd.DataFrame:
    """`outcome_calibration` within each league, one row per league and outcome."""
    frames = [
        outcome_calibration(group).assign(league=league)
        for league, group in df.groupby("League", sort=True)
    ]
    return pd.concat(frames, ignore_index=True)


@dataclass(frozen=True)
class DrawProfile:
    mean: float
    sd: float
    p01: float
    p99: float
    max: float
    market_sd: float
    market_p99: float
    market_max: float
    top_pick_share: float
    market_top_pick_share: float
    draw_rate: float
    seasons_under: int
    seasons: int


def draw_profile(df: pd.DataFrame) -> DrawProfile:
    """How the draw probabilities are spread, and how often a draw is the pick."""
    p = df["prob_D"]
    priced = df[df[MARKET].notna().all(axis=1)]
    m = priced["mkt_D"]
    by_season = df.groupby("Season").agg(
        pred=("prob_D", "mean"), obs=("FTR", lambda s: (s == "D").mean())
    )
    return DrawProfile(
        mean=float(p.mean()),
        sd=float(p.std()),
        p01=float(p.quantile(0.01)),
        p99=float(p.quantile(0.99)),
        max=float(p.max()),
        market_sd=float(m.std()),
        market_p99=float(m.quantile(0.99)),
        market_max=float(m.max()),
        top_pick_share=float((df[MODEL].to_numpy().argmax(axis=1) == 1).mean()),
        market_top_pick_share=float((priced[MARKET].to_numpy().argmax(axis=1) == 1).mean()),
        draw_rate=float((df["FTR"] == "D").mean()),
        seasons_under=int((by_season["pred"] < by_season["obs"]).sum()),
        seasons=len(by_season),
    )


def draw_bands(df: pd.DataFrame, bands: int = 8) -> pd.DataFrame:
    """Draw calibration by equal-count bands of the draw probability."""
    q = pd.qcut(df["prob_D"], bands)
    out = df.groupby(q, observed=True).agg(
        n=("FTR", "size"),
        predicted=("prob_D", "mean"),
        observed=("FTR", lambda s: (s == "D").mean()),
    )
    out["gap"] = out["predicted"] - out["observed"]
    out.index = [f"{iv.left:.3f}-{iv.right:.3f}" for iv in out.index]
    return out


# --- rendering ---------------------------------------------------------------


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _pp(x: float) -> str:
    """A probability gap in percentage points, signed; never "-0.0"."""
    text = f"{x * 100:+.1f}"
    return f"{'0.0' if text in ('+0.0', '-0.0') else text} pp"


def render(df: pd.DataFrame) -> str:
    """``docs/RESULTS.md``: generated, never edited by hand."""
    h = headline(df)
    model = outcome_calibration(df)
    market = outcome_calibration(df[df[MARKET].notna().all(axis=1)], MARKET)
    leagues = league_calibration(df)
    d = draw_profile(df)
    bands = draw_bands(df)

    out = [
        "# Results",
        "",
        "<!-- Generated by `python -m pipelines.report --write`. Do not edit by hand:",
        "     tests/test_published_results.py fails if this file and the data disagree. -->",
        "",
        f"Walk-forward backtest, **{h.n:,} matches**, seasons {h.seasons[0]} to "
        f"{h.seasons[1]}. Each season is predicted by a model trained only on earlier "
        "ones. Source: [`results/backtest_predictions.csv.gz`]"
        "(../results/backtest_predictions.csv.gz), committed, so every number below "
        "can be recomputed from a clean clone with `python -m pipelines.report`.",
        "",
        "## Headline",
        "",
        _table(
            ["", "Matches", "RPS (lower is better)", "Accuracy", "Log loss"],
            [
                ["Base rate", f"{h.n:,}", f"{h.base_rps:.4f}", f"{h.base_accuracy:.1%}", ""],
                [
                    "**This model**",
                    f"{h.n:,}",
                    f"**{h.rps:.4f}**",
                    f"**{h.accuracy:.1%}**",
                    f"{h.log_loss:.4f}",
                ],
                [
                    "This model, priced matches",
                    f"{h.n_odds:,}",
                    f"{h.model_rps_on_odds:.4f}",
                    "",
                    "",
                ],
                [
                    "Bookmakers (Bet365, margin removed)",
                    f"{h.n_odds:,}",
                    f"{h.market_rps:.4f}",
                    f"{h.market_accuracy:.1%}",
                    "",
                ],
            ],
        ),
        "",
        f"The model closes **{h.share_of_gap_closed:.0%}** of the RPS gap between the "
        f"base rate and the bookmakers. The base rate is each season's training-set "
        "outcome frequencies, forecast for every match of that season.",
        "",
        "## Calibration by outcome",
        "",
        "Gap is mean predicted minus observed; z is that gap over its standard error. "
        "Slope is a logistic regression of the outcome on logit(p): 1 is ideal, above 1 "
        "means probabilities are spread too little. ECE is over ten equal-count bins.",
        "",
        _table(
            [
                "Outcome",
                "Predicted",
                "Observed",
                "Gap",
                "z",
                "Slope",
                "ECE",
                "Bookmaker gap",
                "Bookmaker slope",
            ],
            [
                [
                    OUTCOME_NAMES[r["outcome"]],
                    f"{r['predicted']:.1%}",
                    f"{r['observed']:.1%}",
                    _pp(r["gap"]),
                    f"{r['z']:+.1f}",
                    f"{r['slope']:.2f}",
                    f"{r['ece']:.3f}",
                    _pp(mk["gap"]),
                    f"{mk['slope']:.2f}",
                ]
                for r, mk in zip(model.to_dict("records"), market.to_dict("records"), strict=True)
            ],
        ),
        "",
        "## Calibration by league",
        "",
        "Fifteen league-outcome cells: at this many, one |z| above 2 is roughly what "
        "chance alone produces.",
        "",
        _table(
            ["League", "Matches", "Home gap (z)", "Draw gap (z)", "Away gap (z)", "Draw slope"],
            [
                [
                    LEAGUE_NAMES.get(str(league), str(league)),
                    f"{int(g['n'].iloc[0]):,}",
                    *(
                        f"{_pp(cell[o]['gap'])} ({cell[o]['z']:+.1f})"
                        for o in OUTCOMES
                        for cell in [{r["outcome"]: r for r in g.to_dict("records")}]
                    ),
                    f"{g.loc[g['outcome'] == 'D', 'slope'].iloc[0]:.2f}",
                ]
                for league, g in leagues.groupby("league", sort=True)
            ],
        ),
        "",
        "## Draws",
        "",
        f"- Predicted {d.mean:.1%} on average against {d.draw_rate:.1%} observed; below the "
        f"observed rate in {d.seasons_under} of {d.seasons} seasons.",
        f"- The spread is narrower than the market's: standard deviation {d.sd:.3f} against "
        f"{d.market_sd:.3f}, 99th percentile {d.p99:.2f} against {d.market_p99:.2f}, maximum "
        f"{d.max:.2f} against {d.market_max:.2f}.",
        f"- A draw is the single most likely outcome in **{d.top_pick_share:.2%}** of matches "
        f"(bookmakers: {d.market_top_pick_share:.2%}), although {d.draw_rate:.0%} of matches "
        "end level. That is the nature of 1X2 forecasting rather than a defect -- a draw "
        "almost never has the largest share of the probability -- but it means the "
        '"predicted outcome" shown for a match is essentially never a draw, and the '
        "accuracy figure is scored accordingly.",
        "",
        "By band of draw probability:",
        "",
        _table(
            ["P(draw) band", "Matches", "Predicted", "Observed", "Gap"],
            [
                [
                    band,
                    f"{r['n']:,}",
                    f"{r['predicted']:.1%}",
                    f"{r['observed']:.1%}",
                    _pp(r["gap"]),
                ]
                for band, r in zip(bands.index, bands.to_dict("records"), strict=True)
            ],
        ),
        "",
        "The calibration is a single temperature fitted on accumulated out-of-sample "
        "predictions (`footballml.models.calibration`). It cannot correct a bias in one "
        "outcome alone, which is why the draw shortfall survives it. A per-outcome or "
        "per-league recalibration is the obvious next step; per-league Dixon-Coles rho "
        "was tested and not adopted (EXPERIMENTS.md).",
        "",
    ]
    return "\n".join(out)
