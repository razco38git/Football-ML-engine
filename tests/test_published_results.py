"""The published figures must be the ones the committed results file supports.

README, docs/RESULTS.md and the interview notes once quoted three different
base rates and a match count two weeks out of date, each correct when written.
A figure typed by hand goes stale silently; this makes it go stale loudly.

Runs everywhere, CI included: the results file is committed, unlike the match
history that produced it.
"""

from __future__ import annotations

import re

import pytest

from footballml import report
from footballml.data import PROJECT_ROOT

README = PROJECT_ROOT / "README.md"


@pytest.fixture(scope="module")
def results():  # noqa: ANN201 - a DataFrame
    assert report.RESULTS_FILE.exists(), "results/backtest_predictions.csv.gz is missing"
    return report.load()


@pytest.fixture(scope="module")
def headline(results) -> report.Headline:  # noqa: ANN001
    return report.headline(results)


def test_results_doc_is_regenerated(results) -> None:  # noqa: ANN001
    """docs/RESULTS.md is generated; a hand edit or a stale copy fails here."""
    committed = report.RESULTS_DOC.read_text(encoding="utf-8")
    assert committed == report.render(results), (
        "docs/RESULTS.md is out of date: run `python -m pipelines.report --write`"
    )


def _readme_headline() -> str:
    text = README.read_text(encoding="utf-8")
    start = text.index("## How good is it")
    return text[start : text.index("\n## ", start + 1)]


def test_readme_quotes_the_published_figures(headline: report.Headline) -> None:
    section = _readme_headline()
    expected = {
        "match count": f"{headline.n:,}",
        "model RPS": f"{headline.rps:.4f}",
        "model accuracy": f"{headline.accuracy:.1%}",
        "base-rate RPS": f"{headline.base_rps:.4f}",
        "base-rate accuracy": f"{headline.base_accuracy:.1%}",
        "bookmaker RPS": f"{headline.market_rps:.4f}",
        "bookmaker accuracy": f"{headline.market_accuracy:.1%}",
        "share of the gap closed": f"{headline.share_of_gap_closed:.0%}",
    }
    missing = {name: value for name, value in expected.items() if value not in section}
    assert not missing, f"README's headline does not quote the current figures: {missing}"


def test_readme_quotes_no_other_four_decimal_rps(headline: report.Headline) -> None:
    """Any 0.1xxx/0.2xxx in the headline must be one of the computed figures."""
    section = _readme_headline()
    allowed = {
        f"{v:.4f}"
        for v in (
            headline.rps,
            headline.base_rps,
            headline.market_rps,
            headline.model_rps_on_odds,
            headline.market_rps - headline.rps,
            headline.rps - headline.market_rps,
        )
    }
    quoted = set(re.findall(r"\b0\.[12]\d{3}\b", section))
    stale = quoted - allowed
    assert not stale, f"README quotes RPS figures the results file does not support: {stale}"


def test_results_carry_the_baseline_they_were_judged_against(results) -> None:  # noqa: ANN001
    """Without these columns the base-rate RPS cannot be recomputed from the file."""
    for col in report.BASE + report.MODEL:
        assert col in results.columns
    sums = results[report.MODEL].sum(axis=1)
    assert ((sums - 1).abs() < 1e-6).all()
