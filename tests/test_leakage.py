"""The most important tests in the repo.

A leaky feature pipeline produces a model that looks excellent in backtests and
is worthless in production. These tests catch that by construction rather than
by inspection.

The central idea: a feature for match M must depend only on matches *before* M.
So computing it over the full dataset and computing it over a dataset truncated
just before M must give identical answers. If they differ, the future leaked in.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from footballml import synthetic
from footballml.data import PROCESSED_DIR, load_team_match_history
from footballml.features.build import build_match_features
from footballml.features.rolling import add_team_form, prepare_team_match
from footballml.models.match_model import feature_columns


@pytest.fixture(scope="module", params=["synthetic", "real"])
def world(request: pytest.FixtureRequest) -> tuple[pd.DataFrame, dict, pd.Timestamp]:
    """Match history, the extra inputs to build it with, and a truncation cutoff.

    Two worlds, and every test below runs in both:

    - **synthetic** -- generated in memory by `footballml.synthetic`, with the
      real file's columns, promoted sides, a mid-history xG start, European
      ties and a squad-strength table. Always runs, so the invariants hold in
      CI, where the real data does not exist.
    - **real** -- two recent seasons of the five-league file the model trains
      on. Skips on a clean checkout.

    The real world used to be the only one. It reads the multi-league file
    explicitly: these tests once ran against the legacy EPL-only
    `team_match_history.csv` -- one division, ending 2025-05-25, with **no
    `League` column at all** -- so the repo's most load-bearing test was
    validating leakage on a dataset that shared neither the shape nor the span
    of the real one.
    """
    if request.param == "synthetic":
        frame = synthetic.team_match_history()
        extra = {
            "european": synthetic.european_matches(frame),
            "strength": synthetic.team_strength(frame),
        }
        # Mid-way through the middle season: history on both sides of it, a
        # European tie on both sides of it, strength joined on both sides.
        return frame, extra, pd.Timestamp("2023-10-15")

    path = PROCESSED_DIR / "team_match_history_all.csv"
    if not path.exists():
        pytest.skip("team_match_history_all.csv not built; run `pipelines.build_dataset`")
    df = load_team_match_history(path)
    return (
        df[df["Season"].astype(str).isin(["2324", "2425"])].copy(),
        {},
        pd.Timestamp("2025-03-01"),
    )


@pytest.fixture(scope="module")
def tmh(world: tuple[pd.DataFrame, dict, pd.Timestamp]) -> pd.DataFrame:
    return world[0]


@pytest.fixture(scope="module")
def features(world: tuple[pd.DataFrame, dict, pd.Timestamp]) -> pd.DataFrame:
    frame, extra, _ = world
    return build_match_features(frame, **extra)


def _feature_cols(df: pd.DataFrame) -> list[str]:
    ignore = {"League", "Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}
    return [c for c in df.columns if c not in ignore and pd.api.types.is_numeric_dtype(df[c])]


def _changed_columns(
    full: pd.DataFrame, truncated: pd.DataFrame, cutoff: pd.Timestamp
) -> list[str]:
    """Feature columns whose pre-cutoff values differ between the two builds."""
    key = ["Date", "HomeTeam", "AwayTeam"]
    before = full[full["Date"] < cutoff].sort_values(key).reset_index(drop=True)
    after = truncated.sort_values(key).reset_index(drop=True)
    assert len(before) == len(after), "truncation changed the number of matches"
    changed = []
    for col in _feature_cols(before):
        try:
            pd.testing.assert_series_equal(before[col], after[col], check_names=False)
        except AssertionError:
            changed.append(col)
    return changed


def test_truncation_invariance(
    world: tuple[pd.DataFrame, dict, pd.Timestamp], features: pd.DataFrame
) -> None:
    """Features must not change when future matches are removed from the input.

    This is the definitive leakage check. We pick a cutoff, rebuild features
    using only data up to that cutoff, and require the overlapping rows to match
    the full-data build exactly.
    """
    frame, extra, cutoff = world
    assert (frame["Date"] >= cutoff).any(), "cutoff removes nothing; the test would be vacuous"
    truncated = build_match_features(frame[frame["Date"] < cutoff].copy(), **extra)

    leaked = _changed_columns(features, truncated, cutoff)
    assert not leaked, f"features changed when future data was removed -- leakage: {leaked}"


def test_truncation_check_catches_a_planted_leak() -> None:
    """The check above, shown to fail on a leak we plant on purpose.

    A guard that has never been seen to fire proves nothing. Here a column is
    added that reads each home side's *next* home result -- the textbook leak
    of a rolling window shifted the wrong way -- and the same comparison must
    name it, and only it.
    """
    frame = synthetic.team_match_history(leagues=("E0",), seasons=("2324",), seed=3)
    cutoff = pd.Timestamp("2023-10-15")

    def leaky_build(history: pd.DataFrame) -> pd.DataFrame:
        built = build_match_features(history, european=None)
        built = built.sort_values("Date")
        built["leak_next_home_goals"] = built.groupby("HomeTeam")["FTHG"].shift(-1)
        return built

    full = leaky_build(frame)
    truncated = leaky_build(frame[frame["Date"] < cutoff].copy())

    assert _changed_columns(full, truncated, cutoff) == ["leak_next_home_goals"]


def test_form_excludes_current_match(tmh: pd.DataFrame) -> None:
    """A team's rolling form must never include the match it is attached to.

    Checked directly: the ``points_last_5`` on a team's Nth match must equal the
    points they actually took in matches N-5..N-1.
    """
    prepared = prepare_team_match(tmh)
    rolled = add_team_form(prepared, window=5, venue_split=False)

    team = rolled["Team"].iloc[0]
    hist = rolled[rolled["Team"] == team].sort_values("Date").reset_index(drop=True)

    for idx in range(6, min(len(hist), 20)):
        expected = hist.loc[idx - 5 : idx - 1, "Points"].sum()
        actual = hist.loc[idx, "points_last_5"]
        assert actual == pytest.approx(expected), (
            f"{team} match {idx}: points_last_5={actual} but prior 5 matches "
            f"totalled {expected} -- window is misaligned"
        )


def test_venue_form_uses_only_same_venue(tmh: pd.DataFrame) -> None:
    """Venue-split form must draw only on prior matches at that same venue."""
    prepared = prepare_team_match(tmh)
    rolled = add_team_form(prepared, window=5, venue_split=True)

    team = rolled["Team"].iloc[0]
    home = (
        rolled[(rolled["Team"] == team) & (rolled["Venue"] == "Home")]
        .sort_values("Date")
        .reset_index(drop=True)
    )

    for idx in range(6, min(len(home), 15)):
        expected = home.loc[idx - 5 : idx - 1, "Points"].sum()
        actual = home.loc[idx, "points_last_5_venue"]
        assert actual == pytest.approx(expected), (
            f"{team} home match {idx}: venue form drew on non-home matches"
        )


def test_first_match_has_no_form(tmh: pd.DataFrame) -> None:
    """A team's very first match in the dataset must have undefined form, not zero.

    Zero would read to the model as 'lost every one of their last five', which is
    a real and very different claim from 'we have no idea'.
    """
    prepared = prepare_team_match(tmh)
    rolled = add_team_form(prepared, window=5, venue_split=False)

    firsts = rolled.groupby("Team", sort=False).head(1)
    assert firsts["points_last_5"].isna().all(), (
        "first-ever match should have NaN form, not a filled value"
    )


def test_no_target_columns_in_features(features: pd.DataFrame) -> None:
    """Nothing describing the current match may appear as a feature."""
    banned = {"Points", "Win", "Draw", "Loss", "GoalDiff", "ShotAccuracy", "Result"}
    for side in ("home_", "away_"):
        leaked = {c for c in features.columns if c.removeprefix(side) in banned}
        assert not leaked, f"current-match outcome columns leaked into features: {leaked}"


def test_features_are_finite(features: pd.DataFrame) -> None:
    """Guard against inf from division by zero (0-shot matches, etc.)."""
    numeric = features[_feature_cols(features)]
    infinite = numeric.columns[np.isinf(numeric.to_numpy(dtype="float64")).any(axis=0)]
    assert len(infinite) == 0, f"infinite values in {list(infinite)}"


def test_bookmaker_odds_can_never_become_features() -> None:
    """The market is a benchmark, never an input.

    `feature_columns` has always said so in its docstring, but it used to rely
    on odds not being in the frame it was handed -- true only because nothing
    joined them. When the API joined them to show the market beside our own
    number, every odds column silently became a model feature, and the next
    prediction died with `KeyError: ['B365H', 'B365D', 'B365A']` because an
    unplayed fixture has no price yet.

    That failure was loud and therefore lucky. The quiet version is a model
    that has been reading the market all along and looks excellent for it.
    """
    frame = pd.DataFrame(
        {
            "Date": [pd.Timestamp("2026-01-01")],
            "HomeTeam": ["A"],
            "AwayTeam": ["B"],
            "FTHG": [1],
            "FTAG": [0],
            "FTR": ["H"],
            "home_elo": [1500.0],
            "B365H": [1.8],
            "B365D": [3.5],
            "B365A": [4.2],
        }
    )

    cols = feature_columns(frame)

    assert cols == ["home_elo"], f"odds leaked into the feature set: {cols}"


def test_same_match_xg_can_never_become_a_feature() -> None:
    """The retrodiction's inputs are the one thing in this API that would be a
    catastrophic feature: a match's own xG predicts its own result almost
    perfectly, and a model fed it would look superb and be worthless.

    `feature_columns` cannot save us here. It is a *denylist* -- "every numeric
    column that is not an identifier or target" -- so it would happily return
    `match_xg_home`, exactly as it once returned `B365H`. This asserts the
    architectural choice instead: the retrodiction reads a lookup keyed off
    `state.tmh`, and those numbers never join the frame the model is built
    from.
    """
    frame = pd.DataFrame(
        {
            "Date": [pd.Timestamp("2026-01-01")],
            "HomeTeam": ["A"],
            "AwayTeam": ["B"],
            "FTHG": [1],
            "FTAG": [0],
            "FTR": ["H"],
            "home_elo": [1500.0],
            "match_xg_home": [2.1],
            "match_xg_away": [0.4],
        }
    )

    # The denylist does not stop them -- that is the whole point of not relying
    # on it. If this ever starts failing, someone has added them to `excluded`
    # and the real guard below has been quietly replaced by a weaker one.
    assert "match_xg_home" in feature_columns(frame)

    # The guard that actually holds: nothing joins them in the first place.
    import importlib

    api = importlib.import_module("footballml.api.app")
    source = inspect.getsource(api._load_state)
    assert "match_xg" in source, "the lookup is no longer built at load"
    assert "state.features" not in source.split("_match_xg_lookup")[1][:200], (
        "same-match xG is being joined into the frame the model is built from"
    )
