"""A team's later fixtures in one batch must get form from real matches only.

On 2026-12-22 the API scored its Christmas board -- 21 Premier League fixtures
from 26 December to 1 January, every side playing two or three times -- in one
`build_upcoming_features` call. Each team's placeholder rows sat next to each
other, so a second fixture's rolling windows spent slots on the first
fixture's empty row. Because windows use `min_periods=1`, that mostly did not
show as NaN: a third fixture's five-match form quietly averaged three real
matches. About 170 of 235 model features were wrong on every later fixture,
and published probabilities moved by up to 8 points once it was fixed.

The tests below compare content, not shape, against the obviously-correct
alternative: building each fixture on its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footballml.features.build import _fixture_rounds, build_upcoming_features

TEAMS = [f"Team {i}" for i in range(6)]
LAST_PLAYED = pd.Timestamp("2026-12-20")


def _history(rounds: int = 10) -> pd.DataFrame:
    """Played matches, one round a week, ending on ``LAST_PLAYED``."""
    rng = np.random.default_rng(3)
    rows = []
    for k in range(rounds):
        date = LAST_PLAYED - pd.Timedelta(days=7 * (rounds - 1 - k))
        order = list(TEAMS)
        rng.shuffle(order)
        for i in range(0, len(order), 2):
            home, away = order[i], order[i + 1]
            hg, ag = int(rng.integers(0, 4)), int(rng.integers(0, 4))
            for team, opp, venue, gf, ga in (
                (home, away, "Home", hg, ag),
                (away, home, "Away", ag, hg),
            ):
                rows.append(
                    {
                        "League": "E0",
                        "Season": "2627",
                        "Date": date,
                        "Team": team,
                        "Opponent": opp,
                        "Venue": venue,
                        "GoalsFor": gf,
                        "GoalsAgainst": ga,
                        "Result": "W" if gf > ga else "D" if gf == ga else "L",
                        "ShotsFor": int(rng.integers(5, 20)),
                        "ShotsAgainst": int(rng.integers(5, 20)),
                        "ShotsOnTargetFor": int(rng.integers(1, 9)),
                        "ShotsOnTargetAgainst": int(rng.integers(1, 9)),
                    }
                )
    return pd.DataFrame(rows)


def _board() -> pd.DataFrame:
    """A holiday board: three rounds in seven days, every team in each."""
    fixtures = [
        ("2026-12-26", "Team 0", "Team 1"),
        ("2026-12-26", "Team 2", "Team 3"),
        ("2026-12-26", "Team 4", "Team 5"),
        ("2026-12-29", "Team 1", "Team 2"),
        ("2026-12-29", "Team 3", "Team 4"),
        ("2026-12-30", "Team 5", "Team 0"),
        ("2027-01-01", "Team 0", "Team 3"),
        ("2027-01-01", "Team 2", "Team 4"),
        ("2027-01-01", "Team 5", "Team 1"),
    ]
    return pd.DataFrame(
        [
            {
                "League": "E0",
                "Season": "2627",
                "Date": pd.Timestamp(d),
                "HomeTeam": h,
                "AwayTeam": a,
            }
            for d, h, a in fixtures
        ]
    )


def _key(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.set_index(["Date", "HomeTeam", "AwayTeam"]).sort_index()


def _rest(column: str) -> bool:
    return "days_since_last_match" in column or "matches_last_14_days" in column


@pytest.fixture(scope="module")
def built() -> tuple[pd.DataFrame, pd.DataFrame]:
    history, board = _history(), _board()
    batch = build_upcoming_features(history, board, european=None)
    alone = pd.concat(
        [
            build_upcoming_features(history, board.iloc[[i]], european=None)
            for i in range(len(board))
        ],
        ignore_index=True,
    )
    return _key(batch), _key(alone)


def test_every_fixture_gets_form_from_real_matches_only(built):
    """Each fixture's form matches building it alone, field for field.

    This is the regression. Before the fix, the six later fixtures differed
    from their stand-alone build in most form columns.
    """
    batch, alone = built
    assert len(batch) == len(alone) == len(_board())
    numeric = [
        c
        for c in alone.columns
        if pd.api.types.is_numeric_dtype(alone[c]) and c not in ("FTHG", "FTAG") and not _rest(c)
    ]
    form = [c for c in numeric if "_last_" in c]
    assert len(form) > 40, "too few form columns to make this test mean anything"

    differing = [
        c
        for c in numeric
        if not np.allclose(
            batch[c].to_numpy(dtype="float64"), alone[c].to_numpy(dtype="float64"), equal_nan=True
        )
    ]
    assert not differing, (
        f"{len(differing)} feature(s) differ from a stand-alone build: {differing[:5]}"
    )


def test_rest_counts_from_the_scheduled_fixture_before(built):
    """Rest is calendar, not form: a side playing the 26th and 29th has 3 days.

    Building a fixture alone would say 9 (back to the 20th), so this is the one
    place the batch deliberately differs from a stand-alone build.
    """
    batch, alone = built
    row = (pd.Timestamp("2026-12-29"), "Team 1", "Team 2")
    assert batch.loc[row, "home_days_since_last_match"] == 3
    assert batch.loc[row, "away_days_since_last_match"] == 3
    assert alone.loc[row, "home_days_since_last_match"] == 9
    # The 20th and the 26th both fall inside the two weeks before the 29th.
    assert batch.loc[row, "home_matches_last_14_days"] == 2

    if "days_since_last_match_diff" in batch.columns:
        expected = batch["home_days_since_last_match"] - batch["away_days_since_last_match"]
        pd.testing.assert_series_equal(
            batch["days_since_last_match_diff"], expected, check_names=False
        )


def test_first_round_matches_the_old_single_build(built):
    """A team's first fixture never had the problem and must not move at all."""
    batch, alone = built
    first = batch.index.get_level_values("Date") == pd.Timestamp("2026-12-26")
    numeric = [c for c in alone.columns if pd.api.types.is_numeric_dtype(alone[c])]
    pd.testing.assert_frame_equal(
        batch.loc[first, numeric], alone.loc[first, numeric], check_dtype=False
    )


def test_rounds_never_repeat_a_team():
    board = _board()
    rounds = _fixture_rounds(board)
    assert rounds.max() + 1 == 3, "three fixtures per team should need exactly three rounds"
    for _, part in board.groupby(rounds):
        sides = pd.concat([part["HomeTeam"], part["AwayTeam"]])
        assert not sides.duplicated().any()


def test_a_batch_without_repeats_is_a_single_build():
    """The common case takes the original path untouched: one feature build."""
    board = _board().iloc[:3]
    assert _fixture_rounds(board).max() == 0
