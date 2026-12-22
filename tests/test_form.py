"""Recent form for display: the right five matches, and only from before the fixture."""

from __future__ import annotations

import pandas as pd

from footballml.form import build_index, recent_form


def _history() -> pd.DataFrame:
    dates = pd.to_datetime(
        ["2026-08-01", "2026-08-08", "2026-08-15", "2026-08-22", "2026-08-29", "2026-09-05"]
    )
    rows = [
        {
            "Team": "Reds",
            "Date": d,
            "Venue": "Home" if i % 2 == 0 else "Away",
            "Result": "WDLWDL"[i],
            "GoalsFor": i,
            "GoalsAgainst": 0,
            "Opponent": f"O{i}",
            "Unused": "x" * 10,
        }
        for i, d in enumerate(dates)
    ]
    # Out of order and with an undated row, as a raw history can be.
    rows.append({"Team": "Reds", "Date": pd.NaT, "Venue": "Home", "Result": "W", "Opponent": "?"})
    rows.append(
        {"Team": "Blues", "Date": dates[0], "Venue": "Away", "Result": "L", "Opponent": "R"}
    )
    return pd.DataFrame(rows[::-1])


def test_the_cutoff_is_exclusive_and_the_window_is_the_last_n_oldest_first() -> None:
    index = build_index(_history())
    form = recent_form(index, "Reds", pd.Timestamp("2026-09-05"), n=3)
    # The match on the cutoff day itself is the fixture, not its form.
    assert form.opponents == ["O2", "O3", "O4"]
    assert form.goals_for == [2.0, 3.0, 4.0]


def test_venue_restricts_before_taking_the_last_n() -> None:
    index = build_index(_history())
    form = recent_form(index, "Reds", pd.Timestamp("2026-12-01"), n=2, venue="Away")
    assert form.venues == ["Away", "Away"]
    assert form.opponents == ["O3", "O5"]


def test_nothing_before_the_cutoff_or_an_unknown_team_is_empty_form() -> None:
    index = build_index(_history())
    assert recent_form(index, "Reds", pd.Timestamp("2026-08-01")).results == []
    assert recent_form(index, "Nobody", pd.Timestamp("2026-12-01")).results == []


def test_the_index_keeps_only_what_form_shows() -> None:
    index = build_index(_history())
    assert set(index["Reds"].numbers) == {"GoalsFor", "GoalsAgainst"}
    assert len(index["Reds"].dates) == 6  # the undated row is gone
