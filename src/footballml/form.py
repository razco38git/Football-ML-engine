"""Recent-form detail for display.

The model consumes *aggregated* form -- averages over the last five matches.
The UI needs the underlying matches themselves: five W/D/L badges, five xG bars,
five shot counts. Same window, different shape.

Kept separate from :mod:`footballml.features` deliberately. Those functions feed
a model and must never see the future; these feed a screen and are read by eye.
Mixing them would make it easy to accidentally present something the model was
not allowed to use, or worse, to relax a leakage guarantee for a cosmetic reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class TeamForm:
    """One team's recent record going into a fixture."""

    team: str
    results: list[str] = field(default_factory=list)
    xg_for: list[float] = field(default_factory=list)
    xg_against: list[float] = field(default_factory=list)
    shots: list[float] = field(default_factory=list)
    shots_on_target: list[float] = field(default_factory=list)
    goals_for: list[float] = field(default_factory=list)
    goals_against: list[float] = field(default_factory=list)
    opponents: list[str] = field(default_factory=list)
    venues: list[str] = field(default_factory=list)


#: The columns a :class:`TeamForm` shows, as numbers, and the field each fills.
_NUMBERS = {
    "xGFor": "xg_for",
    "xGAgainst": "xg_against",
    "ShotsFor": "shots",
    "ShotsOnTargetFor": "shots_on_target",
    "GoalsFor": "goals_for",
    "GoalsAgainst": "goals_against",
}


@dataclass(frozen=True)
class TeamHistory:
    """One team's matches, oldest first, as plain arrays.

    Arrays rather than a DataFrame because a page scores up to 240 of these
    lookups per request, and pandas' per-call overhead -- slicing, copying,
    column access on a frame carrying ~200 columns -- was most of what
    ``/matches`` spent its two seconds on. A slice of an array costs nothing.
    """

    dates: np.ndarray  # datetime64[ns], sorted
    venues: np.ndarray
    results: np.ndarray
    opponents: np.ndarray
    numbers: dict[str, np.ndarray]  # column -> float array, NaN where missing


def build_index(tmh: pd.DataFrame) -> dict[str, TeamHistory]:
    """Pre-split the history by team, sorted by date, keeping only what form shows.

    Done once at startup. Rows with no date are dropped: they can never fall
    before a cutoff, and a missing date would break the binary search in
    :func:`recent_form`.
    """
    dated = tmh[tmh["Date"].notna()].sort_values("Date", kind="stable")
    index: dict[str, TeamHistory] = {}
    for team, group in dated.groupby("Team", sort=False):

        def text(column: str, group: pd.DataFrame = group) -> np.ndarray:
            if column not in group.columns:
                return np.full(len(group), None, dtype=object)
            return group[column].to_numpy(dtype=object)

        index[str(team)] = TeamHistory(
            dates=pd.to_datetime(group["Date"]).to_numpy(dtype="datetime64[ns]"),
            venues=text("Venue"),
            results=text("Result"),
            opponents=text("Opponent"),
            numbers={
                column: pd.to_numeric(group[column], errors="coerce").to_numpy(dtype=float)
                for column in _NUMBERS
                if column in group.columns
            },
        )
    return index


def recent_form(
    index: dict[str, TeamHistory],
    team: str,
    before: pd.Timestamp,
    n: int = 5,
    venue: str | None = None,
) -> TeamForm:
    """The team's last ``n`` matches before ``before``, oldest first.

    Args:
        index: Output of :func:`build_index`.
        team: Canonical team name.
        before: Exclusive cutoff -- the fixture's own date.
        n: How many matches to return.
        venue: ``"Home"`` or ``"Away"`` to restrict to one venue.

    Returns:
        A :class:`TeamForm`, empty when the team has no prior matches.
    """
    history = index.get(team)
    if history is None or len(history.dates) == 0:
        return TeamForm(team=team)

    # Sorted by date, so everything strictly before the cutoff is a prefix: find
    # its end by binary search rather than comparing every row.
    end = int(np.searchsorted(history.dates, pd.Timestamp(before).to_datetime64(), side="left"))
    rows = np.arange(end)
    if venue:
        rows = rows[history.venues[:end] == venue]
    rows = rows[-n:] if n > 0 else rows[:0]
    if len(rows) == 0:
        return TeamForm(team=team)

    def numbers(column: str) -> list[float]:
        values = history.numbers.get(column)
        if values is None:
            return []
        picked = values[rows]
        # NaN is not valid JSON; the UI treats a missing entry as "unknown".
        return [round(float(v), 2) for v in picked[~np.isnan(picked)]]

    return TeamForm(
        team=team,
        results=[str(r) for r in history.results[rows] if pd.notna(r)],
        opponents=[str(o) for o in history.opponents[rows]],
        venues=[str(v) for v in history.venues[rows]],
        **{field_name: numbers(column) for column, field_name in _NUMBERS.items()},
    )
