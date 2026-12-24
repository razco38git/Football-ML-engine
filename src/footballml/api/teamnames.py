"""Resolving a club name supplied by a caller to the one the history uses."""

from __future__ import annotations

from fastapi import HTTPException

from footballml.entities import load_aliases


def canonical_team(name: str, known: set[str]) -> str:
    """Accept a team by any name the project knows it under.

    `/predict` is the one endpoint callers hand a team name to, and the obvious
    place to get it from is `/teams` -- which serves the ratings table, spelled
    the way Understat does ("Manchester City"). The match history is spelled the
    way football-data does ("Man City"), so the two do not meet and every such
    request 404'd. `config/team_aliases.yaml` is where naming is reconciled, so
    resolve through it rather than asking callers to know which spelling wins.
    """
    if name in known:
        return name
    for source in ("understat", "fbref"):
        try:
            resolved = load_aliases(source).get(name)
        except FileNotFoundError:  # pragma: no cover - config ships with the repo
            continue
        if resolved in known:
            return resolved
    raise HTTPException(404, f"Unknown team {name!r}")
