"""Defensive work from PitchAPI's match files, for the seasons it covers.

Four figures the free FBref tables stopped publishing: clearances, blocks, ball
recoveries and times dribbled past, each per 90 and adjusted for how much of
the ball the opponent had. They feed the ``defensive_work`` sub-rating for
centre backs, full backs and midfielders.

Why these four and nothing else
-------------------------------
On 2026-12-23 eight groups of PitchAPI figures were tested by the same rule,
written down before the run: rate players on one set of matches, then ask
which rating's line-up gap better predicts the xG difference of *later*
matches (2025/26 first half -> second half, and 2025/26 -> 2026/27). Only this
group cleared the bar -- better in both tests, pooled gain +0.003 in
correlation, 95% interval [+0.0004, +0.0061]. Action values (xT, VAEP),
progression, duels, extra creation, ball security and keepers' goals
prevented did not. The gain is small, mostly carried by centre backs, and it
separates clubs' defences rather than team-mates.

PitchAPI's free plan holds 2025/26 and 2026/27 only, so earlier seasons get
NaN columns and are rated exactly as before (see
``supplementary_sub_ratings`` in the rating config).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from footballml.ingest import pitchapi
from footballml.players import advanced

logger = logging.getLogger(__name__)

#: PitchAPI metric slug -> the column the rating config reads.
COLUMNS: dict[str, str] = {
    "clearances": "pa_clearances_padj",
    "blocks": "pa_blocks_padj",
    "recoveries": "pa_recoveries_padj",
    "dribbled_past": "pa_dribbled_past_padj",
}


def season_code(year: str) -> str:
    """``"2025"`` -> ``"2526"``, the form player-seasons use."""
    y = int(year)
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def downloaded_seasons(data_dir: Path) -> dict[str, str]:
    """``{season code: PitchAPI year}`` for every season with a download on disk."""
    if not data_dir.exists():
        return {}
    return {season_code(p.name): p.name for p in sorted(data_dir.glob("20??")) if p.is_dir()}


def attach(players: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """``players`` with the four :data:`COLUMNS`, NaN where PitchAPI has nothing.

    Idempotent: existing columns are replaced, so a frame carried forward from
    the published file can be attached again.
    """
    out = players.drop(columns=[c for c in COLUMNS.values() if c in players.columns])
    for column in COLUMNS.values():
        out[column] = float("nan")
    seasons = out["Season"].astype(str)
    by_slug = {m.slug: m for m in advanced.METRICS}
    for season, year in downloaded_seasons(data_dir).items():
        rows = out[seasons == season]
        if rows.empty:
            continue
        totals = pitchapi.season_totals(data_dir, year)
        if totals.empty:
            continue
        linked = advanced.link(totals, rows[["League", "Team", "Player"]])
        if "pa_minutes" not in linked:
            continue
        for slug, column in COLUMNS.items():
            out.loc[linked.index, column] = advanced._value(linked, by_slug[slug])
        found = out.loc[rows.index, COLUMNS["clearances"]].notna().mean()
        logger.info("PitchAPI defensive work for %s: %.0f%% of player-seasons", season, 100 * found)
    return out


#: What `rate_players` writes. Cleared before a re-rate, so a player who is
#: unrated this time does not keep last time's number.
RATING_OUTPUTS = (
    "rated",
    "unrated_reason",
    "composite_raw",
    "composite",
    "performance_rating",
    "fifa_on_our_scale",
    "measured_share",
    "fifa_weight_used",
    "rating",
)


def rerate(rated: pd.DataFrame, data_dir: Path, config: dict | None = None) -> pd.DataFrame:
    """Re-rate the seasons PitchAPI covers, with its defensive work attached.

    Runs after `keep_published_history`, which carries finished seasons forward
    from the published file while a stand-in source covers the season in
    progress. Their *inputs* stay exactly as published; only the formula is
    applied again. `rate_players` works within (role, season), so re-rating
    some seasons cannot move another.
    """
    from footballml.players.rating import rate_players

    seasons = set(downloaded_seasons(data_dir))
    mask = rated["Season"].astype(str).isin(seasons)
    if not mask.any():
        return rated
    part = rated[mask]
    outputs = [c for c in part.columns if c in RATING_OUTPUTS or c.startswith("sub_")]
    part = attach(part.drop(columns=outputs), data_dir)
    fresh = rate_players(part, config)
    columns = [*rated.columns, *(c for c in fresh.columns if c not in rated.columns)]
    combined = pd.concat([rated[~mask], fresh], ignore_index=True).reindex(columns=columns)
    return combined.sort_values(["Season", "League", "Player"]).reset_index(drop=True)
