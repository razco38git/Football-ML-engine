"""Endpoints for the advanced player metrics.

Read-only views of ``player_advanced.csv`` and ``advanced_metrics.json`` (see
:mod:`footballml.players.advanced`). They sit in their own router with their own
store so they cannot touch a rating, a model feature or any other served state;
`footballml.api.app` loads them with the rest and includes the router.

Four views: the glossary (``/advanced/metrics``), one player's profile
(``/advanced/player/{name}``), several players side by side
(``/advanced/compare``), and a squad or a league table of a chosen metric set
(``/advanced/squad/{team}``, ``/advanced/table``).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from footballml.players.advanced import GROUPS, MIN_MINUTES, group_score

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/advanced", tags=["advanced"])

#: A profile lists this many of the highest and lowest percentiles.
EXTREMES = 5
#: Percentiles are 0-99; a metric is "a strength" at or above this.
STRONG = 80
WEAK = 20


@dataclass
class _Store:
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    meta: dict = field(default_factory=dict)
    by_slug: dict[str, dict] = field(default_factory=dict)


store = _Store()

#: The roles as a reader would say them, for the line saying what a percentile is against.
_ROLE_PLURAL = {
    "GK": "goalkeepers",
    "CB": "centre backs",
    "FB": "full backs",
    "DM": "defensive midfielders",
    "MID": "central midfielders",
    "AMW": "attacking midfielders and wingers",
    "FWD": "forwards",
}


def load(processed_dir: Path) -> int:
    """(Re)read the two files. Returns the number of player-seasons; 0 when absent."""
    table_path = processed_dir / "player_advanced.csv"
    meta_path = processed_dir / "advanced_metrics.json"
    if not table_path.exists() or not meta_path.exists():
        store.table, store.meta, store.by_slug = pd.DataFrame(), {}, {}
        logger.info("No advanced metrics; run `python -m pipelines.build_advanced`")
        return 0
    table = pd.read_csv(table_path, low_memory=False)
    table["Season"] = table["Season"].astype(str)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    store.table, store.meta = table, meta
    store.by_slug = {m["slug"]: m for m in meta["metrics"]}
    logger.info("Loaded advanced metrics for %d player-seasons", len(table))
    return len(table)


# --- response models ---------------------------------------------------------


class MetricInfo(BaseModel):
    slug: str
    label: str
    group: str
    definition: str
    higher_is_better: bool
    goalkeeper: bool
    repeatability: float | None = None
    noisy: bool = False
    #: Share of the group score this figure carries, before normalising.
    weight: float = 1.0
    scout_lab: str = ""
    match: str = ""


class Catalogue(BaseModel):
    built_at: str
    seasons: list[str]
    groups: list[str]
    noisy_below: float
    metrics: list[MetricInfo]


class MetricValue(BaseModel):
    slug: str
    label: str
    value: float | None
    percentile: int | None
    noisy: bool
    higher_is_better: bool
    definition: str


class Group(BaseModel):
    name: str
    #: Mean percentile of the group's measured metrics, each weighted by how well it
    #: repeats from season to season; ``None`` when none were measured.
    score: int | None
    metrics: list[MetricValue]


class Profile(BaseModel):
    player: str
    team: str
    league: str
    season: str
    role: str
    minutes: int
    measured_minutes: int
    rating: int | None
    groups: list[Group]
    strongest: list[MetricValue]
    weakest: list[MetricValue]
    seasons: list[str]
    #: What the percentiles are against, in words, so a reader can check it.
    compared_with: str


class CompareEntry(BaseModel):
    player: str
    team: str
    role: str
    minutes: int
    groups: dict[str, int | None]
    metrics: dict[str, int | None]
    values: dict[str, float | None]


class Comparison(BaseModel):
    season: str
    groups: list[str]
    players: list[CompareEntry]
    #: ``True`` when the players are not all in the same role -- their percentiles
    #: are then each against their own role, and the page says so.
    mixed_roles: bool


class SquadRow(BaseModel):
    player: str
    role: str
    minutes: int
    rating: int | None
    groups: dict[str, int | None]


class Squad(BaseModel):
    team: str
    season: str
    groups: list[str]
    players: list[SquadRow]


class TableRow(BaseModel):
    player: str
    team: str
    league: str
    role: str
    minutes: int
    values: dict[str, float | None]
    percentiles: dict[str, int | None]


class Table(BaseModel):
    season: str
    metrics: list[str]
    total: int
    rows: list[TableRow]


# --- helpers -----------------------------------------------------------------


class Correlation(BaseModel):
    #: Rank correlation with EA's overall across the whole position.
    all: float
    #: The same after taking out each club's average: team strength removed.
    within_club: float


class NamedCorrelation(Correlation):
    slug: str
    label: str


class InsightExample(BaseModel):
    player: str
    team: str
    ea: int
    #: Percentile on xG chain, the involvement figure team strength inflates.
    chain_percentile: int | None
    #: Percentile on the line's ``best`` figure.
    best_percentile: int | None


class InsightLine(BaseModel):
    line: str
    label: str
    n: int
    chain: Correlation
    #: The figure that still tracks EA best once club is taken out.
    best: NamedCorrelation
    #: The top few, best first: the leaders are usually within noise of each other.
    leaders: list[NamedCorrelation] = []
    #: The one that tracks it least (most negative) once club is taken out.
    least: NamedCorrelation
    #: The position's highest-rated player by EA.
    top: InsightExample
    #: A below-median player by EA with the highest xG chain: team strength at work.
    flattered: InsightExample | None


class WhatEaRewards(BaseModel):
    season: str
    min_minutes: int
    lines: list[InsightLine]


def _require() -> pd.DataFrame:
    if store.table.empty:
        raise HTTPException(
            404, "No advanced metrics loaded. Run `python -m pipelines.build_advanced`."
        )
    return store.table


def _int(x: Any) -> int | None:
    return None if x is None or pd.isna(x) else int(round(float(x)))


def _float(x: Any) -> float | None:
    return None if x is None or pd.isna(x) else round(float(x), 3)


def _season_label(code: str) -> str:
    return f"20{code[:2]}/{code[2:]}" if len(code) == 4 else code


def _seasons(table: pd.DataFrame) -> list[str]:
    return sorted(table["Season"].unique(), reverse=True)


def _default_season(table: pd.DataFrame, season: str | None) -> str:
    return str(season) if season else _seasons(table)[0]


def _pick(table: pd.DataFrame, name: str, season: str, team: str | None) -> pd.Series:
    rows = table[(table["Player"].str.lower() == name.lower()) & (table["Season"] == season)]
    if team:
        rows = rows[rows["Team"].str.lower() == team.lower()]
    if rows.empty:
        raise HTTPException(404, f"No advanced metrics for {name!r} in {season}")
    return rows.sort_values("minutes", ascending=False).iloc[0]


def _applicable(role: str) -> list[dict]:
    """The metrics a role is measured on: goalkeepers on theirs, the rest on the others."""
    is_gk = role == "GK"
    return [m for m in store.meta["metrics"] if bool(m["goalkeeper"]) == is_gk]


def _value(row: pd.Series, m: dict) -> MetricValue:
    return MetricValue(
        slug=m["slug"],
        label=m["label"],
        value=_float(row.get(m["slug"])),
        percentile=_int(row.get(f"{m['slug']}__p")),
        noisy=bool(m.get("noisy")),
        higher_is_better=bool(m["higher_is_better"]),
        definition=m["definition"],
    )


def _group_scores(row: pd.Series, role: str) -> dict[str, int | None]:
    out: dict[str, int | None] = {}
    for g in GROUPS:
        slugs = [m["slug"] for m in _applicable(role) if m["group"] == g]
        if not slugs:
            continue
        score = group_score(
            {s: row.get(f"{s}__p") for s in slugs},
            {s: float(store.by_slug[s].get("weight", 1.0)) for s in slugs},
        )
        out[g] = None if score is None else int(round(score))
    return out


# --- endpoints ---------------------------------------------------------------


@router.get("/metrics", response_model=Catalogue)
def metrics() -> Catalogue:
    """Every metric: what it counts, how well it repeats, and the Scout Lab figure it resembles."""
    _require()
    return Catalogue(
        built_at=store.meta["built_at"],
        seasons=store.meta["seasons"],
        groups=store.meta["groups"],
        noisy_below=store.meta["noisy_below"],
        metrics=[MetricInfo(**m) for m in store.meta["metrics"]],
    )


@router.get("/insights", response_model=WhatEaRewards)
def insights() -> WhatEaRewards:
    """What the players EA rates highest have in common, inside each position.

    Built with the table (:func:`footballml.players.advanced.what_ea_rewards`), so
    it is the same numbers every request and cannot drift from the profiles.
    """
    _require()
    found = store.meta.get("what_ea_rewards")
    if not found:
        raise HTTPException(
            404, "No insight in this build. Run `python -m pipelines.build_advanced`."
        )
    return WhatEaRewards(**found)


@router.get("/player/{name}", response_model=Profile)
def player_profile(
    name: str,
    season: str | None = Query(None, description="Defaults to the newest with data"),
    team: str | None = Query(None, description="Only needed when two players share a name"),
) -> Profile:
    """One player's measured profile: every metric's value and percentile, grouped."""
    table = _require()
    shown = _default_season(table, season)
    row = _pick(table, name, shown, team)
    role = str(row["role"])
    groups = []
    for g in GROUPS:
        ms = [m for m in _applicable(role) if m["group"] == g]
        if not ms:
            continue
        groups.append(
            Group(
                name=g,
                score=_group_scores(row, role).get(g),
                metrics=[_value(row, m) for m in ms],
            )
        )
    flat = [v for g in groups for v in g.metrics if v.percentile is not None]
    # "Strength" is a high percentile on a metric where more is better *or* a low
    # one where less is -- the percentile already points the right way, because
    # lower-is-better metrics were ranked descending when it was built.
    ordered = sorted(flat, key=lambda v: v.percentile or 0, reverse=True)
    strongest = [v for v in ordered if (v.percentile or 0) >= STRONG][:EXTREMES]
    weakest = [v for v in reversed(ordered) if (v.percentile or 0) <= WEAK][:EXTREMES]
    pool = _ROLE_PLURAL.get(role, f"{role} players")
    return Profile(
        player=str(row["Player"]),
        team=str(row["Team"]),
        league=str(row["League"]),
        season=shown,
        role=role,
        minutes=int(row["minutes"]),
        measured_minutes=int(row["measured_minutes"]),
        rating=_int(row.get("rating")),
        groups=groups,
        strongest=strongest,
        weakest=weakest,
        seasons=sorted(
            table[table["Player"].str.lower() == name.lower()]["Season"].unique(), reverse=True
        ),
        compared_with=(
            f"Percentiles against {pool} in the top five leagues in {_season_label(shown)}, "
            f"per 90 minutes, for players with at least {MIN_MINUTES} measured minutes."
        ),
    )


@router.get("/compare", response_model=Comparison)
def compare(
    player: Annotated[list[str], Query(description="Repeat for each player, two to six")],
    season: str | None = Query(None),
) -> Comparison:
    """Players side by side: a score per group and every metric's percentile."""
    table = _require()
    if not 2 <= len(player) <= 6:
        raise HTTPException(400, "Compare two to six players")
    shown = _default_season(table, season)
    rows = [_pick(table, n, shown, None) for n in player]
    roles = {str(r["role"]) for r in rows}
    if "GK" in roles and len(roles) > 1:
        raise HTTPException(400, "A goalkeeper can only be compared with other goalkeepers")
    entries = []
    for r in rows:
        role = str(r["role"])
        slugs = [m["slug"] for m in _applicable(role)]
        entries.append(
            CompareEntry(
                player=str(r["Player"]),
                team=str(r["Team"]),
                role=role,
                minutes=int(r["minutes"]),
                groups=_group_scores(r, role),
                metrics={s: _int(r.get(f"{s}__p")) for s in slugs},
                values={s: _float(r.get(s)) for s in slugs},
            )
        )
    groups = [g for g in GROUPS if any(g in e.groups for e in entries)]
    return Comparison(season=shown, groups=groups, players=entries, mixed_roles=len(roles) > 1)


@router.get("/squad/{team}", response_model=Squad)
def squad(team: str, season: str | None = Query(None)) -> Squad:
    """A club's players with a score for each group, most minutes first."""
    table = _require()
    shown = _default_season(table, season)
    rows = table[(table["Team"].str.lower() == team.lower()) & (table["Season"] == shown)]
    if rows.empty:
        raise HTTPException(404, f"No advanced metrics for {team!r} in {shown}")
    rows = rows.sort_values("minutes", ascending=False)
    players = []
    for _, r in rows.iterrows():
        role = str(r["role"])
        players.append(
            SquadRow(
                player=str(r["Player"]),
                role=role,
                minutes=int(r["minutes"]),
                rating=_int(r.get("rating")),
                groups=_group_scores(r, role),
            )
        )
    groups = [g for g in GROUPS if any(g in p.groups for p in players)]
    return Squad(team=str(rows.iloc[0]["Team"]), season=shown, groups=groups, players=players)


@router.get("/table", response_model=Table)
def table_view(
    metric: Annotated[list[str], Query(description="One or more metric slugs")],
    season: str | None = Query(None),
    league: str | None = Query(None, description="Division code, e.g. E0"),
    role: str | None = Query(None, description="GK, CB, FB, DM, MID, AMW or FWD"),
    min_minutes: int = Query(MIN_MINUTES, ge=0),
    min_percentile: int = Query(0, ge=0, le=99, description="On the first metric"),
    sort: str | None = Query(None, description="A metric slug; defaults to the first"),
    descending: bool = Query(True),
    limit: int = Query(50, ge=1, le=500),
) -> Table:
    """Players ranked on chosen metrics -- the data behind a ranking, a finder or a scatter."""
    table = _require()
    unknown = [m for m in metric if m not in store.by_slug]
    if unknown:
        raise HTTPException(400, f"Unknown metric(s): {', '.join(unknown)}")
    key = sort or metric[0]
    if key not in store.by_slug:
        raise HTTPException(400, f"Cannot sort by {key!r}")
    shown = _default_season(table, season)
    rows = table[(table["Season"] == shown) & (table["minutes"] >= min_minutes)]
    if league:
        rows = rows[rows["League"] == league]
    if role:
        rows = rows[rows["role"] == role]
    rows = rows[rows[f"{metric[0]}__p"].fillna(-1) >= min_percentile]
    rows = rows.dropna(subset=[metric[0]])
    rows = rows.sort_values(
        [key, "minutes"], ascending=[not descending, False], na_position="last", kind="stable"
    )
    return Table(
        season=shown,
        metrics=metric,
        total=len(rows),
        rows=[
            TableRow(
                player=str(r["Player"]),
                team=str(r["Team"]),
                league=str(r["League"]),
                role=str(r["role"]),
                minutes=int(r["minutes"]),
                values={m: _float(r.get(m)) for m in metric},
                percentiles={m: _int(r.get(f"{m}__p")) for m in metric},
            )
            for _, r in rows.head(limit).iterrows()
        ],
    )
