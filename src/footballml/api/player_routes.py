"""Player, team and Elo endpoints: the rating half of the API.

Split out of `footballml.api.app`, which serves the match model. Nothing here
touches the model: these routes read the rating tables loaded into
`footballml.api.state.state` and shape them for the site.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from footballml.api.schemas import (
    EloHistory,
    EloPoint,
    EloRankEntry,
    EloRanking,
    LeagueStrength,
    PlayerPage,
    PlayerRating,
    SimilarPlayer,
    SimilarPlayers,
    TeamStrength,
    TeamStrengthPage,
)
from footballml.api.state import state
from footballml.api.teamnames import canonical_team as _canonical_team
from footballml.features.elo import START as ELO_START
from footballml.players.fallback import STAND_IN_SOURCES
from footballml.players.similarity import (
    SUB_RATINGS,
    attribute_set,
    similar_players,
    values_for,
)
from footballml.players.team_strength import MIN_RATED_PLAYERS

router = APIRouter()

_NumT = TypeVar("_NumT", int, float)


#: Sub-rating and stat columns surfaced by the player endpoints.
_PLAYER_SUBS = (
    "finishing",
    "creation",
    "involvement",
    "volume",
    "defending",
    "team_defence",
    "defensive_work",
    "shot_stopping",
    "reliability",
    "workload",
    "penalties",
    # Not part of any rating. See `footballml.players.fallback.duel_scores`.
    "duels",
)
_PLAYER_STATS = (
    "goals",
    "assists",
    "np_xg",
    "xa",
    "key_passes_per90",
    "interceptions_per90",
    "tackles_won_per90",
    "save_pct",
    "goals_against_per90",
)

#: EA's attributes, without the `fifa_` prefix the CSV carries.
_EA_OUTFIELD = ("pace", "shooting", "passing", "dribbling", "defending", "physical")
_EA_KEEPER = ("gk_diving", "gk_handling", "gk_kicking", "gk_positioning", "gk_reflexes")

#: Per-90 rates worth ranking a player on, and what to call them.
#:
#: Rates, not totals: a substitute with four goals in 600 minutes and a starter
#: with four in 3,000 are not the same player, and a percentile over totals
#: would say they were. `goals_against_per90` is inverted at the point of use --
#: conceding fewer is better, and a raw percentile would rank the worst keeper
#: first.
_STAT_PERCENTILES = {
    "np_goals_per90": "Non-penalty goals",
    "np_xg_per90": "Non-penalty xG",
    "assists_per90": "Assists",
    "xa_per90": "Expected assists",
    "key_passes_per90": "Key passes",
    "shots_per90": "Shots",
    "xg_buildup_per90": "Build-up involvement",
    "interceptions_per90": "Interceptions",
    "tackles_won_per90": "Tackles won",
    "save_pct": "Save percentage",
}


def _stat_percentiles(row: pd.Series) -> dict[str, float]:
    """Rank this player's raw output against his own position and season.

    The sub-ratings already do this and then blend several metrics together
    under a weight from the config. This is the step before that blend: one
    number, one rank, so a reader can see that 0.68 non-penalty xG per 90 is not
    merely a figure but the 96th percentile among that season's wingers.

    Ranked within `(role, Season)` for the same reason everything else here is:
    a centre back's tackle rate against other centre backs, never against the
    whole league.
    """
    pool = state.players
    if pool.empty or pd.isna(row.get("role")):
        return {}
    peers = pool[(pool["role"] == row["role"]) & (pool["Season"] == row["Season"])]
    if len(peers) < 20:  # too thin for a percentile to mean anything
        return {}

    out: dict[str, float] = {}
    for column, label in _STAT_PERCENTILES.items():
        if column not in peers.columns or pd.isna(row.get(column)):
            continue
        values = peers[column].dropna()
        if len(values) < 20:
            continue
        rank = float((values < row[column]).mean())
        # Conceding fewer is better, so the raw rank would put the worst
        # goalkeeper top.
        if column == "goals_against_per90":
            rank = 1.0 - rank
        out[label] = round(rank * 100, 1)
    return out


def _to_player(row: pd.Series, percentiles: dict[str, float] | None = None) -> PlayerRating:
    """Convert one rating row into an API response."""

    def num(column: str, cast: Callable[[Any], _NumT]) -> _NumT | None:
        """Cast a stored value for display, rounding rather than truncating.

        `int` truncates, which published a `fifa_on_our_scale` of 51.99 as 51
        -- and then the player panel's own gap came out a point wider than the
        hidden-gems board, which computes it from the stored floats. One
        quantity, two numbers, and nothing on either page to explain it.
        """
        value = row.get(column)
        if pd.isna(value):
            return None
        return cast(round(float(value)) if cast is int else value)

    # The sub-rating and per-90 fields are named from `_PLAYER_SUBS` and
    # `_PLAYER_STATS` rather than written out, so nothing can line them up with
    # the model's own fields; `Any` says that rather than implying a check.
    computed: dict[str, Any] = {
        **{f"sub_{name}": num(f"sub_{name}", int) for name in _PLAYER_SUBS},
        **{
            stat: num(stat, int if stat in {"goals", "assists"} else float)
            for stat in _PLAYER_STATS
        },
    }

    return PlayerRating(
        player=str(row["Player"]),
        team=str(row["Team"]),
        league=str(row["League"]),
        season=str(row["Season"]),
        # `listed_position` is EA's reading of *this* edition and is what a
        # reader should see; `role` is the same thing stabilised across a
        # career for use as the rating-pool key, which is why it can disagree
        # (see `attach_fifa`: Kimmich is a `DM` listed and an `FB` settled).
        # `position_group` is the coarse Understat fallback behind both.
        position=str(
            row.get("listed_position") or row.get("role") or row.get("position_group") or "?"
        ),
        minutes=int(row["minutes"]),
        rating=num("rating", int),
        rated=bool(row.get("rated", False)),
        unrated_reason=(None if pd.isna(row.get("unrated_reason")) else str(row["unrated_reason"])),
        # Files built before the column existed carry only Understat rows.
        source=row["source"] if row.get("source") in STAND_IN_SOURCES else "understat",
        fifa_overall=num("fifa_overall", int),
        performance_rating=num("performance_rating", int),
        fifa_on_our_scale=num("fifa_on_our_scale", int),
        measured_share=num("measured_share", float),
        fifa_weight_used=num("fifa_weight_used", float),
        fifa_attributes={
            name: float(row[f"fifa_{name}"])
            for name in (_EA_KEEPER if row.get("role") == "GK" else _EA_OUTFIELD)
            if f"fifa_{name}" in row.index and pd.notna(row.get(f"fifa_{name}"))
        },
        stat_percentiles=percentiles or {},
        **computed,
    )


#: A season needs this share of a typical season's rated players before it is
#: shown by default.
#:
#: Ratings need a minutes threshold, so a season in progress fills up slowly.
#: Five matchweeks into 2026/27 only 181 players qualified against ~1,980 in a
#: full season -- and because the default was simply the latest season with any
#: ratings, the page silently switched to those 181 and searching for anyone
#: else returned nothing. The same reasoning as `MIN_RATED_PLAYERS` for teams.
#: Columns the player table may be sorted by.
#:
#: An allowlist rather than "any column that exists": the sort silently did
#: nothing for an unrecognised name, so a typo or a renamed column returned
#: whatever order the file happened to be in, looking every bit as deliberate
#: as a real sort.
#:
#: The sub-ratings are here even though they are position-dependent -- a
#: forward has no `sub_defending` -- because sorting by one is meaningful once
#: the caller has filtered to a position, which is exactly what the page does.
SORTABLE: frozenset[str] = frozenset(
    {
        "rating",
        "minutes",
        "fifa_overall",
        "performance_rating",
        "position_group",
        "role",
        "Player",
        "Team",
        "League",
        "Season",
        "goals",
        "assists",
        "np_xg",
        "xa",
        *(f"sub_{name}" for name in _PLAYER_SUBS),
    }
)

MIN_SEASON_SHARE = 0.5


def _default_season(rows: pd.DataFrame) -> str:
    """Newest season with enough rated players to represent a league."""
    counts = rows.groupby("Season").size()
    if counts.empty:
        return ""
    full = float(counts.max()) * MIN_SEASON_SHARE
    eligible = counts[counts.astype(float) >= full]
    return str((eligible if not eligible.empty else counts).index.max())


def _name_matches(rows: pd.DataFrame, search: str) -> pd.DataFrame:
    """Players whose name contains ``search``, ignoring case.

    Literal, not a regex: ``search`` is user input, and a pattern such as
    ``(a+)+$`` run over every name is a denial of service, while an invalid one
    such as ``(`` was a 500.
    """
    return rows[rows["Player"].str.contains(search, case=False, na=False, regex=False)]


@router.get("/players", response_model=PlayerPage)
def players(
    league: str | None = Query(None, description="Division code, e.g. E0"),
    position: str | None = Query(None, description="GK, D, M or F"),
    season: str | None = Query(None, description="Defaults to the latest rated season"),
    search: str | None = Query(None, max_length=80, description="Case-insensitive name match"),
    min_rating: int = Query(0, ge=0, le=99),
    sort: str = Query("rating"),
    descending: bool = Query(True),
    limit: int = Query(100, le=500),
    offset: int = Query(0, ge=0),
) -> PlayerPage:
    """The rated player database, filtered and sorted."""
    if state.players.empty:
        raise HTTPException(
            404, "No player ratings loaded. Run `python -m pipelines.build_players`."
        )

    rows = state.players[state.players["rated"]]
    # Resolve it rather than just applying it: when the caller passes nothing,
    # the page still has to say which season it ended up showing.
    shown = str(season or _default_season(rows))
    rows = rows[rows["Season"].astype(str) == shown]
    # Judged on the whole season, before the filters: an empty search result
    # does not make the season less provisional.
    stand_in = (
        rows[rows["source"].isin(STAND_IN_SOURCES)] if "source" in rows.columns else rows.head(0)
    )
    provisional = not stand_in.empty
    best = None
    if provisional:
        best = "bzzoiro" if (stand_in["source"] == "bzzoiro").any() else "fbref"
    ea_weight = None
    if provisional and "fifa_weight_used" in stand_in.columns:
        median = stand_in["fifa_weight_used"].median()
        ea_weight = None if pd.isna(median) else round(float(median), 2)

    if league:
        rows = rows[rows["League"] == league]
    if position:
        rows = rows[rows["role"] == position]
    if search:
        rows = _name_matches(rows, search)
    if min_rating:
        rows = rows[rows["rating"] >= min_rating]

    if sort not in SORTABLE:
        raise HTTPException(
            400,
            f"Cannot sort by {sort!r}. A silently ignored sort returns rows in "
            f"an arbitrary order that looks deliberate. Sortable: "
            f"{', '.join(sorted(SORTABLE))}",
        )
    if sort in rows.columns:
        # Explicit tie-breakers, and a stable sort under them.
        #
        # Hundreds of players share a rating, and `sort_values` defaults to
        # quicksort, which is not stable -- so the order *within* a rating was
        # whatever the partitioning happened to produce, and changing the
        # minutes filter reshuffled players the filter had not touched. It
        # looked like the filter was reordering the table, which it was, just
        # not deliberately.
        #
        # Minutes then name is a real ordering rather than a tidier accident:
        # among equally rated players the one who played more is the more
        # established answer, and the name settles the rest. Both are present
        # for every row, so the result does not depend on the file's order.
        tie_breaks = [c for c in ("minutes", "Player") if c in rows.columns and c != sort]
        rows = rows.sort_values(
            [sort, *tie_breaks],
            ascending=[not descending, *(c != "Player" for c in tie_breaks)],
            na_position="last",
            kind="stable",
        )

    return PlayerPage(
        total=len(rows),
        players=[_to_player(r) for _, r in rows.iloc[offset : offset + limit].iterrows()],
        seasons=sorted({str(s) for s in state.players["Season"].dropna().unique()}, reverse=True),
        season=shown,
        provisional=provisional,
        provisional_ea_weight=ea_weight,
        provisional_source=best,
    )


@router.get("/players/{name}", response_model=list[PlayerRating])
def player_history(name: str) -> list[PlayerRating]:
    """Every rated season for one player, newest first."""
    if state.players.empty:
        raise HTTPException(404, "No player ratings loaded")

    rows = state.players[state.players["Player"].str.lower() == name.lower()]
    if rows.empty:
        raise HTTPException(404, f"Unknown player {name!r}")

    rows = rows.sort_values("Season", ascending=False)
    return [_to_player(r, percentiles=_stat_percentiles(r)) for _, r in rows.iterrows()]


@router.get("/players/{name}/similar", response_model=SimilarPlayers)
def player_similarity(
    name: str,
    season: str | None = Query(None, description="Defaults to the player's latest"),
    limit: int = Query(10, ge=1, le=50),
    same_role: bool = Query(True, description="False widens the search, EA axis only"),
) -> SimilarPlayers:
    """Players who most resemble this one, on EA's attributes and on ours.

    The two scores answer different questions and are returned separately. EA's
    attributes share a scale across outfield positions, so they survive a
    cross-position search; our sub-ratings are percentiles *within* a position,
    so widening the search drops that axis rather than comparing ranks drawn
    from different populations.
    """
    if state.players.empty:
        raise HTTPException(404, "No player ratings loaded")

    rated = state.players[state.players["rated"]]

    # Default to the same season the player database shows, not simply the
    # player's newest. A season five matchweeks old has a handful of qualifying
    # players, so anchoring there would compare a 450-minute Alisson against a
    # near-empty pool while a team-mate absent from it got a full season.
    if season is None:
        default = _default_season(rated)
        if (rated["Player"].str.lower() == name.lower()).any():
            has_default = rated[
                (rated["Player"].str.lower() == name.lower())
                & (rated["Season"].astype(str) == default)
            ]
            season = default if not has_default.empty else None

    try:
        subject, matches = similar_players(rated, name, season, limit, same_role)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc

    return SimilarPlayers(
        player=_to_player(subject),
        attribute_names=list(attribute_set(str(subject["role"]))),
        player_attributes=values_for(
            subject, [f"fifa_{a}" for a in attribute_set(str(subject["role"]))]
        ),
        player_sub_ratings=values_for(subject, list(SUB_RATINGS)),
        same_role=same_role,
        results=[
            SimilarPlayer(
                player=m.player,
                team=m.team,
                league=m.league,
                season=m.season,
                position=m.role,
                rating=m.rating,
                minutes=m.minutes,
                fifa_similarity=m.fifa_similarity,
                percentile_similarity=m.percentile_similarity,
                combined=m.combined,
                attributes=m.attributes,
                sub_ratings=m.sub_ratings,
            )
            for m in matches
        ],
    )


#: How much of a normal season a season needs before it is offered as a choice.
#:
#: A club gets a rating only once eleven of its players clear the minutes
#: threshold (`MIN_RATED_PLAYERS`), so a season in progress fills up gradually:
#: completed seasons here hold 96-98 clubs, and 2026/27 held **5** nine
#: matchweeks in. Offering that as the newest season -- and defaulting to it --
#: meant the Team Strength page showed five clubs and two leagues, and the
#: What-If tab would pair only those five.
#:
#: Three quarters is high enough that the page is representative and low enough
#: that it opens a few weeks into a season rather than in May. It is a share of
#: a *typical* season rather than a fixed count, so promotion, relegation or a
#: sixth league do not quietly move the bar.
SEASON_COVERAGE = 0.75


def _publishable_seasons(teams: pd.DataFrame) -> list[str]:
    """Seasons complete enough to offer, newest first.

    The season in progress is excluded from its own yardstick -- otherwise a
    season with five clubs would be measured against five clubs and always
    qualify.
    """
    if teams.empty or "Season" not in teams.columns:
        return []
    counts = teams.groupby(teams["Season"].astype(str)).size()
    if counts.empty:
        return []
    settled = counts.drop(index=counts.index.max()) if len(counts) > 1 else counts
    yardstick = float(settled.median())
    return [
        s for s in sorted(counts.index, reverse=True) if counts[s] >= SEASON_COVERAGE * yardstick
    ]


def _team_rows(season: str | None) -> pd.DataFrame:
    """Both ratings for one season, outer-joined on the club.

    An outer join rather than a left one, because the two ratings cover
    different clubs on purpose. The measured rating has no row for a club with
    fewer than eleven players past the minutes gate -- 78 of 96 clubs five
    weeks into a season -- and the pre-season rating has none for a club EA's
    edition does not carry.
    """
    keys = ["League", "Season", "Team"]
    measured = state.teams
    if not measured.empty:
        measured = measured[measured["Season"].astype(str) == str(season)]
    pre = state.squads
    if not pre.empty:
        pre = pre[pre["Season"].astype(str) == str(season)]
        pre = pre.rename(
            columns={"n_from_history": "squad_from_history", "n_players": "squad_n_players"}
        )
        pre = pre.drop(columns=["ea_label"], errors="ignore")

    if measured.empty:
        return pre.rename(columns={"squad_n_players": "n_players"})
    if pre.empty:
        return measured
    joined = measured.merge(pre, on=keys, how="outer")
    if "squad_n_players" in joined.columns:
        # `n_players` describes whichever rating the row is showing, so a club
        # with no measured rating reports the fifteen behind its pre-season one
        # rather than a zero that reads as "no players".
        joined["n_players"] = joined["n_players"].fillna(joined["squad_n_players"])
        joined = joined.drop(columns=["squad_n_players"])
    return joined


def _ordering(rows: pd.DataFrame) -> str:
    """Which rating orders the table: the measured one unless it is too thin.

    Reuses :data:`SEASON_COVERAGE` rather than inventing a second threshold.
    Below it the measured column exists for a handful of clubs and ordering by
    it would bury the rest of the league in arrival order, so the pre-season
    column orders instead -- and the page is told, because a table ordered by
    a projection and presented as a measurement is the one failure here that
    a reader could not detect.
    """
    if "strength_overall" not in rows.columns or rows.empty:
        return "pre-season"
    share = float(rows["strength_overall"].notna().mean())
    return "measured" if share >= SEASON_COVERAGE else "pre-season"


def _stand_in_source(players: pd.DataFrame, season: str | None) -> str | None:
    """The best stand-in behind a season's player ratings, or ``None``.

    Team ratings carry no source of their own: they are provisional exactly when
    the players they are built from are. See `footballml.players.fallback`.
    """
    if season is None or players.empty or "source" not in players.columns:
        return None
    now = players[players["Season"].astype(str) == str(season)]
    found = set(now["source"].dropna()) & set(STAND_IN_SOURCES)
    if not found:
        return None
    return "bzzoiro" if "bzzoiro" in found else "fbref"


@router.get("/teams", response_model=TeamStrengthPage)
def teams(
    league: str | None = Query(None, description="Division code, e.g. E0"),
    season: str | None = Query(None, description="Defaults to the latest available"),
    limit: int = Query(100, le=200),
) -> TeamStrengthPage:
    """Team ratings built from player ratings, strongest first."""
    if state.teams.empty and state.squads.empty:
        raise HTTPException(404, "No team ratings loaded. Run `python -m pipelines.build_players`.")

    # Over both ratings: the season in progress is publishable on the
    # pre-season column alone, which is the case that column exists for.
    offered = (
        state.teams
        if state.squads.empty
        else pd.concat(
            [state.teams[["League", "Season", "Team"]], state.squads[["League", "Season", "Team"]]]
        ).drop_duplicates()
    )
    seasons = _publishable_seasons(offered)
    # An explicit `season=` is still honoured, including one held back below:
    # the rows are real, they are only too thin to put in front of someone who
    # did not ask for them.
    shown = season or (seasons[0] if seasons else None)
    rows = _team_rows(shown)
    if league and not rows.empty:
        rows = rows[rows["League"] == league]

    ordered_by = _ordering(rows)
    sort_on = "strength_overall" if ordered_by == "measured" else "squad_overall"
    if sort_on in rows.columns:
        rows = rows.sort_values(sort_on, ascending=False, na_position="last")
    rows = rows.head(limit)

    def num(row: pd.Series, column: str) -> float | None:
        value = row.get(column)
        return None if value is None or pd.isna(value) else round(float(value), 1)

    def count(row: pd.Series, column: str) -> int | None:
        value = row.get(column)
        return None if value is None or pd.isna(value) else int(value)

    stand_in = _stand_in_source(state.players, shown)

    return TeamStrengthPage(
        provisional=stand_in is not None,
        provisional_source=stand_in,
        teams=[
            TeamStrength(
                team=str(r["Team"]),
                league=str(r["League"]),
                season=str(r["Season"]),
                method=str(r.get("method") if isinstance(r.get("method"), str) else "best_n"),
                n_players=count(r, "n_players") or 0,
                strength_overall=num(r, "strength_overall"),
                strength_goalkeeper=num(r, "strength_goalkeeper"),
                strength_defence=num(r, "strength_defence"),
                strength_midfield=num(r, "strength_midfield"),
                strength_attack=num(r, "strength_attack"),
                squad_overall=num(r, "squad_overall"),
                squad_goalkeeper=num(r, "squad_goalkeeper"),
                squad_defence=num(r, "squad_defence"),
                squad_midfield=num(r, "squad_midfield"),
                squad_attack=num(r, "squad_attack"),
                squad_from_history=count(r, "squad_from_history"),
            )
            for _, r in rows.iterrows()
        ],
        seasons=seasons,
        season=str(shown) if shown is not None else None,
        ordered_by=ordered_by,
    )


@router.get("/leagues/strength", response_model=list[LeagueStrength])
def league_strength(
    season: str | None = Query(None, description="Defaults to the latest available"),
) -> list[LeagueStrength]:
    """How the five leagues compare, averaged over each one's squad ratings.

    Context for a cross-league question: `/predict` will happily score Real
    Madrid against Man City, but the model has never seen the two divisions
    meet, so the honest framing is "here is how far apart these leagues are on
    our own ratings" rather than a fixture forecast.

    The comparison is meaningful because a rating is not league-relative -- see
    `LeagueStrength` -- with one caveat worth stating: the performance half is
    built from per-90 output, which is easier to accumulate against weaker
    opponents. That flatters the weaker leagues, so if anything the real gaps
    are wider than these.
    """
    if state.teams.empty:
        raise HTTPException(404, "No team ratings loaded. Run `python -m pipelines.build_players`.")

    rows = state.teams
    # The same coverage floor `/teams` applies, and for a sharper reason: a
    # league average over a season in progress is taken across whichever clubs
    # happen to be rated yet. Nine matchweeks into 2026/27 that was Ligue 1
    # from one club and LaLiga from four, published as "average squad rating"
    # beside a note about how the leagues compare.
    publishable = _publishable_seasons(state.teams)
    default = publishable[0] if publishable else rows["Season"].max()
    rows = rows[rows["Season"].astype(str) == str(season or default)]
    rows = rows[rows["strength_overall"].notna()]
    if rows.empty:
        raise HTTPException(404, f"No team ratings for season {season!r}")

    out: list[LeagueStrength] = []
    for league, block in rows.groupby("League"):
        # `.loc[idxmax()]` would read better, but `idxmax` answers a bare
        # `Hashable` and `.loc` will not take one. A mask picks out the same row
        # -- the first one at the extreme -- without the detour through a label.
        strength = block["strength_overall"]
        strongest = block[strength == strength.max()].iloc[0]
        weakest = block[strength == strength.min()].iloc[0]
        out.append(
            LeagueStrength(
                league=str(league),
                season=str(block["Season"].iloc[0]),
                n_teams=len(block),
                mean_strength=round(float(block["strength_overall"].mean()), 1),
                median_strength=round(float(block["strength_overall"].median()), 1),
                # Population sd, not sample: these are all the clubs in the
                # league, not a sample drawn from a larger set.
                spread=round(float(block["strength_overall"].std(ddof=0)), 1),
                strongest_team=str(strongest["Team"]),
                strongest_strength=round(float(strongest["strength_overall"]), 1),
                weakest_team=str(weakest["Team"]),
                weakest_strength=round(float(weakest["strength_overall"]), 1),
            )
        )
    return sorted(out, key=lambda x: x.mean_strength, reverse=True)


@router.get("/elo", response_model=EloRanking)
def elo_ranking(limit: int = Query(15, ge=1, le=50)) -> EloRanking:
    """Who Elo rates highest now, and who it has ever rated highest.

    The Team Strength tab publishes a *squad* rating: how good the players are,
    computed once a season from minutes and performance. This is the other
    number, and the two disagree often enough that showing one without the other
    is misleading. Elo knows nothing about who is in the squad -- it moves only
    when a result disagrees with what the rating expected, so it carries form,
    European nights and a decade of accumulated standing, and it updates every
    match rather than every August.

    Both lists are built from the same pre-match ratings the model was given, so
    a "current" rating is the one the side carried *into* its most recent
    fixture and has not seen that result. See `EloRanking`.
    """
    features = state.features
    if features.empty:
        raise HTTPException(503, "Feature table not loaded")

    # One row per (team, match) from both sides, carrying the pre-match rating.
    frames = []
    for side in ("Home", "Away"):
        col = f"{side.lower()}_elo"
        if col not in features.columns:
            continue
        frames.append(
            features[[f"{side}Team", col, "Date", "Season", "League"]]
            .rename(columns={f"{side}Team": "team", col: "elo"})
            .dropna(subset=["elo"])
        )
    if not frames:
        raise HTTPException(503, "No Elo columns in the feature table")

    long = pd.concat(frames, ignore_index=True)
    long["Date"] = pd.to_datetime(long["Date"])

    def entries(rows: pd.DataFrame) -> list[EloRankEntry]:
        return [
            EloRankEntry(
                team=str(r["team"]),
                league=str(r.get("League", "")),
                elo=round(float(r["elo"]), 1),
                season=str(r.get("Season", "")),
                date=str(pd.Timestamp(r["Date"]).date()),
            )
            for _, r in rows.iterrows()
        ]

    latest = long.sort_values("Date").groupby("team", as_index=False).last()
    best = long.sort_values("elo").groupby("team", as_index=False).last()

    return EloRanking(
        current=entries(latest.nlargest(limit, "elo")),
        peak=entries(best.nlargest(limit, "elo")),
        start=ELO_START,
    )


@router.get("/teams/{name}/elo", response_model=EloHistory)
def team_elo(name: str, seasons: int = Query(3, ge=1, le=12)) -> EloHistory:
    """How a team's Elo rating has moved, match by match.

    The only rating in the project that moves *within* a season. Player ratings
    and squad strength are whole-season numbers, fixed from one August to the
    next, so a chart of either would be a staircase with one step a year. Elo
    updates on every result, which is what makes a trend line honest here.

    Each point is the rating the side carried *into* that match, which is the
    same number the model was given -- never one that has seen its own result.
    """
    features = state.features
    if features.empty:
        raise HTTPException(503, "Feature table not loaded")

    # The caller is the team-strength panel, which spells clubs the way the
    # ratings table does ("Paris Saint Germain"). The feature table is spelled
    # the way football-data does ("Paris SG"), so 44 of the 168 rated clubs --
    # Manchester City, Dortmund and Atletico among them -- never matched here
    # and the chart silently vanished for a quarter of the site. Same mismatch
    # `_canonical_team` was written for on `/predict`.
    name = _canonical_team(name, set(features["HomeTeam"].dropna().unique()))

    home = features["HomeTeam"] == name
    away = features["AwayTeam"] == name
    if not (home | away).any():
        raise HTTPException(404, f"No matches found for {name}")

    played = features[home | away].sort_values("Date")
    if "Season" in played.columns:
        wanted = sorted(played["Season"].astype(str).unique())[-seasons:]
        played = played[played["Season"].astype(str).isin(wanted)]

    points = []
    for _, row in played.iterrows():
        at_home = row["HomeTeam"] == name
        rating = row.get("home_elo") if at_home else row.get("away_elo")
        if pd.isna(rating):
            continue
        points.append(
            EloPoint(
                date=str(pd.Timestamp(row["Date"]).date()),
                season=str(row.get("Season", "")),
                elo=round(float(rating), 1),
                opponent=str(row["AwayTeam"] if at_home else row["HomeTeam"]),
                venue="H" if at_home else "A",
            )
        )
    if not points:
        raise HTTPException(404, f"No rated matches for {name}")

    return EloHistory(team=name, current=points[-1].elo, points=points)


@router.get("/teams/{name}/squad", response_model=list[PlayerRating])
def team_squad(
    name: str,
    season: str | None = Query(None),
) -> list[PlayerRating]:
    """The players behind a team's rating, highest minutes first.

    Shows who the eleven was built from, so the team number can be checked
    against the players that produced it.
    """
    if state.players.empty:
        raise HTTPException(404, "No player ratings loaded")

    rows = state.players[
        state.players["rated"] & (state.players["Team"].str.lower() == name.lower())
    ]
    if rows.empty:
        raise HTTPException(404, f"Unknown team {name!r}")

    # Not simply the newest season this player file has. Five matchweeks into a
    # campaign barely anyone has cleared the minutes floor -- 181 rated players
    # across all five leagues in 2026/27 -- so `max()` picked a season in which
    # Liverpool had two rated players, a goalkeeper and a centre back. Team
    # *ratings* already refuse a season that thin (`MIN_RATED_PLAYERS`), so the
    # panel header read 2025/26 while the squad under it was 2026/27 and two
    # names long.
    if season is None:
        counts = rows.groupby("Season").size()
        enough = counts[counts >= MIN_RATED_PLAYERS]
        season = enough.index.max() if not enough.empty else counts.index.max()
    rows = rows[rows["Season"].astype(str) == str(season)]
    return [_to_player(r) for _, r in rows.sort_values("minutes", ascending=False).iterrows()]
