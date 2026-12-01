"""Player season statistics from Understat.

Understat is used rather than FBref for three reasons found by measurement:
its player endpoint returns in under a second where FBref takes 45 and needs a
headless Chrome; soccerdata exposes only five of FBref's stat tables, omitting
passing, defending and possession; and FBref's ``standard`` table comes back
without any xG columns at all, leaving goals, assists and cards.

What Understat gives is genuinely well suited to rating attacking contribution:

- **npxG / xA** -- chance quality created, stripped of penalties
- **key passes / shots** -- volume behind that quality
- **xGChain** -- total xG of every possession the player was involved in
- **xGBuildup** -- the same, excluding shots and key passes, so it isolates
  contribution to moves the player did not finish

That last pair matters most. Goals and assists reward only the final two touches;
xGBuildup credits the defender who started the move and the midfielder who
carried it, which is exactly the contribution a naive rating misses.

.. warning::
    Goalkeepers cannot be meaningfully rated from this source. Understat carries
    no saves, no post-shot xG, nothing defensive -- a keeper's row is essentially
    empty. They are ingested but deliberately left unrated; see
    :mod:`footballml.players.rating`.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from footballml.ingest.bzzoiro import STATS as BZZOIRO_STATS
from footballml.ingest.matchhistory import current_season_label
from footballml.ingest.understat import UNDERSTAT_LEAGUES, season_labels
from footballml.ingest.understat_cache import (
    LEAGUE_PAYLOADS,
    UnusablePayloadError,
    understat_reader,
    unusable_payloads,
)

logger = logging.getLogger(__name__)

#: Understat encodes position as space-separated letters covering every role the
#: player occupied, plus ``S`` for substitute appearances. Precedence below is
#: ordered by how much the role defines a player's statistical profile.
#:
#: ``D`` outranks ``F`` because a defender who occasionally pushes up is still
#: judged as a defender, while ``F`` outranks ``M`` because most forwards are
#: listed "F M S" -- resolving those to midfield would compare strikers against
#: midfielders and inflate them badly.
POSITION_PRECEDENCE = ("GK", "D", "F", "M")

#: Counting stats converted to per-90 rates before any comparison. Raw totals
#: would simply rank by minutes played.
PER_90_METRICS = (
    "np_xg",
    "xa",
    "shots",
    "key_passes",
    "xg_chain",
    "xg_buildup",
    "np_goals",
    "assists",
    "yellow_cards",
    "red_cards",
)


def position_group(position: str | float) -> str | None:
    """Reduce an Understat position string to one group.

    ``"F M S"`` -> ``"F"``, ``"D M S"`` -> ``"D"``, ``"GK"`` -> ``"GK"``.
    Returns ``None`` for players listed only as ``"S"``, who have no recorded
    role at all.
    """
    if not isinstance(position, str):
        return None
    tokens = set(position.split())
    for group in POSITION_PRECEDENCE:
        if group in tokens:
            return group
    return None


#: Involvement metrics expressed as a share of the team's own output.
TEAM_RELATIVE_METRICS = ("xg_chain", "xg_buildup", "np_xg", "xa")


def _add_team_relative(df: pd.DataFrame) -> pd.DataFrame:
    """Express involvement as a share of the team's attacking output.

    xGChain and xGBuildup credit a player for every possession they touched that
    ended in a shot. That makes them heavily team-dependent: a full-back at a
    side with 65% possession accumulates enormous involvement without being
    especially good, which is why an unadjusted rating fills its top twenty with
    Bayern and Leverkusen defenders.

    Dividing by the team's own per-90 total asks a better question -- *of
    everything this team created, how much ran through this player?* -- and that
    is a property of the player rather than of their employer.
    """
    out = df.copy()
    per90 = {m: f"{m}_per90" for m in TEAM_RELATIVE_METRICS if f"{m}_per90" in out.columns}
    if not per90:
        return out

    # Team baseline: minutes-weighted mean across the squad, which approximates
    # the team's own per-90 rate without needing a separate team dataset.
    weights = out["nineties"].clip(lower=0)
    for metric, column in per90.items():
        totals = out.groupby(["League", "Season", "team"], observed=True)[metric].transform("sum")
        team_nineties = weights.groupby([out["League"], out["Season"], out["team"]]).transform(
            "sum"
        )
        # 11 players on the pitch, so squad nineties are ~11x team nineties.
        team_rate = (totals / team_nineties.replace(0, np.nan)) * 11.0
        out[f"{metric}_share"] = out[column].div(team_rate).where(team_rate > 0)

    return out


#: Six of these never arrive, and cannot be made to. Do not try again.
#:
#: Only ``interceptions`` and ``tackles_won`` are ever populated, both from
#: FBref's ``misc`` table. The rest were written for FBref's *defensive
#: actions* page, which soccerdata does not list among its valid stat types --
#: so on 2026-10-15 that page was fetched directly through soccerdata's own
#: session, parsed by ``data-stat`` attribute, and found to serve the columns
#: with **every cell blank**:
#:
#:     season  tackles      clearances   blocks       interceptions
#:     2223    0 of 1226    0 of 1226    0 of 1226    1178 of 1226
#:     2425    0 of 1236    0 of 1236    0 of 1236    1188 of 1236
#:     2526    0 of 1190    0 of 1190    0 of 1190    1142 of 1190
#:
#: The headers are there and the values are not, in every season, which is the
#: same way aerial duels disappeared earlier. Reaching the page is not the
#: problem and no wrapper upgrade will fix it; FBref has stopped publishing the
#: numbers. Clearances, blocks and duels would have to come from a different
#: provider entirely.
#:
#: Defensive actions distorted by how much a team has the ball.
#:
#: Every one of these is a *count* of something that can only happen while the
#: opposition has possession. Clearances and blocks belong here every bit as
#: much as tackles: a centre-back at a side with 65% of the ball simply gets
#: fewer chances to make any of them. Adding the new metrics raw made Saliba and
#: Van Dijk score *lower* than before, which is the bias arriving by the front
#: door.
#:
#: Rates are deliberately absent -- `dribbler_tackle_pct` is already a success
#: rate, so dividing it by team volume would be meaningless.
DEFENSIVE_VOLUME_METRICS = (
    "interceptions",
    "tackles_won",
    "tackles",
    "recoveries",
    "clearances",
    "blocks",
    "shots_blocked",
    "passes_blocked",
)


def _add_possession_adjusted(df: pd.DataFrame) -> pd.DataFrame:
    """Rescale defensive volume by how much defending a team actually does.

    Tackles and interceptions can only happen when the opposition has the ball,
    so a centre-back at a side with 65% possession records far fewer of them
    than an equally good one at a side pinned back all game. Judged on raw
    volume, every defender at a dominant club looks poor -- which is exactly what
    happened: Rudiger, Tah, Zabarnyi and Huijsen all scored in the 50s and 60s
    while EA rates them low 80s.

    Dividing by the team's own defensive volume asks the better question: of the
    defensive work this team did, how much did this player do? That is a
    property of the player, not of their possession share.
    """
    out = df.copy()
    team_col = "Team" if "Team" in out.columns else "team"
    available = [m for m in DEFENSIVE_VOLUME_METRICS if f"{m}_per90" in out.columns]
    if not available or team_col not in out.columns:
        return out

    weights = out["nineties"].clip(lower=0)
    keys = [out["League"], out["Season"], out[team_col]]
    for metric in available:
        # The per-90 rate is the reliable input: several of these metrics arrive
        # from FBref already divided by minutes, with no raw total alongside.
        rate = out[f"{metric}_per90"]
        totals = (rate * weights).groupby(keys).transform("sum")
        team_nineties = weights.groupby(keys).transform("sum")
        # Ten outfielders defend at once, so squad nineties are ~10x team ones.
        team_rate = (totals / team_nineties.replace(0, np.nan)) * 10.0
        out[f"{metric}_padj"] = rate.div(team_rate).where(team_rate > 0)

    return out


def _career_position(df: pd.DataFrame) -> pd.Series:
    """Resolve each player to one position across their whole career.

    Per-season labels are noisy in a way that badly distorts the rating.
    Understat lists every role a player occupied, so a midfielder who covered at
    full-back for three matches comes back as ``"D M S"`` and, under the
    precedence rule alone, is judged against defenders for the entire season.
    That is how Szoboszlai, Laimer and Zaïre-Emery ended up rated as defenders.

    Taking the label the player carried across the most minutes fixes it: an
    occasional role change cannot outweigh the position they actually play.
    """
    minutes = pd.to_numeric(df["minutes"], errors="coerce").fillna(0)
    tally = (
        df.assign(_minutes=minutes)
        .dropna(subset=["season_position"])
        .groupby(["player", "season_position"], observed=True)["_minutes"]
        .sum()
    )
    if tally.empty:
        return df["season_position"]

    dominant = tally.reset_index().sort_values("_minutes", ascending=False)
    lookup = dominant.drop_duplicates(subset=["player"], keep="first").set_index("player")[
        "season_position"
    ]
    # Fall back to the season label for players with no usable career history.
    return df["player"].map(lookup).fillna(df["season_position"])


def _attach_fbref(out: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """FBref's defensive and goalkeeping columns, joined under FBref's own names.

    Matched within league-season-team, so name collisions cannot pair the wrong
    players. A stand-in row has been renamed to our spellings while FBref's other
    tables still file the player under theirs, and both names matter:

    - Renamed "Giménez", José María Giménez lost every defensive figure.
    - Asked for at "Deportivo La Coruna", which FBref calls "Dep. A Coruña",
      no club matched, and the league-wide pass handed that row the figures of the
      same player's 37 minutes at Atlético. Three others had the same fault.

    So the join asks under ``fbref_name`` and ``fbref_team`` where a row carries
    them, and the published spellings go back afterwards.
    """
    from footballml.players.fbref import match_players

    asked = out.assign(_player=out["Player"], _team=out["Team"])
    for ours, theirs in (("Player", "fbref_name"), ("Team", "fbref_team")):
        if theirs in out.columns:
            asked[ours] = out[theirs].fillna(out[ours])
    joined = match_players(
        asked, extra, on=["League", "Season", "Team"], fallback_on=["League", "Season"]
    )
    return joined.assign(Player=joined["_player"], Team=joined["_team"]).drop(
        columns=["_player", "_team"]
    )


def _own_spellings(stored: pd.DataFrame, codes: list[str], season: str) -> pd.DataFrame:
    """Every name Understat itself has written, for the stand-in to be checked against.

    The finished seasons, and what is stored of the one in progress -- read league
    by league, so that one ruined file costs one league and no more.
    """
    columns = ["league", "season", "team", "player"]
    found = [stored[columns]]
    for code in codes:
        try:
            reader = understat_reader([UNDERSTAT_LEAGUES[code]], [season])
            current = reader.read_player_season_stats(force_cache=True).reset_index()
        except Exception as exc:  # noqa: BLE001 - a missing or ruined file, any shape
            logger.info(
                "No stored Understat names for %s %s (%s)", code, season, type(exc).__name__
            )
            continue
        found.append(current.assign(season=current["season"].astype(str))[columns])
    return pd.concat(found, ignore_index=True)


def fetch_player_seasons(
    leagues: list[str] | None = None,
    seasons: list[str] | None = None,
    with_fbref: bool = True,
    with_fifa: bool = True,
    use_cache: bool = True,
    understat_from_cache: bool = False,
    allow_fallback: bool = True,
) -> pd.DataFrame:
    """Fetch per-season player totals and derive per-90 rates.

    Args:
        leagues: Division codes. Defaults to all five.
        seasons: Season labels. Defaults to every season Understat covers.
        with_fbref: Merge FBref's defensive and goalkeeping metrics. FBref also
            settles which club a player-season belongs to where Understat names
            several, so turning this off leaves that to Understat's own
            ordering; see :mod:`footballml.players.clubs`.
        with_fifa: Blend in the EA exports and their detailed positions.
        use_cache: Serve finished seasons' FBref reads from
            :mod:`footballml.players.cache`. Only that read is cached, and
            :mod:`footballml.players.cache` says at length why nothing further
            can be -- three of the corrections here deliberately compare a
            player's seasons against each other.
        understat_from_cache: Read the season in progress from soccerdata's
            stored Understat payload instead of fetching it. soccerdata never
            serves the current season from cache by default, which is right --
            it changes daily -- so this is off unless asked for.

            It exists because that default makes Understat a hard dependency of
            every rebuild, including rebuilds that have nothing to do with new
            matches. On 2026-11-02 understat.com's authoritative nameservers
            went unreachable (Cloudflare: ``EDE(22) No Reachable Authority at
            delegation``), and a correct, merged, already-tested ingest fix
            could not be published for want of data we already had on disk.

            The cost is explicit: player stats are then as of the last
            successful fetch, so a rebuild on this path must not be presented
            as including matches played since. It does not touch FBref or the
            EA editions, which are read normally.
        allow_fallback: When Understat cannot be read, take the finished seasons
            from its stored copy and build the season in progress from FBref,
            without xG; see :mod:`footballml.players.fallback`. Those rows carry
            ``source = "fbref"``. Needs ``with_fbref``.

    Returns:
        One row per player per team per season, with raw totals, ``*_per90``
        rates, ``position_group`` and ``nineties`` (minutes / 90).
    """
    codes = leagues or sorted(UNDERSTAT_LEAGUES)
    seasons = seasons or season_labels()

    reader = understat_reader([UNDERSTAT_LEAGUES[c] for c in codes], seasons)
    if understat_from_cache:
        # Said here, in words, because the alternative is a bare JSONDecodeError
        # from deep inside soccerdata. Before the cache was guarded a failed
        # fetch stored Understat's maintenance page over the real payload, and
        # reading it back looks identical to any other parse failure.
        ruined = unusable_payloads(reader.data_dir, LEAGUE_PAYLOADS)
        if ruined:
            raise UnusablePayloadError(
                "Understat's stored payload cannot be rebuilt from: "
                + ", ".join(p.name for p in ruined)
                + " hold a maintenance page, not data. A normal run refetches the "
                "season in progress and replaces them once Understat answers; "
                "until then there is nothing for --understat-from-cache to read."
            )
        logger.warning(
            "Reading Understat from soccerdata's stored payload: the season in "
            "progress is as of its last successful fetch, not as of now."
        )
    # Which season FBref is standing in for, if any, and which ones Understat
    # itself supplied.
    stand_in: str | None = None
    understat_seasons = seasons
    try:
        raw = reader.read_player_season_stats(force_cache=understat_from_cache).reset_index()
    except Exception as exc:  # noqa: BLE001 - an outage arrives from DNS, TLS and parsing alike
        in_progress = current_season_label(pd.Timestamp.today())
        finished = [s for s in seasons if s != in_progress]
        usable = allow_fallback and with_fbref and not understat_from_cache
        if not usable or in_progress not in seasons or not finished:
            raise
        from footballml.data import PROCESSED_DIR
        from footballml.players.fallback import current_season_from_fbref, published_names

        logger.warning(
            "Understat is unavailable (%s: %s). Reading finished seasons from the stored "
            "copy and rating %s from FBref, without xG.",
            type(exc).__name__,
            exc,
            in_progress,
        )
        reader = understat_reader([UNDERSTAT_LEAGUES[c] for c in codes], finished)
        stored = reader.read_player_season_stats(force_cache=True).reset_index()
        stored = stored.assign(season=stored["season"].astype(str))
        spellings = published_names(PROCESSED_DIR / "player_ratings.csv", in_progress)
        known = pd.concat(
            [stored[["league", "season", "team", "player"]], spellings], ignore_index=True
        )
        stand_in_rows = current_season_from_fbref(
            codes, in_progress, known, understat=_own_spellings(stored, codes, in_progress)
        )
        raw = pd.concat([stored, stand_in_rows], ignore_index=True)
        stand_in, understat_seasons = in_progress, finished
    logger.info("Fetched %d player-seasons", len(raw))

    inverse = {v: k for k, v in UNDERSTAT_LEAGUES.items()}
    df = raw.assign(
        League=raw["league"].map(inverse),
        Season=raw["season"].astype(str),
        season_position=raw["position"].map(position_group),
    )
    df["position_group"] = _career_position(df)
    # A stand-in row already says what built it; everything else is Understat's.
    own = df["source"] if "source" in df.columns else pd.Series(np.nan, index=df.index)
    df["source"] = np.where(df["Season"] == stand_in, own.fillna("fbref"), "understat")

    numeric = [
        "minutes",
        "matches",
        "goals",
        "xg",
        "np_goals",
        "np_xg",
        "assists",
        "xa",
        "shots",
        "key_passes",
        "yellow_cards",
        "red_cards",
        "xg_chain",
        "xg_buildup",
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["nineties"] = df["minutes"] / 90.0
    for metric in PER_90_METRICS:
        # Guard against a zero-minute row producing inf.
        df[f"{metric}_per90"] = df[metric].div(df["nineties"]).where(df["nineties"] > 0)

    # Finishing relative to chance quality. Positive means the player scored
    # more than the chances warranted -- a real skill in small part, and noise
    # in large part, which is why it carries little weight in the rating.
    df["finishing_delta_per90"] = (
        (df["np_goals"] - df["np_xg"]).div(df["nineties"]).where(df["nineties"] > 0)
    )

    # FBref is fetched here rather than after the frame is assembled, because
    # club attribution has to be settled before anything is grouped by club.
    # Understat files a player who appeared for two clubs under whichever one
    # sorts first, and for Ligue 1 2026/27 it tags all 31 participants of PSG
    # 2-2 Rennes with both clubs -- which put fifteen Rennes players into PSG's
    # squad and so into PSG's team-relative shares. See
    # :mod:`footballml.players.clubs`.
    extra = None
    if with_fbref:
        from footballml.players.clubs import club_candidates, resolve_club_attribution
        from footballml.players.fbref import fetch_fbref_stats

        extra = fetch_fbref_stats(codes, seasons, use_cache=use_cache)
        df = resolve_club_attribution(df, extra, club_candidates(reader, understat_seasons))
    else:
        logger.info(
            "No FBref read, so a player-season listing several clubs keeps "
            "whichever club Understat named first."
        )

    df = _add_team_relative(df)

    keep = [
        "League",
        "Season",
        "player",
        "team",
        "position",
        "position_group",
        "season_position",
        "source",
        # Present only when a stand-in supplied them.
        "fbref_name",
        "fbref_team",
        "bzzoiro_name",
        "stand_in_xga",
        *[c for c in BZZOIRO_STATS.values() if c.startswith("bz_")],
        "nineties",
        *numeric,
        *[f"{m}_per90" for m in PER_90_METRICS],
        "finishing_delta_per90",
        *[f"{m}_share" for m in TEAM_RELATIVE_METRICS],
        *[f"{m}_padj" for m in DEFENSIVE_VOLUME_METRICS],
    ]
    # dict.fromkeys preserves order while dropping repeats: `numeric` already
    # contains minutes and matches, and a duplicated name makes df[col] return a
    # DataFrame rather than a Series, which fails much later and confusingly.
    unique = [c for c in dict.fromkeys(keep) if c in df.columns]
    out = df[unique].rename(columns={"player": "Player", "team": "Team"})

    if extra is not None:
        # FBref supplies the defensive and goalkeeping metrics Understat has
        # none of.
        out = _attach_fbref(out, extra)

    if with_fifa:
        # Optional: adds EA overalls for the blend and, more importantly, the
        # detailed positions no free performance source provides.
        from footballml.players.fifa import FifaDataMissingError, attach_fifa, load_fifa

        try:
            out = attach_fifa(out, load_fifa())
        except FifaDataMissingError as exc:
            logger.warning("%s", exc)

    # Quality per defensive action, not volume of them.
    #
    # FBref strips tackle *attempts* from the player rows, so a success rate is
    # not directly available -- but fouls are served, and a foul is what a
    # failed challenge usually looks like. These ask how often a challenge ends
    # with the ball rather than a free kick, which is the question a defender
    # who rarely needs to tackle should be judged on.
    with np.errstate(divide="ignore", invalid="ignore"):
        won = out.get("tackles_won_per90")
        ints = out.get("interceptions_per90")
        fouls = out.get("fouls_per90")
        if won is not None and fouls is not None:
            out["clean_challenge_rate"] = won.div((won + fouls).replace(0, np.nan))
        if won is not None and ints is not None and fouls is not None:
            out["ball_won_per_foul"] = (won + ints).div(fouls.replace(0, np.nan))

    # Possession adjustment runs last, once every defensive metric has arrived.
    # Placed before the FBref merges it silently produced nothing at all: the
    # clearances and blocks it needs did not exist yet, and neither did the
    # tackles and interceptions, so every `_padj` column the config referenced
    # was quietly absent.
    out = _add_possession_adjusted(out)
    out = add_team_defence(out)
    if stand_in is not None and "team_xga_per_match" in out.columns:
        # The history holds xG for this season only up to the outage, so a
        # club's expected goals against from August to October is not this
        # season's. The stand-in's own figure replaces it where there is one,
        # and nothing does otherwise -- each as the fallback was measured.
        supplied = out["stand_in_xga"] if "stand_in_xga" in out.columns else np.nan
        out["team_xga_per_match"] = out["team_xga_per_match"].mask(
            out["Season"] == stand_in, supplied
        )
    out = out.drop(
        columns=["stand_in_xga", "fbref_name", "fbref_team", "bzzoiro_name"], errors="ignore"
    )

    return out.sort_values(["Season", "League", "Player"]).reset_index(drop=True)


#: How a club's own defensive record reaches the players in front of the keeper.
#:
#: Negative weights elsewhere mean "lower is better", and these are written to
#: be used that way -- see the `GK` block in ``config/player_rating.yaml``, which
#: already rates a keeper on ``goals_against_per90: -2.0``.
TEAM_DEFENCE_COLUMNS = (
    "team_xga_per_match",
    "team_ga_per_match",
    "team_clean_sheet_pct",
)


def add_team_defence(players: pd.DataFrame, history: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach the club's own defensive record to each player-season.

    Measured across 859 team-seasons, the back line's `sub_defending` correlates
    **+0.10** with the goals its team conceded: not weak, *backwards*. Teams
    whose defenders rank higher on "defending" concede more. Every input to it
    reduces to tackles won, interceptions and fouls, which count how often a
    defender makes a defensive action -- and he makes more of them when his team
    defends worse. All the real signal in a defender's rating comes from EA's
    overall (-0.52) and from involvement (-0.50).

    So this supplies the thing the defending group never had: what actually
    happened at the other end. It is not a new idea in this codebase, it is an
    existing one never applied past the goalkeeper, who is already rated 97% on
    outcomes while the centre-backs ahead of him are rated 0% on them.

    The honest limitation is that it is a *club* number. Every centre-back at a
    club gets the same value, so it cannot separate Saliba from Gabriel; it can
    only stop Arsenal's back line scoring the same as Werder Bremen's. It also
    makes a player's rating depend on his teammates, which is a real change to
    what the number means.

    Inert until the rating config references these columns.

    Args:
        players: The player-season frame being built.
        history: ``team_match_history_all.csv``. Read from disk when omitted.

    Returns:
        ``players`` with :data:`TEAM_DEFENCE_COLUMNS` joined on league, season
        and team. Clubs with no history keep NaN, which `_weighted` treats as
        absent evidence rather than filling.
    """
    if history is None:
        from footballml.data import PROCESSED_DIR

        path = PROCESSED_DIR / "team_match_history_all.csv"
        if not path.exists():
            logger.warning(
                "No %s; team-defence columns will be absent. Run build_dataset first.",
                path.name,
            )
            return players
        history = pd.read_csv(path, low_memory=False)

    needed = {"League", "Season", "Team", "GoalsAgainst"}
    if not needed <= set(history.columns):
        logger.warning("Match history is missing %s", sorted(needed - set(history.columns)))
        return players

    frame = history.assign(Season=history["Season"].astype(str))
    grouped = frame.groupby(["League", "Season", "Team"], observed=True)
    # Club names have to be translated before anything is joined, exactly as
    # `add_team_strength` does. Player data carries Understat's spellings
    # ("Manchester City", "Atletico Madrid", "Paris Saint Germain") and the
    # match history carries football-data's ("Man City", "Ath Madrid",
    # "Paris SG"). Left untranslated the merge fails silently -- a left join
    # just leaves NaN -- and it fails hardest on the biggest clubs, which is
    # the worst possible place: 26.6% of defenders went unjoined, led by Milan,
    # Atletico, PSG, both Manchester clubs and Athletic.
    team = grouped.agg(
        team_ga_per_match=("GoalsAgainst", "mean"),
        matches=("GoalsAgainst", "size"),
    )
    # A clean sheet is the outcome a defence is actually trying to produce, and
    # it is not the same question as the mean: a side that keeps ten and then
    # loses 5-0 is not the side that concedes one every week.
    team["team_clean_sheet_pct"] = grouped["GoalsAgainst"].apply(lambda s: (s == 0).mean())
    if "xGAgainst" in frame.columns:
        # Understat starts at 1415, so earlier seasons get NaN here and lean on
        # the goals columns. `_weighted` renormalises over what is present.
        team["team_xga_per_match"] = grouped["xGAgainst"].mean()

    # Match on a temporary key rather than casting `Season` in place, for the
    # reason `add_team_strength` spells out: callers compare seasons
    # numerically -- `run_backtest` filters `s >= start_season` against an int
    # -- so quietly turning the column into strings breaks them a long way from
    # here, with an error that points nowhere near this function.
    team = team.reset_index().drop(columns=["matches"]).rename(columns={"Season": "_season_key"})
    from footballml.entities import load_aliases

    # Idempotent: a frame that already carries these is re-joined cleanly
    # rather than growing `_x`/`_y` pairs that every later lookup then misses.
    players = players.drop(columns=list(TEAM_DEFENCE_COLUMNS), errors="ignore")
    out = players.assign(
        _season_key=players["Season"].astype(str),
        _team_key=players["Team"].replace(load_aliases("understat")),
    ).merge(
        team.rename(columns={"Team": "_team_key"}),
        on=["League", "_season_key", "_team_key"],
        how="left",
        validate="many_to_one",
    )
    out = out.drop(columns=["_season_key", "_team_key"])
    present = [c for c in TEAM_DEFENCE_COLUMNS if c in out.columns]
    logger.info(
        "Team defence joined for %d of %d player-seasons",
        int(out[present[0]].notna().sum()) if present else 0,
        len(out),
    )
    return out
