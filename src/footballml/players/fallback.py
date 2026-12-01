"""Rate the season in progress from FBref while Understat cannot be reached.

Understat has been unreachable since 2 November 2026, and it is where the player
rows themselves come from. This builds those rows for **the season in progress
only** from FBref's ``standard`` table -- who played, where, for how long, with
what goals, assists and cards -- in the shape Understat's reader returns, so
everything downstream runs unchanged. Finished seasons still come from the stored
Understat payloads.

What FBref cannot supply is chance quality and creation: xG, xA, key passes,
xGChain, xGBuildup. The first three come from Bzzoiro when its token is set and
it answers (:func:`add_chance_data`, and `footballml.ingest.bzzoiro` for how it
was measured). The last two come from nowhere. Whatever is missing arrives
empty, and the rating engine already handles an empty metric -- it drops it,
renormalises what is left, and leans further on EA.

Each row says what built it in ``source``: ``"bzzoiro"`` for FBref plus
Bzzoiro's chance data, ``"fbref"`` for FBref alone.

FBref alone was measured before it was built, by blanking those columns for 2023/24 to 2025/26
and re-rating through production: correlation **0.88** with the real rating, an
average miss of **2.7** points on 0-99, 37 of the top 50 kept. EA's rating alone
manages 0.84 and 3.7; carrying last season's rating, 0.76 and 3.8. The cost is
at team level: overall strength stays within 1.2 points but predicts the next
season less well (attack against goals scored 0.73 -> 0.64). So these rows are
labelled, and they are replaced the first time Understat answers.

Two things that measurement did not cover, because past seasons cannot show
them: whether FBref's counts equal Understat's, and how well the two sources'
player names are matched (:func:`adopt_known_names`).
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from footballml.browser import headless
from footballml.entities.teams import load_aliases
from footballml.ingest import bzzoiro
from footballml.ingest.understat import UNDERSTAT_LEAGUES
from footballml.players.fbref import _flatten_columns, match_players
from footballml.players.fbref_pages import fbref_reader
from footballml.players.fifa import normalise_name

logger = logging.getLogger(__name__)

#: Where a player-season row came from.
SOURCE_UNDERSTAT = "understat"
SOURCE_FBREF = "fbref"
SOURCE_BZZOIRO = "bzzoiro"
#: Everything that is not Understat's own, and so is provisional.
STAND_IN_SOURCES = (SOURCE_FBREF, SOURCE_BZZOIRO)

#: Bzzoiro must have seen this share of a player's FBref minutes before its
#: rates are scaled up to them.
MIN_COVERAGE = 0.5

#: And it must match this share of the regulars, or the download is not what it
#: should be and FBref stands alone.
MIN_MATCHED_REGULARS = 0.8
REGULAR_MINUTES = 450

#: A big-five league has used over 400 players by November. Far fewer means the
#: table did not come through, and publishing it would quietly delete squads.
MIN_PLAYERS_PER_LEAGUE = 250

#: How far the two sources may differ on one player's season and it still be the
#: same record: ``(absolute, share)``, whichever is larger. On 2,146 players
#: known by an identical name, minutes agreed this closely for 98.4%, goals
#: exactly for 99.6%, assists within one for all, and shots this closely for 99.9%.
MINUTES_SLACK = (20.0, 0.03)
SHOTS_SLACK = (2.0, 0.2)

#: Minutes before a record is evidence of who someone is: beside a shared part of
#: the name, and with no name in common at all. See :func:`link_by_record`.
MIN_MINUTES_NAME_AND_RECORD = 180
MIN_MINUTES_RECORD_ALONE = 450

#: How alike two differently spelled first names must be to be one person's,
#: when they do not simply start the same way. See :func:`settle_names`.
FIRST_NAME_ALIKE = 0.6

#: Positions shown a duel score on a stand-in season. See :func:`duel_scores`.
DUEL_ROLES = ("FWD", "FB")

_POSITIONS = {"GK": "GK", "DF": "D", "MF": "M", "FW": "F"}

#: FBref ``standard`` column -> the name Understat's reader uses.
_COUNTS = {
    "MP": "matches",
    "Min": "minutes",
    "Gls": "goals",
    "G-PK": "np_goals",
    "Ast": "assists",
    "CrdY": "yellow_cards",
    "CrdR": "red_cards",
}

#: What only Understat knows. Present and empty, so nothing downstream has to
#: ask whether the column exists.
_UNAVAILABLE = ("xg", "np_xg", "xa", "key_passes", "xg_chain", "xg_buildup")


class FallbackUnavailableError(RuntimeError):
    """FBref could not supply a season complete enough to publish."""


def understat_position(value: object) -> str | None:
    """FBref's ``"DF,MF"`` as Understat would write it, ``"D M"``."""
    if not isinstance(value, str):
        return None
    found = [_POSITIONS[token] for token in re.split(r"[,/ ]+", value) if token in _POSITIONS]
    return " ".join(found) or None


def understat_club(fbref_name: str) -> str:
    """A club as Understat spells it, by way of the canonical name both alias to."""
    canonical = load_aliases("fbref").get(fbref_name, fbref_name)
    for understat, target in load_aliases("understat").items():
        if target == canonical:
            return understat
    return canonical


def season_rows(
    standard: pd.DataFrame, season: str, shooting: pd.DataFrame | None = None
) -> pd.DataFrame:
    """FBref's tables as the rows Understat's reader would have returned.

    Args:
        standard: ``read_player_season_stats("standard")``, index reset and
            columns flattened.
        season: The season label the rows belong to.
        shooting: The same for ``"shooting"``, if it could be read. Without it
            shots are left empty, which the measurement above showed costs
            little (0.87 against 0.88).

    Raises:
        FallbackUnavailableError: A needed column is missing.
    """
    needed = {"league", "team", "player", "pos", *_COUNTS}
    missing = sorted(needed - set(standard.columns))
    if missing:
        raise FallbackUnavailableError(
            f"FBref's standard table lacks {missing}; it has {sorted(standard.columns)}"
        )

    rows = pd.DataFrame(
        {
            "league": standard["league"].astype(str),
            "season": season,
            "team": standard["team"].astype(str),
            "player": standard["player"].astype(str),
            "position": standard["pos"].map(understat_position),
        }
    )
    for source, name in _COUNTS.items():
        text = standard[source].astype(str).str.replace(",", "", regex=False)
        rows[name] = pd.to_numeric(text, errors="coerce")

    rows["shots"] = float("nan")
    if shooting is not None and "Sh" in shooting.columns:
        key = ["league", "team", "player"]
        shots = shooting[[*key, "Sh"]].drop_duplicates(key)
        merged = rows[key].merge(shots, on=key, how="left")
        rows["shots"] = pd.to_numeric(merged["Sh"], errors="coerce").to_numpy()

    for name in _UNAVAILABLE:
        rows[name] = float("nan")
    rows["player_id"] = float("nan")
    # Kept through any renaming: FBref's other tables file the player under it.
    rows["fbref_name"] = rows["player"]

    rows = rows[rows["minutes"].fillna(0) > 0].reset_index(drop=True)
    # Kept beside ours for the same join: "Dep. A Coruña" is not our spelling.
    rows["fbref_team"] = rows["team"]
    rows["team"] = rows["team"].map({t: understat_club(t) for t in rows["team"].unique()})
    return rows


def adopt_known_names(rows: pd.DataFrame, known: pd.DataFrame) -> pd.DataFrame:
    """Rename FBref players to the spelling Understat has used for them.

    A player's role, career position and EA match are all found by name across
    seasons, so a second spelling would make him a second player. Matching uses
    the same passes that already join FBref's defensive tables to Understat's
    rows: within the club first, then within the league for those who moved.

    The same name at the same club is settled first. Looser passes run only on
    what is left, so a namesake elsewhere in the league cannot contest it: the
    first version dropped any name two known players claimed, and "Eric
    Garcia", spelled that way for three seasons at Barcelona, came out as a new
    player.

    Args:
        rows: Output of :func:`season_rows`.
        known: Understat rows for finished seasons and the last published file
            (``league``, ``season``, ``team``, ``player``). A newer season's
            spelling wins.

    Returns:
        ``rows``, renamed where one known player and one FBref player pair up.
        Anyone unmatched keeps FBref's spelling.
    """
    key = ["league", "team", "_norm"]
    latest = (
        known.sort_values("season", ascending=False, kind="stable")
        .assign(_norm=lambda frame: frame["player"].map(normalise_name))
        .drop_duplicates(key)[[*key, "player"]]
        .reset_index(drop=True)
    )
    mine = rows[["league", "team", "player"]].assign(_norm=rows["player"].map(normalise_name))

    exact = mine.merge(latest.rename(columns={"player": "known"}), on=key, how="inner")
    names = {
        (league, fbref): understat
        for league, fbref, understat in zip(
            exact["league"], exact["player"], exact["known"], strict=True
        )
    }

    # Everyone else: the same loose passes that join FBref's defensive tables,
    # over known players and FBref players nobody has claimed yet.
    used = {(league, normalise_name(name)) for (league, _), name in names.items()}
    spare = latest[
        [(lg, n) not in used for lg, n in zip(latest["league"], latest["_norm"], strict=True)]
    ]
    spare = (
        spare.drop_duplicates(["league", "_norm"])[["league", "team", "player"]]
        .rename(columns={"player": "Player"})
        .reset_index(drop=True)
    )
    unnamed = mine[
        [(lg, p) not in names for lg, p in zip(mine["league"], mine["player"], strict=True)]
    ]
    if not spare.empty and not unnamed.empty:
        candidates = unnamed[["league", "team", "player"]].rename(columns={"player": "Player"})
        candidates = candidates.assign(fbref_name=candidates["Player"])
        paired = match_players(spare, candidates, on=["league", "team"], fallback_on=["league"])
        paired = paired.dropna(subset=["fbref_name"])
        # Two known players claiming one FBref name is no match at all.
        paired = paired.drop_duplicates(["league", "fbref_name"], keep=False)
        names.update(
            {
                (league, fbref): understat
                for league, fbref, understat in zip(
                    paired["league"], paired["fbref_name"], paired["Player"], strict=True
                )
            }
        )

    renamed = rows.copy()
    renamed["player"] = [
        names.get((league, player), player)
        for league, player in zip(rows["league"], rows["player"], strict=True)
    ]
    # Never at the price of two rows for one player at one club.
    clash = renamed.duplicated(["league", "team", "player"], keep=False)
    renamed.loc[clash, "player"] = rows.loc[clash, "player"]
    logger.info(
        "Known spellings adopted for %d of %d FBref players",
        sum((lg, p) in names for lg, p in zip(rows["league"], rows["player"], strict=True)),
        len(rows),
    )
    return renamed


def _plausible_rename(old: str, new: str) -> bool:
    """Whether ``new`` reads as a spelling of ``old``.

    The loose matching passes join an initial and a surname, which is right for
    "Mathew Ryan" and "Mat Ryan" and wrong for "Hugo Pérez" and "Hernán Pérez".
    """
    mine, theirs = normalise_name(old).split(), normalise_name(new).split()
    if not mine or not theirs:
        return False
    if set(mine) <= set(theirs) or set(theirs) <= set(mine):
        return True
    first, other = mine[0], theirs[0]
    return first[:2] == other[:2] or (
        SequenceMatcher(None, first, other).ratio() >= FIRST_NAME_ALIKE
    )


def settle_names(rows: pd.DataFrame, understat: pd.DataFrame) -> pd.DataFrame:
    """Check each stand-in row's name against what Understat itself has written.

    ``understat`` holds only Understat's own rows -- finished seasons and the
    stored copy of the one in progress -- and never the published file, which
    echoes whatever an earlier stand-in chose, mistakes included. Where Understat
    used the shown name at this club, it stands. Otherwise:

    - A rename to an unlike first name is undone. A 19-year-old "Hugo Pérez" at
      Racing had been published as "Hernán Pérez", a name from other clubs.
    - If Understat did use the name Bzzoiro gives, that spelling is taken:
      "Isaac Palazón Camacho" is "Isi Palazón", which reconnects the
      earlier seasons.

    Never at the price of two rows for one player at one club.

    Args:
        rows: ``league``, ``team``, ``player``, ``fbref_name`` and, where
            linked, ``bzzoiro_name``.
        understat: ``league``, ``season``, ``team``, ``player``. A ``team`` may
            name two clubs, comma separated.
    """
    latest = understat.sort_values("season", kind="stable")
    spelled = {
        (league, club, normalise_name(player)): player
        for league, team, player in zip(
            latest["league"], latest["team"], latest["player"], strict=True
        )
        for club in str(team).split(",")
    }
    names = []
    for row in rows.to_dict("records"):
        name = row["player"]
        club = (row["league"], row["team"])
        if (*club, normalise_name(name)) not in spelled:
            if not _plausible_rename(row["fbref_name"], name):
                name = row["fbref_name"]
            other = row.get("bzzoiro_name")
            if isinstance(other, str):
                name = spelled.get((*club, normalise_name(other)), name)
        names.append(name)
    settled = rows.assign(player=names)
    clash = settled.duplicated(["league", "team", "player"], keep=False)
    settled.loc[clash, "player"] = rows.loc[clash, "player"]
    changed = settled["player"] != rows["player"]
    logger.info("Names settled against Understat's own: %d changed", int(changed.sum()))
    return settled


def published_names(path: Path, season: str) -> pd.DataFrame:
    """The spellings the last published file used for the season in progress.

    A player new this season is in no finished season, so Understat's spelling of
    him survives only in what was built before the outage. Without it a first
    rehearsal lost track of 41 players over little more than an accent. Rows an
    earlier fallback wrote count too: their names were adopted from these, and
    dropping them would change a spelling between one run and the next.

    Returns an empty frame when there is no published file.
    """
    columns = ["league", "season", "team", "player"]
    if not path.exists():
        return pd.DataFrame(columns=columns)
    published = pd.read_csv(path, usecols=["League", "Season", "Team", "Player"])
    published = published[published["Season"].astype(str) == season]
    return pd.DataFrame(
        {
            "league": published["League"].map(UNDERSTAT_LEAGUES),
            "season": season,
            "team": published["Team"],
            "player": published["Player"],
        }
    )[columns]


def keep_published_history(rated: pd.DataFrame, published: Path) -> pd.DataFrame:
    """Finished seasons exactly as last published; only the stand-in season is new.

    Re-rating finished seasons beside a stand-in season moves them: a player's
    role is settled across his whole career, so rows from a different source get
    a vote. The first rehearsal shifted 14 finished ratings and 12 team
    strengths, and finished-season strength is a **model input**. A provisional
    source must not change one, so those rows are carried forward -- the same
    choice `build_dataset` makes with published xG when Understat is away.

    Returns ``rated`` unchanged when nothing in it came from FBref.
    """
    stand_in = set(rated.loc[rated["source"].isin(STAND_IN_SOURCES), "Season"].astype(str))
    if not stand_in or not published.exists():
        return rated
    previous = pd.read_csv(published, low_memory=False)
    previous["Season"] = previous["Season"].astype(str)
    history = previous[~previous["Season"].isin(stand_in)]
    # A season the published file never held has to come from this build.
    fresh = stand_in | (set(rated["Season"].astype(str)) - set(history["Season"]))
    combined = pd.concat(
        [history, rated[rated["Season"].astype(str).isin(fresh)]], ignore_index=True
    )
    combined["source"] = combined["source"].fillna(SOURCE_UNDERSTAT)
    logger.info(
        "Carried %d finished-season rows forward from %s; rebuilt %s",
        len(history),
        published.name,
        ", ".join(sorted(fresh)),
    )
    return combined.sort_values(["Season", "League", "Player"]).reset_index(drop=True)


def _name_parts(name: str) -> set[str]:
    return {word for word in normalise_name(name).split() if len(word) >= 3}


def link_by_record(rows: pd.DataFrame, lines: pd.DataFrame) -> dict:
    """Pair players no name could, by what both sources counted.

    FBref's "Mbwana Samatta" is Bzzoiro's "Ally Samatta", and its "José Luis
    García Vayá" is "Pepelu". Left unlinked a player gets no chance data at all,
    so on 2026-11-30 all 17 rated players without it were in Bzzoiro after all.

    Both passes ask for the same club and goals, close minutes and shots,
    assists within one, and a single candidate in each direction. The first also
    wants part of a name in common. The second takes no name, so it wants equal
    assists, known shots and more minutes.

    Measured by hiding known players' own lines: searching a whole squad, the
    first pass then picked someone else 0.12% of the time and the second 4.9%.
    Searching only the lines no name had claimed, which is all it is given in
    production, neither did so once.

    Args:
        rows: Unlinked FBref rows: ``league``, ``team``, ``player``,
            ``minutes``, ``goals``, ``assists``, ``shots``.
        lines: Unclaimed Bzzoiro lines: ``league``, ``team``, ``Player``,
            ``minutes``, ``goals``, ``assists``, ``shots``.

    Returns:
        ``{row index: line index}``.
    """
    links: dict = {}
    for named in (True, False):
        floor = MIN_MINUTES_NAME_AND_RECORD if named else MIN_MINUTES_RECORD_ALONE
        free = lines.drop(index=list(links.values()))
        pairs: list[tuple] = []
        for index, row in rows.drop(index=list(links)).iterrows():
            shots_known = pd.notna(row["shots"])
            if row["minutes"] < floor or not (named or shots_known):
                continue
            fits = (
                (free["league"] == row["league"])
                & (free["team"] == row["team"])
                & (free["goals"] == row["goals"])
                & ((free["assists"] - row["assists"]).abs() <= (1 if named else 0))
                & (
                    (free["minutes"] - row["minutes"]).abs()
                    <= max(MINUTES_SLACK[0], MINUTES_SLACK[1] * row["minutes"])
                )
            )
            if shots_known:
                slack = max(SHOTS_SLACK[0], SHOTS_SLACK[1] * row["shots"])
                fits &= (free["shots"] - row["shots"]).abs() <= slack
            found = free[fits]
            if named:
                parts = _name_parts(row["player"])
                found = found[[bool(parts & _name_parts(n)) for n in found["Player"]]]
            pairs.extend((index, line) for line in found.index)
        wanted = Counter(index for index, _ in pairs)
        claimed = Counter(line for _, line in pairs)
        links.update(
            {index: line for index, line in pairs if wanted[index] == 1 and claimed[line] == 1}
        )
    return links


def add_chance_data(rows: pd.DataFrame, totals: bzzoiro.SeasonTotals) -> pd.DataFrame:
    """FBref's rows with Bzzoiro's xG, expected assists and key passes on them.

    Bzzoiro's figures are taken as **rates**, scaled to the minutes FBref counts.
    The two sources need not be up to the same round, and a total from nine
    matches divided by the minutes of twelve would mark every player down.

    Non-penalty xG is not served, so each penalty a player took is subtracted
    at :data:`footballml.ingest.bzzoiro.PENALTY_XG`: those scored from FBref's
    goals, those missed from Bzzoiro.

    Its defensive counts are carried through under ``bz_`` names, and each
    club's opponents' xG per match as ``stand_in_xga``.

    Raises:
        footballml.ingest.bzzoiro.BzzoiroUnavailableError: Too few regulars
            matched for the figures to be trusted.
    """
    stats = list(bzzoiro.STATS.values())
    theirs = totals.players.assign(
        league=totals.players["League"].map(UNDERSTAT_LEAGUES),
        _norm=totals.players["Player"].map(normalise_name),
    )
    mine = rows[["league", "team", "player"]].assign(_norm=rows["player"].map(normalise_name))

    # Their clubs under our names, decided by whose players they share.
    shared = theirs.merge(mine[["league", "team", "_norm"]], on=["league", "_norm"])
    clubs = (
        shared.groupby(["league", "team_id", "team"])
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False, kind="stable")
        .drop_duplicates(["league", "team_id"])[["league", "team_id", "team"]]
    )
    theirs = theirs.merge(clubs, on=["league", "team_id"])
    once = (
        theirs.sort_values("minutes", ascending=False, kind="stable")
        .drop_duplicates(["league", "team", "_norm"])
        .reset_index(drop=True)
    )
    right = once[["league", "team", "Player", *stats]].rename(columns={c: f"_b_{c}" for c in stats})
    right["_b_line"] = once.index
    left = (
        rows[["league", "team", "player"]]
        .rename(columns={"player": "Player"})
        .reset_index(drop=True)
        .rename_axis("_row")
        .reset_index()
    )
    joined = match_players(left, right, on=["league", "team"], fallback_on=["league"])
    joined = joined.drop_duplicates("_row").set_index("_row").sort_index()
    joined.index = rows.index

    # Whoever no name reached, against the lines no name claimed.
    unclaimed = once[~once.index.isin(joined["_b_line"].dropna())]
    links = link_by_record(rows[joined["_b_line"].isna()], unclaimed)
    for index, line in links.items():
        for name in stats:
            joined.loc[index, f"_b_{name}"] = once.loc[line, name]
        logger.info(
            "Linked by record: %s (%s) is Bzzoiro's %s",
            rows.loc[index, "player"],
            rows.loc[index, "team"],
            once.loc[line, "Player"],
        )

    seen = joined["_b_minutes"].astype(float)
    covered = (seen > 0) & (seen >= MIN_COVERAGE * rows["minutes"])
    regular = rows["minutes"] >= REGULAR_MINUTES
    if regular.any() and covered[regular].mean() < MIN_MATCHED_REGULARS:
        raise bzzoiro.BzzoiroUnavailableError(
            f"only {covered[regular].mean():.0%} of regulars matched with enough minutes"
        )

    scale = rows["minutes"] / seen.where(covered)
    out = rows.copy()
    # What Bzzoiro calls each linked player: another name EA may know them by.
    lines = joined["_b_line"].copy()
    for index, line in links.items():
        lines.loc[index] = line
    out["bzzoiro_name"] = [
        once.at[int(line), "Player"] if pd.notna(line) else np.nan for line in lines
    ]
    for name in ("key_passes", "xg", "xa"):
        out[name] = joined[f"_b_{name}"].astype(float) * scale
    out["shots"] = out["shots"].fillna(joined["_b_shots"].astype(float) * scale)
    missed = joined["_b_pen_missed"].astype(float) * scale
    penalties = (out["goals"] - out["np_goals"]).clip(lower=0) + missed
    out["np_xg"] = (out["xg"] - bzzoiro.PENALTY_XG * penalties).clip(lower=0)
    for name in stats:
        if name.startswith("bz_"):
            out[name] = joined[f"_b_{name}"].astype(float) * scale

    against = totals.teams.assign(league=totals.teams["League"].map(UNDERSTAT_LEAGUES)).merge(
        clubs, on=["league", "team_id"]
    )
    lookup = against.set_index(["league", "team"])["xg_against"]
    out["stand_in_xga"] = lookup.reindex(
        pd.MultiIndex.from_frame(out[["league", "team"]])
    ).to_numpy()
    out["source"] = np.where(covered, SOURCE_BZZOIRO, SOURCE_FBREF)
    logger.info(
        "Bzzoiro chance data on %d of %d players (%.0f%% of regulars)",
        int(covered.sum()),
        len(out),
        100 * covered[regular].mean() if regular.any() else 0,
    )
    return out


def duel_scores(players: pd.DataFrame) -> pd.Series:
    """Share of duels won, ranked among rated players of one position and season.

    **For display only.** A stand-in season has no build-up, which leaves
    forwards and full backs with no fourth attribute to show. This fills that
    column. It is worked out from the published file, after the ratings, so no
    rating can depend on it, and the page marks it as outside OVR.

    Chosen on 2026-11-30 over aerials (too few attackers have enough of them),
    crossing (0.80 with a full back's creation) and recoveries (a count, so
    partly the team's defending). For the same player in the same position it
    held from 2024/25 to 2025/26 at 0.50 for forwards and 0.42 for full backs.

    Returns:
        0-99 on ``players``' index. Empty for other positions, unrated players
        and anyone Bzzoiro did not cover.
    """
    scores = pd.Series(np.nan, index=players.index)
    needed = {"Season", "role", "rated", "bz_duels_won", "bz_duels_lost"}
    if not needed <= set(players.columns):
        return scores
    won = pd.to_numeric(players["bz_duels_won"], errors="coerce")
    contested = won + pd.to_numeric(players["bz_duels_lost"], errors="coerce")
    share = won / contested.where(contested > 0)
    pool = players["rated"].astype(bool) & players["role"].isin(DUEL_ROLES) & share.notna()
    ranked = share[pool].groupby([players.loc[pool, "Season"], players.loc[pool, "role"]])
    scores.loc[pool] = (ranked.rank(pct=True) * 99).round()
    return scores


def with_bzzoiro(rows: pd.DataFrame, season: str, codes: list[str]) -> pd.DataFrame:
    """``rows`` with Bzzoiro's chance data, or unchanged if it cannot be had.

    Never fatal: this is the better of two stand-ins, and the other one is
    already in hand.
    """
    try:
        client = bzzoiro.Client(bzzoiro.saved_token())
        return add_chance_data(rows, bzzoiro.season_totals(client, season, codes))
    except Exception as exc:  # noqa: BLE001 - any failure leaves FBref's rows standing
        logger.warning(
            "No Bzzoiro chance data (%s: %s); rating %s from FBref alone, without xG",
            type(exc).__name__,
            exc,
            season,
        )
        return rows


def _read(reader, stat_type: str) -> pd.DataFrame:
    frame = reader.read_player_season_stats(stat_type).reset_index()
    frame.columns = _flatten_columns(frame.columns)
    return frame


def current_season_from_fbref(
    codes: list[str],
    season: str,
    known: pd.DataFrame,
    understat: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The season in progress, from FBref, in Understat's shape.

    Args:
        codes: Division codes.
        season: The season in progress.
        known: Spellings to adopt; see :func:`adopt_known_names`.
        understat: Understat's own rows, to check the adopted names against;
            see :func:`settle_names`.

    Raises:
        FallbackUnavailableError: The table could not be read, or came back with
            too few players in some league to be the real thing. The caller then
            publishes nothing, and the previous file stands.
    """
    names = [UNDERSTAT_LEAGUES[c] for c in codes]
    reader = fbref_reader(names, season, season, headless=headless())
    try:
        standard = _read(reader, "standard")
    except Exception as exc:  # noqa: BLE001 - scraper failures come in many types
        raise FallbackUnavailableError(f"FBref's standard table could not be read ({exc})") from exc
    try:
        shooting: pd.DataFrame | None = _read(reader, "shooting")
    except Exception as exc:  # noqa: BLE001 - shots are wanted, not required
        logger.warning("No FBref shooting table (%s); shots left empty", exc)
        shooting = None

    rows = season_rows(standard, season, shooting).assign(source=SOURCE_FBREF)
    counts = rows.groupby("league").size().reindex(names, fill_value=0)
    short = counts[counts < MIN_PLAYERS_PER_LEAGUE]
    if not short.empty:
        raise FallbackUnavailableError(
            f"FBref returned too few players to publish: {short.to_dict()} "
            f"(need {MIN_PLAYERS_PER_LEAGUE} per league)"
        )
    built = with_bzzoiro(adopt_known_names(rows, known), season, codes)
    return built if understat is None else settle_names(built, understat)
