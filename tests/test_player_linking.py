"""A player two sources name differently must still be one player.

On 2026-11-30 the stand-in season showed blank attributes for 18 players. Bzzoiro
had 17 of them under another name, and the eighteenth lost every defending figure
by being renamed before FBref's defensive table was joined on. These pin both
fixes -- and, more than that, who must *not* be linked: a wrong link publishes
one player's numbers under another's name, which is worse than a blank.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footballml.ingest import bzzoiro as bz
from footballml.players import fallback as fb
from footballml.players import fifa, ingest

LEAGUE = "FRA-Ligue 1"


def ours(*players: tuple[str, int, int, int, float]) -> pd.DataFrame:
    """Unlinked FBref rows: ``(name, minutes, goals, assists, shots)``."""
    frame = pd.DataFrame(players, columns=["player", "minutes", "goals", "assists", "shots"])
    return frame.assign(league=LEAGUE, team="Le Havre")


def theirs(*players: tuple[str, int, int, int, int]) -> pd.DataFrame:
    """Unclaimed Bzzoiro lines, in the same order of columns."""
    frame = pd.DataFrame(players, columns=["Player", "minutes", "goals", "assists", "shots"])
    return frame.assign(league=LEAGUE, team="Le Havre")


@pytest.mark.parametrize(
    ("mine", "other"),
    [
        (("Mbwana Samatta", 790, 2, 0, 20), ("Ally Samatta", 799, 2, 0, 21)),
        (("José Luis García Vayá", 1195, 1, 0, 11), ("Pepelu", 1214, 1, 0, 11)),
        (("Late Arrival", 200, 0, 0, 2), ("Another Arrival", 205, 0, 1, 2)),
        (("Mbwana Samatta", 790, 2, 0, np.nan), ("Ally Samatta", 799, 2, 0, 21)),
    ],
    ids=["shared surname", "nickname", "from 180 minutes with a name", "shots unknown"],
)
def test_the_same_record_under_another_name_is_linked(mine, other) -> None:
    assert fb.link_by_record(ours(mine), theirs(other)) == {0: 0}


@pytest.mark.parametrize(
    ("mine", "other"),
    [
        (("Mbwana Samatta", 790, 2, 0, 20), ("Ally Samatta", 799, 3, 0, 20)),
        (("Mbwana Samatta", 790, 2, 0, 20), ("Ally Samatta", 900, 2, 0, 20)),
        (("Mbwana Samatta", 790, 2, 0, 20), ("Ally Samatta", 799, 2, 2, 20)),
        (("Mbwana Samatta", 790, 2, 0, 20), ("Ally Samatta", 799, 2, 0, 40)),
        (("Mbwana Samatta", 170, 0, 0, 2), ("Ally Samatta", 172, 0, 0, 2)),
        (("Junior Winger", 400, 0, 0, 5), ("Nickname", 401, 0, 0, 5)),
        (("Junior Winger", 900, 0, 1, 9), ("Nickname", 901, 0, 0, 9)),
        (("Junior Winger", 900, 0, 0, np.nan), ("Nickname", 901, 0, 0, 9)),
    ],
    ids=[
        "other goals",
        "other minutes",
        "assists two apart",
        "other shots",
        "too few minutes",
        "too few minutes without a name",
        "assists apart without a name",
        "no shots and no name",
    ],
)
def test_a_record_that_does_not_fit_is_left_blank(mine, other) -> None:
    assert fb.link_by_record(ours(mine), theirs(other)) == {}


def test_two_possible_lines_is_no_link() -> None:
    lines = theirs(("Ali Samatta", 799, 2, 0, 20), ("Omar Samatta", 785, 2, 0, 19))

    assert fb.link_by_record(ours(("Mbwana Samatta", 790, 2, 0, 20)), lines) == {}


def test_two_players_wanting_one_line_is_no_link() -> None:
    rows = ours(("Junior Winger", 900, 0, 0, 9), ("Other Winger", 905, 0, 0, 9))

    assert fb.link_by_record(rows, theirs(("Winger", 902, 0, 0, 9))) == {}


def test_another_clubs_player_is_never_taken() -> None:
    lines = theirs(("Ally Samatta", 799, 2, 0, 20)).assign(team="Lens")

    assert fb.link_by_record(ours(("Mbwana Samatta", 790, 2, 0, 20)), lines) == {}


def test_a_line_a_name_already_claimed_is_not_offered_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The unmatched player's record fits a team-mate exactly; the team-mate's
    name has already claimed that line."""
    rows = pd.DataFrame(
        {
            "league": LEAGUE,
            "team": "Le Havre",
            "player": ["Known Winger", "Unknown Winger"],
            "minutes": [900, 900],
            "goals": [2, 2],
            "np_goals": [2, 2],
            "assists": [1, 1],
            "shots": [10.0, 10.0],
        }
    ).assign(key_passes=np.nan, xg=np.nan, np_xg=np.nan, xa=np.nan, source=fb.SOURCE_FBREF)
    line = dict.fromkeys(bz.STATS.values(), 0.0)
    line.update(League="F1", team_id=1, club="Le Havre", Player="Known Winger")
    line.update(minutes=900, goals=2, assists=1, shots=10, xg=1.5)
    teams = pd.DataFrame({"League": ["F1"], "team_id": [1], "xg_against": [1.0]})
    # One regular of two is unmatched, so lower the bar the whole download is held to.
    monkeypatch.setattr(fb, "MIN_MATCHED_REGULARS", 0.5)

    source = bz.SeasonTotals(pd.DataFrame([line]), teams, 1, 1)
    out = fb.add_chance_data(rows, source).set_index("player")

    assert out.loc["Known Winger", "xg"] == 1.5
    assert np.isnan(out.loc["Unknown Winger", "xg"])
    assert out.loc["Unknown Winger", "source"] == fb.SOURCE_FBREF


def test_a_record_link_brings_the_chance_figures_across() -> None:
    rows = ours(("Mbwana Samatta", 790, 2, 0, 20)).assign(
        np_goals=2, key_passes=np.nan, xg=np.nan, np_xg=np.nan, xa=np.nan, source=fb.SOURCE_FBREF
    )
    # A team-mate matched by name, which is how Bzzoiro's club is recognised.
    mate = rows.assign(player="Plain Mate", minutes=900, goals=0, np_goals=0, shots=1.0)
    rows = pd.concat([rows, mate], ignore_index=True)
    lines = []
    for name, minutes, goals, shots, xg in (
        ("Ally Samatta", 790, 2, 20, 2.4),
        ("Plain Mate", 900, 0, 1, 0.1),
    ):
        line = dict.fromkeys(bz.STATS.values(), 0.0)
        line.update(League="F1", team_id=1, club="Le Havre AC", Player=name)
        line.update(minutes=minutes, goals=goals, shots=shots, xg=xg)
        lines.append(line)
    teams = pd.DataFrame({"League": ["F1"], "team_id": [1], "xg_against": [1.0]})

    out = fb.add_chance_data(rows, bz.SeasonTotals(pd.DataFrame(lines), teams, 1, 1))

    samatta = out.set_index("player").loc["Mbwana Samatta"]
    assert samatta["xg"] == pytest.approx(2.4)
    assert samatta["source"] == fb.SOURCE_BZZOIRO


# --- defending joins under FBref's own name -------------------------------------


def _published(*players: tuple[str, object]) -> pd.DataFrame:
    """Rows as the ingest holds them: ``(published name, FBref name)``."""
    frame = pd.DataFrame(players, columns=["Player", "fbref_name"])
    return frame.assign(League="SP1", Season="2627", Team="Deportivo La Coruna")


def _defending(*players: tuple[str, int]) -> pd.DataFrame:
    frame = pd.DataFrame(players, columns=["Player", "interceptions"])
    return frame.assign(League="SP1", Season="2627", Team="Deportivo La Coruna")


def test_a_renamed_player_keeps_the_defending_filed_under_fbrefs_name() -> None:
    out = ingest._attach_fbref(
        _published(("Giménez", "José María Giménez")),
        _defending(("José María Giménez", 11), ("Carlos Giménez", 3)),
    )

    assert list(out["Player"]) == ["Giménez"], "the published spelling changed"
    assert list(out["interceptions"]) == [11]
    assert list(out["fbref_name"]) == ["José María Giménez"], "EA matching needs it next"


def test_a_row_without_an_fbref_name_joins_as_it_always_did() -> None:
    out = ingest._attach_fbref(
        _published(("Ximo Navarro", np.nan)), _defending(("Ximo Navarro", 10))
    )

    assert list(out["interceptions"]) == [10]


def test_two_spells_in_one_league_keep_their_own_figures() -> None:
    """Published as one spelling at two clubs, one of which FBref spells otherwise."""
    players = _published(
        ("Giménez", "José María Giménez"), ("Giménez", "José María Giménez")
    ).assign(
        Team=["Atletico Madrid", "Deportivo La Coruna"],
        fbref_team=["Atlético Madrid", "Dep. A Coruña"],
    )
    theirs = _defending(("José María Giménez", 0), ("José María Giménez", 11)).assign(
        Team=["Atlético Madrid", "Dep. A Coruña"]
    )

    out = ingest._attach_fbref(players, theirs)

    assert list(out["interceptions"]) == [0, 11]
    assert list(out["Team"]) == ["Atletico Madrid", "Deportivo La Coruna"]
    assert list(out["Player"]) == ["Giménez", "Giménez"]


def test_the_fbref_name_survives_renaming() -> None:
    rows = fb.season_rows(
        pd.DataFrame(
            {
                "league": [LEAGUE],
                "team": ["Le Havre"],
                "player": ["José María Giménez"],
                "pos": ["DF"],
                "MP": [10],
                "Min": [900],
                "Gls": [0],
                "G-PK": [0],
                "Ast": [0],
                "CrdY": [0],
                "CrdR": [0],
            }
        ),
        "2627",
    )
    known = pd.DataFrame(
        {"league": [LEAGUE], "season": ["2526"], "team": ["Le Havre"], "player": ["Giménez"]}
    )

    renamed = fb.adopt_known_names(rows, known)

    assert list(renamed["player"]) == ["Giménez"]
    assert list(renamed["fbref_name"]) == ["José María Giménez"]
    assert list(renamed["fbref_team"]) == ["Le Havre"]


# --- the EA entry under another name ---------------------------------------------

EA_COLUMNS = ["fifa_name", "fifa_alt_name", "fifa_club", "fifa_overall", "role"]


def edition(*entries: tuple[str, str, int, str]) -> pd.DataFrame:
    """EA entries as ``(name, club, overall, role)``."""
    frame = pd.DataFrame(entries, columns=["fifa_name", "fifa_club", "fifa_overall", "role"])
    return frame.assign(fifa_alt_name=np.nan)


def squad(*players: tuple[str, object, str]) -> pd.DataFrame:
    """Unmatched players as ``(published name, Bzzoiro name, position group)``, beside
    three team-mates already matched, which is how Valencia's EA name is learnt."""
    mates = [(f"Mate {i}", np.nan, "M") for i in range(3)]
    frame = pd.DataFrame([*mates, *players], columns=["Player", "bzzoiro_name", "position_group"])
    frame = frame.assign(Team="Valencia", fbref_name=frame["Player"])
    for column in EA_COLUMNS:
        frame[column] = pd.Series([np.nan] * len(frame), dtype=object)
    for i in range(3):
        frame.loc[i, EA_COLUMNS] = [f"Mate {i}", np.nan, "Valencia CF", 70, "MID"]
    return frame


def match(players: pd.DataFrame, entries: pd.DataFrame) -> pd.Series:
    out = fifa._match_by_alias(players, entries, EA_COLUMNS, "2627")
    return out["fifa_overall"].iloc[3:]


def test_a_nickname_is_found_at_the_players_club() -> None:
    players = squad(("José Luis García Vayá", "Pepelu", "M"))

    assert list(match(players, edition(("Pepelu", "Valencia CF", 76, "DM")))) == [76]


def test_a_full_name_is_found_at_a_previous_club() -> None:
    players = squad(("Giménez", np.nan, "D")).assign(
        fbref_name=["Mate 0", "Mate 1", "Mate 2", "José María Giménez"]
    )
    entries = edition(("José María Giménez", "Atlético de Madrid", 82, "CB"))

    assert list(match(players, entries)) == [82]


@pytest.mark.parametrize(
    ("player", "entries"),
    [
        (("Joaquín Martínez", "Oso", "D"), [("Oso", "Sevilla FC", 73, "FB")]),
        (
            ("Someone Else", "Ali Kone", "M"),
            [("Ali Kone", "Lens", 70, "MID"), ("Ali Kone", "Metz", 60, "MID")],
        ),
        (("Someone Else", "Pepelu", "GK"), [("Pepelu", "Valencia CF", 76, "CB")]),
        (("Someone Else", "Pepe", "M"), [("Pepelu", "Valencia CF", 76, "DM")]),
        (("Someone Else", np.nan, "M"), [("Pepelu", "Valencia CF", 76, "DM")]),
    ],
    ids=[
        "one word at another club",
        "two entries with the name",
        "an impossible position",
        "only part of the name",
        "no other name",
    ],
)
def test_a_doubtful_entry_is_not_taken(player, entries) -> None:
    assert match(squad(player), edition(*entries)).isna().all()


def test_another_players_entry_is_not_taken() -> None:
    players = squad(("Someone Else", "Mate 0", "M"))

    assert match(players, edition(("Mate 0", "Valencia CF", 70, "MID"))).isna().all()


def test_two_players_wanting_one_entry_both_go_without() -> None:
    players = squad(("First Player", "Pepelu", "M"), ("Second Player", "Pepelu", "M"))

    assert match(players, edition(("Pepelu", "Valencia CF", 76, "DM"))).isna().all()


# --- the name a stand-in row is published under -----------------------------------


def _own(*players: tuple[str, str, str]) -> pd.DataFrame:
    """Understat's own rows as ``(season, team, player)``."""
    frame = pd.DataFrame(players, columns=["season", "team", "player"])
    return frame.assign(league=LEAGUE)


def _shown(
    fbref_name: str, player: str, bzzoiro_name: object, team: str = "Racing"
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "league": [LEAGUE],
            "team": [team],
            "player": [player],
            "fbref_name": [fbref_name],
            "bzzoiro_name": [bzzoiro_name],
        }
    )


@pytest.mark.parametrize(
    ("row", "history", "expected"),
    [
        (
            ("Hugo Pérez", "Hernán Pérez", np.nan),
            ("2021", "Alaves", "Hernán Pérez"),
            "Hugo Pérez",
        ),
        (
            ("Moustapha Mbow", "Mamadou Mbow", "Moustapha Mbow"),
            ("2526", "Racing", "Mamadou Mbow"),
            "Mamadou Mbow",
        ),
        (
            ("Mathew Ryan", "Mat Ryan", np.nan),
            ("2223", "Valencia", "Mat Ryan"),
            "Mat Ryan",
        ),
        (
            ("Isaac Palazón Camacho", "Isaac Palazón Camacho", "Isi Palazón"),
            ("2526", "Racing", "Isi Palazón"),
            "Isi Palazón",
        ),
        (
            ("Rubén", "Rubén", "Rubén Sánchez"),
            ("2627", "Racing,Alaves", "Rubén Sánchez"),
            "Rubén Sánchez",
        ),
        (
            ("Rubén", "Rubén", "Rubén Sánchez"),
            ("2526", "Espanyol", "Rubén Sánchez"),
            "Rubén",
        ),
    ],
    ids=[
        "an unlike first name from another club is undone",
        "an unlike first name Understat used here stands",
        "a short form stands",
        "Bzzoiro's name that Understat used here is taken",
        "one of two clubs counts",
        "Bzzoiro's name from another club is not",
    ],
)
def test_names_are_settled_against_understats_own(row, history, expected) -> None:
    settled = fb.settle_names(_shown(*row), _own(history))

    assert list(settled["player"]) == [expected]


def test_settling_never_makes_two_rows_one_player() -> None:
    rows = pd.concat(
        [_shown("Rafa", "Rafa", "Rafa Garrido"), _shown("Rafa Garrido", "Rafa Garrido", np.nan)],
        ignore_index=True,
    )

    settled = fb.settle_names(rows, _own(("2526", "Racing", "Rafa Garrido")))

    assert list(settled["player"]) == ["Rafa", "Rafa Garrido"]


def test_a_ruined_stored_season_costs_only_its_own_league(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Reader:
        def __init__(self, leagues: list[str]) -> None:
            self.league = leagues[0]

        def read_player_season_stats(self, force_cache: bool = False) -> pd.DataFrame:
            if "Bundesliga" in self.league:
                raise ValueError("a maintenance page")
            row = {"league": self.league, "season": "2627", "team": "Arsenal", "player": "New Man"}
            return pd.DataFrame([row]).set_index(["league", "season", "team", "player"])

    monkeypatch.setattr(ingest, "understat_reader", lambda leagues, seasons: _Reader(leagues))
    stored = _own(("2526", "Arsenal", "Old Man"))

    out = ingest._own_spellings(stored, ["D1", "E0"], "2627")

    assert sorted(out["player"]) == ["New Man", "Old Man"]


# --- an EA entry held at the wrong club -------------------------------------------


def test_a_namesake_elsewhere_gives_way_to_the_entry_at_the_players_club() -> None:
    players = squad(("Joshua King", "Josh King", "M"))
    players.loc[3, EA_COLUMNS] = ["Joshua King", np.nan, "Al Khaleej", 78, "FWD"]
    entries = edition(
        ("Joshua King", "Al Khaleej", 78, "FWD"), ("Josh King", "Valencia CF", 74, "AMW")
    )

    assert list(match(players, entries)) == [74]


@pytest.mark.parametrize(
    ("held_at", "other"),
    [
        ("Valencia CF", ("Josh King", "Valencia CF", 74, "AMW")),
        ("Al Khaleej", ("Josh King", "Lens", 74, "AMW")),
    ],
    ids=["already at the right club", "the other name is elsewhere too"],
)
def test_an_entry_is_not_given_up_otherwise(held_at, other) -> None:
    players = squad(("Joshua King", "Josh King", "M"))
    players.loc[3, EA_COLUMNS] = ["Joshua King", np.nan, held_at, 78, "FWD"]

    assert list(match(players, edition(("Joshua King", held_at, 78, "FWD"), other))) == [78]
