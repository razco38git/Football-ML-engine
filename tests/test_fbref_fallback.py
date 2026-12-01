"""The season in progress can be rated from FBref when Understat cannot be read.

Understat has been unreachable since 2 November 2026 and supplies the player
rows themselves, so the players table froze. These pin what stands in for it,
and -- as important -- when it must not: it is labelled, it never replaces a
finished season, and a table that did not come through publishes nothing.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from footballml.players import fallback as fb
from footballml.players import ingest

LEAGUE = "ENG-Premier League"


def standard(*players: tuple[str, str, str, object]) -> pd.DataFrame:
    """FBref's standard table, flattened: ``(team, name, pos, minutes)`` rows."""
    return pd.DataFrame(
        {
            "league": LEAGUE,
            "season": "2627",
            "team": [p[0] for p in players],
            "player": [p[1] for p in players],
            "pos": [p[2] for p in players],
            "MP": 10,
            "Min": [p[3] for p in players],
            "Gls": 3,
            "G-PK": 2,
            "Ast": 1,
            "CrdY": 1,
            "CrdR": 0,
        }
    )


# --- translating FBref into Understat's shape ---------------------------------


@pytest.mark.parametrize(
    ("fbref", "understat"),
    [("GK", "GK"), ("DF", "D"), ("DF,MF", "D M"), ("FW,MF", "F M"), ("", None), (np.nan, None)],
)
def test_positions_are_written_as_understat_writes_them(fbref, understat) -> None:
    assert fb.understat_position(fbref) == understat


@pytest.mark.parametrize(
    ("fbref", "understat"),
    [
        ("Manchester Utd", "Manchester United"),
        ("Paris SG", "Paris Saint Germain"),
        ("Arsenal", "Arsenal"),
    ],
)
def test_clubs_are_given_understats_names(fbref, understat) -> None:
    assert fb.understat_club(fbref) == understat


def test_counts_come_across_and_the_chance_metrics_stay_empty() -> None:
    rows = fb.season_rows(standard(("Arsenal", "Bukayo Saka", "FW", "1,012")), "2627")

    only = rows.iloc[0]
    assert (only["minutes"], only["goals"], only["np_goals"], only["assists"]) == (1012, 3, 2, 1)
    assert only["position"] == "F"
    for name in ("xg", "np_xg", "xa", "key_passes", "xg_chain", "xg_buildup", "shots"):
        assert np.isnan(only[name]), f"{name} was invented"


def test_a_player_who_has_not_played_is_left_out() -> None:
    rows = fb.season_rows(
        standard(("Arsenal", "Played", "FW", 90), ("Arsenal", "Unused", "DF", None)), "2627"
    )
    assert list(rows["player"]) == ["Played"]


def test_shots_are_used_when_fbref_serves_them() -> None:
    table = standard(("Arsenal", "Bukayo Saka", "FW", 900))
    shooting = table[["league", "team", "player"]].assign(Sh=27)

    assert fb.season_rows(table, "2627", shooting).iloc[0]["shots"] == 27


def test_a_table_missing_a_column_is_refused_by_name() -> None:
    table = standard(("Arsenal", "Bukayo Saka", "FW", 900)).drop(columns=["Min"])
    with pytest.raises(fb.FallbackUnavailableError, match="Min"):
        fb.season_rows(table, "2627")


# --- one player, one spelling --------------------------------------------------


def known(*players: tuple[str, str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "league": LEAGUE,
            "season": [p[0] for p in players],
            "team": [p[1] for p in players],
            "player": [p[2] for p in players],
        }
    )


def test_a_known_player_keeps_the_spelling_understat_used() -> None:
    rows = fb.season_rows(standard(("Arsenal", "Gabriel Magalhães", "DF", 900)), "2627")

    renamed = fb.adopt_known_names(rows, known(("2526", "Arsenal", "Gabriel Magalhaes")))

    assert list(renamed["player"]) == ["Gabriel Magalhaes"]


def test_a_new_player_keeps_fbrefs_spelling() -> None:
    rows = fb.season_rows(standard(("Arsenal", "Entirely New", "MF", 90)), "2627")

    renamed = fb.adopt_known_names(rows, known(("2526", "Arsenal", "Bukayo Saka")))

    assert list(renamed["player"]) == ["Entirely New"]


def test_renaming_never_creates_two_rows_for_one_player() -> None:
    rows = fb.season_rows(
        standard(("Arsenal", "Joao Silva", "MF", 90), ("Arsenal", "João Silva", "DF", 90)),
        "2627",
    )

    renamed = fb.adopt_known_names(rows, known(("2526", "Arsenal", "Joao Silva")))

    assert not renamed.duplicated(["league", "team", "player"]).any()
    assert len(renamed) == 2


# --- publishing nothing rather than half a season -----------------------------


class _FBref:
    def __init__(self, table: pd.DataFrame) -> None:
        self.table = table

    def read_player_season_stats(self, stat_type: str) -> pd.DataFrame:
        if stat_type != "standard":
            raise RuntimeError("not served")
        return self.table.set_index(["league", "season", "team", "player"])


def test_too_few_players_publishes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    thin = standard(("Arsenal", "Bukayo Saka", "FW", 900))
    monkeypatch.setattr(fb, "fbref_reader", lambda *a, **k: _FBref(thin))

    with pytest.raises(fb.FallbackUnavailableError, match="too few players"):
        fb.current_season_from_fbref(["E0"], "2627", known(("2526", "Arsenal", "Bukayo Saka")))


def test_a_full_table_comes_through_without_shooting(monkeypatch: pytest.MonkeyPatch) -> None:
    full = standard(
        *[("Arsenal", f"Player {i}", "MF", 450) for i in range(fb.MIN_PLAYERS_PER_LEAGUE)]
    )
    monkeypatch.setattr(fb, "fbref_reader", lambda *a, **k: _FBref(full))

    rows = fb.current_season_from_fbref(["E0"], "2627", known(("2526", "Arsenal", "Nobody")))

    assert len(rows) == fb.MIN_PLAYERS_PER_LEAGUE
    assert rows["shots"].isna().all()


# --- when it stands in, and when it must not -----------------------------------


def understat_frame(season: str, player: str) -> pd.DataFrame:
    row = {
        "league": LEAGUE,
        "season": season,
        "team": "Arsenal",
        "player": player,
        "player_id": 1,
        "position": "F",
        "matches": 30,
        "minutes": 2700,
        "goals": 10,
        "np_goals": 9,
        "assists": 5,
        "shots": 60,
        "yellow_cards": 2,
        "red_cards": 0,
        "xg": 9.0,
        "np_xg": 8.0,
        "xa": 4.0,
        "key_passes": 40,
        "xg_chain": 12.0,
        "xg_buildup": 6.0,
    }
    return pd.DataFrame([row]).set_index(["league", "season", "team", "player"])


@pytest.fixture
def outage(monkeypatch: pytest.MonkeyPatch):
    """Understat fails whenever the season in progress is asked for."""
    from footballml.players import clubs, fbref

    class _Understat:
        def __init__(self, seasons: list[str]) -> None:
            self.seasons = seasons

        def read_player_season_stats(self, force_cache: bool = False) -> pd.DataFrame:
            if "2627" in self.seasons:
                raise ConnectionError("understat.com did not answer")
            return understat_frame("2526", "Bukayo Saka")

    monkeypatch.setattr(ingest, "understat_reader", lambda leagues, seasons: _Understat(seasons))
    monkeypatch.setattr(ingest, "current_season_label", lambda *_: "2627")
    monkeypatch.setattr(
        fb,
        "current_season_from_fbref",
        lambda codes, season, stored, understat=None: fb.season_rows(
            standard(("Arsenal", "Bukayo Saka", "FW", 990)), season
        ),
    )
    empty = pd.DataFrame(columns=["League", "Season", "Team", "Player"])
    monkeypatch.setattr(fbref, "fetch_fbref_stats", lambda *a, **k: empty)
    monkeypatch.setattr(clubs, "club_candidates", lambda *a, **k: {})
    monkeypatch.setattr(clubs, "resolve_club_attribution", lambda df, *a, **k: df)
    monkeypatch.setattr(ingest, "add_team_defence", lambda out: out.assign(team_xga_per_match=1.2))


def fetch(**kwargs: object) -> pd.DataFrame:
    return ingest.fetch_player_seasons(["E0"], ["2526", "2627"], with_fifa=False, **kwargs)


def test_only_the_season_in_progress_comes_from_fbref_and_says_so(outage) -> None:
    out = fetch().set_index("Season")

    assert out.loc["2526", "source"] == "understat"
    assert out.loc["2627", "source"] == "fbref"
    assert out.loc["2526", "np_xg"] == 8.0
    assert np.isnan(out.loc["2627", "np_xg"])
    assert out.loc["2627", "minutes"] == 990


def test_this_seasons_expected_goals_against_is_not_carried_over(outage) -> None:
    """The history holds it only to the outage, and the fallback was measured
    without it."""
    out = fetch().set_index("Season")

    assert out.loc["2526", "team_xga_per_match"] == 1.2
    assert np.isnan(out.loc["2627", "team_xga_per_match"])


@pytest.mark.parametrize(
    "kwargs",
    [{"allow_fallback": False}, {"understat_from_cache": True}, {"with_fbref": False}],
    ids=["switched off", "from cache", "no FBref"],
)
def test_it_does_not_stand_in_uninvited(outage, monkeypatch, tmp_path, kwargs) -> None:
    if kwargs.get("understat_from_cache"):
        monkeypatch.setattr(ingest, "unusable_payloads", lambda *a: [])
        original = ingest.understat_reader

        def with_dir(leagues, seasons):
            reader = original(leagues, seasons)
            reader.data_dir = tmp_path
            return reader

        monkeypatch.setattr(ingest, "understat_reader", with_dir)

    with pytest.raises(ConnectionError):
        fetch(**kwargs)


# --- the page says so -----------------------------------------------------------


def _board(*sources: object) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Player": [f"P{i}" for i in range(len(sources))],
            "Team": "Arsenal",
            "League": "E0",
            "Season": "2627",
            "role": "FWD",
            "minutes": 900,
            "rating": 70,
            "rated": True,
            "unrated_reason": None,
            "source": list(sources),
        }
    )


@pytest.mark.parametrize(
    ("sources", "provisional"),
    [(("fbref", "fbref"), True), (("understat", "understat"), False)],
)
def test_the_players_page_is_marked_provisional(monkeypatch, sources, provisional) -> None:
    app = importlib.import_module("footballml.api.app")

    monkeypatch.setattr(app.state, "players", _board(*sources))

    page = app.players(
        league=None,
        position=None,
        season="2627",
        search="nobody-matches-this",
        min_rating=0,
        sort="rating",
        descending=True,
        limit=10,
        offset=0,
    )

    assert page.provisional is provisional, "an empty search must not change the answer"


def test_a_file_from_before_the_column_reads_as_understat(monkeypatch) -> None:
    app = importlib.import_module("footballml.api.app")

    monkeypatch.setattr(app.state, "players", _board("understat").drop(columns=["source"]))

    page = app.players(
        league=None,
        position=None,
        season="2627",
        search=None,
        min_rating=0,
        sort="rating",
        descending=True,
        limit=10,
        offset=0,
    )

    assert page.provisional is False
    assert [p.source for p in page.players] == ["understat"]


# --- what must not move -----------------------------------------------------------


def _published(tmp_path, *rows: tuple[str, str, str, int]):
    """A published ratings file from ``(season, team, player, rating)`` rows."""
    frame = pd.DataFrame(
        {
            "League": "E0",
            "Season": [r[0] for r in rows],
            "Team": [r[1] for r in rows],
            "Player": [r[2] for r in rows],
            "rating": [r[3] for r in rows],
        }
    )
    path = tmp_path / "player_ratings.csv"
    frame.to_csv(path, index=False)
    return path


def _rebuilt(*rows: tuple[str, str, int, str]) -> pd.DataFrame:
    """A fresh build from ``(season, player, rating, source)`` rows."""
    return pd.DataFrame(
        {
            "League": "E0",
            "Season": [r[0] for r in rows],
            "Team": "Arsenal",
            "Player": [r[1] for r in rows],
            "rating": [r[2] for r in rows],
            "source": [r[3] for r in rows],
        }
    )


def test_finished_seasons_are_carried_forward_untouched(tmp_path) -> None:
    """They are a model input, and a stand-in source must not move one."""
    published = _published(
        tmp_path, ("2526", "Arsenal", "Saka", 88), ("2627", "Arsenal", "Saka", 80)
    )
    rebuilt = _rebuilt(("2526", "Saka", 85, "understat"), ("2627", "Saka", 90, "fbref"))

    out = fb.keep_published_history(rebuilt, published).set_index("Season")

    assert out.loc["2526", "rating"] == 88, "a finished season was re-rated"
    assert out.loc["2627", "rating"] == 90, "the season in progress was not replaced"
    assert out.loc["2526", "source"] == "understat"
    assert out.loc["2627", "source"] == "fbref"


def test_a_player_only_in_the_old_current_season_does_not_linger(tmp_path) -> None:
    published = _published(tmp_path, ("2627", "Arsenal", "Gone", 70))
    rebuilt = _rebuilt(("2627", "Arrived", 60, "fbref"))

    out = fb.keep_published_history(rebuilt, published)

    assert list(out["Player"]) == ["Arrived"]


def test_a_normal_understat_build_is_left_alone(tmp_path) -> None:
    published = _published(tmp_path, ("2526", "Arsenal", "Saka", 88))
    rebuilt = _rebuilt(("2526", "Saka", 85, "understat"))

    assert fb.keep_published_history(rebuilt, published) is rebuilt


def test_a_season_never_published_comes_from_the_build(tmp_path) -> None:
    published = _published(tmp_path, ("2526", "Arsenal", "Saka", 88))
    rebuilt = _rebuilt(
        ("2425", "Old", 50, "understat"),
        ("2526", "Saka", 85, "understat"),
        ("2627", "Saka", 90, "fbref"),
    )

    out = fb.keep_published_history(rebuilt, published)

    assert sorted(out["Season"]) == ["2425", "2526", "2627"]


def test_spellings_from_the_last_file_are_offered_to_the_matcher(tmp_path) -> None:
    """A player new this season appears in no finished one."""
    published = _published(
        tmp_path, ("2526", "Arsenal", "Old", 70), ("2627", "Arsenal", "Dan Ballard", 70)
    )

    names = fb.published_names(published, "2627")

    assert names.to_dict("records") == [
        {"league": LEAGUE, "season": "2627", "team": "Arsenal", "player": "Dan Ballard"}
    ]
    rows = fb.season_rows(standard(("Arsenal", "Daniel Ballard", "DF", 900)), "2627")
    assert list(fb.adopt_known_names(rows, names)["player"]) == ["Dan Ballard"]


def test_no_published_file_is_not_an_error(tmp_path) -> None:
    assert fb.published_names(tmp_path / "none.csv", "2627").empty


def test_the_same_name_at_the_same_club_beats_a_namesake_elsewhere() -> None:
    """The first rehearsals lost "Eric Garcia" this way: an older, accented
    namesake claimed the FBref row too, and both claims were thrown out."""
    rows = fb.season_rows(standard(("Barcelona", "Eric García", "DF", 900)), "2627")

    renamed = fb.adopt_known_names(
        rows,
        known(("2526", "Barcelona", "Eric Garcia"), ("1920", "Girona", "Eric García")),
    )

    assert list(renamed["player"]) == ["Eric Garcia"]


def test_the_newest_spelling_at_a_club_wins() -> None:
    rows = fb.season_rows(standard(("Arsenal", "Martin Odegaard", "MF", 900)), "2627")

    renamed = fb.adopt_known_names(
        rows,
        known(("1920", "Arsenal", "Martin Odegaard"), ("2526", "Arsenal", "Martin Ødegaard")),
    )

    assert list(renamed["player"]) == ["Martin Ødegaard"]


@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        (("understat",), None),
        (("fbref",), "fbref"),
        (("fbref", "bzzoiro"), "bzzoiro"),
        ((np.nan,), None),
    ],
    ids=["real", "fbref only", "with bzzoiro", "file from before the column"],
)
def test_team_strength_is_provisional_exactly_when_its_players_are(sources, expected) -> None:
    app = importlib.import_module("footballml.api.app")

    assert app._stand_in_source(_board(*sources), "2627") == expected
    assert app._stand_in_source(_board(*sources), "2526") is None


def test_the_team_page_carries_the_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    app = importlib.import_module("footballml.api.app")
    teams = pd.DataFrame(
        {
            "League": ["E0"],
            "Season": ["2627"],
            "Team": ["Arsenal"],
            "n_players": [15],
            "strength_overall": [80.0],
        }
    )
    monkeypatch.setattr(app.state, "players", _board("bzzoiro"))
    monkeypatch.setattr(app.state, "teams", teams)
    monkeypatch.setattr(app.state, "squads", teams.head(0))

    page = app.teams(league=None, season="2627", limit=10)

    assert (page.provisional, page.provisional_source) == (True, "bzzoiro")


# --- the duel score ----------------------------------------------------------------


def _duellists(*rows: tuple[str, str, bool, float, float]) -> pd.DataFrame:
    """Players from ``(season, role, rated, won, lost)`` rows."""
    return pd.DataFrame(rows, columns=["Season", "role", "rated", "bz_duels_won", "bz_duels_lost"])


def test_duels_are_ranked_by_share_won_within_position_and_season() -> None:
    players = _duellists(
        ("2627", "FWD", True, 30, 70),
        ("2627", "FWD", True, 6, 4),
        ("2627", "FB", True, 10, 90),
        ("2526", "FWD", True, 1, 99),
    )

    scores = fb.duel_scores(players)

    assert list(scores) == [50, 99, 99, 99], "share won, not the number won"


@pytest.mark.parametrize(
    "row",
    [
        ("2627", "MID", True, 5, 5),
        ("2627", "FWD", False, 5, 5),
        ("2627", "FWD", True, np.nan, np.nan),
        ("2627", "FWD", True, 0, 0),
    ],
    ids=["another position", "unrated", "no Bzzoiro data", "no duels"],
)
def test_who_gets_no_duel_score_and_moves_nobody_else(row) -> None:
    players = _duellists(("2627", "FWD", True, 3, 7), ("2627", "FWD", True, 6, 4), row)

    scores = fb.duel_scores(players)

    assert list(scores.iloc[:2]) == [50, 99]
    assert np.isnan(scores.iloc[2])


def test_a_file_without_duel_counts_has_no_duel_scores() -> None:
    assert fb.duel_scores(_board("understat", "understat")).isna().all()


def test_the_duel_score_reaches_the_page_and_can_be_sorted_on(monkeypatch) -> None:
    app = importlib.import_module("footballml.api.app")
    players = _board("bzzoiro", "bzzoiro").assign(sub_duels=[20.0, 80.0])
    monkeypatch.setattr(app.state, "players", players)

    page = app.players(
        league=None,
        position="FWD",
        season="2627",
        search=None,
        min_rating=0,
        sort="sub_duels",
        descending=True,
        limit=10,
        offset=0,
    )

    assert [p.sub_duels for p in page.players] == [80, 20]
