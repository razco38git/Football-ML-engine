"""Bzzoiro supplies the chance data while Understat is away.

A third-party service with a secret and a daily allowance, so what is pinned is
as much about restraint as about parsing: the token goes nowhere it should not,
a refusal stops the run, a stored match is not bought twice, and anything short
of a usable download leaves the FBref rows to stand alone.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import REAL_SAVED_TOKEN

from footballml.ingest import bzzoiro as bz
from footballml.players import fallback as fb

TOKEN = "s3cr3t-token-value"
PL = "ENG-Premier League"


# --- the token ----------------------------------------------------------------


@pytest.mark.parametrize(
    "saved",
    [
        "abc123",
        "  abc123 \n",
        "BZZOIRO_KEY=abc123",
        "Token abc123",
        "Authorization: Token abc123",
        '"abc123"',
    ],
)
def test_the_token_survives_what_gets_saved_around_it(monkeypatch, saved) -> None:
    monkeypatch.setenv(bz.ENV_VAR, saved)
    assert REAL_SAVED_TOKEN() == "abc123"


def test_no_token_means_no_client() -> None:
    with pytest.raises(bz.BzzoiroUnavailableError, match=bz.ENV_VAR):
        bz.Client("")


# --- the client ---------------------------------------------------------------


class _Reply:
    def __init__(self, status=200, body=None, headers=None) -> None:
        self.status_code = status
        self._body = body
        self.headers = headers or {}

    def json(self):
        if self._body is None:
            raise ValueError("not JSON")
        return self._body


class _Session:
    def __init__(self, *replies: _Reply) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []

    def get(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def client(*replies: _Reply) -> tuple[bz.Client, _Session, list[float]]:
    session, slept = _Session(*replies), []
    return bz.Client(TOKEN, session=session, sleep=slept.append, clock=lambda: 0.0), session, slept


def test_the_token_goes_in_the_header_to_bzzoiro_and_nowhere_else() -> None:
    reader, session, _ = client(_Reply(body={"ok": 1}))

    reader.get("/events/", limit=1)

    call = session.calls[0]
    assert call["url"].startswith("https://sports.bzzoiro.com/")
    assert call["headers"]["Authorization"] == f"Token {TOKEN}"
    assert call["allow_redirects"] is False, "a redirect would carry the token elsewhere"
    assert TOKEN not in call["url"] and TOKEN not in str(call["params"])


@pytest.mark.parametrize(
    "reply",
    [_Reply(401, {}), _Reply(403, {}), _Reply(429, {"code": "taster_exhausted"})],
    ids=["unauthorised", "forbidden", "allowance spent"],
)
def test_a_refusal_stops_at_once_without_naming_the_token(reply, caplog) -> None:
    reader, session, _ = client(reply)

    with pytest.raises(bz.BzzoiroUnavailableError) as caught:
        reader.get("/events/")

    assert len(session.calls) == 1, "a refusal was retried"
    assert TOKEN not in str(caught.value) and TOKEN not in caplog.text


def test_a_burst_limit_waits_as_long_as_asked_then_carries_on() -> None:
    reader, session, slept = client(
        _Reply(429, {"code": "rate_limited"}, {"Retry-After": "7"}), _Reply(body={"ok": 1})
    )

    assert reader.get("/events/") == {"ok": 1}
    assert 7.0 in slept


def test_the_last_of_the_allowance_is_left_unspent() -> None:
    low = _Reply(body={}, headers={"ratelimit": f'"football";r={bz.QUOTA_RESERVE};t=100'})
    reader, session, _ = client(low)
    reader.get("/events/")

    with pytest.raises(bz.BzzoiroUnavailableError, match="in hand"):
        reader.get("/events/")

    assert len(session.calls) == 1


def test_a_missing_record_is_none_and_junk_is_an_error() -> None:
    assert client(_Reply(404, {}))[0].get("/players/1/") is None
    with pytest.raises(bz.BzzoiroUnavailableError):
        client(_Reply(200, None))[0].get("/events/")


# --- reading a season ---------------------------------------------------------


def event(number: int, stage: str | None = "regular-season", days_ago: int = 30) -> dict:
    return {
        "id": number,
        "stage": stage,
        "event_date": (datetime.now(UTC) - timedelta(days=days_ago)).isoformat(),
        "home_team_id": 1,
        "home_team": "Arsenal",
        "away_team_id": 2,
        "away_team": "Chelsea",
    }


def line(player: int, team: int, **stats: float) -> dict:
    return {"player_id": player, "team_id": team, "minutes_played": 90, **stats}


class _Api:
    """Answers the paths the reader asks for, and remembers them."""

    def __init__(self, events=(), lines=None, squads=None, players=None) -> None:
        self.events, self.lines = list(events), lines or {}
        self.squads, self.players = squads or {}, players or {}
        self.asked: list[str] = []
        self.requests_made, self.remaining = 0, None

    def get(self, path: str, **params):
        self.asked.append(path)
        if path.endswith("/seasons/"):
            return {"seasons": [{"id": 9, "year": 2026}]}
        if path == "/events/":
            offset = params["offset"]
            return {"count": len(self.events), "results": self.events[offset : offset + 200]}
        if path.endswith("/player-stats/"):
            return {"player_stats": self.lines.get(int(path.split("/")[2]), [])}
        if path == "/players/":
            return {"results": self.squads.get(params["team_id"], [])}
        return self.players.get(int(path.split("/")[2]))


def test_both_labels_for_a_league_match_count_and_play_offs_do_not(tmp_path: Path) -> None:
    """Bundesliga and Ligue 1 are "league-phase"; keeping only "regular-season"
    dropped two of the five leagues in the first test of this source."""
    api = _Api([event(1), event(2, "league-phase"), event(3, "final"), event(4, None)])

    found = bz.season_events(api, "D1", "2627", tmp_path)

    assert sorted(e["id"] for e in found) == [1, 2, 4]


def test_every_page_of_matches_is_read(tmp_path: Path) -> None:
    api = _Api([event(i) for i in range(450)])
    assert len(bz.season_events(api, "E0", "2627", tmp_path)) == 450


def test_an_old_match_is_bought_once(tmp_path: Path) -> None:
    api = _Api(lines={1: [line(10, 1)]})

    first = bz.match_lines(api, event(1), tmp_path)
    again = bz.match_lines(api, event(1), tmp_path)

    assert first == again == [line(10, 1)]
    assert api.asked == ["/events/1/player-stats/"]


def test_a_recent_match_is_read_again_once_its_copy_ages(tmp_path: Path) -> None:
    api = _Api(lines={1: [line(10, 1, goals=1)]})
    bz.match_lines(api, event(1, days_ago=1), tmp_path)
    stamp = (datetime.now(UTC) - bz.RECHECK_AFTER - timedelta(hours=1)).timestamp()
    os.utime(tmp_path / "1.json", (stamp, stamp))
    api.lines[1] = [line(10, 1, goals=2)]

    assert bz.match_lines(api, event(1, days_ago=1), tmp_path)[0]["goals"] == 2


def test_a_match_with_no_statistics_yet_is_not_remembered_as_empty(tmp_path: Path) -> None:
    api = _Api()

    assert bz.match_lines(api, event(1), tmp_path) == []
    assert not (tmp_path / "1.json").exists()


def test_names_come_from_squads_then_singly_and_are_kept(tmp_path: Path) -> None:
    api = _Api(squads={1: [{"id": 10, "name": "In Squad"}]}, players={11: {"name": "Left Club"}})

    names = bz.player_names(api, {10: 1, 11: 1}, tmp_path)
    again = _Api()
    bz.player_names(again, {10: 1, 11: 1}, tmp_path)

    assert names == {10: "In Squad", 11: "Left Club"}
    assert again.asked == [], "known names were looked up again"


def test_one_man_filed_twice_is_merged_but_two_namesakes_are_not() -> None:
    lines = pd.DataFrame(
        {
            "League": "E0",
            "team_id": 1,
            "match": [1, 2, 1, 1],
            "player_id": [10, 11, 20, 21],
            "Player": ["Split Record", "Split Record", "Two People", "Two People"],
        }
    )

    merged = bz._merge_split_records(lines)

    assert set(merged.loc[merged.Player == "Split Record", "player_id"]) == {10}
    assert set(merged.loc[merged.Player == "Two People", "player_id"]) == {20, 21}


def test_a_season_is_summed_per_player_with_opponents_xg_per_match(tmp_path: Path) -> None:
    api = _Api(
        [event(1), event(2)],
        lines={
            1: [line(10, 1, expected_goals=0.5), line(20, 2, expected_goals=1.5)],
            # No xG field at all means he had no shot.
            2: [line(10, 1), line(20, 2, expected_goals=0.5)],
        },
        squads={1: [{"id": 10, "name": "Home Man"}], 2: [{"id": 20, "name": "Away Man"}]},
    )

    totals = bz.season_totals(api, "2627", ["E0"], tmp_path)

    mine = totals.players.set_index("Player")
    assert mine.loc["Home Man", "xg"] == 0.5
    assert mine.loc["Home Man", "minutes"] == 180
    assert totals.teams.set_index("team_id").loc[1, "xg_against"] == 1.0
    assert (totals.matches, totals.with_lines) == (2, 2)


def test_a_season_with_nothing_in_it_is_unavailable(tmp_path: Path) -> None:
    with pytest.raises(bz.BzzoiroUnavailableError, match="no player lines"):
        bz.season_totals(_Api([event(1)]), "2627", ["E0"], tmp_path)


# --- onto FBref's rows ---------------------------------------------------------


def fbref_rows(*players: tuple[str, str, int, int, int]) -> pd.DataFrame:
    """``(team, name, minutes, goals, non-penalty goals)``."""
    frame = pd.DataFrame(players, columns=["team", "player", "minutes", "goals", "np_goals"])
    frame["league"] = PL
    frame["assists"] = 0
    for column in ("shots", "key_passes", "xg", "np_xg", "xa", "xg_chain", "xg_buildup"):
        frame[column] = np.nan
    return frame.assign(source=fb.SOURCE_FBREF)


def totals(*players: tuple[int, str, str, dict]) -> bz.SeasonTotals:
    """``(team_id, club, name, stats)``."""
    rows = []
    for team_id, club, name, stats in players:
        row = dict.fromkeys(bz.STATS.values(), 0.0)
        row.update(League="E0", team_id=team_id, club=club, Player=name, **stats)
        rows.append(row)
    teams = pd.DataFrame({"League": "E0", "team_id": [1], "xg_against": [0.8]})
    return bz.SeasonTotals(pd.DataFrame(rows), teams, 1, 1)


def test_chance_figures_are_taken_as_rates_over_fbrefs_minutes() -> None:
    """Bzzoiro may be a round behind. Its total over FBref's minutes would mark
    everyone down."""
    rows = fbref_rows(("Arsenal", "Bukayo Saka", 1800, 5, 5))
    source = totals(
        (1, "Arsenal FC", "Bukayo Saka", {"minutes": 900, "xg": 4.0, "xa": 2.0, "key_passes": 20})
    )

    out = fb.add_chance_data(rows, source).iloc[0]

    assert (out["xg"], out["xa"], out["key_passes"]) == (8.0, 4.0, 40.0)
    assert out["source"] == fb.SOURCE_BZZOIRO
    assert np.isnan(out["xg_chain"]) and np.isnan(out["xg_buildup"]), "invented build-up"


def test_penalties_come_off_non_penalty_xg() -> None:
    rows = fbref_rows(("Arsenal", "Taker", 900, 5, 3))
    source = totals((1, "Arsenal", "Taker", {"minutes": 900, "xg": 5.0, "pen_missed": 1}))

    out = fb.add_chance_data(rows, source).iloc[0]

    assert out["np_xg"] == pytest.approx(5.0 - bz.PENALTY_XG * 3)


def test_defending_counts_ride_along_without_displacing_fbrefs() -> None:
    rows = fbref_rows(("Arsenal", "Defender", 900, 0, 0)).assign(interceptions=12.0)
    source = totals(
        (1, "Arsenal", "Defender", {"minutes": 900, "bz_aerials_won": 30, "bz_interceptions": 99})
    )

    out = fb.add_chance_data(rows, source).iloc[0]

    assert out["bz_aerials_won"] == 30
    assert out["interceptions"] == 12.0
    assert out["stand_in_xga"] == 0.8


def test_a_player_barely_seen_keeps_fbref_alone() -> None:
    regulars = [("Arsenal", f"Regular {i}", 900, 0, 0) for i in range(9)]
    rows = fbref_rows(*regulars, ("Arsenal", "Barely Seen", 900, 0, 0))
    source = totals(
        *[(1, "Arsenal", f"Regular {i}", {"minutes": 900, "xg": 1.0}) for i in range(9)],
        (1, "Arsenal", "Barely Seen", {"minutes": 90, "xg": 1.0}),
    )

    out = fb.add_chance_data(rows, source).set_index("player")

    assert out.loc["Barely Seen", "source"] == fb.SOURCE_FBREF
    assert np.isnan(out.loc["Barely Seen", "xg"])


def test_too_few_regulars_matched_is_a_failed_download() -> None:
    rows = fbref_rows(*[("Arsenal", f"Regular {i}", 900, 0, 0) for i in range(10)])
    source = totals((1, "Arsenal", "Regular 0", {"minutes": 900}))

    with pytest.raises(bz.BzzoiroUnavailableError, match="regulars"):
        fb.add_chance_data(rows, source)


def test_without_a_token_the_fbref_rows_stand_alone(caplog) -> None:
    rows = fbref_rows(("Arsenal", "Bukayo Saka", 900, 0, 0))

    out = fb.with_bzzoiro(rows, "2627", ["E0"])

    assert out is rows
    assert "FBref alone" in caplog.text


# --- it is still provisional ----------------------------------------------------


def test_finished_seasons_are_carried_forward_for_this_source_too(tmp_path: Path) -> None:
    published = tmp_path / "player_ratings.csv"
    pd.DataFrame(
        {"League": "E0", "Season": ["2526"], "Team": "Arsenal", "Player": "Saka", "rating": [88]}
    ).to_csv(published, index=False)
    rebuilt = pd.DataFrame(
        {
            "League": "E0",
            "Season": ["2526", "2627"],
            "Team": "Arsenal",
            "Player": "Saka",
            "rating": [85, 90],
            "source": ["understat", fb.SOURCE_BZZOIRO],
        }
    )

    out = fb.keep_published_history(rebuilt, published).set_index("Season")

    assert out.loc["2526", "rating"] == 88


def test_stored_downloads_are_never_committed() -> None:
    """The licence forbids redistributing the raw data."""
    root = Path(__file__).resolve().parents[1]
    ignored = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "data/raw/*" in ignored
    assert bz.CACHE_DIR.relative_to(root).parts[:2] == ("data", "raw")
