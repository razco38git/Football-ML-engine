"""The PitchAPI reader: what it sums, what it refuses, and what it never does with a key."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from footballml.ingest import pitchapi


def _player(pid: int, team: int, minutes: float, **stats: float) -> dict:
    values = {"minutes_played": {"value": minutes}, "touches": {"value": 50}}
    values.update({k: {"value": v} for k, v in stats.items()})
    return {
        "player": {"id": pid, "name": f"P{pid}"},
        "team_id": team,
        "stats": [{"key": "x", "stats": {k: {"key": k, "stat": v} for k, v in values.items()}}],
    }


def _advanced(pid: int, chain: float, vaep: float = 0.5) -> dict:
    return {
        "player": {"id": pid},
        "possession_value": {"vaep_total": vaep},
        "creation": {"xg_chain": chain, "xag": chain, "xg_buildup": chain},
    }


def _write_match(root: Path, mid: int, players: list, advanced: list) -> None:
    (root / "2026").mkdir(parents=True, exist_ok=True)
    (root / "2026" / f"{mid}_players.json").write_text(json.dumps({"players": players}))
    (root / "2026" / f"{mid}_advanced.json").write_text(json.dumps({"players": advanced}))


@pytest.fixture
def download(tmp_path: Path) -> Path:
    listing = [
        {
            "id": 1,
            "date": "2026-08-01",
            "home_team": {"id": 10, "name": "A"},
            "away_team": {"id": 20, "name": "B"},
        },
        {
            "id": 2,
            "date": "2026-08-08",
            "home_team": {"id": 10, "name": "A"},
            "away_team": {"id": 20, "name": "B"},
        },
    ]
    (tmp_path / "matches_ENG_2026.json").write_text(json.dumps(listing))
    # Match 1 measured; match 2's creation figures arrived as all zeros (the defect).
    _write_match(
        tmp_path,
        1,
        [_player(1, 10, 90, goals=1), _player(2, 20, 90)],
        [_advanced(1, 0.8), _advanced(2, 0.2)],
    )
    _write_match(
        tmp_path,
        2,
        [_player(1, 10, 90, goals=0), _player(2, 20, 90)],
        [_advanced(1, 0.0), _advanced(2, 0.0)],
    )
    return tmp_path


def test_a_match_with_all_zero_creation_is_missing_not_zero(download: Path) -> None:
    totals = pitchapi.season_totals(download, "2026").set_index("player_id")
    one = totals.loc[1]
    # Both matches count for minutes and VAEP; only the measured one for the three creation figures.
    assert one["minutes"] == 180
    assert one["adv_minutes"] == 180
    assert one["creation_minutes"] == 90
    assert one["xg_chain"] == pytest.approx(0.8)
    assert one["vaep"] == pytest.approx(1.0)
    assert one["goals"] == 1


def test_split_halves_partition_the_matches(download: Path) -> None:
    a = pitchapi.season_totals(download, "2026", half=0).set_index("player_id")
    b = pitchapi.season_totals(download, "2026", half=1).set_index("player_id")
    assert a.loc[1, "minutes"] == 90 and b.loc[1, "minutes"] == 90


def test_opponent_share_reflects_who_had_the_ball(tmp_path: Path) -> None:
    listing = [
        {
            "id": 1,
            "date": "2026-08-01",
            "home_team": {"id": 10, "name": "A"},
            "away_team": {"id": 20, "name": "B"},
        }
    ]
    (tmp_path / "matches_ENG_2026.json").write_text(json.dumps(listing))
    a = _player(1, 10, 90)
    a["stats"][0]["stats"]["touches"]["stat"]["value"] = 300
    b = _player(2, 20, 90)
    b["stats"][0]["stats"]["touches"]["stat"]["value"] = 100
    _write_match(tmp_path, 1, [a, b], [])
    totals = pitchapi.season_totals(tmp_path, "2026").set_index("player_id")
    # A had 75% of the touches, so B defended against 75%; A against 25%.
    assert totals.loc[2, "opp_share_minutes"] / totals.loc[2, "minutes"] == pytest.approx(0.75)
    assert totals.loc[1, "opp_share_minutes"] / totals.loc[1, "minutes"] == pytest.approx(0.25)


def test_a_top_speed_in_another_unit_is_dropped(tmp_path: Path) -> None:
    listing = [
        {
            "id": 1,
            "date": "2026-08-01",
            "home_team": {"id": 10, "name": "A"},
            "away_team": {"id": 20, "name": "B"},
        }
    ]
    (tmp_path / "matches_ENG_2026.json").write_text(json.dumps(listing))
    p = _player(1, 10, 90, physical_metrics_distance_covered=10000, physical_metrics_topspeed=9900)
    _write_match(tmp_path, 1, [p], [])
    row = pitchapi.season_totals(tmp_path, "2026").iloc[0]
    assert row["top_speed"] == 0
    assert row["physical_minutes"] == 90


def test_a_missing_download_gives_an_empty_frame(tmp_path: Path) -> None:
    assert pitchapi.season_totals(tmp_path, "2026").empty


@pytest.mark.parametrize(
    ("saved", "expected"),
    [
        ("PITCHAPI_API_KEY=pk_live_abc-123_XYZ-extra-text", "pk_live_abc-123_XYZ-extra-text"),
        ("  pk_test_k9 ", "pk_test_k9"),
        ("nothing like a key", ""),
    ],
)
def test_key_is_extracted_by_shape(
    monkeypatch: pytest.MonkeyPatch, saved: str, expected: str
) -> None:
    monkeypatch.setenv(pitchapi.ENV_VAR, saved)
    assert pitchapi.saved_key() == expected


def test_a_client_needs_a_key() -> None:
    with pytest.raises(ValueError, match="nothing was sent"):
        pitchapi.Client("")


def test_the_key_goes_only_to_the_provider_and_redirects_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict = {}

    class Reply:
        status_code = 200
        headers: dict = {}

        def json(self) -> dict:
            return {"data": {"ok": 1}}

    def fake_get(self, url, **kwargs):  # noqa: ANN001
        seen["url"], seen["kwargs"] = url, kwargs
        return Reply()

    import requests

    monkeypatch.setattr(requests.Session, "get", fake_get)
    client = pitchapi.Client("pk_live_secret", pause=0)
    assert client.get("/v1/leagues/1/matches", season="2026/2027") == {"ok": 1}
    assert seen["url"].startswith(pitchapi.BASE + "/")
    assert seen["kwargs"]["allow_redirects"] is False


def test_a_refusal_stops_the_run_and_does_not_leak_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    class Reply:
        status_code = 403
        headers: dict = {}

        def json(self) -> dict:
            return {"error": {"code": "PLAN_UPGRADE_REQUIRED"}}

    import requests

    monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: Reply())
    client = pitchapi.Client("pk_live_secret", pause=0)
    with pytest.raises(pitchapi.Quota) as caught:
        client.get("/v1/matches/1/players")
    assert "pk_live_secret" not in str(caught.value)
