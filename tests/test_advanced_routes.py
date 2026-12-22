"""The advanced-metrics endpoints, against a table small enough to read."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from footballml.api import advanced_routes as routes
from footballml.players import advanced


def _table() -> pd.DataFrame:
    rows = []
    for name, team, role, tackles_p, vaep_p, gk_p in (
        ("Ana", "Reds", "CB", 90, 40, None),
        ("Ben", "Reds", "CB", 30, 80, None),
        ("Cal", "Blues", "FWD", 10, 99, None),
        ("Dee", "Blues", "GK", None, None, 70),
    ):
        row = {
            "League": "E0",
            "Season": "2627",
            "Player": name,
            "Team": team,
            "role": role,
            "minutes": 1000,
            "rating": 70,
            "measured_minutes": 1000,
        }
        for m in advanced.METRICS:
            row[m.slug] = 1.0
            row[f"{m.slug}__p"] = None
        row["tackles__p"], row["vaep__p"], row["gk_saves__p"] = tackles_p, vaep_p, gk_p
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    _table().to_csv(tmp_path / "player_advanced.csv", index=False)
    meta = {
        "built_at": "2026-12-22T00:00:00+00:00",
        "seasons": ["2627"],
        "noisy_below": advanced.NOISY_BELOW,
        "groups": list(advanced.GROUPS),
        "metrics": [
            {
                **m,
                "repeatability": 0.2 if m["slug"] == "vaep" else 0.8,
                "noisy": m["slug"] == "vaep",
            }
            for m in advanced.catalogue()
        ],
    }
    (tmp_path / "advanced_metrics.json").write_text(json.dumps(meta))
    assert routes.load(tmp_path) == 4
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


def test_nothing_loaded_is_a_404_not_an_empty_page(tmp_path: Path) -> None:
    routes.load(tmp_path)  # empty folder
    app = FastAPI()
    app.include_router(routes.router)
    assert TestClient(app).get("/advanced/player/Ana").status_code == 404


def test_a_profile_flags_noisy_metrics_and_scores_each_group(client: TestClient) -> None:
    body = client.get("/advanced/player/Ana").json()
    by_slug = {m["slug"]: m for g in body["groups"] for m in g["metrics"]}
    assert by_slug["vaep"]["noisy"] is True
    assert by_slug["tackles"]["noisy"] is False
    assert by_slug["tackles"]["percentile"] == 90
    assert "Goalkeeping" not in [g["name"] for g in body["groups"]]
    assert [m["label"] for m in body["strongest"]] == ["Tackles"]
    assert "centre backs" in body["compared_with"]


def test_a_goalkeeper_is_measured_on_goalkeeping_only(client: TestClient) -> None:
    body = client.get("/advanced/player/Dee").json()
    assert [g["name"] for g in body["groups"]] == ["Goalkeeping"]


def test_an_unknown_player_is_a_404(client: TestClient) -> None:
    assert client.get("/advanced/player/Nobody").status_code == 404


def test_compare_needs_two_to_six_and_will_not_mix_a_keeper_with_the_rest(
    client: TestClient,
) -> None:
    assert client.get("/advanced/compare", params={"player": "Ana"}).status_code == 400
    mixed = client.get("/advanced/compare", params=[("player", "Ana"), ("player", "Dee")])
    assert mixed.status_code == 400
    ok = client.get("/advanced/compare", params=[("player", "Ana"), ("player", "Cal")]).json()
    assert ok["mixed_roles"] is True
    assert [p["player"] for p in ok["players"]] == ["Ana", "Cal"]


def test_squad_lists_one_clubs_players_with_group_scores(client: TestClient) -> None:
    body = client.get("/advanced/squad/Reds").json()
    assert [p["player"] for p in body["players"]] == ["Ana", "Ben"]
    assert body["players"][0]["groups"]["Defending and duels"] == 90


def test_table_filters_sorts_and_rejects_unknown_metrics(client: TestClient) -> None:
    rows = client.get(
        "/advanced/table", params=[("metric", "vaep"), ("min_percentile", 50)]
    ).json()["rows"]
    assert {r["player"] for r in rows} == {"Ben", "Cal"}
    assert client.get("/advanced/table", params=[("metric", "nope")]).status_code == 400


def test_the_catalogue_carries_repeatability_and_the_scout_lab_match(client: TestClient) -> None:
    body = client.get("/advanced/metrics").json()
    vaep = next(m for m in body["metrics"] if m["slug"] == "vaep")
    assert vaep["noisy"] is True and vaep["scout_lab"] == "Total VAEP"


def test_an_old_build_without_the_insight_is_a_404(client: TestClient) -> None:
    assert client.get("/advanced/insights").status_code == 404


def test_the_insight_is_served_as_built(client: TestClient) -> None:
    example = {
        "player": "Ana",
        "team": "Reds",
        "ea": 80,
        "chain_percentile": 90,
        "best_percentile": 70,
    }
    routes.store.meta["what_ea_rewards"] = {
        "season": "2526",
        "min_minutes": 900,
        "lines": [
            {
                "line": "CB",
                "label": "Centre-backs",
                "n": 300,
                "chain": {"all": 0.45, "within_club": 0.03},
                "best": {"slug": "tackles", "label": "Tackles", "all": 0.3, "within_club": 0.2},
                "least": {"slug": "blocks", "label": "Blocks", "all": -0.1, "within_club": -0.2},
                "top": example,
                "flattered": None,
            }
        ],
    }
    body = client.get("/advanced/insights").json()
    assert body["lines"][0]["chain"]["within_club"] == 0.03
    assert body["lines"][0]["top"]["player"] == "Ana"
    assert body["lines"][0]["flattered"] is None
