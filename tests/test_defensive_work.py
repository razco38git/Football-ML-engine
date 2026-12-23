"""The `defensive_work` sub-rating, and the rule that keeps it out of old seasons.

PitchAPI starts in 2025/26. A season without its figures must be rated exactly
as before -- same composite, same share of EA -- which is what
`supplementary_sub_ratings` promises.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from footballml.players import pitch_defending
from footballml.players.rating import load_config, rate_players

DW = list(pitch_defending.COLUMNS.values())


def _centre_backs(n: int = 120, seed: int = 0, season: str = "2526") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.1, 1.0, n)
    minutes = rng.uniform(900, 3000, n)
    frame = pd.DataFrame(
        {
            "League": "E0",
            "Season": season,
            "Player": [f"P{i}" for i in range(n)],
            "Team": [f"T{i % 20}" for i in range(n)],
            "role": "CB",
            "minutes": minutes,
            "nineties": minutes / 90,
            "interceptions_padj": q + rng.normal(0, 0.2, n),
            "tackles_won_padj": q + rng.normal(0, 0.2, n),
            "fouls_per90": rng.uniform(0.5, 2.0, n),
            "clean_challenge_rate": rng.uniform(0.3, 0.8, n),
            "ball_won_per_foul": rng.uniform(1, 4, n),
            "xg_buildup_share": q * 0.1,
            "xg_buildup_per90": q * 0.3,
            "xg_chain_share": q * 0.1,
            "xg_chain_per90": q * 0.3,
            "xa_per90": rng.uniform(0, 0.1, n),
            "key_passes_per90": rng.uniform(0, 1, n),
            "np_xg_per90": rng.uniform(0, 0.1, n),
            "np_goals_per90": rng.uniform(0, 0.1, n),
            "team_xga_per_match": rng.uniform(0.8, 2.0, n),
            "team_ga_per_match": rng.uniform(0.8, 2.0, n),
            "team_clean_sheet_pct": rng.uniform(0.1, 0.5, n),
            "fifa_overall": 60 + 25 * q + rng.normal(0, 3, n),
        }
    )
    return frame


def _with_dw(frame: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = frame.copy()
    for column in DW:
        out[column] = rng.uniform(0, 5, len(out))
    return out


def test_a_season_without_pitchapi_is_rated_exactly_as_before() -> None:
    """Same composite, same rating and the same share of EA as a config that
    never heard of defensive work."""
    config = load_config()
    without = copy.deepcopy(config)
    for spec in without["positions"].values():
        spec["sub_ratings"].pop("defensive_work", None)
        spec["sub_rating_weights"].pop("defensive_work", None)
    frame = _centre_backs(season="2223")

    new = rate_players(frame, config)
    old = rate_players(frame, without)

    pd.testing.assert_series_equal(new["rating"], old["rating"])
    pd.testing.assert_series_equal(new["composite"], old["composite"])
    pd.testing.assert_series_equal(new["fifa_weight_used"], old["fifa_weight_used"])


def test_without_the_declaration_a_missing_source_would_lean_on_ea() -> None:
    """What `supplementary_sub_ratings` prevents: counted as unmeasured, the
    missing sub-rating would hand EA a fifth more of every older rating."""
    config = load_config()
    undeclared = copy.deepcopy(config)
    undeclared["supplementary_sub_ratings"] = []
    frame = _centre_backs(season="2223")

    leaning = rate_players(frame, undeclared)
    rated = leaning["rated"].astype(bool)

    assert (leaning.loc[rated, "fifa_weight_used"] > config["fifa_weight"]).all()


def test_more_defensive_work_rates_higher_all_else_equal() -> None:
    frame = _with_dw(_centre_backs())
    better = frame.copy()
    better.loc[0, ["pa_clearances_padj", "pa_blocks_padj", "pa_recoveries_padj"]] = 99.0
    better.loc[0, "pa_dribbled_past_padj"] = 0.0
    worse = frame.copy()
    worse.loc[0, ["pa_clearances_padj", "pa_blocks_padj", "pa_recoveries_padj"]] = 0.0
    worse.loc[0, "pa_dribbled_past_padj"] = 99.0

    hi = rate_players(better).loc[0, "sub_defensive_work"]
    lo = rate_players(worse).loc[0, "sub_defensive_work"]

    assert hi > 90
    assert lo < 10
    assert rate_players(better).loc[0, "composite"] > rate_players(worse).loc[0, "composite"]


def test_being_dribbled_past_counts_against() -> None:
    frame = _with_dw(_centre_backs())
    frame[["pa_clearances_padj", "pa_blocks_padj", "pa_recoveries_padj"]] = 1.0
    rated = rate_players(frame)
    ok = rated["rated"].astype(bool)
    r = np.corrcoef(
        rated.loc[ok, "pa_dribbled_past_padj"], rated.loc[ok, "sub_defensive_work"].astype(float)
    )[0, 1]

    assert r < -0.9


def test_the_new_sub_rating_is_a_fifth_of_the_composite() -> None:
    config = load_config()
    for role in ("CB", "FB", "DM", "MID"):
        weights = config["positions"][role]["sub_rating_weights"]
        assert abs(weights["defensive_work"] / sum(weights.values()) - 0.20) < 1e-9
    for role in ("FWD", "AMW", "GK"):
        assert "defensive_work" not in config["positions"][role]["sub_rating_weights"]
    assert config["supplementary_sub_ratings"] == ["defensive_work"]


def test_season_codes_follow_the_download_folders(tmp_path: Path) -> None:
    (tmp_path / "2025").mkdir()
    (tmp_path / "2026").mkdir()
    (tmp_path / "notes").mkdir()

    assert pitch_defending.season_code("2025") == "2526"
    assert pitch_defending.downloaded_seasons(tmp_path) == {"2526": "2025", "2627": "2026"}
    assert pitch_defending.downloaded_seasons(tmp_path / "absent") == {}


def test_nothing_on_disk_leaves_the_ratings_alone(tmp_path: Path) -> None:
    rated = rate_players(_centre_backs())

    again = pitch_defending.rerate(rated, tmp_path / "absent")
    attached = pitch_defending.attach(rated, tmp_path / "absent")

    assert again is rated
    assert attached[DW].isna().all().all()
    pd.testing.assert_series_equal(attached["rating"], rated["rating"])
