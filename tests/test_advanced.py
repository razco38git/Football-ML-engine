"""Advanced metrics: values, percentiles, and what they must never do."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footballml.ingest import pitchapi
from footballml.players import advanced


def _linked(n: int = 10) -> pd.DataFrame:
    """A season of ``n`` outfield players of one role, each with 900 measured minutes."""
    return pd.DataFrame(
        {
            "League": "E0",
            "Season": "2627",
            "Player": [f"P{i}" for i in range(n)],
            "Team": "T",
            "role": "CB",
            "rated": True,
            "minutes": 900,
            "pa_minutes": 900.0,
            "pa_adv_minutes": 900.0,
            "pa_creation_minutes": 900.0,
            "pa_opp_share_minutes": 450.0,  # average opponent share 0.5
            "pa_tackles": np.arange(n, dtype=float) + 1,
            "pa_dispossessed": np.arange(n, dtype=float) + 1,
            "pa_passes_ok": 80.0,
            "pa_passes": 100.0,
        }
    )


def _metric(slug: str) -> advanced.Metric:
    return next(m for m in advanced.METRICS if m.slug == slug)


def test_slugs_are_unique_and_every_column_a_metric_reads_is_produced() -> None:
    slugs = [m.slug for m in advanced.METRICS]
    assert len(slugs) == len(set(slugs))
    produced = (
        set(pitchapi.COUNT_STATS.values())
        | set(pitchapi.ADVANCED_FIELDS)
        | {c for pair in pitchapi.RATIO_STATS.values() for c in pair}
        | set(pitchapi.PHYSICAL_STATS.values())
        | {"minutes", "adv_minutes", "creation_minutes", "physical_minutes", "shots_faced"}
    )
    for m in advanced.METRICS:
        assert m.top in produced, f"{m.slug} reads {m.top!r}, which the reader never produces"
        assert m.bottom in produced | {""}, f"{m.slug} divides by unknown {m.bottom!r}"
        assert m.group in advanced.GROUPS


def test_every_metric_has_a_definition_in_plain_words() -> None:
    for m in advanced.METRICS:
        assert len(m.definition) > 20, m.slug


def test_per_90_needs_the_minutes_floor() -> None:
    frame = _linked(3)
    frame.loc[0, "pa_adv_minutes"] = 100.0  # under MIN_MINUTES
    v = advanced._value(frame, _metric("dispossessed"))
    assert np.isnan(v.iloc[0])
    assert v.iloc[1] == pytest.approx(2 / 900 * 90)


def test_a_percentage_needs_enough_attempts() -> None:
    frame = _linked(2)
    frame.loc[0, "pa_passes"] = 10.0
    v = advanced._value(frame, _metric("pass_acc"))
    assert np.isnan(v.iloc[0])
    assert v.iloc[1] == pytest.approx(80.0)


def test_defending_is_scaled_to_a_side_with_half_the_ball() -> None:
    frame = _linked(2)
    frame.loc[1, "pa_opp_share_minutes"] = 630.0  # opponent had 70% of the ball
    v = advanced._value(frame, _metric("tackles"))
    plain = frame["pa_tackles"] / 900 * 90
    assert v.iloc[0] == pytest.approx(plain.iloc[0])  # 50%: unchanged
    assert v.iloc[1] == pytest.approx(plain.iloc[1] * 0.5 / 0.7)  # 70%: credited less


def test_the_possession_adjustment_is_bounded() -> None:
    frame = _linked(1)
    frame["pa_opp_share_minutes"] = 0.0  # would divide by zero unclamped
    assert np.isfinite(advanced._adjust(frame).iloc[0])
    assert advanced._adjust(frame).iloc[0] == pytest.approx(0.5 / 0.30)


def test_lower_is_better_metrics_rank_the_other_way() -> None:
    out = advanced.build_season_values(_linked(10))
    # The player who was dispossessed least ranks highest.
    assert out["dispossessed__p"].iloc[0] > out["dispossessed__p"].iloc[9]
    # The player who tackled most ranks highest.
    assert out["tackles__p"].iloc[9] > out["tackles__p"].iloc[0]
    assert out["tackles__p"].max() == 99


def test_percentiles_ignore_unrated_players_and_keepers_rank_apart() -> None:
    frame = _linked(6)
    frame.loc[5, "rated"] = False
    frame.loc[0, "role"] = "GK"
    out = advanced.build_season_values(frame)
    assert np.isnan(out["tackles__p"].iloc[5])  # unrated: not ranked, not in the pool
    assert np.isnan(out["tackles__p"].iloc[0])  # a keeper has no outfield percentile


def test_percentiles_are_within_role_and_season() -> None:
    a, b = _linked(5), _linked(5)
    b["role"] = "FWD"
    b["pa_tackles"] = 100.0  # every forward tackles a lot; irrelevant to the centre backs
    out = advanced.build_season_values(pd.concat([a, b], ignore_index=True))
    assert out["tackles__p"].iloc[:5].max() == 99 and out["tackles__p"].iloc[:5].min() < 30


def test_repeatability_marks_a_metric_that_does_not_repeat() -> None:
    rng = np.random.default_rng(0)
    n = 60
    base = rng.normal(size=n)
    rows = []
    for season in ("2526", "2627"):
        rows.append(
            pd.DataFrame(
                {
                    "Player": [f"P{i}" for i in range(n)],
                    "Season": season,
                    "role": "CB",
                    "rated": True,
                    "minutes": 900,
                    "tackles": base + rng.normal(size=n) * 0.01,  # repeats
                    "dispossessed": rng.normal(size=n),  # does not
                }
            )
        )
    frame = pd.concat(rows, ignore_index=True)
    values = frame.reindex(columns=[m.slug for m in advanced.METRICS])
    values["tackles"], values["dispossessed"] = frame["tackles"], frame["dispossessed"]
    r = advanced.repeatability(values, frame, "2526", "2627")
    assert r["tackles"] > 0.95
    assert r["dispossessed"] < advanced.NOISY_BELOW


def test_link_maps_club_names_through_shared_players() -> None:
    ours = pd.DataFrame(
        {
            "League": ["E0"] * 3,
            "Team": ["Man United"] * 3,
            "Player": ["Bruno Fernandes", "Casemiro", "Rasmus Hojlund"],
            "Season": "2627",
        }
    )
    totals = pd.DataFrame(
        {
            "League": ["E0"] * 3,
            "player_id": [1, 2, 3],
            "Player": ["Bruno Fernandes", "Casemiro", "Rasmus Højlund"],
            "team_id": [7] * 3,
            "pa_team": ["Manchester United"] * 3,
            "minutes": [900.0, 800.0, 700.0],
        }
    )
    out = advanced.link(totals, ours)
    assert out["pa_minutes"].tolist() == [900.0, 800.0, 700.0]


def test_building_never_changes_the_ratings_it_reads() -> None:
    ratings = _linked(4).assign(rating=[60, 70, 80, 90])
    before = ratings.copy()
    table, _ = advanced.build(ratings, {})
    assert table.empty
    pd.testing.assert_frame_equal(ratings, before)
