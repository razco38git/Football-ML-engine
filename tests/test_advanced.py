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


def test_a_figure_that_repeats_carries_more_of_the_group_score() -> None:
    weights = advanced.score_weights({"tackles": 0.8, "blocks": 0.1, "clearances": -0.2})
    assert weights["tackles"] == pytest.approx(0.8)
    assert weights["clearances"] == 0.0  # worse than chance: no information
    # Unmeasured figures take the median of the measured ones, not 0 and not 1.
    assert weights["interceptions"] == pytest.approx(0.1)
    score = advanced.group_score({"tackles": 90.0, "blocks": 10.0}, weights)
    assert score == pytest.approx((90 * 0.8 + 10 * 0.1) / 0.9)


def test_a_group_score_skips_unmeasured_figures_and_needs_some_weight() -> None:
    w = {"a": 0.5, "b": 0.5, "c": 0.0}
    assert advanced.group_score({"a": 80.0, "b": None, "c": 10.0}, w) == pytest.approx(80.0)
    assert advanced.group_score({"c": 10.0}, w) is None
    assert advanced.group_score({"a": float("nan")}, w) is None


def test_every_discipline_figure_points_the_same_way() -> None:
    """Fouls won once sat here beside fouls committed, so the group averaged a thing
    to avoid with a thing to seek and rewarded a player for being kicked."""
    group = [m for m in advanced.METRICS if m.group == "Discipline and errors"]
    assert group, "the group exists"
    assert all(not m.higher_is_better for m in group)
    assert next(m for m in advanced.METRICS if m.slug == "fouled").group != "Discipline and errors"


def test_a_figure_the_source_left_flat_gets_no_percentile() -> None:
    """PitchAPI once sent "errors leading to a shot" as zero for every player, which
    ranked them all equal and dragged every discipline score to the middle."""
    frame = _linked(10)
    frame["pa_fouls"] = 0.0
    out = advanced.build_season_values(frame)
    assert out["fouls"].eq(0).all()  # the value is still shown
    assert out["fouls__p"].isna().all()  # but no rank is invented from it
    assert out["tackles__p"].notna().all()


def _clubs(n_clubs: int = 8, per_club: int = 8) -> pd.DataFrame:
    """Centre-backs at clubs of different strength.

    xG chain rises with the club, EA with the club *and* the player, and
    interceptions with the player only -- so inside a club, only interceptions
    should still track EA.
    """
    rng = np.random.default_rng(0)
    rows = []
    for c in range(n_clubs):
        for p in range(per_club):
            skill = rng.normal()
            row = {
                "Season": "2526",
                "Player": f"C{c}P{p}",
                "Team": f"Club{c}",
                "role": "CB",
                "minutes": 2000,
                "fifa_overall": 70 + 3 * c + 3 * skill,
                "xg_chain__p": 10 * c + rng.normal(),
                "interceptions__p": 50 + 20 * skill,
                "clearances__p": rng.normal(),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def test_what_ea_rewards_separates_the_player_from_the_club() -> None:
    repeat = {"interceptions": 0.8, "clearances": 0.8}
    found = advanced.what_ea_rewards(_clubs(), repeat)
    assert found is not None and found["season"] == "2526"
    (cb,) = found["lines"]
    # Involvement looks strong across the league and is nothing within a club.
    assert cb["chain"]["all"] > 0.5
    assert abs(cb["chain"]["within_club"]) < 0.3
    assert cb["best"]["slug"] == "interceptions"
    assert cb["best"]["within_club"] > 0.8
    assert cb["top"]["ea"] == round(_clubs()["fifa_overall"].max() - 0.5)


def test_a_noisy_figure_cannot_be_the_answer() -> None:
    found = advanced.what_ea_rewards(_clubs(), {"interceptions": 0.1, "clearances": 0.8})
    assert found is not None
    assert found["lines"][0]["best"]["slug"] == "clearances"


def test_no_ea_column_means_no_insight() -> None:
    assert advanced.what_ea_rewards(_clubs().drop(columns="fifa_overall"), {}) is None


def test_a_figure_measured_for_few_of_the_position_cannot_be_its_answer() -> None:
    """Long-ball accuracy topped the forwards on the 42% who play long balls at all."""
    frame = _clubs()
    # A perfect signal, but only for a third of the players.
    frame["long_acc__p"] = frame["interceptions__p"].where(frame.index % 3 == 0) + 1
    repeat = {"interceptions": 0.8, "clearances": 0.8, "long_acc": 0.8}
    found = advanced.what_ea_rewards(frame, repeat)
    assert found is not None
    slugs = [x["slug"] for x in found["lines"][0]["leaders"]]
    assert "long_acc" not in slugs
    assert slugs[0] == "interceptions"


def test_a_lower_is_better_figure_is_named_the_right_way_round() -> None:
    frame = _clubs()
    frame["fouls__p"] = frame["interceptions__p"]  # better players foul less
    found = advanced.what_ea_rewards(frame, {"fouls": 0.8, "clearances": 0.8})
    assert found is not None
    assert found["lines"][0]["best"]["label"] == "Fewer fouls committed"
