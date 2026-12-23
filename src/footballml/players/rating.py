"""The 0-99 player rating.

Four steps, each of which can be inspected on its own:

1. **Percentiles.** Every per-90 metric is ranked within its position group and
   season. This is what makes the rating comparable: a defender is only ever
   measured against defenders, and a high-scoring season inflates nobody because
   everyone's percentile moves together.
2. **Sub-ratings.** Percentiles combine into named groups -- finishing,
   creation, involvement -- using weights from ``config/player_rating.yaml``.
   These are what the UI shows as attribute bars.
3. **Shrinkage.** The composite is pulled toward the position mean in proportion
   to how little the player has played. Without it the leaderboard fills with
   players who had one good afternoon.
4. **Scale.** The shrunk composite's percentile maps onto 0-99 through the
   anchors in the config.

A fifth step sits outside those four: the scaled performance rating is blended
with EA's overall, half and half, by ``_blend_with_fifa``. ``rating`` is that
blend; ``performance_rating`` is the number this module computes on its own, and
both are carried so a reader can see which half is doing the work.

Everything debatable is a number in the YAML, not a decision buried in code.

.. note::
    **What this can and cannot see.** Goalkeepers *are* rated, on save
    percentage, goals against, clean sheets and penalties saved -- 72% of a
    keeper's composite is shot-stopping. Outfield defending is real too:
    possession-adjusted interceptions and tackles carry 62% of a centre-back's
    composite and reach 92% of them, via FBref.

    What is genuinely missing is anything needing event-level data -- every
    touch with its location and outcome. So there is no xThreat, no VAEP, no
    carries or progressive actions, no duels, no post-shot xG, and no
    open-play/set-piece split. Those are not gaps in the method but in the
    sources: Understat and FBref publish season aggregates, and no weighting of
    aggregates reconstructs them.

    The consequence worth knowing: defending is measured by *volume* of
    defensive actions, not by their quality or by chances prevented. A
    centre-back who positions well and rarely needs to tackle rates below one
    who tackles constantly. Measured against next-season goals conceded, the
    defence line reaches -0.48 where squad overall reaches -0.52 -- the defence
    number is the weaker of the two, and the match model has learned to
    discount it.

    Van Dijk is the clearest case and worth stating plainly, because it looks
    like a bug and is not. His interception share is respectable and swings
    with his role (15th to 80th percentile across his Liverpool seasons); his
    *tackles won* share sits at the 3rd to 10th percentile in every one of
    them, and tackles carry 2.5 of the 6.0 defending weight. He does not
    tackle because he does not have to. Two fixes were measured and both made
    the rating worse, which is why neither was taken:

    ====================================  =========  ========
    centre-back defending weights         def > GA   Van Dijk
    ====================================  =========  ========
    int 3.0 + tackles 2.5 (this)            -0.439     77
    tackles halved                          -0.433     83
    interceptions only                      -0.426     92
    one combined ball-winning metric        -0.430     73
    ====================================  =========  ========

    Tackles are the *better* half, not the worse one: dropping them raises Van
    Dijk fifteen points and costs the only thing the number is for. The limit
    is the data. Aerial duels would settle it and FBref no longer publishes
    them -- see :data:`footballml.players.fbref.MISC_COLUMNS`.

    Partly addressed, and worth knowing how far. `defending` now carries two
    *quality* terms beside the volume ones -- what share of a player's
    challenges ended with the ball rather than a free kick, and how much he
    wins per foul given away. Van Dijk is 3rd to 11th percentile on volume and
    70th to 97th on those, which is the whole complaint in two numbers, and his
    published rating moves 79 to 82 across his Liverpool seasons.

    It is a proxy, not the measurement anyone would choose. FBref strips tackle
    *attempts* from player rows, so a true success rate is out of reach and a
    foul stands in for a failed challenge. Three things that would settle it
    outright are not available at player level in any of the 65 cached
    league-seasons: tackle success rate, passing accuracy and clearances are
    served at 4% -- the squad summary rows only -- and aerial duels and
    recoveries are absent from the HTML entirely.

    The `playing_time` table was probed for the same reason and rejected on
    measurement. It *is* served, with goals conceded on the pitch and an
    On-Off column, but neither works: on-pitch goals conceded varies nearly
    twice as much between clubs as within them, so it says which side a player
    turns out for, and On-Off is wildest for exactly the ever-presents it would
    need to judge -- a median absolute value of 1.25 for players who sat out
    fewer than four matches, against 0.44 for those who sat out fourteen, with
    one reading of 30.29.

    Where a metric is missing rather than merely crude, the rating now says
    so instead of filling the gap: see :data:`MIN_METRIC_COVERAGE` and
    :data:`MAX_MISSING_WEIGHT`. 2014/15 centre-backs carry no defending score
    at all, and 2015/16 goalkeepers are not rated, because FBref served no
    ``misc`` table for the first and no ``keeper`` table for the second.

    And where most of a role is missing, the rating now says how much. Refusing
    the sub-rating was only half the job: the composite renormalised over what
    survived and was published at the usual 50/50, so a 2014/15 centre back was
    ranked on his passing and his goals -- 38% of what the role means -- and
    presented as though the rest had been weighed. ``measured_share`` carries
    that fraction through to the blend, which leans on EA in proportion to it;
    ``fifa_weight_used`` records where it landed. The seasons affected:

        CB 38%   FB 62%   DM 80%   MID 80%   AMW 92%   FWD 100%

    This does not rescue a famous season, and should not be sold as though it
    might. Leicester are 15th in 2015/16 team strength and move by less than a
    point, because EA's own FC16 ratings put that squad **18th of 20** -- below
    Watford and Aston Villa -- and the bookmakers said 5000-1. A squad-quality
    rating that liked Leicester in 2015/16 would be the broken one. What the
    correction fixes is the *ordering of defenders within* those two seasons,
    which was decided by attacking output.

    The larger limit is not fixable here and belongs on the page. Correlated
    against EA's next-edition move, the rating tracks forwards at 0.15 and
    goalkeepers at 0.23, but centre backs, full backs and midfielders at
    0.04-0.06, in *every* season. The cause is the stripped FBref tables
    described in :mod:`footballml.players.fbref`: the rating is better at
    attackers because the data is.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from footballml.data import PROJECT_ROOT

logger = logging.getLogger(__name__)

RATING_CONFIG = PROJECT_ROOT / "config" / "player_rating.yaml"

#: Position groups with no configured rating, keyed to the reason shown to
#: users. Empty now that FBref supplies goalkeeping stats, but kept as the
#: mechanism for refusing to invent a number when data is missing.
UNRATED_GROUPS: dict[str, str] = {}


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Read the rating configuration."""
    return yaml.safe_load((path or RATING_CONFIG).read_text(encoding="utf-8"))


def percentile_within(
    df: pd.DataFrame, metric: str, by: list[str], higher_is_better: bool = True
) -> pd.Series:
    """Rank a metric into 0-1 percentiles within each group.

    Uses average ranking so tied players share a percentile, and normalises by
    the group size so groups of different sizes stay comparable.
    """
    ranked = df.groupby(by, observed=True)[metric].rank(pct=True, method="average")
    return ranked if higher_is_better else 1.0 - ranked


#: How much of a sub-rating's configured weight may be missing before the
#: sub-rating is refused rather than computed from what is left.
#:
#: Half. A metric or two short of a well-specified group is the case the 0.5
#: fill was written for, and renormalising over the rest is honest there. Most
#: of the group missing is a different situation entirely -- see `_weighted`.
MAX_MISSING_WEIGHT = 0.5

#: How much of a (role, season) pool a metric must cover to count as present.
#:
#: A percentile is a ranking against peers, and a peer with no value is filled
#: with 0.5 -- fine for the odd player, meaningless when most of the pool is
#: filled that way. FBref served only La Liga's `misc` table for 2015/16, so
#: interceptions and tackles reached 16-22% of each outfield pool: the Spanish
#: players spread out and everyone else sat on the median, which is how that
#: season's centre-back defending came back with a spread of 9 against ~20
#: everywhere else. Coverage in this dataset is bimodal -- every other
#: role-season-metric is at 87% or above -- so the threshold has plenty of room
#: either side of it.
MIN_METRIC_COVERAGE = 0.5

#: Warnings already emitted, so a message fires once per run rather than once
#: per (role, season) group -- 66 groups would bury it.
_WARNED: set[str] = set()


def _warn_once(message: str, *args: object) -> None:
    key = message % args
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning("%s", key)


def usable_weights(
    frame: pd.DataFrame, weights: dict[str, float]
) -> tuple[dict[str, float], float]:
    """Which weighted columns carry enough data, and what share of the weight they are.

    Split out of :func:`_weighted` because the share is worth more than the
    warning it used to produce. It says how much of a role's definition the
    season actually supports, and `rate_players` passes that on to the blend:
    a rating built from 38% of what the role means should not be trusted like
    one built from all of it. See `measured_share` there.

    Returns the usable subset and the fraction of total absolute weight it
    accounts for -- 1.0 when everything is present, 0.0 when nothing is.
    """
    usable = {
        c: w
        for c, w in weights.items()
        if c in frame.columns and w != 0 and frame[c].notna().mean() >= MIN_METRIC_COVERAGE
    }
    total = sum(abs(w) for w in weights.values() if w != 0)
    if not total:
        return usable, 0.0
    return usable, sum(abs(w) for w in usable.values()) / total


def _weighted(
    frame: pd.DataFrame,
    weights: dict[str, float],
    max_missing_weight: float = MAX_MISSING_WEIGHT,
) -> pd.Series:
    """Weighted mean of percentile columns, ignoring any that are absent.

    A **negative weight means lower is better**: the percentile is flipped and
    the magnitude used as the weight. That is how ``goals_against_per90: -2.0``
    and ``fouls_per90: -0.5`` are expressed. Subtracting them instead would both
    corrupt the normaliser and let a metric drag a sub-rating below zero.

    Missing values default to 0.5 -- the middle of the distribution -- so a
    player with one unavailable metric is treated as average on it rather than
    worst.
    """
    # A column that is mostly missing carries little information, and filling
    # it with 0.5 would drag every player toward the middle of a sub-rating
    # while looking like a contribution. FBref serves several of its tables
    # with the values stripped -- headers present, cells empty -- so this is
    # not hypothetical: without the guard, ~25 empty columns quietly diluted
    # the metrics that did have data. See `MIN_METRIC_COVERAGE` for why the bar
    # is a share of the pool rather than "any value at all".
    usable, measured = usable_weights(frame, weights)

    # Skipping quietly is how a third of the centre-back defending weight went
    # missing unnoticed: `recoveries_per90` and `recoveries_padj` were weighted
    # 1.5 each in the config but never built, so `defending` silently reduced to
    # interceptions and tackles. Name what was dropped and how much weight went
    # with it, once per distinct set rather than once per group.
    dropped = {c: w for c, w in weights.items() if w != 0 and c not in usable}
    share = 1.0 - measured
    if dropped:
        _warn_once(
            "Ignoring %d configured metric(s) with no data (%.0f%% of the weight): %s",
            len(dropped),
            100 * share,
            ", ".join(sorted(dropped)),
        )

    # What is left has to be most of what was asked for. Renormalising over a
    # small remainder does not recover the sub-rating, it replaces it: with no
    # FBref `misc` table for 2014/15, centre-back defending kept only
    # `fouls_per90` -- a *negative* weight -- so 92% of the weight went missing
    # and the survivor ranked defenders by who fouled least. That is worse than
    # admitting the number cannot be computed, because it looks like defending.
    if not usable or share > max_missing_weight:
        return pd.Series(np.nan, index=frame.index)

    total = sum(abs(w) for w in usable.values())

    # The same rule, applied per *player* rather than per column.
    #
    # The guard above asks whether a metric covers enough of the pool to mean
    # anything. It cannot see a player who is missing from a column the rest of
    # the pool fills, and `fillna(0.5)` then handed that player the exact
    # middle of every distribution -- which for a centre-back missing all five
    # defending inputs published a defending rating of precisely 50 out of 100,
    # invented end to end. Thirty of 402 centre-backs in 2025/26 were scored
    # that way, Gabriel and Bremer and Konsa among them: first-choice defenders
    # whose only problem was that their name is spelled differently by two
    # sources.
    #
    # So: a missing metric is absent evidence, the rest is renormalised over
    # what is actually there, and a player missing more than
    # `max_missing_weight` of it comes back blank. That is the philosophy this
    # function already states for columns; a row deserves the same reading.
    # Where nothing is missing -- the overwhelming majority -- the arithmetic is
    # unchanged, because `present` equals `total`.
    # Started from a zero Series rather than the implicit integer 0: `usable` is
    # non-empty by the guard above, so the sums are Series either way, but the
    # explicit start is what makes that true of the *type* as well.
    nothing = pd.Series(0.0, index=frame.index)
    present = sum(
        (frame[c].notna().astype(float) * abs(w) for c, w in usable.items()), start=nothing
    )
    stacked = sum(
        ((frame[c] if w > 0 else 1.0 - frame[c]).fillna(0.0) * abs(w) for c, w in usable.items()),
        start=nothing,
    )
    measured_share = present / total
    return (stacked / present.replace(0.0, np.nan)).where(
        measured_share >= 1.0 - max_missing_weight
    )


def _season_weights(
    frame: pd.DataFrame, weights: dict[str, float], config: dict[str, Any]
) -> dict[str, float]:
    """The sub-rating weights a (role, season) block is judged on.

    A *supplementary* sub-rating comes from a source that covers only some
    seasons (`defensive_work` needs PitchAPI, which starts in 2025/26). Where a
    season has none of it, it is left out of the weights entirely rather than
    counted as unmeasured. Counting it would raise EA's share of every earlier
    rating through `measured_share`, and a gap in what a source offers is not a
    gap in what the season measured. Left out, those seasons are rated exactly
    as before: the remaining weights renormalise to their old proportions.
    """
    supplementary = set(config.get("supplementary_sub_ratings", ()))
    return {
        name: weight
        for name, weight in weights.items()
        if name not in supplementary
        or (name in frame.columns and frame[name].notna().mean() >= MIN_METRIC_COVERAGE)
    }


def _peak_over_rated_sub_ratings(
    work: pd.DataFrame, config: dict, present: list[str] | None = None
) -> pd.Series:
    """Each player's best sub-rating, among the ones his role is rated on.

    Among, not over all of them. A sub-rating weighted zero is defined but not
    published -- that is how the config can hold `team_defence` for full backs
    and `workload` for keepers while the sweep that would switch them on is
    still pending -- and a plain `max` over every defined column quietly broke
    that, because a weight of zero keeps a term out of the composite but not
    out of the peak.

    It was not a theoretical hole. Rebuilding with `team_defence` defined at
    zero weight for full backs moved 807 of 3,904 of them, by up to 4 points,
    with no full-back weight and no full-back sub-rating changed: a left back
    at a mean-defence club was being credited for being "outstanding" at his
    club's clean sheets. `usable_weights` already filters `w != 0` for the
    composite, and this makes the peak agree with it.

    Args:
        work: The in-progress frame, carrying ``role`` and the ``sub_*``
            columns.
        config: The rating configuration.
        present: The ``sub_*`` columns to consider. Defaults to every one the
            frame carries.

    Returns:
        A float series on ``work``'s index, NaN where the role is rated on
        nothing.
    """
    if present is None:
        present = [c for c in work.columns if c.startswith("sub_")]
    peak = pd.Series(np.nan, index=work.index)
    for group, block in work.groupby("role", observed=True, sort=False):
        spec = config["positions"].get(group)
        if spec is None:
            continue
        rated_on = [
            f"sub_{name}"
            for name, weight in spec["sub_rating_weights"].items()
            if weight != 0 and f"sub_{name}" in present
        ]
        if rated_on:
            peak.loc[block.index] = block[rated_on].astype(float).max(axis=1)
    return peak


def rate_players(players: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Compute ratings for every eligible player-season.

    Args:
        players: Output of :func:`footballml.players.ingest.fetch_player_seasons`.
        config: Parsed rating config. Loaded from disk when omitted.

    Returns:
        ``players`` plus ``rating`` (0-99), ``composite`` (0-1 before scaling),
        each ``sub_*`` rating, and ``rated`` / ``unrated_reason`` flags.
    """
    config = config or load_config()
    min_minutes = config["min_minutes"]
    k = float(config["shrinkage_nineties"])

    df = players.copy()
    # Ratings are computed per role. `role` carries the five outfield roles plus
    # goalkeeper and comes from EA positions; without a FIFA export we fall back
    # to Understat's coarse GK/D/M/F, which cannot tell a centre-back from a
    # full-back but still rates everyone.
    if "role" not in df.columns:
        from footballml.players.fifa import FALLBACK_ROLE

        df["role"] = df["position_group"].map(FALLBACK_ROLE)
    df["rated"] = False
    df["unrated_reason"] = pd.Series([None] * len(df), dtype="object")

    df.loc[df["role"].isna(), "unrated_reason"] = "No position recorded"
    for unrated_role, reason in UNRATED_GROUPS.items():
        df.loc[df["role"] == unrated_role, "unrated_reason"] = reason
    df.loc[(df["minutes"] < min_minutes) & df["unrated_reason"].isna(), "unrated_reason"] = (
        f"Under {min_minutes} minutes played"
    )

    # Percentiles need a real distribution behind them. Drop pools too small to
    # provide one -- in practice the season currently in progress.
    min_group = int(config.get("min_group_size", 0))
    if min_group:
        qualified = df[df["unrated_reason"].isna()]
        sizes = qualified.groupby(["role", "Season"], observed=True).size()
        sparse = {key for key, size in sizes.items() if size < min_group}
        if sparse:
            keys = list(zip(df["role"], df["Season"], strict=True))
            too_small = pd.Series([k in sparse for k in keys], index=df.index)
            df.loc[too_small & df["unrated_reason"].isna(), "unrated_reason"] = (
                f"Fewer than {min_group} comparable players this season"
            )
            logger.info("Skipped %d sparse position-season pools", len(sparse))

    eligible = df["unrated_reason"].isna()
    if not eligible.any():
        logger.warning("No eligible players to rate")
        return df

    work = df[eligible].copy()
    by = ["role", "Season"]

    # --- 1 & 2: percentiles into sub-ratings -------------------------------
    # Declared from the config up front, in config order, and insertion-ordered
    # rather than a set. Three reasons, all about the column layout being the
    # same on every run: a set iterates in string-hash order, which Python
    # randomises per process, so two builds of identical data wrote the same
    # numbers under a different layout; discovering the columns as the groups
    # are walked would make the layout depend on which (role, season) came
    # first; and each column needs to start as plain float64, because assigning
    # a nullable Float64 block into one another group created as float64 raises.
    sub_columns: dict[str, None] = {
        f"sub_{name}": None for spec in config["positions"].values() for name in spec["sub_ratings"]
    }
    for column in sub_columns:
        work[column] = np.nan
    composites = pd.Series(np.nan, index=work.index)
    # How much of each role's definition the season actually supports. Carried
    # to `_blend_with_fifa`, which leans on EA in proportion to what is missing.
    measured_shares = pd.Series(np.nan, index=work.index)

    # Per role *and season*, not per role. `_weighted` drops a metric with no
    # data anywhere in the frame it is handed, and renormalises what is left --
    # but handed a whole role's twelve seasons it only ever sees the metric as
    # present, so a season where nobody has it falls through to the
    # fill-with-0.5 path instead. FBref serves no `misc` table at all for
    # 2014/15 and only La Liga's for 2015/16, which meant every centre-back in
    # those two seasons shared one invented defending score: the spread across
    # the pool was 2.3 points against ~20 in every other season, and defending
    # is 62% of a centre-back's composite. Splitting by season puts the guard
    # where the data actually varies. Percentiles are already ranked within
    # (role, season), so no other number moves.
    for (group, _season), block in work.groupby(by, observed=True, sort=False):
        spec = config["positions"].get(group)
        if spec is None:
            continue
        sub_values: dict[str, pd.Series] = {}
        for sub_name, metrics in spec["sub_ratings"].items():
            percentiles = pd.DataFrame(
                {
                    metric: percentile_within(block, metric, by)
                    for metric in metrics
                    if metric in block.columns
                }
            )
            sub_values[sub_name] = _weighted(percentiles, metrics)

        # `.astype(float)` on every assignment below, and it is load-bearing.
        # The ingest hands over nullable Float64 columns, so a group whose
        # metrics are all absent comes back as a Float64 block of pd.NA --
        # which pandas refuses to write into the plain float64 column the
        # previous group created. Reading the same data back from CSV flattens
        # the dtypes and hides it, so a dry run against the built file cannot
        # catch this; only the real pipeline can.
        for sub_name, values in sub_values.items():
            work.loc[block.index, f"sub_{sub_name}"] = values.astype(float)

        # No floor here, unlike the metric calls above. A missing *metric* is
        # absent evidence and renormalising over a sliver of what was asked for
        # invents a number; a missing *sub-rating* has already been refused on
        # that ground, and renormalising over the rest is what the sub-rating
        # weights are for. Refusing again would drop every 2014/15 centre-back
        # -- defending is 62% of the composite -- and with them EA's half of
        # their rating, which is present and is the better half for a defender
        # anyway. What is left is weaker, visibly so: `sub_defending` comes
        # back blank rather than as a plausible 50.
        frame = pd.DataFrame(sub_values)
        weights = _season_weights(frame, spec["sub_rating_weights"], config)
        composite = _weighted(frame, weights, max_missing_weight=1.0)
        # The share of the role's definition that survived, for this pool. A
        # 2014/15 centre back keeps 38% of his: `defending` is 62% of the
        # composite and FBref served no `misc` table that season, so what is
        # left is passing and goals. The composite is still published -- see
        # the note above on why refusing twice is wrong -- but it is published
        # with how much of it was measured, and the blend reads that.
        _, measured = usable_weights(frame, weights)
        measured_shares.loc[block.index] = measured

        # Discipline only ever costs: a clean player is not rewarded, a
        # frequently sent-off one is penalised.
        discipline = config.get("discipline", {})
        if discipline:
            penalties = pd.DataFrame(
                {
                    metric: percentile_within(block, metric, by, higher_is_better=False)
                    for metric in discipline["metrics"]
                    if metric in block.columns
                }
            )
            if not penalties.empty:
                score = _weighted(penalties, discipline["metrics"])
                weight = float(discipline["weight"])
                # Guarded like the peak blend below, and for the same reason.
                # `_weighted` returns all-NaN when the cards are missing or
                # cover less than half the pool, and an unguarded blend would
                # multiply every composite in the block by that -- unrating a
                # whole role-season over a 3% term. Cards are served for every
                # season in this dataset, so this has never fired; it is the
                # kind of thing that fires the first time a source changes.
                blended = np.where(
                    score.notna(),
                    composite * (1 - weight) + score * weight,
                    composite,
                )
                composite = pd.Series(blended, index=block.index)

        composites.loc[block.index] = composite.astype(float)

    work["composite_raw"] = composites
    work["measured_share"] = measured_shares

    # Credit being outstanding at something, not just being tidy at everything.
    #
    # A weighted mean of percentiles cannot distinguish a player who is 97th
    # percentile at the thing his position exists for from one who is middling
    # across the board, and it ranks the second above the first whenever the
    # weights happen to favour what the specialist does not do. Mane's 22-goal
    # 2018/19 rated below his 11-goal 2020/21 for exactly that reason. See
    # `peak_weight` in the config for the sweep behind the number.
    peak_weight = float(config.get("peak_weight", 0.0))
    if peak_weight > 0 and sub_columns:
        present = [c for c in sub_columns if c in work.columns]
        # Per role, and only over the sub-ratings that role is actually rated
        # on. A sub-rating weighted zero is defined but not published -- that
        # is the whole reason the config can hold `team_defence` for full backs
        # and `workload` for keepers while the sweep that would switch them on
        # is still pending -- and taking a plain `max` over every column
        # quietly broke that, because a weight of zero keeps a term out of the
        # composite but not out of the peak.
        #
        # It is not a theoretical hole. Rebuilding with `team_defence` defined
        # at zero weight for full backs moved 807 of 3,904 of them, by up to 4
        # points, with no full-back weight changed and no full-back sub-rating
        # changed: a left back at a mean-defence club was being credited for
        # being "outstanding" at his club's clean sheets. `usable_weights`
        # already filters `w != 0` for the composite; this makes the peak agree
        # with it.
        #
        # Sub-ratings are 0-1 here -- they are only scaled to 0-99 at the very
        # end -- so the peak is already on the composite's own scale.
        peak = _peak_over_rated_sub_ratings(work, config, present)
        # A row with no sub-rating at all keeps its composite rather than being
        # pulled toward a NaN: `max` of an empty row is NaN, and blending that
        # in would silently unrate the player.
        work["composite_raw"] = np.where(
            peak.notna(),
            (1 - peak_weight) * work["composite_raw"] + peak_weight * peak,
            work["composite_raw"],
        )

    # A group whose sub-ratings could not be computed at all -- every 2015/16
    # goalkeeper, because FBref served no `keeper` table that season -- must
    # not come back as a rated player with a blank rating, which is the one
    # outcome `unrated_reason` exists to prevent.
    #
    # But only where there is nothing else. EA's overall is half the published
    # rating and is present for ~95% of these players, so refusing outright
    # would throw away a real number to avoid publishing a missing one, and
    # take every 2015/16 team's goalkeeper line with it. Those players keep a
    # rating from EA alone and a blank `performance_rating`, which is exactly
    # what the two columns are carried separately to show.
    hollow = work["composite_raw"].isna()
    if hollow.any():
        missing = sorted(
            f"{role} {season}"
            for role, season in work.loc[hollow, by].drop_duplicates().itertuples(index=False)
        )
        rescued = hollow & work.get("fifa_overall", pd.Series(np.nan, index=work.index)).notna()
        logger.warning(
            "No usable performance data for %d player-season(s) (%s); %d keep a "
            "rating from EA alone, %d are left unrated",
            int(hollow.sum()),
            ", ".join(missing),
            int(rescued.sum()),
            int((hollow & ~rescued).sum()),
        )
        df.loc[work.index[hollow & ~rescued], "unrated_reason"] = "No performance data this season"
        work = work[~(hollow & ~rescued)]
        if work.empty:
            return df

    # --- 3: shrink toward the positional mean ------------------------------
    work["composite"] = shrink_toward_mean(work, "composite_raw", by, k)

    # --- 4: map onto 0-99 --------------------------------------------------
    # Ranked *within position*, not across all players. Ranking globally lets
    # whichever group has the widest spread dominate both tails: goalkeepers
    # play whole seasons, so shrinkage barely moves them (median weight 0.78
    # against 0.66 for forwards), their composites spread twice as wide, and
    # they took 30% of the top fifty while being 7% of the pool. Midfielders,
    # the most tightly clustered group, were squeezed out at 10% of 21%.
    #
    # Within-position ranking means the best keeper and the best forward land
    # on the same rating, which is both what the eye expects and how EA's own
    # scale behaves.
    work["performance_rating"] = _to_scale(
        work.groupby(by, observed=True)["composite"].rank(pct=True),
        config["scale"],
    )
    work["rating"] = _blend_with_fifa(work, config)
    work["rated"] = True

    # `performance_rating` is carried through alongside the blended `rating` so
    # the two can be compared. Where they disagree is the interesting part: a
    # player well above their EA overall is in form, one well below is coasting
    # on reputation.
    carried = [
        *sub_columns,
        "composite_raw",
        "composite",
        "performance_rating",
        "fifa_on_our_scale",
        "measured_share",
        "fifa_weight_used",
        "rating",
    ]
    for column in carried:
        if column in work.columns:
            df.loc[work.index, column] = work[column]
    df.loc[work.index, "rated"] = True

    # Sub-ratings are nicer to read on the same 0-99 scale as the overall.
    for column in sub_columns:
        df[column] = (df[column] * 99).round().astype("Float64")

    df["rating"] = df["rating"].round().astype("Int64")
    logger.info(
        "Rated %d of %d player-seasons (%d unrated)",
        int(df["rated"].sum()),
        len(df),
        int((~df["rated"]).sum()),
    )
    return df


def shrink_toward_mean(
    frame: pd.DataFrame, column: str, by: list[str], k: float | pd.Series
) -> pd.Series:
    """Empirical-Bayes shrinkage of ``column`` toward its group mean.

    Each value keeps weight ``n / (n + k)`` of itself, where ``n`` is the
    player's 90-minute appearances; the rest comes from the mean of his
    ``by`` group. ``k`` is how many nineties of evidence it takes to be
    trusted halfway.

    ``k`` may be a Series indexed like ``frame``, so the bar can be raised for
    players whose pool measured less of them -- see the unmatched branch of
    :func:`_blend_with_fifa`.
    """
    prior = frame.groupby(by, observed=True)[column].transform("mean")
    n = frame["nineties"].clip(lower=0)
    weight = n / (n + k)
    return weight * frame[column] + (1 - weight) * prior


def _blend_with_fifa(work: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    """Combine the performance rating with EA's overall.

    The two measure genuinely different things and each covers the other's gap.
    EA's rating is balanced across positions by people who watch players, and it
    does not care how many minutes someone played. Ours is grounded in what
    actually happened on the pitch this season, and moves when form does.

    Blending needs care on one point: the two scales are not the same. EA's
    ratings cluster in the sixties and seventies with a long thin top, ours are
    spread by construction. Averaging them raw would let whichever is wider
    dominate, so EA's overall is first mapped onto our scale by percentile --
    within position, so a keeper is compared with keepers.

    Players with no EA entry are not penalised for the gap, but they are shrunk
    toward their role's mean by ``unmatched_shrinkage_nineties``. They have
    strictly less evidence behind them, and left alone they were the most
    extreme ratings in the table: the blend pulls every matched player's
    percentile toward EA's clustered middle, so an unmatched Las Palmas
    centre-back with one strong season out-rated nearly everyone. ~16% of
    rated player-seasons were unmatched, yet they held 11-18 of each season's
    top fifty.
    """
    weight = float(config.get("fifa_weight", 0.0))
    performance = work["performance_rating"]

    if weight <= 0 or "fifa_overall" not in work.columns:
        return performance

    present = work["fifa_overall"].notna()
    if not present.any():
        logger.warning("fifa_weight set but no FIFA ratings matched; using performance only")
        return performance

    group = "role" if "role" in work.columns else "position_group"
    fifa_percentile = work.groupby([group, "Season"], observed=True)["fifa_overall"].rank(pct=True)
    fifa_on_our_scale = _to_scale(fifa_percentile, config["scale"])
    # Kept, not just used. Published as `fifa_on_our_scale`, because without it
    # the page shows three numbers that cannot be reconciled: Chema Andres is
    # EA 63, performance 78, rating 64, and no reader can get 64 out of 63 and
    # 78. The blend is of 78.5 and *49.4* -- EA's 63 is the 1st percentile
    # among 181 defensive midfielders, and that is what 63 means once both
    # numbers are on one scale.
    work["fifa_on_our_scale"] = fifa_on_our_scale.where(present)

    # Lean on EA in proportion to how much of the role we actually measured.
    #
    # A flat 50/50 asserts that the performance half is worth half, whatever
    # went into it. For 2014/15 and 2015/16 that is false by a wide margin:
    # FBref served no `misc` table, so a centre back keeps 38% of his
    # definition and a full back 62%, and the rating was published as though
    # the missing part had been weighed and found average. Wes Morgan, an
    # ever-present title-winning captain, came out at 58 -- ranked on his
    # passing, because his defending was not in the file.
    #
    #     w_eff = weight + (1 - weight) * (1 - measured_share)
    #
    # It reduces to the old behaviour at both ends: a fully measured pool gets
    # `weight` exactly, and a pool with nothing gets 1.0, which is the hollow
    # rule below arrived at by arithmetic instead of a branch. A 2014/15 centre
    # back lands on 0.81.
    share = work["measured_share"] if "measured_share" in work.columns else None
    if share is None:
        effective = pd.Series(weight, index=work.index)
    else:
        # `fillna(1.0)`, not 0: a role with no config spec never enters the
        # loop that sets this, and reading its blank as "nothing was measured"
        # would hand it wholly to EA on the strength of a missing config entry.
        measured = share.astype(float).fillna(1.0).clip(0.0, 1.0)
        shift = float(config.get("unmeasured_shift", 1.0))
        effective = (weight + (1 - weight) * shift * (1 - measured)).clip(weight, 1.0)
    work["fifa_weight_used"] = effective.where(present)

    blended = performance.copy()
    blended[present] = (
        performance[present] * (1 - effective[present])
        + fifa_on_our_scale[present] * effective[present]
    )
    # No performance half to blend: the season's source table was missing for
    # this whole group (see `rate_players`). EA's judgement is the entire
    # rating rather than half of it.
    hollow = present & performance.isna()
    if hollow.any():
        blended[hollow] = fifa_on_our_scale[hollow]

    k = float(config.get("unmatched_shrinkage_nineties", 0.0))
    if k > 0 and (~present).any():
        # The prior is the mean over the whole role-season, matched players
        # included: it is the pool the performance percentile was ranked in.
        #
        # A player with no EA entry cannot lean on EA, so the correction above
        # cannot reach him -- and he is in the same thin pool, with the same
        # 38% of a rating. The pool mean is the only other thing to lean on.
        # `k` is how many nineties it takes to be trusted halfway, so dividing
        # it by the measured share says it takes proportionally more evidence
        # to be trusted when less of the role was measured: unchanged at 1.0,
        # and 4 nineties becomes 10.5 for a 2014/15 centre back.
        nineties: float | pd.Series = k
        if share is not None:
            nineties = k / share.astype(float).fillna(0.0).clip(lower=0.1)
        shrunk = shrink_toward_mean(work, "performance_rating", [group, "Season"], nineties)
        blended[~present] = shrunk[~present]
    logger.info(
        "Blended %d/%d ratings with FIFA at weight %.2f (mean effective %.2f)",
        int(present.sum()),
        len(work),
        weight,
        float(effective[present].mean()),
    )
    return blended


def _to_scale(percentiles: pd.Series, anchors: list[list[float]]) -> pd.Series:
    """Interpolate percentiles onto the 0-99 scale defined by ``anchors``."""
    xs = [float(p) for p, _ in anchors]
    ys = [float(v) for _, v in anchors]
    return pd.Series(
        np.interp(percentiles.to_numpy(dtype="float64"), xs, ys),
        index=percentiles.index,
    )


def latest_ratings(rated: pd.DataFrame) -> pd.DataFrame:
    """One row per player: their most recent rated season.

    Players move clubs mid-season and appear twice; the latest row by season,
    then by minutes, is the best single summary of where they are now.
    """
    ordered = rated.sort_values(["Season", "minutes"], ascending=[False, False])
    return ordered.drop_duplicates(subset=["Player"], keep="first").reset_index(drop=True)
