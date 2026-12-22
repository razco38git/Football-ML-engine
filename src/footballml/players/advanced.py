"""Advanced player metrics: a catalogue, per-90 values, and percentiles within a role.

The rating (OVR) is untouched by anything here. This is a second, *descriptive*
table: for each rated player and season, how much of each measured thing they
did, and how that ranks against players in the same role in the same season. It
is what a profile page, a comparison or a squad table reads.

Why it is not folded into OVR. It was tested twice (see EXPERIMENTS.md): the
metrics exist for two seasons only, so they cannot be validated the way the match
model is, and blended into the rating they moved a squad-strength check by +0.011
with a 90% interval of [-0.004, +0.024] -- no demonstrated effect. They are shown,
not scored.

**Percentile pools.** Percentiles are taken within ``(Season, role)`` among rated
outfield players (goalkeepers in their own pool), and only for players with at
least :data:`MIN_MINUTES` of measured play. A percentile is a rank, scaled 0-99.

**Possession.** Defensive counts depend on how much of the ball the opponent had,
so they are scaled to what the player would have done against a side with half of
it (:func:`_adjust`), the way the better public profiles do.

**Repeatability.** A percentile on a number that does not repeat from one season
to the next says more about luck than about the player. Each metric is measured
for it (season-to-season correlation inside the role) and flagged ``noisy`` when it
falls under :data:`NOISY_BELOW`; the profile shows it, marked, rather than hiding it.

**Group scores** are averages of the group's percentiles *weighted by that
repeatability* (:func:`score_weights`), so a figure that is mostly luck moves the
score little and one that is mostly the player moves it a lot. An equal-weight mean
let defensive VAEP (0.12) count as much as progressive carries (0.77).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from footballml.players.fbref import match_players
from footballml.players.fifa import normalise_name

#: Per-90 values need this many measured minutes, so one cameo cannot top a table.
MIN_MINUTES = 270
#: A percentage needs this many attempts behind it.
MIN_ATTEMPTS = 15
#: Season-to-season correlation under this marks a metric as noisy.
NOISY_BELOW = 0.40
#: Possession adjustment is clamped to this range of the opponent's share.
_SHARE_BOUNDS = (0.30, 0.70)

#: ``kind`` values: per90 | per90_padj | pct | ratio | max.
MINUTE_COLUMNS = ("minutes", "adv_minutes", "creation_minutes", "physical_minutes")

#: Groups shown in this order on the profile. The last two are not outfield groups.
GROUPS = (
    "Value of actions",
    "Finishing",
    "Creating",
    "Build-up",
    "Progression",
    "Passing and dribbling",
    "Defending and duels",
    "Discipline and errors",
    "Physical",
    "Goalkeeping",
)


@dataclass(frozen=True)
class Metric:
    """One measured figure and everything needed to compute and explain it."""

    slug: str
    label: str
    group: str
    top: str  #: numerator column (a PitchAPI total)
    bottom: str  #: minutes column for per90, attempts column for pct/ratio, "" for max
    kind: str
    higher_is_better: bool
    definition: str
    scout_lab: str = ""  #: the Scout Lab figure it matches, if any
    match: str = ""  #: "same" | "close" -- how well it matches that figure
    goalkeeper: bool = False


def _m(slug, label, group, top, bottom, kind, definition, *, up=True, sl="", match="", gk=False):
    return Metric(slug, label, group, top, bottom, kind, up, definition, sl, match, gk)


METRICS: tuple[Metric, ...] = (
    # --- value of every action ------------------------------------------------
    _m(
        "xt",
        "Expected threat",
        "Value of actions",
        "xt",
        "adv_minutes",
        "per90",
        "How much the player's passes and carries raised the chance of the team scoring, "
        "from where the ball started to where it ended.",
        sl="xThreat Created",
        match="same",
    ),
    _m(
        "vaep",
        "VAEP, all actions",
        "Value of actions",
        "vaep",
        "adv_minutes",
        "per90",
        "Every on-ball action valued by how it changed the chance of the team scoring and of "
        "conceding in the next few actions.",
        sl="Total VAEP",
        match="same",
    ),
    _m(
        "vaep_off",
        "VAEP, attacking",
        "Value of actions",
        "vaep_off",
        "adv_minutes",
        "per90",
        "The attacking half of VAEP: what the player's actions added to the "
        "team's chance of scoring.",
        sl="Offensive Action VAEP",
        match="close",
    ),
    _m(
        "vaep_def",
        "VAEP, defensive",
        "Value of actions",
        "vaep_def",
        "adv_minutes",
        "per90",
        "The defensive half of VAEP: what the player's actions took from the "
        "opponent's chance of scoring.",
        sl="Defensive Action VAEP",
        match="close",
    ),
    # --- finishing --------------------------------------------------------------
    _m(
        "np_xg",
        "Non-penalty xG",
        "Finishing",
        "np_xg",
        "minutes",
        "per90",
        "The quality of the shots taken, as the chance each had of being a "
        "goal, penalties left out.",
        sl="npxG",
        match="same",
    ),
    _m(
        "xgot",
        "xG on target",
        "Finishing",
        "xgot",
        "minutes",
        "per90",
        "How good the shots on target were once placement is counted. Higher "
        "than xG means well placed.",
        sl="npxGOT",
        match="close",
    ),
    _m(
        "shots",
        "Shots",
        "Finishing",
        "shots",
        "minutes",
        "per90",
        "Shots taken per 90 minutes.",
        sl="Shots",
        match="same",
    ),
    _m(
        "shot_acc",
        "Shots on target %",
        "Finishing",
        "shots_on_target",
        "shots",
        "pct",
        "The share of shots that hit the target.",
    ),
    _m(
        "xg_per_shot",
        "xG per shot",
        "Finishing",
        "np_xg",
        "shots",
        "ratio",
        "Average quality of a shot the player takes. High means they shoot from good positions.",
        sl="npxG per Shot (average)",
        match="close",
    ),
    _m(
        "box_touches",
        "Touches in the box",
        "Finishing",
        "box_touches",
        "minutes",
        "per90",
        "Times the player received or played the ball inside the opponent's penalty area.",
        sl="Deep Zone Involvement",
        match="close",
    ),
    # --- creating ---------------------------------------------------------------
    _m(
        "xa",
        "Expected assists",
        "Creating",
        "xa",
        "minutes",
        "per90",
        "The quality of the chances the player's passes created, as the chance "
        "each had of being a goal.",
        sl="Open Play xA",
        match="close",
    ),
    _m(
        "sca",
        "Shot-creating actions",
        "Creating",
        "sca",
        "adv_minutes",
        "per90",
        "The two actions that led to a shot: the pass before it, and the one before that.",
    ),
    _m(
        "gca",
        "Goal-creating actions",
        "Creating",
        "gca",
        "adv_minutes",
        "per90",
        "The two actions that led to a goal.",
    ),
    _m(
        "chances_created",
        "Chances created",
        "Creating",
        "chances_created",
        "adv_minutes",
        "per90",
        "Passes that led directly to a shot.",
    ),
    _m(
        "into_box",
        "Passes into the box",
        "Creating",
        "into_box",
        "adv_minutes",
        "per90",
        "Completed passes into the penalty area.",
        sl="Deep Completions",
        match="close",
    ),
    _m(
        "through_balls",
        "Through balls",
        "Creating",
        "through_balls",
        "adv_minutes",
        "per90",
        "Completed passes played in behind the defence.",
        sl="Through Ball Passes",
        match="same",
    ),
    _m(
        "crosses",
        "Crosses",
        "Creating",
        "crosses",
        "adv_minutes",
        "per90",
        "Crosses attempted per 90 minutes.",
    ),
    _m(
        "cross_acc",
        "Cross accuracy %",
        "Creating",
        "crosses_ok",
        "crosses_tried",
        "pct",
        "The share of crosses that found a teammate.",
        sl="OP Cross%",
        match="close",
    ),
    _m(
        "corners",
        "Corners taken",
        "Creating",
        "corners",
        "minutes",
        "per90",
        "Corners taken: a set-piece role.",
    ),
    # --- build-up ---------------------------------------------------------------
    _m(
        "xg_chain",
        "xG chain",
        "Build-up",
        "xg_chain",
        "creation_minutes",
        "per90",
        "The xG of every move the player touched the ball in, shared among all who touched it.",
        sl="xGChain",
        match="same",
    ),
    _m(
        "xg_buildup",
        "xG build-up",
        "Build-up",
        "xg_buildup",
        "creation_minutes",
        "per90",
        "xG chain without the shot and the pass before it: the quiet work earlier in the move.",
        sl="xT Buildup",
        match="close",
    ),
    # --- progression ------------------------------------------------------------
    _m(
        "prog_passes",
        "Progressive passes",
        "Progression",
        "prog_passes",
        "adv_minutes",
        "per90",
        "Completed passes that move the ball much closer to the opponent's goal.",
        sl="Progressive Passes",
        match="same",
    ),
    _m(
        "prog_pass_dist",
        "Progressive pass distance",
        "Progression",
        "prog_pass_dist",
        "adv_minutes",
        "per90",
        "Total distance gained towards goal by progressive passes.",
        sl="Fields Gained by Passes",
        match="close",
    ),
    _m(
        "into_third",
        "Passes into final third",
        "Progression",
        "into_third",
        "minutes",
        "per90",
        "Completed passes from outside the final third into it.",
        sl="Passes to Final Third",
        match="same",
    ),
    _m(
        "line_breaking",
        "Line-breaking passes",
        "Progression",
        "line_breaking",
        "minutes",
        "per90",
        "Passes that bypass a line of opposing players.",
    ),
    _m(
        "prog_carries",
        "Progressive carries",
        "Progression",
        "prog_carries",
        "adv_minutes",
        "per90",
        "Runs with the ball that move it much closer to the opponent's goal.",
        sl="Progressive Carries",
        match="same",
    ),
    _m(
        "prog_carry_dist",
        "Carry distance forward",
        "Progression",
        "prog_carry_dist",
        "adv_minutes",
        "per90",
        "Total distance gained towards goal while carrying the ball.",
        sl="Fields Gained by Carries",
        match="close",
    ),
    _m(
        "carries_third",
        "Carries into final third",
        "Progression",
        "carries_third",
        "adv_minutes",
        "per90",
        "Carries that start outside the final third and end inside it.",
        sl="Carries to Final Third",
        match="same",
    ),
    _m(
        "carries_box",
        "Carries into the box",
        "Progression",
        "carries_box",
        "adv_minutes",
        "per90",
        "Carries that end inside the penalty area.",
        sl="Deep Carries",
        match="close",
    ),
    # --- passing and dribbling --------------------------------------------------
    _m(
        "touches",
        "Touches",
        "Passing and dribbling",
        "touches",
        "minutes",
        "per90",
        "How often the player was on the ball.",
    ),
    _m(
        "pass_acc",
        "Pass accuracy %",
        "Passing and dribbling",
        "passes_ok",
        "passes",
        "pct",
        "The share of passes that found a teammate.",
    ),
    _m(
        "long_acc",
        "Long ball accuracy %",
        "Passing and dribbling",
        "long_ok",
        "long",
        "pct",
        "The share of long passes that found a teammate.",
        sl="Long Pass%",
        match="same",
    ),
    _m(
        "take_ons",
        "Take-ons attempted",
        "Passing and dribbling",
        "take_ons",
        "adv_minutes",
        "per90",
        "Attempts to dribble past an opponent.",
    ),
    _m(
        "take_ons_won",
        "Take-ons won",
        "Passing and dribbling",
        "take_ons_won",
        "adv_minutes",
        "per90",
        "Successful dribbles past an opponent.",
        sl="Successful Dribbles",
        match="same",
    ),
    _m(
        "take_on_pct",
        "Take-on success %",
        "Passing and dribbling",
        "take_ons_won",
        "take_ons",
        "pct",
        "The share of dribbles that got past the opponent.",
    ),
    _m(
        "carries",
        "Carries",
        "Passing and dribbling",
        "carries",
        "adv_minutes",
        "per90",
        "Runs with the ball, per 90 minutes.",
    ),
    _m(
        "fouled",
        "Fouls won",
        "Passing and dribbling",
        "fouled",
        "minutes",
        "per90",
        "Fouls drawn from opponents per 90 minutes: usually a dribbler, or a player "
        "who shields the ball well.",
    ),
    _m(
        "dispossessed",
        "Times dispossessed",
        "Passing and dribbling",
        "dispossessed",
        "adv_minutes",
        "per90",
        "Lost the ball to a tackle or challenge. Lower is better.",
        up=False,
    ),
    _m(
        "miscontrols",
        "Miscontrols",
        "Passing and dribbling",
        "miscontrols",
        "adv_minutes",
        "per90",
        "Lost the ball through a poor touch. Lower is better.",
        up=False,
    ),
    # --- defending (possession-adjusted) ----------------------------------------
    _m(
        "tackles",
        "Tackles",
        "Defending and duels",
        "tackles",
        "adv_minutes",
        "per90_padj",
        "Tackles, scaled to a side with half the ball.",
        sl="Own-Half Defending",
        match="close",
    ),
    _m(
        "interceptions",
        "Interceptions",
        "Defending and duels",
        "interceptions",
        "adv_minutes",
        "per90_padj",
        "Passes read and cut out, scaled to a side with half the ball.",
    ),
    _m(
        "blocks",
        "Blocks",
        "Defending and duels",
        "blocks",
        "adv_minutes",
        "per90_padj",
        "Shots and passes blocked, scaled to a side with half the ball.",
        sl="Blocked Shots",
        match="same",
    ),
    _m(
        "clearances",
        "Clearances",
        "Defending and duels",
        "clearances",
        "adv_minutes",
        "per90_padj",
        "Clearances, scaled to a side with half the ball.",
        sl="Box Defending",
        match="close",
    ),
    _m(
        "recoveries",
        "Ball recoveries",
        "Defending and duels",
        "recoveries",
        "minutes",
        "per90_padj",
        "Loose balls won back, scaled to a side with half the ball.",
        sl="High Press",
        match="close",
    ),
    _m(
        "ground_pct",
        "Ground duels won %",
        "Defending and duels",
        "ground_won",
        "ground",
        "pct",
        "The share of ground duels won.",
        sl="Def. Ground Win Probability",
        match="close",
    ),
    _m(
        "aerials_won",
        "Aerials won",
        "Defending and duels",
        "aerials_won",
        "adv_minutes",
        "per90_padj",
        "Headed duels won, scaled to a side with half the ball.",
    ),
    _m(
        "aerial_pct",
        "Aerials won %",
        "Defending and duels",
        "aerials_won",
        "aerials",
        "pct",
        "The share of headed duels won.",
        sl="Aerial Win Probability",
        match="same",
    ),
    _m(
        "dribbled_past",
        "Times dribbled past",
        "Defending and duels",
        "dribbled_past",
        "minutes",
        "per90_padj",
        "Beaten by a dribble, scaled to a side with half the ball. Lower is better.",
        up=False,
    ),
    # --- discipline and errors: every figure here is "lower is better" ----------
    #
    # Fouls *won* used to sit here too, which made the group score an average of
    # a thing to avoid and a thing to seek: a player could score well on
    # discipline by being kicked a lot. It is a ball-carrying figure, so it now
    # lives with dribbling.
    _m(
        "fouls",
        "Fouls committed",
        "Discipline and errors",
        "fouls",
        "minutes",
        "per90",
        "Fouls conceded per 90 minutes. Lower is better.",
        up=False,
    ),
    # Not "errors leading to a shot": PitchAPI leaves that field at zero for every
    # player in 2025/26 and all but 11 in 2026/27, so it ranked everyone equal.
    _m(
        "errors_to_goal",
        "Errors leading to a goal",
        "Discipline and errors",
        "errors_to_goal",
        "minutes",
        "per90",
        "Mistakes that led directly to an opposition goal, per 90 minutes. Rare, so "
        "most players have none. Lower is better.",
        up=False,
    ),
    _m(
        "pens_conceded",
        "Penalties conceded",
        "Discipline and errors",
        "penalties_conceded",
        "minutes",
        "per90",
        "Penalties given away, per 90 minutes. Rare, so most players have none. Lower is better.",
        up=False,
    ),
    # --- physical (Premier League 2026/27 only) ---------------------------------
    _m(
        "distance",
        "Distance covered (km)",
        "Physical",
        "distance",
        "physical_minutes",
        "per90",
        "Distance run per 90 minutes.",
        sl="Athleticism index",
        match="close",
    ),
    _m(
        "sprint_dist",
        "Sprint distance (m)",
        "Physical",
        "sprint_dist",
        "physical_minutes",
        "per90",
        "Distance covered at sprint speed per 90 minutes.",
        sl="Athleticism index",
        match="close",
    ),
    _m(
        "sprints",
        "Sprints",
        "Physical",
        "sprints",
        "physical_minutes",
        "per90",
        "Number of sprints per 90 minutes.",
        sl="Athleticism index",
        match="close",
    ),
    _m(
        "top_speed",
        "Top speed (km/h)",
        "Physical",
        "top_speed",
        "",
        "max",
        "The fastest speed recorded in a match this season.",
        sl="Athleticism index",
        match="close",
    ),
    # --- goalkeeping ------------------------------------------------------------
    _m(
        "gk_saves",
        "Saves",
        "Goalkeeping",
        "saves",
        "minutes",
        "per90",
        "Shots on target saved per 90 minutes.",
        gk=True,
    ),
    _m(
        "gk_save_pct",
        "Save %",
        "Goalkeeping",
        "saves",
        "shots_faced",
        "pct",
        "The share of shots on target saved.",
        gk=True,
    ),
    _m(
        "gk_prevented",
        "Goals prevented",
        "Goalkeeping",
        "goals_prevented",
        "minutes",
        "per90",
        "Goals the keeper stopped beyond what the shots faced would usually give: "
        "xG on target faced minus goals conceded.",
        gk=True,
    ),
    _m(
        "gk_claims",
        "High claims",
        "Goalkeeping",
        "high_claims",
        "minutes",
        "per90",
        "Crosses claimed from the air.",
        gk=True,
    ),
    _m(
        "gk_sweeper",
        "Sweeper actions",
        "Goalkeeping",
        "sweeper_actions",
        "minutes",
        "per90",
        "Times the keeper came out of the area to clear danger.",
        gk=True,
    ),
    _m(
        "gk_pass_acc",
        "Pass accuracy %",
        "Goalkeeping",
        "passes_ok",
        "passes",
        "pct",
        "The share of the keeper's passes that found a teammate.",
        gk=True,
    ),
)

_BY_SLUG = {m.slug: m for m in METRICS}


def score_weights(repeat: dict[str, float]) -> dict[str, float]:
    """Each metric's weight in its group score: its season-to-season correlation.

    The correlation is the share of a figure's spread that belongs to the player
    rather than to the season, which is what a weight in a summary should be.
    Negative correlations are floored at 0 -- a figure that repeats *worse* than
    chance carries no information about the player. A metric that could not be
    measured (one season only, or too few players in both) gets the median of
    those that could, rather than being silently dropped or trusted fully.
    """
    measured = [r for r in repeat.values() if np.isfinite(r)]
    fallback = float(np.median(measured)) if measured else 1.0
    return {
        m.slug: max(0.0, float(repeat[m.slug])) if m.slug in repeat else fallback for m in METRICS
    }


def group_score(percentiles: dict[str, float | None], weights: dict[str, float]) -> float | None:
    """Weighted mean percentile of the measured figures; ``None`` when there is no weight."""
    pairs = [
        (p, weights.get(slug, 0.0))
        for slug, p in percentiles.items()
        if p is not None and np.isfinite(p)
    ]
    total = sum(w for _, w in pairs)
    if total <= 0:
        return None
    return sum(p * w for p, w in pairs) / total


def catalogue() -> list[dict]:
    """The metrics as plain dicts, in display order, for the API and the glossary."""
    return [asdict(m) for m in METRICS]


# --- linking to our players --------------------------------------------------


def link(totals: pd.DataFrame, ours: pd.DataFrame) -> pd.DataFrame:
    """``ours`` with PitchAPI season totals attached as ``pa_*`` columns.

    PitchAPI names clubs differently from us, so a club is mapped through the
    players both sides agree on -- the club most of a team's names appear under in
    our table -- and a player is then matched inside it.
    """
    if totals.empty:
        return ours.copy()
    pa = totals.copy()
    pa["_n"] = pa["Player"].map(normalise_name)
    truth = ours.assign(_n=ours["Player"].map(normalise_name))
    pairs = pa.merge(truth[["League", "Team", "_n"]], on=["League", "_n"])
    club = (
        pairs.groupby(["League", "team_id", "Team"])
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False)
        .drop_duplicates(["League", "team_id"])
    )
    pa = pa.merge(club[["League", "team_id", "Team"]], on=["League", "team_id"], how="left")
    metrics = [c for c in pa.columns if c not in ("League", "Team", "Player", "pa_team", "_n")]
    right = pa[["League", "Team", "Player", *metrics]].rename(
        columns={c: f"pa_{c}" for c in metrics}
    )
    left = ours[["League", "Team", "Player"]].reset_index().rename(columns={"index": "row"})
    joined = match_players(left, right, on=["League", "Team"], fallback_on=["League"])
    return ours.join(joined.set_index("row").filter(like="pa_"))


# --- values and percentiles --------------------------------------------------


def _adjust(frame: pd.DataFrame) -> pd.Series:
    """Factor turning a defensive count into its half-the-ball equivalent.

    ``opp_share_minutes / minutes`` is the average share of the ball the opponent
    had while the player was on the pitch; at 0.5 nothing changes, and a defender
    facing 70% of the ball is credited less for the same number of tackles.
    """
    share = (frame["pa_opp_share_minutes"] / frame["pa_minutes"]).clip(*_SHARE_BOUNDS)
    return 0.5 / share


def _value(frame: pd.DataFrame, metric: Metric) -> pd.Series:
    top = f"pa_{metric.top}"
    if top not in frame:
        return pd.Series(np.nan, index=frame.index)
    x = frame[top].astype(float)
    if metric.kind in ("per90", "per90_padj"):
        minutes = frame[f"pa_{metric.bottom}"]
        v = x / minutes.where(minutes >= MIN_MINUTES) * 90
        if metric.kind == "per90_padj":
            v = v * _adjust(frame)
        if metric.slug == "distance":
            v = v / 1000
        return v
    if metric.kind in ("pct", "ratio"):
        if metric.bottom == "shots_faced":
            attempts = frame["pa_saves"].astype(float) + frame["pa_goals_conceded"].astype(float)
        else:
            attempts = frame[f"pa_{metric.bottom}"].astype(float)
        scale = 100 if metric.kind == "pct" else 1
        return x / attempts.where(attempts >= (MIN_ATTEMPTS if metric.kind == "pct" else 5)) * scale
    return x.where(x > 0)  # "max"


def _pool(frame: pd.DataFrame, goalkeepers: bool) -> pd.Series:
    rated = frame["rated"].fillna(False).astype(bool)
    is_gk = frame["role"] == "GK"
    return rated & frame["pa_minutes"].notna() & (is_gk if goalkeepers else ~is_gk)


def build_season_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-90 values and percentiles for one linked frame (any number of seasons)."""
    out = {}
    pools = {False: _pool(frame, False), True: _pool(frame, True)}
    for metric in METRICS:
        v = _value(frame, metric)
        if metric.group == "Physical":
            measured = frame.get("pa_physical_minutes", pd.Series(0.0, index=frame.index))
            v = v.where(measured.fillna(0) >= MIN_MINUTES)
        out[metric.slug] = v
        pooled = v.where(pools[metric.goalkeeper])
        keys = [frame["Season"], frame["role"]]
        ranked = pooled.groupby(keys).rank(pct=True, ascending=metric.higher_is_better)
        # A figure the source left flat (every player the same, usually all zero)
        # ranks everyone equal; that is an absence of data, not a middling score.
        spread = pooled.groupby(keys).transform("nunique")
        out[f"{metric.slug}__p"] = (ranked * 99).round().where(spread > 1)
    return pd.DataFrame(out, index=frame.index)


def repeatability(values: pd.DataFrame, frame: pd.DataFrame, a: str, b: str) -> dict[str, float]:
    """Season-to-season correlation of each metric inside the role, players in both seasons.

    Needs players with 450+ minutes in both seasons; metrics with fewer than 30
    such players are left out rather than reported on noise.
    """
    keep = frame["rated"].fillna(False).astype(bool) & (frame["minutes"] >= 450)
    wide = values.loc[keep, [m.slug for m in METRICS]].join(
        frame.loc[keep, ["Player", "Season", "role"]]
    )
    wide = wide[wide["Season"].isin([a, b])]
    result: dict[str, float] = {}
    for m in METRICS:
        pair = wide.pivot_table(index=["Player", "role"], columns="Season", values=m.slug).dropna()
        if len(pair) < 30 or a not in pair or b not in pair:
            continue
        centred = pair - pair.groupby(level="role").transform("mean")
        with np.errstate(invalid="ignore"):  # a constant column has no correlation
            r = float(np.corrcoef(centred[a], centred[b])[0, 1])
        if np.isfinite(r):
            result[m.slug] = round(r, 2)
    return result


def build(
    ratings: pd.DataFrame, totals_by_season: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, dict[str, float]]:
    """The advanced table and each metric's season-to-season repeatability.

    Args:
        ratings: ``player_ratings.csv`` as a frame. Never modified.
        totals_by_season: ``{"2627": season_totals(...), ...}`` -- seasons with
            no download are simply absent from the output.
    """
    ratings = ratings.copy()
    ratings["Season"] = ratings["Season"].astype(str)
    pieces = []
    for season, totals in totals_by_season.items():
        part = ratings[ratings["Season"] == season].copy()
        pieces.append(link(totals, part))
    if not pieces:
        return pd.DataFrame(), {}
    frame = pd.concat(pieces)
    linked = frame[frame["pa_minutes"].notna()].copy()
    values = build_season_values(linked)
    keep = ["League", "Season", "Player", "Team", "role", "minutes", "rating", "pa_minutes"]
    # EA's own number rides along for :func:`what_ea_rewards`; it is not a metric.
    keep += [c for c in ("fifa_overall",) if c in linked.columns]
    table = linked[keep].rename(columns={"pa_minutes": "measured_minutes"}).join(values)
    seasons = sorted(totals_by_season)
    repeat = repeatability(values, linked, seasons[-2], seasons[-1]) if len(seasons) >= 2 else {}
    return table.reset_index(drop=True), repeat


#: Positions as the "what the best players share" insight groups them.
INSIGHT_LINES = (
    ("FWD", "Forwards", ("FWD",)),
    ("AMW", "Attacking mids and wingers", ("AMW",)),
    ("MID", "Midfielders", ("MID", "DM")),
    ("CB", "Centre-backs", ("CB",)),
    ("FB", "Full-backs", ("FB",)),
)
#: A full season's worth of minutes: a rank on less is too noisy to explain anything.
INSIGHT_MIN_MINUTES = 900
#: Team strength's own figures, reported separately rather than as the answer.
_TEAM_FIGURES = ("xg_chain", "xg_buildup")
#: Share of a position a figure must be measured for before it can be the answer.
#:
#: Percentages need :data:`MIN_ATTEMPTS` behind them, so a figure like long-ball
#: accuracy exists only for players who do the thing: 42% of forwards in 2025/26
#: (the median forward plays 13 long balls a season). Its correlation is then
#: about a self-selected subset, not the position, and it topped the forwards'
#: list on 52 players while every other figure was measured on all 171.
MIN_COVERAGE = 2 / 3
#: How many figures each position lists. More than one because the leaders sit
#: within noise of each other: resampling clubs, the top four centre-back figures
#: (0.19-0.21) each came first in 22-32% of draws. Crowning one would claim a
#: precision the data does not have.
INSIGHT_TOP = 3


def _insight_label(slug: str) -> str:
    """The figure's name, turned the right way round for a "higher is better" list.

    Percentiles rank lower-is-better figures descending, so a positive correlation
    on "Fouls committed" means the better players commit *fewer*.
    """
    metric = _BY_SLUG[slug]
    return metric.label if metric.higher_is_better else f"Fewer {metric.label.lower()}"


def _within_club(frame: pd.DataFrame, col: str, target: str) -> float:
    """Rank correlation after taking out each club's average for both columns.

    Only clubs with two or more players in the pool count: with one player there is
    nothing to compare inside the club. What is left is "the better player *at the
    same club*", so playing for a strong side cannot explain it.
    """
    sub = frame[[col, target, "Team"]].dropna()
    sub = sub[sub.groupby("Team")[col].transform("size") > 1]
    if len(sub) < 30:
        return float("nan")
    centred = sub[[col, target]] - sub.groupby("Team")[[col, target]].transform("mean")
    return float(centred[col].corr(centred[target], method="spearman"))


def _example(row: pd.Series, best: str) -> dict:
    return {
        "player": row["Player"],
        "team": row["Team"],
        "ea": int(row["fifa_overall"]),
        "chain_percentile": None if pd.isna(row["xg_chain__p"]) else int(row["xg_chain__p"]),
        "best_percentile": None if pd.isna(row[f"{best}__p"]) else int(row[f"{best}__p"]),
    }


def what_ea_rewards(table: pd.DataFrame, repeat: dict[str, float]) -> dict | None:
    """Which measured figures rise with EA's rating, inside each position.

    Measured against **EA's overall, not OVR**, because OVR's performance half is
    built from some of these same figures (xG chain, xG build-up, tackles,
    interceptions -- see ``config/player_rating.yaml``), and a figure correlating
    with a number made from it is not a finding. EA's scouts never see ours.

    Two correlations per figure: across the whole position, and within club. The
    first is flattered by team strength -- a squad player at a dominant side is
    involved in many attacks -- and the gap between the two is the size of that.
    Only figures that repeat between seasons (not noisy) and are measured for most
    of the position (:data:`MIN_COVERAGE`) can be a line's answer, and the top
    :data:`INSIGHT_TOP` are listed because the leaders are within noise.

    Returns ``None`` when there is no EA column or no season with enough players.
    """
    if table.empty or "fifa_overall" not in table.columns:
        return None
    full = table[(table["minutes"] >= INSIGHT_MIN_MINUTES) & table["fifa_overall"].notna()]
    if full.empty:
        return None
    # The season with the most full-time players: the last complete one, until the
    # current one overtakes it.
    season = str(full.groupby("Season").size().idxmax())
    pool = full[full["Season"].astype(str) == season]
    candidates = [
        m.slug
        for m in METRICS
        if not m.goalkeeper
        and m.group != "Physical"
        and m.slug not in _TEAM_FIGURES
        and repeat.get(m.slug, 0.0) >= NOISY_BELOW
    ]
    lines = []
    for code, label, roles in INSIGHT_LINES:
        g = pool[pool["role"].isin(roles)]
        if len(g) < 40:
            continue
        within = {
            s: _within_club(g, f"{s}__p", "fifa_overall")
            for s in candidates
            if f"{s}__p" in g.columns
            and g[f"{s}__p"].notna().sum() >= 40
            and g[f"{s}__p"].notna().mean() >= MIN_COVERAGE
        }
        within = {s: r for s, r in within.items() if np.isfinite(r)}
        if not within:
            continue
        ranked = sorted(within, key=lambda s: within[s], reverse=True)
        best, least = ranked[0], ranked[-1]

        def corr(slug: str, g: pd.DataFrame = g) -> float:
            return round(float(g[f"{slug}__p"].corr(g["fifa_overall"], method="spearman")), 2)

        def named(slug: str, within: dict[str, float] = within) -> dict:
            return {
                "slug": slug,
                "label": _insight_label(slug),
                "all": corr(slug),
                "within_club": round(within[slug], 2),
            }

        top = g.sort_values("fifa_overall", ascending=False).iloc[0]
        # A modest player by EA who is nonetheless in on most of the attacks: the
        # cleanest illustration of what team strength does to an involvement figure.
        modest = g[g["fifa_overall"] < g["fifa_overall"].median()].dropna(subset=["xg_chain__p"])
        flattered = (
            modest.sort_values("xg_chain__p", ascending=False).iloc[0] if not modest.empty else None
        )
        lines.append(
            {
                "line": code,
                "label": label,
                "n": int(len(g)),
                "chain": {
                    "all": corr("xg_chain"),
                    "within_club": round(_within_club(g, "xg_chain__p", "fifa_overall"), 2),
                },
                "best": named(best),
                "leaders": [named(x) for x in ranked[:INSIGHT_TOP]],
                "least": named(least),
                "top": _example(top, best),
                "flattered": None if flattered is None else _example(flattered, best),
            }
        )
    if not lines:
        return None
    return {"season": season, "min_minutes": INSIGHT_MIN_MINUTES, "lines": lines}
