"""What the API loads once and shares across requests.

Its own module so that the route modules (`footballml.api.player_routes`,
`footballml.api.advanced_routes`) can read it without importing the
application module, which imports them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd

from footballml import registry
from footballml.api.schemas import Prediction, RatingInsights

#: Upcoming fixtures change at most a few times a day, and predicting them costs
#: a feature build over the full history. Cache rather than recompute per request.
FIXTURE_CACHE_TTL = timedelta(minutes=30)


@dataclass
class State:
    """Everything loaded once at startup and shared across requests."""

    model: Any = None
    metadata: registry.ModelMetadata | None = None
    tmh: pd.DataFrame = field(default_factory=pd.DataFrame)
    features: pd.DataFrame = field(default_factory=pd.DataFrame)
    columns: list[str] = field(default_factory=list)
    form_index: dict = field(default_factory=dict)
    players: pd.DataFrame = field(default_factory=pd.DataFrame)
    teams: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: The pre-season squad rating, from `pipelines.build_squad_strength`. A
    #: second column beside `teams`, never a substitute: it is measurably worse
    #: on all three validity correlations and exists because it covers the
    #: season in progress, which the measured rating cannot until about half of
    #: it has been played.
    squads: pd.DataFrame = field(default_factory=pd.DataFrame)
    backtest: pd.DataFrame = field(default_factory=pd.DataFrame)

    #: Each played match's own xG, keyed `(date, home, away)`.
    #:
    #: A dict rather than columns on `state.features`, and that is the whole
    #: point. `feature_columns` is a *denylist* -- "every numeric column that is
    #: not an identifier or target" -- so a `match_xg_home` column there becomes
    #: a model input on the next build. Its own docstring records the last time
    #: this happened: "the moment the API joined them for display, every odds
    #: column silently became a model feature." Same-match xG is a far more
    #: plausible-looking feature than a bookmaker price, so it never goes near
    #: that frame.
    match_xg: dict[tuple, tuple[float, float]] = field(default_factory=dict)

    #: The newest match date in `match_xg`, so `/health` can report how far the
    #: shot data reaches without walking the dict on every request.
    xg_through: date | None = None

    #: Every played match scored against its own chances, newest first. The
    #: same retrodiction a match card shows, computed once so the "against the
    #: run of play" board does not re-run 22,000 Dixon-Coles matrices per
    #: request. 60ms to build; it is derived from `match_xg`, which is why it
    #: is rebuilt beside it.
    retrodicted: pd.DataFrame = field(default_factory=pd.DataFrame)

    #: When the walk-forward run was evaluated, and whether the files it read
    #: have changed since. `None` for both means no provenance was recorded --
    #: reported as unknown rather than quietly as fresh.
    backtest_evaluated_at: str | None = None
    backtest_stale: bool | None = None
    #: Squad strength for the model's features -- distinct from `teams`, which is
    #: the same file presented for display. Every feature build must pass it, or
    #: the artifact's expected columns cannot be produced.
    strength: pd.DataFrame = field(default_factory=pd.DataFrame)
    projection: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: Scored European ties, from `pipelines.validate_european`. These cannot be
    #: produced on demand like domestic ones: `state.features` is built from the
    #: domestic match history, which deliberately excludes European results so
    #: they never reach a rolling window or the Elo walk as history.
    european: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: Per-league goal-rate offsets for cross-league pairings. Empty until
    #: `pipelines.fit_league_adjustment` runs, and empty means every gap is
    #: zero, i.e. the correction is the identity.
    league_offsets: dict[str, float] = field(default_factory=dict)

    #: True when the loaded correction cannot be trusted for the serving model
    #: -- fitted against a different one, or carrying no stamp at all. Surfaced
    #: by `/health` rather than only logged, because a log line nobody reads is
    #: how the European results went four weeks stale unnoticed.
    league_offsets_stale: bool = False
    # Scored predictions, not raw fixtures. Rebuilding features over the full
    # history costs ~6.5s, which is far too slow to repeat per request when the
    # answer only changes when the fixture list does.
    _upcoming: list[Prediction] | None = None
    _upcoming_at: datetime | None = None
    #: Cached on first request, not at load: it aggregates 24,000 player-seasons
    #: twice and nothing on the site needs it until somebody opens Discover.
    _rating_insights: RatingInsights | None = None
    #: The hidden-gems board and the claim behind it, cached together so a
    #: reader filtering by role does not recompute the statistic that
    #: justifies the board.
    _gems: tuple[pd.DataFrame, dict] | None = None
    #: The fitted achievement rows and every club's run, cached together:
    #: the sparklines are the same fit the board is read off, so computing
    #: them twice could only make them disagree.
    _achievement: tuple[pd.DataFrame, dict] | None = None

    @property
    def upcoming_is_stale(self) -> bool:
        if self._upcoming is None or self._upcoming_at is None:
            return True
        return datetime.now(UTC) - self._upcoming_at > FIXTURE_CACHE_TTL


state = State()
