"""A small, fake football world with the exact shape of the real data.

Two uses, one generator:

- **CI.** The real history is built from scraped and licensed sources and is
  not in the repository, so every test that needs it skips on a clean
  checkout -- including the leakage tests the README leans on. These frames let
  those invariants run everywhere, on data with the same columns, dtypes, gaps
  and edge cases (promoted sides, a mid-history xG start, European ties).
- **The demo.** ``python -m pipelines.demo`` builds features, trains and runs a
  walk-forward backtest on this data, so anyone can run the whole pipeline end
  to end without the scrapers.

The numbers are not football. Each club gets a latent attack and defence
strength that drifts across seasons, goals are Poisson in those strengths with
a home advantage, and the match statistics are noisy functions of the goals.
That is enough for the model to have something to learn and for the leakage
tests to have something to catch: a feature that leaks the result will track
it far more closely than any honest one can.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

#: Columns of ``team_match_history_all.csv``, in file order.
HISTORY_COLUMNS = [
    "League",
    "Season",
    "Date",
    "Team",
    "Opponent",
    "Venue",
    "GoalsFor",
    "GoalsAgainst",
    "Result",
    "ShotsFor",
    "ShotsAgainst",
    "ShotsOnTargetFor",
    "ShotsOnTargetAgainst",
    "FoulsFor",
    "FoulsAgainst",
    "CornersFor",
    "CornersAgainst",
    "YellowCardsFor",
    "YellowCardsAgainst",
    "RedCardsFor",
    "RedCardsAgainst",
    "source",
    "xGFor",
    "xGAgainst",
    "npxGFor",
    "npxGAgainst",
    "PPDAFor",
    "DeepCompletionsFor",
]

HOME_ADVANTAGE = 0.25
BASE_RATE = np.log(1.35)


def _season_start(label: str) -> pd.Timestamp:
    return pd.Timestamp(f"20{label[:2]}-08-10")


def _double_round_robin(teams: list[str]) -> list[list[tuple[str, str]]]:
    """Circle-method schedule: every pair meets twice, once at each ground."""
    order = list(teams)
    if len(order) % 2:
        order.append("")
    n = len(order)
    first_half = []
    for _ in range(n - 1):
        pairs = [(order[i], order[n - 1 - i]) for i in range(n // 2)]
        first_half.append([(h, a) for h, a in pairs if h and a])
        order = [order[0], order[-1], *order[1:-1]]
    second_half = [[(a, h) for h, a in rnd] for rnd in first_half]
    return first_half + second_half


def team_match_history(
    leagues: Sequence[str] = ("E0", "SP1"),
    seasons: Sequence[str] = ("2223", "2324", "2425"),
    n_teams: int = 10,
    promoted_per_season: int = 2,
    xg_from: str | None = "2324",
    seed: int = 0,
) -> pd.DataFrame:
    """Long team-match rows (one per team per match), as the loader returns them.

    Args:
        leagues: Division codes to generate.
        seasons: Season labels in order, e.g. ``"2324"``.
        n_teams: Clubs per division per season.
        promoted_per_season: Clubs swapped out for new ones each season, so the
            "first match ever" and "no previous season" paths are exercised.
        xg_from: First season with xG columns; earlier ones are NaN, as Understat
            begins partway through the real history. ``None`` for no xG at all.
        seed: RNG seed. The same seed always produces the same frame.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for league in leagues:
        strength: dict[str, tuple[float, float]] = {}

        def new_club(league: str = league, strength: dict = strength) -> str:
            name = f"{league} Club {len(strength):02d}"
            strength[name] = (rng.normal(0, 0.3), rng.normal(0, 0.3))
            return name

        clubs = [new_club() for _ in range(n_teams)]
        for s_index, season in enumerate(seasons):
            if s_index > 0:
                # Relegate the weakest by attack minus defence; promote new ones.
                ranked = sorted(clubs, key=lambda c: strength[c][0] - strength[c][1])
                clubs = ranked[promoted_per_season:] + [
                    new_club() for _ in range(promoted_per_season)
                ]
                for club in clubs:
                    att, dfc = strength[club]
                    strength[club] = (att + rng.normal(0, 0.08), dfc + rng.normal(0, 0.08))

            has_xg = xg_from is not None and season >= xg_from
            start = _season_start(season)
            for r_index, fixtures in enumerate(_double_round_robin(clubs)):
                round_date = start + pd.Timedelta(days=7 * r_index)
                for f_index, (home, away) in enumerate(fixtures):
                    # Spread a round over a weekend, as real rounds are.
                    date = round_date + pd.Timedelta(days=f_index % 3)
                    rows.extend(
                        _match_rows(rng, league, season, date, home, away, strength, has_xg)
                    )

    frame = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
    frame["Date"] = pd.to_datetime(frame["Date"])
    return frame.sort_values(["Date", "League", "Team"]).reset_index(drop=True)


def _match_rows(
    rng: np.random.Generator,
    league: str,
    season: str,
    date: pd.Timestamp,
    home: str,
    away: str,
    strength: dict[str, tuple[float, float]],
    has_xg: bool,
) -> list[dict[str, object]]:
    h_att, h_def = strength[home]
    a_att, a_def = strength[away]
    mu_home = float(np.exp(BASE_RATE + HOME_ADVANTAGE + h_att - a_def))
    mu_away = float(np.exp(BASE_RATE + a_att - h_def))
    goals = (int(rng.poisson(mu_home)), int(rng.poisson(mu_away)))
    mus = (mu_home, mu_away)

    sides = []
    for side in (0, 1):
        g, mu = goals[side], mus[side]
        shots = int(rng.poisson(8 + 4 * mu))
        on_target = int(min(shots, g + rng.poisson(1.5 * mu)))
        xg = float(np.clip(mu * rng.lognormal(0, 0.25), 0.05, None)) if has_xg else np.nan
        sides.append(
            {
                "goals": g,
                "shots": shots,
                "on_target": on_target,
                "fouls": int(rng.poisson(11)),
                "corners": int(rng.poisson(3 + 1.5 * mu)),
                "yellow": int(rng.poisson(1.8)),
                "red": int(rng.random() < 0.05),
                "xg": xg,
                "npxg": xg * 0.9 if has_xg else np.nan,
                "ppda": float(rng.uniform(7, 16)) if has_xg else np.nan,
                "deep": int(rng.poisson(5 + 3 * mu)) if has_xg else np.nan,
            }
        )

    out = []
    for own, opp, venue in ((0, 1, "Home"), (1, 0, "Away")):
        mine, theirs = sides[own], sides[opp]
        result = (
            "W"
            if mine["goals"] > theirs["goals"]
            else "L"
            if mine["goals"] < theirs["goals"]
            else "D"
        )
        out.append(
            {
                "League": league,
                "Season": season,
                "Date": date,
                "Team": (home, away)[own],
                "Opponent": (home, away)[opp],
                "Venue": venue,
                "GoalsFor": float(mine["goals"]),
                "GoalsAgainst": float(theirs["goals"]),
                "Result": result,
                "ShotsFor": float(mine["shots"]),
                "ShotsAgainst": float(theirs["shots"]),
                "ShotsOnTargetFor": float(mine["on_target"]),
                "ShotsOnTargetAgainst": float(theirs["on_target"]),
                "FoulsFor": float(mine["fouls"]),
                "FoulsAgainst": float(theirs["fouls"]),
                "CornersFor": float(mine["corners"]),
                "CornersAgainst": float(theirs["corners"]),
                "YellowCardsFor": float(mine["yellow"]),
                "YellowCardsAgainst": float(theirs["yellow"]),
                "RedCardsFor": float(mine["red"]),
                "RedCardsAgainst": float(theirs["red"]),
                "source": "synthetic",
                "xGFor": mine["xg"],
                "xGAgainst": theirs["xg"],
                "npxGFor": mine["npxg"],
                "npxGAgainst": theirs["npxg"],
                "PPDAFor": mine["ppda"],
                "DeepCompletionsFor": mine["deep"],
            }
        )
    return out


def european_matches(tmh: pd.DataFrame, per_season: int = 6, seed: int = 1) -> pd.DataFrame:
    """Wide UEFA-style ties between clubs of different divisions.

    Shaped like ``european_matches.csv`` (the columns
    :func:`footballml.features.build.european_elo_rows` reads), dated midweek
    inside each season, so cross-league Elo has something to learn from.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for season, block in tmh.groupby("Season", sort=True):
        leagues = sorted(block["League"].unique())
        if len(leagues) < 2:
            continue
        start, end = block["Date"].min(), block["Date"].max()
        for k in range(per_season):
            la, lb = rng.choice(leagues, size=2, replace=False)
            home = rng.choice(sorted(block.loc[block["League"] == la, "Team"].unique()))
            away = rng.choice(sorted(block.loc[block["League"] == lb, "Team"].unique()))
            date = start + (end - start) * (k + 0.5) / per_season
            date = date.normalize() + pd.Timedelta(days=(2 - date.dayofweek) % 7)  # a Wednesday
            rows.append(
                {
                    "League": "UCL",
                    "Season": str(season),
                    "Date": date,
                    "HomeTeam": str(home),
                    "AwayTeam": str(away),
                    "FTHG": float(rng.poisson(1.4)),
                    "FTAG": float(rng.poisson(1.1)),
                    "Round": "League phase",
                }
            )
    return pd.DataFrame(rows)


def team_strength(tmh: pd.DataFrame, seed: int = 2) -> pd.DataFrame:
    """Per team-season squad ratings, shaped like ``team_strength.csv``.

    Values encode their own season (``base = 60 + season index``) plus noise,
    so a test can tell which season's rating a match was given.
    """
    rng = np.random.default_rng(seed)
    seasons = sorted(tmh["Season"].astype(str).unique())
    rows = []
    for (league, season, team), _ in tmh.groupby(["League", "Season", "Team"]):
        base = 60.0 + seasons.index(str(season))
        noise = float(rng.normal(0, 0.1))
        rows.append(
            {
                "League": league,
                "Season": str(season),
                "Team": team,
                "strength_overall": base + noise,
                "strength_attack": base + noise + 0.5,
                "strength_defence": base + noise - 0.5,
            }
        )
    return pd.DataFrame(rows)
