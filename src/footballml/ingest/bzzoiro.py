"""Per-match player lines from Bzzoiro, for the season Understat cannot supply.

Understat has been unreachable since 2 November 2026. Bzzoiro (sports.bzzoiro.com)
serves, per player per match, xG, expected assists, key passes, shots and a
set of defensive counts. It was measured against Understat before being used:
on 2025/26 ratings built from it correlate 0.97 with the real ones (average miss
1.3 points on 0-99); on 2026/27 to 1 November, 0.96 and 1.5, against 0.89 and
2.5 for FBref alone. It has **no xGChain or xGBuildup**, and no non-penalty xG
(see :data:`PENALTY_XG`).

The data is third-party and its origin undisclosed. The licence allows keeping
it and publishing what is derived from it, and forbids redistributing it, so the
downloads live under ``data/raw`` and are never committed.

**The token** is read from the ``BZZOIRO_KEY`` environment variable, or from the
saved Windows user or system variable of that name -- a scheduled task started
before the variable was saved does not see it in its environment. It is sent
only to :data:`BASE_URL`, redirects are refused so it cannot be forwarded, and it
is never logged.

**The allowance** is 7,500 requests a day on the free tier. Each finished match
is one request and is kept for good; the client stops with
:data:`QUOTA_RESERVE` unspent rather than running into the limit.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import requests

from footballml.atomic import write_bytes
from footballml.data import RAW_DIR

logger = logging.getLogger(__name__)

BASE_URL = "https://sports.bzzoiro.com/api/v2"
ENV_VAR = "BZZOIRO_KEY"
CACHE_DIR = RAW_DIR / "bzzoiro"

#: Division code -> Bzzoiro's league id.
LEAGUE_IDS = {"E0": 1, "SP1": 3, "I1": 4, "D1": 5, "F1": 6}

#: Event stages that are league matches. Bundesliga and Ligue 1 are labelled
#: "league-phase"; filtering on "regular-season" alone silently drops both.
#: Anything else is a play-off or a qualifier, which Understat does not count.
LEAGUE_STAGES = frozenset({None, "", "regular-season", "league-phase"})

PER_SECOND = 5.0  # the documented burst limit is 25
QUOTA_RESERVE = 150

#: A match this recent may still be corrected, so its stored lines are read
#: again once they are older than :data:`RECHECK_AFTER`.
SETTLING = timedelta(days=3)
RECHECK_AFTER = timedelta(hours=12)

#: What a penalty is worth in expected goals, taken off a player's total for
#: each one he took, since only the total is served.
PENALTY_XG = 0.76

#: Bzzoiro's name for a statistic -> ours. The defensive ones carry a prefix so
#: they can never displace FBref's columns of the same meaning.
STATS = {
    "minutes_played": "minutes",
    "goals": "goals",
    "goal_assist": "assists",
    "total_shots": "shots",
    "key_pass": "key_passes",
    "expected_goals": "xg",
    "expected_assists": "xa",
    "penalty_miss": "pen_missed",
    "total_tackle": "bz_tackles",
    "won_tackle": "bz_tackles_won",
    "interception": "bz_interceptions",
    "total_clearance": "bz_clearances",
    "outfielder_block": "bz_blocks",
    "ball_recovery": "bz_recoveries",
    "aerial_won": "bz_aerials_won",
    "aerial_lost": "bz_aerials_lost",
    "duel_won": "bz_duels_won",
    "duel_lost": "bz_duels_lost",
    "challenge_lost": "bz_dribbled_past",
    "error_lead_to_a_shot": "bz_errors_to_shot",
    "error_lead_to_a_goal": "bz_errors_to_goal",
}


class BzzoiroUnavailableError(RuntimeError):
    """Bzzoiro cannot be read: no token, refused, spent, or not answering."""


def saved_token() -> str:
    """The token, or ``""``. Tolerates ``BZZOIRO_KEY=`` or ``Token `` saved around it."""
    value = os.environ.get(ENV_VAR, "")
    if not value and sys.platform == "win32":
        import winreg

        for hive, path in (
            (winreg.HKEY_CURRENT_USER, "Environment"),
            (
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            ),
        ):
            try:
                with winreg.OpenKey(hive, path) as env:
                    value = winreg.QueryValueEx(env, ENV_VAR)[0]
                    break
            except OSError:
                continue
    value = re.sub(r"^\s*(?:[A-Z_]+\s*=\s*)?(?:Authorization:\s*)?(?:Token\s+)?", "", value)
    return value.strip().strip("\"'")


class Client:
    """A paced, quota-aware reader. One per run."""

    def __init__(
        self,
        token: str,
        session: Any = None,
        per_second: float = PER_SECOND,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not token:
            raise BzzoiroUnavailableError(f"{ENV_VAR} is not set")
        self.session = session if session is not None else requests.Session()
        self._headers = {
            "Authorization": f"Token {token}",
            "User-Agent": "football-research-client",
            "Accept": "application/json",
        }
        self._interval = 1.0 / per_second
        self._sleep, self._clock = sleep, clock
        self._next = 0.0
        self.requests_made = 0
        self.remaining: int | None = None

    def _pace(self) -> None:
        wait = self._next - self._clock()
        if wait > 0:
            self._sleep(wait)
        self._next = max(self._clock(), self._next) + self._interval

    def get(self, path: str, **params: Any) -> Any:
        """The decoded reply, ``None`` for a 404.

        Raises:
            BzzoiroUnavailableError: Refused, out of allowance, or silent.
        """
        if self.remaining is not None and self.remaining <= QUOTA_RESERVE:
            raise BzzoiroUnavailableError(
                f"only {self.remaining} requests left today; keeping {QUOTA_RESERVE} in hand"
            )
        problem = "no attempt made"
        for attempt in range(4):
            self._pace()
            try:
                reply = self.session.get(
                    BASE_URL + path,
                    params=params,
                    headers=self._headers,
                    timeout=30,
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                problem = type(exc).__name__
                self._sleep(2.0 * (attempt + 1))
                continue
            self.requests_made += 1
            found = re.search(r"r=(\d+)", reply.headers.get("ratelimit", ""))
            if found:
                self.remaining = int(found.group(1))
            if reply.status_code == 404:
                return None
            try:
                body = reply.json()
            except ValueError:
                body = None
            if reply.status_code == 200 and body is not None:
                return body
            code = body.get("code", "") if isinstance(body, dict) else ""
            if reply.status_code in (401, 402, 403) or code == "taster_exhausted":
                raise BzzoiroUnavailableError(f"HTTP {reply.status_code} {code} for {path}")
            problem = f"HTTP {reply.status_code}"
            self._sleep(float(reply.headers.get("Retry-After", 2.0 * (attempt + 1))))
        raise BzzoiroUnavailableError(f"no usable answer for {path} ({problem})")


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _store(data: Any, path: Path) -> None:
    write_bytes(json.dumps(data).encode("utf-8"), path)


def season_events(client: Client, code: str, season: str, cache: Path = CACHE_DIR) -> list[dict]:
    """The finished league matches of one division and season, oldest first."""
    league = LEAGUE_IDS[code]
    year = 2000 + int(season[:2])
    index = cache / "index" / f"seasons_{code}.json"
    seasons = _read(index)
    if not seasons or all(s["year"] != year for s in seasons["seasons"]):
        seasons = client.get(f"/leagues/{league}/seasons/")
        _store(seasons, index)
    match = next((s for s in seasons["seasons"] if s["year"] == year), None)
    if match is None:
        raise BzzoiroUnavailableError(f"{code} {season} is not among Bzzoiro's seasons")
    rows: list[dict] = []
    offset = 0
    while True:
        page = client.get(
            "/events/",
            league_id=league,
            season_id=match["id"],
            status="finished",
            limit=200,
            offset=offset,
        )
        rows.extend(page["results"])
        offset += 200
        if offset >= page["count"]:
            break
    return sorted(
        (e for e in rows if e.get("stage") in LEAGUE_STAGES), key=lambda e: e["event_date"]
    )


def match_lines(
    client: Client, event: dict, season_dir: Path, now: datetime | None = None
) -> list[dict]:
    """One match's player lines, from the cache when it can be trusted.

    An empty reply is never stored, so a match whose statistics are late is
    asked for again next time rather than remembered as having none.
    """
    path = season_dir / f"{event['id']}.json"
    stored = _read(path)
    now = now or datetime.now(UTC)
    if stored is not None:
        recent = now - datetime.fromisoformat(event["event_date"]) < SETTLING
        age = now - datetime.fromtimestamp(path.stat().st_mtime, UTC)
        if not (recent and age > RECHECK_AFTER):
            return stored.get("player_stats", [])
    fresh = client.get(f"/events/{event['id']}/player-stats/")
    if fresh and fresh.get("player_stats"):
        _store(fresh, path)
        return fresh["player_stats"]
    return stored.get("player_stats", []) if stored else []


def player_names(client: Client, wanted: dict[int, int], cache: Path = CACHE_DIR) -> dict[int, str]:
    """Names for ``{player_id: team_id}``: match lines carry only the id.

    Squad lists answer most of them thirty at a time; anyone who has since left
    is looked up alone. What is learnt is kept for good.
    """
    path = cache / "names.json"
    names = {int(k): v for k, v in (_read(path) or {}).items()}
    teams = sorted({team for player, team in wanted.items() if player not in names})
    try:
        for team in teams:
            page = client.get("/players/", team_id=team, limit=200)
            for player in (page or {}).get("results", []):
                names[player["id"]] = player["name"]
        for player_id in sorted(set(wanted) - set(names)):
            player = client.get(f"/players/{player_id}/")
            if player and player.get("name"):
                names[player_id] = player["name"]
    finally:
        _store(names, path)
    return names


class SeasonTotals(NamedTuple):
    #: One row per player and division: ``League``, ``team_id``, ``club``,
    #: ``Player`` and the :data:`STATS` summed over the season.
    players: pd.DataFrame
    #: ``League``, ``team_id``, ``xg_against``: opponents' xG per match.
    teams: pd.DataFrame
    #: Finished matches found, and how many of them had player lines.
    matches: int
    with_lines: int


def _merge_split_records(lines: pd.DataFrame) -> pd.DataFrame:
    """One id for a player Bzzoiro filed twice at one club.

    Same name and club under two ids that never appear in the same match is one
    man recorded twice. Two ids that do share a match are two people and are
    left alone.
    """
    from footballml.players.fifa import normalise_name

    key = ["League", "team_id", "_name"]
    lines = lines.assign(_name=lines["Player"].map(normalise_name))
    ids = lines.groupby(key)["player_id"].unique()
    for found in ids[ids.map(len) > 1]:
        mine = lines["player_id"].isin(found)
        if lines[mine].groupby("match")["player_id"].nunique().max() == 1:
            lines.loc[mine, "player_id"] = found[0]
    return lines.drop(columns="_name")


def season_totals(
    client: Client, season: str, codes: list[str], cache: Path = CACHE_DIR
) -> SeasonTotals:
    """Everything Bzzoiro has on a season in progress, summed per player."""
    season_dir = cache / str(2000 + int(season[:2]))
    rows: list[dict] = []
    sides: list[dict] = []
    matches = with_lines = 0
    for code in codes:
        for event in season_events(client, code, season, cache):
            matches += 1
            lines = match_lines(client, event, season_dir)
            if not lines:
                continue
            with_lines += 1
            clubs = {
                event["home_team_id"]: event["home_team"],
                event["away_team_id"]: event["away_team"],
            }
            xg = dict.fromkeys(clubs, 0.0)
            for line in lines:
                team = line["team_id"]
                xg[team] = xg.get(team, 0.0) + float(line.get("expected_goals") or 0)
                rows.append(
                    {
                        "League": code,
                        "match": event["id"],
                        "player_id": line["player_id"],
                        "team_id": team,
                        "club": clubs.get(team),
                        **{ours: line.get(theirs) for theirs, ours in STATS.items()},
                    }
                )
            home, away = event["home_team_id"], event["away_team_id"]
            sides.append({"League": code, "team_id": home, "xg_against": xg.get(away, 0.0)})
            sides.append({"League": code, "team_id": away, "xg_against": xg.get(home, 0.0)})
    if not rows:
        raise BzzoiroUnavailableError(f"no player lines for {season}")

    lines_frame = pd.DataFrame(rows)
    columns = list(STATS.values())
    # Absent means none: a player with no shot has no xG field at all.
    lines_frame[columns] = lines_frame[columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    wanted = dict(zip(lines_frame["player_id"], lines_frame["team_id"], strict=True))
    names = player_names(client, wanted, cache)
    lines_frame["Player"] = lines_frame["player_id"].map(names)
    lines_frame = _merge_split_records(lines_frame.dropna(subset=["Player"]))

    totals = lines_frame.groupby(["League", "player_id"])[columns].sum().reset_index()
    home_club = (
        lines_frame.groupby(["League", "player_id", "team_id", "club", "Player"])["minutes"]
        .sum()
        .reset_index()
        .sort_values("minutes", ascending=False)
        .drop_duplicates(["League", "player_id"])
    )
    players = totals.merge(
        home_club[["League", "player_id", "team_id", "club", "Player"]],
        on=["League", "player_id"],
    )
    teams = pd.DataFrame(sides).groupby(["League", "team_id"])["xg_against"].mean().reset_index()
    logger.info(
        "Bzzoiro %s: %d of %d matches with player lines, %d players; %d requests, %s left today",
        season,
        with_lines,
        matches,
        len(players),
        client.requests_made,
        client.remaining,
    )
    return SeasonTotals(players[players["minutes"] > 0], teams, matches, with_lines)
