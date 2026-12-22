"""PitchAPI: per-match player statistics, summed into a season for each player.

PitchAPI serves, for every match, a ``players`` file (the box-score numbers) and
an ``advanced`` file (possession value, carries, creation, defending). This
module does two separable jobs:

* :func:`refresh_season` downloads what is missing -- the only function here that
  touches the network, and the only one that reads the key;
* :func:`season_totals` reads what is on disk and sums it per player, with no
  network at all, so everything downstream can be tested and rebuilt offline.

**The key.** Read from ``PITCHAPI_KEY`` (or, on Windows, the saved user or system
environment, which is where a scheduled task finds it). It may be saved with
extra text around it, so it is extracted by shape. It is sent only to
:data:`BASE`, redirects are refused so it cannot follow one elsewhere, and it is
never logged, printed or put in an exception message.

**Two defects handled.**

* Since September 2026 about half the matches arrived with every creation figure
  (xAG, xG chain, xG build-up) exactly zero. All-or-nothing per match, so those
  matches are treated as *missing* for those three fields and the player's
  per-90 is taken over the matches that do have them. PitchAPI has since repaired
  them; the guard stays, because the same fault would otherwise read as a player
  who never builds an attack.
* One match reports top speed in another unit (values around 9,900). Anything
  over 40 m/s is a unit error and is dropped.

Physical figures exist only for some competitions, so their minutes are tracked
separately and a player is never judged on distances he was not measured for.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

BASE = "https://api.pitchapi.dev"
ENV_VAR = "PITCHAPI_KEY"
_KEY_SHAPE = re.compile(r"pk_(?:live|test)_[A-Za-z0-9_-]+")

#: PitchAPI country code -> our division code.
COUNTRY_TO_DIVISION = {"ENG": "E0", "ESP": "SP1", "GER": "D1", "ITA": "I1", "FRA": "F1"}

#: Our name for a figure -> (group, field) in the ``advanced`` file.
ADVANCED_FIELDS: dict[str, tuple[str, str]] = {
    "xt": ("possession_value", "xt_total"),
    "vaep": ("possession_value", "vaep_total"),
    "vaep_off": ("possession_value", "vaep_offensive"),
    "vaep_def": ("possession_value", "vaep_defensive"),
    "prog_passes": ("passing", "progressive_passes"),
    "prog_pass_dist": ("passing", "progressive_pass_distance"),
    "into_box": ("passing", "passes_into_box"),
    "through_balls": ("passing", "through_balls"),
    "crosses": ("passing", "crosses"),
    "switches": ("passing", "switches"),
    "key_passes": ("passing", "key_passes"),
    "carries": ("carrying", "carries"),
    "carry_dist": ("carrying", "carry_distance"),
    "prog_carries": ("carrying", "progressive_carries"),
    "prog_carry_dist": ("carrying", "progressive_carry_distance"),
    "carries_third": ("carrying", "carries_into_final_third"),
    "carries_box": ("carrying", "carries_into_box"),
    "take_ons": ("carrying", "take_ons"),
    "take_ons_won": ("carrying", "take_ons_won"),
    "miscontrols": ("carrying", "miscontrols"),
    "dispossessed": ("carrying", "dispossessed"),
    "sca": ("creation", "sca"),
    "gca": ("creation", "gca"),
    "chances_created": ("creation", "chances_created"),
    "second_assists": ("creation", "second_assists"),
    "xag": ("creation", "xag"),
    "xg_chain": ("creation", "xg_chain"),
    "xg_buildup": ("creation", "xg_buildup"),
    "tackles": ("defending", "tackles"),
    "interceptions": ("defending", "interceptions"),
    "blocks": ("defending", "blocks"),
    "clearances": ("defending", "clearances"),
    "aerials": ("defending", "aerials"),
    "aerials_won": ("defending", "aerials_won"),
}

#: The three figures that arrive as zeros when a match's creation data is missing.
CREATION_FIELDS = frozenset({"xag", "xg_chain", "xg_buildup"})

#: ``players`` file stat key -> our name, summed as a plain count.
COUNT_STATS: dict[str, str] = {
    "goals": "goals",
    "assists": "assists",
    "total_shots": "shots",
    "ShotsOnTarget": "shots_on_target",
    "expected_goals_non_penalty": "np_xg",
    "expected_goals_on_target_variant": "xgot",
    "expected_assists": "xa",
    "touches": "touches",
    "touches_opp_box": "box_touches",
    "passes_into_final_third": "into_third",
    "line_breaking_passes": "line_breaking",
    "recoveries": "recoveries",
    "dribbled_past": "dribbled_past",
    "corners": "corners",
    "fouls": "fouls",
    "was_fouled": "fouled",
    "penalties_won": "penalties_won",
    "conceded_penalties": "penalties_conceded",
    "errors_led_to_shot": "errors_to_shot",
    "errors_led_to_goal": "errors_to_goal",
    # Goalkeeping.
    "saves": "saves",
    "goals_conceded": "goals_conceded",
    "expected_goals_on_target_faced": "xgot_faced",
    "goals_prevented": "goals_prevented",
    "keeper_high_claim": "high_claims",
    "keeper_sweeper": "sweeper_actions",
    "punches": "punches",
    "saved_penalties": "penalties_saved",
}

#: Stat key -> (successes column, attempts column), read from ``value`` and ``total``.
RATIO_STATS: dict[str, tuple[str, str]] = {
    "accurate_passes": ("passes_ok", "passes"),
    "ground_duels_won": ("ground_won", "ground"),
    "long_balls_accurate": ("long_ok", "long"),
    "accurate_crosses": ("crosses_ok", "crosses_tried"),
}

PHYSICAL_STATS = {
    "physical_metrics_distance_covered": "distance",
    "physical_metrics_sprinting": "sprint_dist",
    "physical_metrics_number_of_sprints": "sprints",
    "physical_metrics_topspeed": "top_speed",
}

#: Top speed above this is a unit error (one match reports it as ~9,900).
MAX_PLAUSIBLE_SPEED = 40.0


def saved_key() -> str:
    """The API key, or ``""``. Never log what this returns."""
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
    found = _KEY_SHAPE.search(value or "")
    return found.group(0) if found else ""


# --- reading what is on disk -------------------------------------------------


def _stat_values(player: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {s["key"]: s["stat"] for group in player["stats"] for s in group["stats"].values()}


def _read(path: Path) -> Any | None:
    """The parsed file, or ``None`` when it is absent or recorded as unavailable."""
    if not path.exists():
        return None
    blob = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(blob, dict) and "unavailable" in blob:
        return None
    return blob


def _as_players(blob: Any) -> list[dict[str, Any]]:
    if blob is None:
        return []
    return blob.get("players", []) if isinstance(blob, dict) else blob


def has_creation(blob: Any) -> bool:
    """True when at least one player has a non-zero xG chain -- i.e. it was measured."""
    return any(((p.get("creation") or {}).get("xg_chain") or 0) != 0 for p in _as_players(blob))


def season_totals(data_dir: Path, year: str, half: int | None = None) -> pd.DataFrame:
    """One row per player for a season, summed over every match on disk.

    Args:
        data_dir: The ``data/raw/pitchapi`` folder.
        year: The season's starting year as PitchAPI folders name it, e.g. ``"2026"``.
        half: ``0`` or ``1`` keeps alternate matches (by date), for split-half
            reliability checks. ``None`` keeps all.
    """
    totals: dict[tuple[str, int], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    who: dict[tuple[str, int], dict[tuple, float]] = defaultdict(lambda: defaultdict(float))

    for country, division in COUNTRY_TO_DIVISION.items():
        listing_path = data_dir / f"matches_{country}_{year}.json"
        if not listing_path.exists():
            continue
        listing = sorted(
            json.loads(listing_path.read_text(encoding="utf-8")),
            key=lambda m: (m["date"], m["id"]),
        )
        for match in listing if half is None else listing[half::2]:
            _add_match(totals, who, data_dir, year, division, match)

    rows = []
    for key, t in totals.items():
        name, team_id, team = max(who[key], key=lambda k: who[key][k])
        rows.append(
            {
                "League": key[0],
                "player_id": key[1],
                "Player": name,
                "team_id": team_id,
                "pa_team": team,
                **t,
            }
        )
    return pd.DataFrame(rows)


def _add_match(
    totals: dict, who: dict, data_dir: Path, year: str, division: str, match: dict[str, Any]
) -> None:
    names = {match[s]["id"]: match[s]["name"] for s in ("home_team", "away_team")}
    players = _as_players(_read(data_dir / year / f"{match['id']}_players.json"))
    advanced = _as_players(_read(data_dir / year / f"{match['id']}_advanced.json"))
    creation_ok = has_creation(advanced)

    # How much of the ball each side had decides how much a defender could have
    # done: more touches for the opponent means more to defend against.
    touches: dict[int, float] = defaultdict(float)
    for p in players:
        touches[p["team_id"]] += float(_stat_values(p).get("touches", {}).get("value") or 0)
    every = sum(touches.values())

    minutes: dict[int, float] = {}
    for p in players:
        stats = _stat_values(p)
        played = float(stats.get("minutes_played", {}).get("value") or 0)
        if played <= 0:
            continue
        pid = p["player"]["id"]
        key = (division, pid)
        minutes[pid] = played
        who[key][(p["player"]["name"], p["team_id"], names.get(p["team_id"]))] += played
        t = totals[key]
        t["minutes"] += played
        t["opp_share_minutes"] += played * (1 - touches[p["team_id"]] / every if every else 0.5)
        for source, ours in COUNT_STATS.items():
            t[ours] += float(stats.get(source, {}).get("value") or 0)
        for source, (won, tried) in RATIO_STATS.items():
            stat = stats.get(source, {})
            t[won] += float(stat.get("value") or 0)
            t[tried] += float(stat.get("total") or 0)
        if "physical_metrics_distance_covered" in stats:
            t["physical_minutes"] += played
            for source, ours in PHYSICAL_STATS.items():
                value = float(stats.get(source, {}).get("value") or 0)
                if ours == "top_speed":
                    value = 0.0 if value > MAX_PLAUSIBLE_SPEED else value
                    t[ours] = max(t[ours], value)
                else:
                    t[ours] += value

    for p in advanced:
        pid = p["player"]["id"]
        if pid not in minutes:
            continue
        t = totals[(division, pid)]
        t["adv_minutes"] += minutes[pid]
        if creation_ok:
            t["creation_minutes"] += minutes[pid]
        for ours, (group, field) in ADVANCED_FIELDS.items():
            if ours in CREATION_FIELDS and not creation_ok:
                continue
            t[ours] += float((p.get(group) or {}).get(field) or 0)


# --- downloading what is missing ---------------------------------------------


class Quota(RuntimeError):
    """The provider refused us; stop rather than push."""


class Client:
    """A paced reader. One per run; the key never leaves this object."""

    def __init__(self, key: str, pause: float = 0.2) -> None:
        import requests

        if not key:
            raise ValueError(f"{ENV_VAR} is not saved; nothing was sent")
        self._session = requests.Session()
        self._session.headers.update({"X-API-KEY": key, "User-Agent": "football-research-client"})
        self._pause = pause
        self.calls = 0

    def get(self, path: str, **params: Any) -> Any | None:
        """The response's ``data``; ``None`` for a 404 or after repeated failure."""
        for attempt in range(4):
            time.sleep(self._pause)
            self.calls += 1
            try:
                # Redirects are refused so the key can only ever reach BASE.
                r = self._session.get(BASE + path, params=params, timeout=30, allow_redirects=False)
                body = r.json()
            except Exception as exc:  # noqa: BLE001 - retried, and logged by type only
                logger.warning("%s: %s", path, type(exc).__name__)
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 200 and "data" in body:
                return body["data"]
            if r.status_code == 404:
                return None
            code = (body.get("error") or {}).get("code", "")
            if code == "DAILY_QUOTA_EXCEEDED" or r.status_code in (401, 403):
                raise Quota(f"HTTP {r.status_code} {code}")
            time.sleep(float(r.headers.get("Retry-After", 3 * (attempt + 1))))
        return None


def refresh_season(
    client: Client, data_dir: Path, division_ids: dict[str, dict], season: str
) -> dict[str, int]:
    """Fetch matches PitchAPI has that we do not, and re-ask for repaired ones.

    A stored file is replaced only by one at least as complete: an ``advanced``
    file with creation data is never overwritten by one without.

    Args:
        division_ids: ``leagues.json`` -- ``{country: {"id": ...}}``.
        season: PitchAPI's name for the season, e.g. ``"2026/2027"``.
    """
    year = season[:4]
    (data_dir / year).mkdir(parents=True, exist_ok=True)
    new = retried = repaired = 0
    for country, league in division_ids.items():
        listing = client.get(f"/v1/leagues/{league['id']}/matches", season=season)
        if not listing:
            continue
        matches = listing["matches"]
        (data_dir / f"matches_{country}_{year}.json").write_text(
            json.dumps(matches), encoding="utf-8"
        )
        for m in matches:
            for kind, tail in (("players", "players"), ("advanced", "advanced/players")):
                target = data_dir / year / f"{m['id']}_{kind}.json"
                old = json.loads(target.read_text(encoding="utf-8")) if target.exists() else None
                usable = old is not None and not (isinstance(old, dict) and "unavailable" in old)
                if usable and (kind == "players" or has_creation(old)):
                    continue
                data = client.get(f"/v1/matches/{m['id']}/{tail}")
                if old is None:
                    new += 1
                else:
                    retried += 1
                if data is None:
                    continue
                if usable and kind == "advanced":
                    if not has_creation(data):
                        continue
                    repaired += 1
                target.write_text(json.dumps(data), encoding="utf-8")
    return {"new": new, "retried": retried, "repaired": repaired, "requests": client.calls}
