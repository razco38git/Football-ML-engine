"""Re-download this season's FBref player pages, without ever losing a good one.

soccerdata's `FBref.read_player_season_stats` asks for a page with
``self.get(url, filepath)`` and no cache bypass, so a player page stored once is
served for good. For a finished season that is right. For the season in progress
it froze the numbers on the day of the first download: on 2026-11-30 the 2026/27
``misc`` and ``keeper`` pages still dated from 15 September. The published
ratings held at most 5.8 matches of defending against 11 played, and keepers
were judged on a median of four. `footballml.players.fbref` says the season in
progress "is never served from cache" -- true of this project's own cache, and
not of the HTML underneath it.

The reader built here re-downloads a current-season player page once it is older
than :data:`PLAYER_PAGE_MAX_AGE`. The new page goes to a side file first and
replaces the stored one only if it is the table that was asked for, has players
with minutes in it, and covers **at least as much football** as the copy being
replaced. Anything else -- a bot check, an error page, a table served with its
cells blank, which FBref does for several tables -- leaves the stored copy where
it was, and that copy is served.

Nothing here tries to get past a bot check. The browser stays headless, which is
soccerdata's mode that gives up on a CAPTCHA rather than operating it.
"""

from __future__ import annotations

import functools
import io
import logging
import re
import time
from datetime import timedelta
from pathlib import Path
from typing import IO, Any

from footballml.atomic import write_bytes

logger = logging.getLogger(__name__)

#: How old a current-season player page may be before it is fetched again.
#: The ratings are rebuilt weekly, so anything under a week would do; half a day
#: matches the schedule pages and keeps a rerun the same morning free.
PLAYER_PAGE_MAX_AGE = timedelta(hours=12)

#: A league's keeper table is the smallest there is, and has two or more rows per
#: club once a round has been played.
MIN_PLAYERS = 10

_PLAYER_PAGE = re.compile(r"^players_.+_(?P<season>\d{4})_(?P<stat>[a-z_]+)\.html$")


class UnusablePageError(RuntimeError):
    """The download is not a player table worth storing."""


def minutes_played(payload: bytes, stat_type: str) -> list[float]:
    """Each player's 90-minute count in a stats page, ``[]`` if it has no table.

    FBref ships most tables inside an HTML comment, so the markers are stripped
    before parsing.
    """
    from lxml import html

    document = html.fromstring(payload.replace(b"<!--", b"").replace(b"-->", b""))
    rows = document.xpath(f"//table[@id='stats_{stat_type}']//tbody/tr[./td[@data-stat='player']]")
    found: dict[int, float] = {}
    for index, row in enumerate(rows):
        text = "".join(row.xpath("./td[@data-stat='minutes_90s']//text()")).strip()
        try:
            found[index] = float(text.replace(",", ""))
        except ValueError:
            continue
    # A table served with its statistics stripped has players and no numbers.
    if len(found) * 2 < len(rows):
        return []
    return list(found.values())


def check_player_page(payload: bytes, stat_type: str, previous: bytes | None) -> None:
    """Raise :class:`UnusablePageError` unless ``payload`` may replace ``previous``."""
    try:
        fresh = minutes_played(payload, stat_type)
    except Exception as exc:  # lxml raises several unrelated types on junk input
        raise UnusablePageError(f"it could not be read as HTML ({exc})") from exc
    if len(fresh) < MIN_PLAYERS:
        raise UnusablePageError(
            f"it holds {len(fresh)} player(s) with minutes in a '{stat_type}' table, "
            f"fewer than {MIN_PLAYERS}"
        )
    if previous is None:
        return
    held = minutes_played(previous, stat_type)
    if held and max(fresh) < max(held):
        raise UnusablePageError(
            f"its busiest player has {max(fresh):g} matches' minutes, "
            f"the stored copy has {max(held):g}"
        )


def needs_refresh(path: Path, season: str, now: float | None = None) -> str | None:
    """The stat type if ``path`` is a stale player page of ``season``, else ``None``."""
    match = _PLAYER_PAGE.match(path.name)
    if not match or match["season"] != season:
        return None
    if path.exists():
        age = (now if now is not None else time.time()) - path.stat().st_mtime
        if age <= PLAYER_PAGE_MAX_AGE.total_seconds():
            return None
    return match["stat"]


@functools.cache
def _refreshing_class(current_season: str) -> type:
    import soccerdata as sd  # imported lazily: pulls a heavy browser stack

    # Named `FBref` on purpose: soccerdata finds a reader's league ids through
    # `cls.__name__`.
    class FBref(sd.FBref):
        def get(
            self, url: str, filepath: Path | None = None, *args: Any, **kwargs: Any
        ) -> IO[bytes]:
            stat = None if filepath is None else needs_refresh(filepath, current_season)
            if filepath is None or stat is None:
                return super().get(url, filepath, *args, **kwargs)

            incoming = filepath.with_name(filepath.name + ".incoming")
            previous = filepath.read_bytes() if filepath.exists() else None
            try:
                payload = super().get(url, incoming, no_cache=True).read()
                check_player_page(payload, stat, previous)
            except Exception as exc:
                if previous is None:
                    raise
                logger.warning(
                    "Could not refresh %s (%s); keeping the stored copy", filepath.name, exc
                )
                return io.BytesIO(previous)
            finally:
                incoming.unlink(missing_ok=True)
            write_bytes(payload, filepath)
            logger.info("Refreshed %s", filepath.name)
            return io.BytesIO(payload)

    return FBref


def fbref_reader(
    leagues: list[str], seasons: Any, current_season: str, *, headless: bool, **kwargs: Any
) -> Any:
    """A ``soccerdata.FBref`` that keeps this season's player pages current.

    ``headless`` has no default on purpose. soccerdata's own is ``False``, which
    opens a window and lets it try to operate a bot check; a caller has to say
    `footballml.browser.headless`, and a test checks that each one does.
    """
    return _refreshing_class(current_season)(
        leagues=leagues, seasons=seasons, headless=headless, **kwargs
    )
