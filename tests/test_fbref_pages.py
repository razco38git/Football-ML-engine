"""This season's FBref pages must refresh, and a bad download must change nothing.

soccerdata serves a stored player page for good. On 2026-11-30 the 2026/27
``misc`` and ``keeper`` pages still dated from 15 September: the published
ratings held 5.8 matches of defending at most, against 11 played.

The tests drive the real ``soccerdata.FBref`` subclass with the browser
download replaced, because the fault was in which method gets called with what,
not in any parsing.
"""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from footballml.players import fbref_pages as fp

sd = pytest.importorskip("soccerdata")

URL = "https://fbref.com/en/comps/9/misc/players/x"
NAME = "players_ENG-Premier League_2627_misc.html"


def page(stat: str = "misc", players: int = 30, nineties: float | None = 11.0) -> bytes:
    """A stats page shaped like FBref's: the table inside an HTML comment."""
    value = "" if nineties is None else str(nineties)
    rows = "".join(
        f"<tr><td data-stat='player'>P{i}</td><td data-stat='minutes_90s'>{value}</td></tr>"
        for i in range(players)
    )
    table = f"<table id='stats_{stat}'><tbody>{rows}</tbody></table>"
    return f"<html><body><div><!-- {table} --></div></body></html>".encode()


BOT_CHECK = b"<html><body><h1>Just a moment...</h1><div id='captcha'></div></body></html>"
OLD = page(nineties=4.0)
NEW = page(nineties=12.0)


def age(path: Path, hours: float) -> None:
    stamp = time.time() - hours * 3600
    os.utime(path, (stamp, stamp))


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch):
    """Replace the browser download; record what was asked for."""
    asked: list[str] = []
    answer: dict[str, object] = {"body": NEW}

    def fake(self, url, filepath=None, var=None):
        asked.append(url)
        body = answer["body"]
        if isinstance(body, Exception):
            raise body
        if filepath is not None:
            filepath.write_bytes(body)
        return io.BytesIO(body)

    monkeypatch.setattr(sd.FBref, "_download_and_save", fake)
    return asked, answer


@pytest.fixture
def reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Constructing a real reader launches Chrome. Nothing here browses, CI has
    # no browser, and the first run of this file left a driver process behind.
    monkeypatch.setattr(
        sd.FBref, "_init_webdriver", lambda self: SimpleNamespace(quit=lambda: None)
    )
    return fp.fbref_reader(["ENG-Premier League"], "2627", "2627", headless=True, data_dir=tmp_path)


def stored(tmp_path: Path, body: bytes = OLD, hours: float = 24, name: str = NAME) -> Path:
    path = tmp_path / name
    path.write_bytes(body)
    age(path, hours)
    return path


# --- the bug ------------------------------------------------------------------


def test_a_stale_current_season_page_is_downloaded_again(tmp_path, downloads, reader) -> None:
    asked, _ = downloads
    path = stored(tmp_path)

    served = reader.get(URL, path).read()

    assert asked == [URL]
    assert served == NEW
    assert path.read_bytes() == NEW


def test_a_recent_page_is_served_without_a_download(tmp_path, downloads, reader) -> None:
    asked, _ = downloads
    path = stored(tmp_path, hours=1)

    assert reader.get(URL, path).read() == OLD
    assert asked == []


def test_a_finished_season_is_never_downloaded_again(tmp_path, downloads, reader) -> None:
    asked, _ = downloads
    path = stored(tmp_path, hours=24 * 400, name="players_ENG-Premier League_2526_misc.html")

    assert reader.get(URL, path).read() == OLD
    assert asked == []


# --- a bad download must change nothing ---------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        BOT_CHECK,
        b"",
        page(players=3),
        page(nineties=None),
        page(stat="keeper", nineties=12.0),
        page(nineties=2.0),
        RuntimeError("CAPTCHA detected and could not be solved."),
    ],
    ids=["bot check", "empty", "too few", "cells blank", "wrong table", "older", "download fails"],
)
def test_anything_unusable_keeps_the_stored_page(tmp_path, downloads, reader, body) -> None:
    _, answer = downloads
    answer["body"] = body
    path = stored(tmp_path)

    served = reader.get(URL, path).read()

    assert served == OLD
    assert path.read_bytes() == OLD
    assert [p.name for p in tmp_path.glob("*.incoming")] == []


def test_with_nothing_stored_a_bad_page_is_an_error_not_data(tmp_path, downloads, reader) -> None:
    _, answer = downloads
    answer["body"] = BOT_CHECK
    path = tmp_path / NAME

    with pytest.raises(fp.UnusablePageError):
        reader.get(URL, path)

    assert not path.exists()


def test_with_nothing_stored_a_good_page_is_kept(tmp_path, downloads, reader) -> None:
    path = tmp_path / NAME

    assert reader.get(URL, path).read() == NEW
    assert path.read_bytes() == NEW


def test_other_pages_are_left_to_soccerdata(tmp_path, downloads, reader) -> None:
    """Schedules and season lists have their own freshness rules."""
    asked, _ = downloads
    path = stored(tmp_path, name="schedule_ENG-Premier League_2627.html", hours=24 * 30)

    assert reader.get(URL, path).read() == OLD
    assert asked == []


# --- the wiring ---------------------------------------------------------------


def test_the_subclass_keeps_the_name_soccerdata_uses_to_find_leagues() -> None:
    cls = fp._refreshing_class("2627")
    assert cls.__name__ == "FBref"
    assert cls._all_leagues() == sd.FBref._all_leagues()


def test_player_stats_are_read_through_the_refreshing_reader() -> None:
    source = (
        Path(__file__).resolve().parents[1] / "src" / "footballml" / "players" / "fbref.py"
    ).read_text(encoding="utf-8")
    assert "sd.FBref(" not in source, "a raw reader serves this season's pages for good"
    assert "fbref_reader(" in source
