"""Suite-wide guards."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from footballml.ingest import bzzoiro

# The module, not the FastAPI instance: `footballml/api/__init__.py` rebinds the
# package attribute `app` to the application object.
api_app = importlib.import_module("footballml.api.app")

#: The real reader of the token, for the tests that are about it.
REAL_SAVED_TOKEN = bzzoiro.saved_token


@pytest.fixture(autouse=True)
def no_bzzoiro_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test may use the machine's Bzzoiro token.

    It is read from the environment or the Windows registry, so on the machine
    that has one, any test reaching the fallback would spend the day's real
    allowance and depend on a third party being up.
    """
    monkeypatch.setattr(bzzoiro, "saved_token", lambda: "")


@pytest.fixture(autouse=True)
def no_live_fixture_board(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No test may write the fixture board the running site serves after a restart.

    Any test that builds the board through the real refresh path saves it, and one
    did: the live file became a one-fixture test board, which the next restart
    refused, making the first visitor wait for a rebuild.
    """
    monkeypatch.setattr(api_app, "UPCOMING_BOARD_PATH", tmp_path / "upcoming_board.json")


@pytest.fixture(autouse=True)
def no_health_report(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test may run the end-of-job health checks.

    They read the live data directory and write ``logs/health.json``; a test of
    the daily or weekly job's control flow wants neither.
    """
    weekly = importlib.import_module("pipelines.weekly")
    daily = importlib.import_module("pipelines.daily")
    monkeypatch.setattr(weekly, "report_health", lambda: None)
    monkeypatch.setattr(daily, "report_health", lambda: None)
