"""Suite-wide guards."""

from __future__ import annotations

import pytest

from footballml.ingest import bzzoiro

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
