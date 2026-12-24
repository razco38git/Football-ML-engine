"""The hardening a public deployment depends on.

Each test names the attack it stops. They run against the real application
object with settings swapped in, so a refactor that unhooks the middleware or
drops the admin guard fails here rather than in production.
"""

from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from footballml import registry
from footballml.api import security
from footballml.api.schemas import PredictRequest

api_app = importlib.import_module("footballml.api.app")

TOKEN = "t" * 40


def _settings(**overrides: object) -> security.Settings:
    base = security.Settings(
        public=False,
        cors_origins=(),
        admin_token=None,
        rate_limit=300,
        predict_rate_limit=6,
        rate_limit_enabled=False,
        trust_proxy=False,
    )
    return dataclasses.replace(base, **overrides)  # type: ignore[arg-type]


@pytest.fixture
def use(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201 - returns a setter
    def apply(**overrides: object) -> security.Settings:
        settings = _settings(**overrides)
        monkeypatch.setattr(security, "settings", settings)
        security.limiter.reset()
        return settings

    yield apply
    security.limiter.reset()


@pytest.fixture
def client() -> TestClient:
    # No lifespan: these tests are about the HTTP layer, not the loaded data,
    # so an endpoint that reaches the (unloaded) state may well 500. That is
    # fine here; what matters is whether the request got that far.
    return TestClient(api_app.app, raise_server_exceptions=False)


# --- admin -------------------------------------------------------------------


def test_admin_refuses_a_remote_caller_on_a_home_install(use, client: TestClient) -> None:
    """TestClient reports its host as "testclient": not loopback, so refused."""
    use()
    assert client.post("/admin/reload").status_code == 403


def test_admin_is_off_on_a_public_deployment_without_a_token(use, client: TestClient) -> None:
    """Behind a proxy every request is loopback; public mode must not trust that."""
    use(public=True)
    assert client.post("/admin/reload").status_code == 403


def test_admin_needs_the_exact_token(use, client: TestClient) -> None:
    use(public=True, admin_token=TOKEN)
    assert client.post("/admin/reload").status_code == 401
    wrong = {"Authorization": f"Bearer {TOKEN[:-1]}x"}
    assert client.post("/admin/reload", headers=wrong).status_code == 401


def test_admin_accepts_the_token(use, client: TestClient, monkeypatch) -> None:
    use(public=True, admin_token=TOKEN)
    monkeypatch.setattr(api_app, "_load_state", lambda: {"matches": 0})
    monkeypatch.setattr(api_app, "_require_model", lambda: (None, _Meta()))
    response = client.post("/admin/reload", headers={"Authorization": f"Bearer {TOKEN}"})
    assert response.status_code == 200
    assert response.json()["reloaded"] is True


class _Meta:
    version = "v-test"


def test_loopback_is_recognised() -> None:
    assert security._is_loopback("127.0.0.1")
    assert security._is_loopback("::1")
    assert not security._is_loopback("10.0.0.1")
    assert not security._is_loopback("testclient")


# --- CORS --------------------------------------------------------------------


def test_cors_wildcard_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FOOTBALLIQ_CORS_ORIGINS", "*")
    with pytest.raises(ValueError, match="may not contain"):
        security.Settings.from_env()


def test_cors_defaults_to_local_origins_only() -> None:
    kwargs = _settings().cors_kwargs()
    assert "allow_origins" not in kwargs
    import re

    pattern = re.compile(str(kwargs["allow_origin_regex"]))
    assert pattern.match("http://localhost:8443")
    assert pattern.match("http://127.0.0.1:5173")
    assert not pattern.match("https://evil.example")
    assert not pattern.match("http://localhost.evil.example")


def test_cors_uses_the_configured_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FOOTBALLIQ_CORS_ORIGINS", "https://footballiq.pages.dev/, https://x.dev")
    kwargs = security.Settings.from_env().cors_kwargs()
    assert kwargs["allow_origins"] == ["https://footballiq.pages.dev", "https://x.dev"]
    assert kwargs["allow_credentials"] is False


def test_live_app_answers_a_foreign_origin_without_cors_headers(client: TestClient) -> None:
    """The app object built at import uses the default (local-only) policy."""
    response = client.get("/leagues", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_short_admin_token_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FOOTBALLIQ_ADMIN_TOKEN", "short")
    with pytest.raises(ValueError, match="32 characters"):
        security.Settings.from_env()


# --- rate limiting -----------------------------------------------------------


def test_predict_is_rate_limited_per_client(use, client: TestClient) -> None:
    """`/predict` runs the model live; one client must not be able to pin the CPU."""
    use(rate_limit_enabled=True, predict_rate_limit=3)
    body = {"home_team": "x", "away_team": "y"}
    codes = [client.post("/predict", json=body).status_code for _ in range(5)]
    assert codes[:3] != [429, 429, 429]
    assert codes[3:] == [429, 429]


def test_reads_have_their_own_budget(use, client: TestClient) -> None:
    use(rate_limit_enabled=True, rate_limit=2, predict_rate_limit=100)
    codes = [client.get("/leagues").status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_rate_limit_window_resets() -> None:
    limiter = security.RateLimiter(window_seconds=60)
    assert limiter.allow("a", "read", 1, now=0.0)
    assert not limiter.allow("a", "read", 1, now=1.0)
    assert limiter.allow("a", "read", 1, now=61.0)


def test_rate_limiter_memory_is_bounded() -> None:
    limiter = security.RateLimiter(max_clients=10)
    for i in range(100):
        limiter.allow(f"c{i}", "read", 5, now=0.0)
    assert len(limiter._hits) == 10


def test_forwarded_for_is_ignored_unless_the_proxy_is_trusted() -> None:
    """Otherwise a client rotates the header and never hits its limit."""
    from starlette.requests import Request

    scope = {
        "type": "http",
        "headers": [(b"x-forwarded-for", b"1.2.3.4, 5.6.7.8")],
        "client": ("9.9.9.9", 1234),
    }
    request = Request(scope)
    assert security.client_address(request, trust_proxy=False) == "9.9.9.9"
    # The last hop is the one our proxy appended; earlier ones are client-chosen.
    assert security.client_address(request, trust_proxy=True, proxy_hops=1) == "5.6.7.8"
    # Two trusted proxies (Cloudflare, then Cloud Run): one further left.
    assert security.client_address(request, trust_proxy=True, proxy_hops=2) == "1.2.3.4"


def test_predict_concurrency_is_capped(use, client: TestClient, monkeypatch) -> None:
    """A burst of live predictions must not take every worker thread."""
    use(predict_concurrency=1)
    middleware = _hardening(client)
    monkeypatch.setattr(middleware, "_live_predictions", 1)
    response = client.post("/predict", json={"home_team": "x", "away_team": "y"})
    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"


def _hardening(client: TestClient) -> security.HardeningMiddleware:
    """The live middleware instance, built on the app's first request."""
    client.get("/leagues")
    stack = api_app.app.middleware_stack
    while stack is not None and not isinstance(stack, security.HardeningMiddleware):
        stack = getattr(stack, "app", None)
    assert stack is not None, "HardeningMiddleware is not installed"
    return stack


# --- request shape -----------------------------------------------------------


def test_oversized_body_is_refused_before_parsing(use, client: TestClient) -> None:
    use()
    big = "x" * (security.MAX_BODY_BYTES + 1)
    response = client.post("/predict", content=big, headers={"Content-Type": "application/json"})
    assert response.status_code == 413


def test_team_names_are_bounded() -> None:
    with pytest.raises(ValueError):
        PredictRequest(home_team="a" * 81, away_team="b")
    with pytest.raises(ValueError):
        PredictRequest(home_team="", away_team="b")


def test_security_headers_are_set(use, client: TestClient) -> None:
    use(public=True)
    response = client.get("/leagues")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["content-security-policy"].startswith("default-src 'none'")
    assert "strict-transport-security" in response.headers


def test_player_search_is_literal_not_a_regex() -> None:
    """A user-supplied regex is a ReDoS, and an invalid one used to be a 500."""
    import pandas as pd

    rows = pd.DataFrame({"Player": ["Kylian Mbappé", "A(b", "aaaa"]})
    assert api_app._name_matches(rows, "A(b")["Player"].tolist() == ["A(b"]
    assert api_app._name_matches(rows, "(a+)+$").empty
    assert api_app._name_matches(rows, "mbapp")["Player"].tolist() == ["Kylian Mbappé"]


# --- public mode -------------------------------------------------------------


def test_public_mode_never_scrapes(use, monkeypatch: pytest.MonkeyPatch) -> None:
    use(public=True)
    monkeypatch.setattr(api_app.state, "_upcoming", None)

    def boom() -> None:
        raise AssertionError("public mode tried to score fixtures, which scrapes")

    monkeypatch.setattr(api_app, "_score_upcoming", boom)
    with pytest.raises(RuntimeError, match="no fixture board"):
        api_app._refresh_upcoming()


# --- model integrity ---------------------------------------------------------


def _artifact(tmp_path: Path) -> Path:
    target = tmp_path / "v1"
    target.mkdir()
    joblib.dump({"not": "a model"}, target / "model.joblib")
    return target


def test_tampered_model_is_refused_before_unpickling(tmp_path: Path) -> None:
    target = _artifact(tmp_path)
    registry.write_checksum(target)
    (target / "model.joblib").write_bytes(b"tampered")
    with pytest.raises(registry.ModelIntegrityError, match="does not match"):
        registry.verify_checksum(target, required=False)


def test_missing_checksum_is_fatal_only_when_required(tmp_path: Path) -> None:
    target = _artifact(tmp_path)
    registry.verify_checksum(target, required=False)
    with pytest.raises(registry.ModelIntegrityError, match="refusing"):
        registry.verify_checksum(target, required=True)


def test_matching_checksum_passes(tmp_path: Path) -> None:
    target = _artifact(tmp_path)
    registry.write_checksum(target)
    registry.verify_checksum(target, required=True)


def test_public_mode_requires_checksums_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FOOTBALLIQ_REQUIRE_MODEL_CHECKSUM", raising=False)
    monkeypatch.setenv("FOOTBALLIQ_PUBLIC", "1")
    assert registry.checksum_required()
    monkeypatch.setenv("FOOTBALLIQ_PUBLIC", "0")
    assert not registry.checksum_required()
