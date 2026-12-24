"""Deployment settings and the HTTP hardening that goes with them.

The API was written to run on one machine, bound to 127.0.0.1, beside the
pipelines that feed it. Everything here exists for the other case: the same
process serving the public internet from a container. The defaults are the
local ones, so nothing changes for the home setup; a deployment opts in with
``FOOTBALLIQ_PUBLIC=1`` and gets the strict version of every rule.

Settings are read from the environment once, at import, because they describe
the process rather than a request:

``FOOTBALLIQ_PUBLIC``
    ``1`` for an internet-facing deployment. Serve-only: no fixture scraping,
    no background warmer, no writes to disk, and ``/admin/*`` refused unless a
    token is configured.
``FOOTBALLIQ_CORS_ORIGINS``
    Comma-separated browser origins allowed to call the API. Unset means local
    development origins only (``localhost``/``127.0.0.1`` on any port). There is
    no wildcard: the API never needs one, and a wildcard is what lets any page
    on the web script a visitor's browser against it.
``FOOTBALLIQ_ADMIN_TOKEN``
    Bearer token for ``/admin/*``. Unset locally means "loopback callers only",
    which is what ``pipelines.weekly`` needs. Unset in public mode means the
    admin routes are off altogether, because behind a reverse proxy every
    request arrives from loopback and that test would admit the whole internet.
``FOOTBALLIQ_RATE_LIMIT``
    Requests per minute per client for read endpoints (default 300). Rate
    limiting is on in public mode, or locally when either limit is set: one
    page of the site fires a dozen requests at once, and throttling the only
    user of a home install protects nothing.
``FOOTBALLIQ_PREDICT_RATE_LIMIT``
    Requests per minute per client for ``POST /predict``, the one endpoint that
    runs the model live (default 6). It rebuilds features over the whole
    history for the pairing, which measured 7.7 s of CPU per call: twenty a
    minute from one client would keep more than two cores busy.
``FOOTBALLIQ_PREDICT_CONCURRENCY``
    How many ``/predict`` calls may run at once across all clients (default 2).
    Beyond that the API answers 503 at once rather than queueing, so a burst of
    What-If requests cannot starve every other page of the thread pool.
``FOOTBALLIQ_TRUST_PROXY``
    ``1`` to take the client address from ``X-Forwarded-For``. Only correct
    behind a proxy that sets it (Cloud Run, Caddy): anywhere else a client can
    write the header itself and dodge the rate limit.
``FOOTBALLIQ_PROXY_HOPS``
    How many trusted proxies append to ``X-Forwarded-For`` (default 1: Cloud
    Run's front end alone). With Cloudflare proxying in front of it, 2.
"""

from __future__ import annotations

import hmac
import ipaddress
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import TypedDict

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

#: Local development origins: the Vite dev server and `vite preview`, on any
#: port, over either loopback spelling.
LOCAL_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"

#: Largest request body accepted. The only body the API reads is
#: ``PredictRequest`` -- two team names, a division code and a flag -- which is
#: well under a kilobyte. Anything bigger is not a request this API serves.
MAX_BODY_BYTES = 16 * 1024


class CorsOptions(TypedDict, total=False):
    """The keyword arguments `cors_kwargs` passes to Starlette's CORSMiddleware."""

    allow_origins: list[str]
    allow_origin_regex: str
    allow_methods: list[str]
    allow_headers: list[str]
    allow_credentials: bool
    max_age: int


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    public: bool
    cors_origins: tuple[str, ...]
    admin_token: str | None
    rate_limit: int
    predict_rate_limit: int
    rate_limit_enabled: bool
    trust_proxy: bool
    proxy_hops: int = 1
    predict_concurrency: int = 2

    @classmethod
    def from_env(cls) -> Settings:
        origins = tuple(
            o.strip().rstrip("/")
            for o in os.environ.get("FOOTBALLIQ_CORS_ORIGINS", "").split(",")
            if o.strip()
        )
        if "*" in origins:
            raise ValueError(
                "FOOTBALLIQ_CORS_ORIGINS may not contain '*'; list the site's origin instead"
            )
        token = os.environ.get("FOOTBALLIQ_ADMIN_TOKEN", "").strip() or None
        if token is not None and len(token) < 32:
            raise ValueError("FOOTBALLIQ_ADMIN_TOKEN must be at least 32 characters")
        return cls(
            public=_flag("FOOTBALLIQ_PUBLIC"),
            cors_origins=origins,
            admin_token=token,
            rate_limit=_int("FOOTBALLIQ_RATE_LIMIT", 300),
            predict_rate_limit=_int("FOOTBALLIQ_PREDICT_RATE_LIMIT", 6),
            rate_limit_enabled=_flag("FOOTBALLIQ_PUBLIC")
            or bool(os.environ.get("FOOTBALLIQ_RATE_LIMIT", "").strip())
            or bool(os.environ.get("FOOTBALLIQ_PREDICT_RATE_LIMIT", "").strip()),
            trust_proxy=_flag("FOOTBALLIQ_TRUST_PROXY"),
            proxy_hops=_int("FOOTBALLIQ_PROXY_HOPS", 1),
            predict_concurrency=_int("FOOTBALLIQ_PREDICT_CONCURRENCY", 2),
        )

    def cors_kwargs(self) -> CorsOptions:
        """Keyword arguments for Starlette's ``CORSMiddleware``.

        Explicit origins when configured, local development origins otherwise.
        Never both: a deployment that names its site should not also answer a
        page served from a visitor's own ``localhost``.
        """
        options = CorsOptions(
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
            allow_credentials=False,
            max_age=600,
        )
        if self.cors_origins:
            options["allow_origins"] = list(self.cors_origins)
        else:
            options["allow_origin_regex"] = LOCAL_ORIGIN_REGEX
        return options


settings = Settings.from_env()


def client_address(
    request: Request, trust_proxy: bool | None = None, proxy_hops: int | None = None
) -> str:
    """The caller's address, for rate limiting.

    Behind trusted proxies, counted from the *right* of ``X-Forwarded-For``:
    each proxy appends the address it received the request from, so the entry
    our outermost proxy wrote is ``proxy_hops`` from the end, and everything to
    its left is whatever the client chose to send.
    """
    trust = settings.trust_proxy if trust_proxy is None else trust_proxy
    hops_back = settings.proxy_hops if proxy_hops is None else proxy_hops
    if trust:
        forwarded = request.headers.get("x-forwarded-for", "")
        hops = [h.strip() for h in forwarded.split(",") if h.strip()]
        if len(hops) >= hops_back:
            return hops[-hops_back]
    return request.client.host if request.client else "unknown"


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def require_admin(request: Request) -> None:
    """FastAPI dependency guarding ``/admin/*``.

    Three cases, in order of how much they trust the caller:

    - A token is configured: the request must present it, from anywhere.
      Compared in constant time so the comparison does not leak its length of
      matching prefix.
    - No token, public mode: refused. See the module docstring for why loopback
      cannot be trusted behind a proxy.
    - No token, local mode: loopback callers only -- the weekly job on the same
      machine, which is the only caller there has ever been.
    """
    if settings.admin_token is not None:
        supplied = request.headers.get("authorization", "")
        expected = f"Bearer {settings.admin_token}"
        if not hmac.compare_digest(supplied.encode(), expected.encode()):
            raise HTTPException(401, "Admin token required")
        return
    if settings.public:
        raise HTTPException(403, "Admin routes are disabled on this deployment")
    host = request.client.host if request.client else ""
    if not _is_loopback(host):
        raise HTTPException(403, "Admin routes are only reachable from this machine")


class RateLimiter:
    """A fixed-window counter per (client, bucket).

    Deliberately small: one process, one dict, no shared store. That is enough
    to stop one client from pinning a two-core box on ``/predict``; it is not a
    defence against a distributed flood, which belongs at the edge (Cloudflare,
    the platform's own limits) and is documented as such in ``docs/DEPLOY.md``.

    Memory is bounded by evicting the least recently seen clients.
    """

    def __init__(self, max_clients: int = 10_000, window_seconds: float = 60.0) -> None:
        self.window = window_seconds
        self.max_clients = max_clients
        self._hits: OrderedDict[tuple[str, str], tuple[float, int]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, client: str, bucket: str, limit: int, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        key = (client, bucket)
        with self._lock:
            start, count = self._hits.get(key, (now, 0))
            if now - start >= self.window:
                start, count = now, 0
            count += 1
            self._hits[key] = (start, count)
            self._hits.move_to_end(key)
            while len(self._hits) > self.max_clients:
                self._hits.popitem(last=False)
            return count <= limit

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = RateLimiter()

#: Paths that serve the interactive API docs. Swagger UI loads its script and
#: stylesheet from a CDN, so these get a looser content policy than the JSON
#: endpoints, which need none at all.
_DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")

_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "cross-origin",
    "Permissions-Policy": "geolocation=(), camera=(), microphone=()",
}


class HardeningMiddleware(BaseHTTPMiddleware):
    """Body-size cap, per-client rate limit and security headers, in one pass."""

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)
        # Mutated only from the event loop, between awaits, so no lock needed.
        self._live_predictions = 0

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        refused = self._refuse(request)
        if refused is not None:
            return self._secure(refused, request)

        live = request.method == "POST" and request.url.path == "/predict"
        if live:
            self._live_predictions += 1
        try:
            response = await call_next(request)
        finally:
            if live:
                self._live_predictions -= 1
        return self._secure(response, request)

    def _refuse(self, request: Request) -> Response | None:
        """The early answer for a request that must not reach the app, if any."""
        length = request.headers.get("content-length")
        if length is not None:
            try:
                too_big = int(length) > MAX_BODY_BYTES
            except ValueError:
                return JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
            if too_big:
                return JSONResponse({"detail": "Request body too large"}, status_code=413)

        live = request.method == "POST" and request.url.path == "/predict"
        if settings.rate_limit_enabled and request.method != "OPTIONS":
            bucket, limit = (
                ("predict", settings.predict_rate_limit) if live else ("read", settings.rate_limit)
            )
            if not limiter.allow(client_address(request), bucket, limit):
                return JSONResponse(
                    {"detail": "Too many requests; slow down and retry in a minute"},
                    status_code=429,
                    headers={"Retry-After": "60"},
                )

        if live and self._live_predictions >= settings.predict_concurrency:
            return JSONResponse(
                {"detail": "The live model is busy; retry in a few seconds"},
                status_code=503,
                headers={"Retry-After": "5"},
            )
        return None

    @staticmethod
    def _secure(response: Response, request: Request) -> Response:
        for name, value in _SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        if not request.url.path.startswith(_DOCS_PATHS):
            response.headers.setdefault(
                "Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'"
            )
        if settings.public:
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        return response
