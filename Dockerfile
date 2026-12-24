# Read-only serving image for the FootballIQ API.
#
# Build the bundle first, at home, where the data lives:
#     python -m pipelines.export_bundle
#     docker build -t footballiq-api .
#
# The image holds code, pinned libraries and the exported bundle -- no raw
# scrapes, no API keys, no pipelines that write. It runs as an unprivileged
# user that cannot write to /app at all, and in public mode, which disables
# scraping, background work, disk writes and the admin routes.

FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY deploy/requirements.txt deploy/requirements.txt
RUN pip install -r deploy/requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY pipelines/__init__.py pipelines/export_bundle.py ./pipelines/
RUN pip install --no-deps -e .

COPY deploy/bundle/ ./
# Fail the build, not the first request, if the bundle is not what was exported.
RUN python - <<'PY'
import hashlib, pathlib, sys
root = pathlib.Path("/app")
bad = []
for line in (root / "MANIFEST.sha256").read_text().splitlines():
    digest, rel = line.split("  ", 1)
    p = root / rel
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        bad.append(rel)
sys.exit(f"bundle mismatch: {bad[:5]}" if bad else 0)
PY

RUN useradd --system --uid 10001 --no-create-home app \
    && chown -R root:root /app && chmod -R a-w /app
USER 10001

# TRUST_PROXY: Cloud Run's front end is the only way in, and it appends the
# caller's address to X-Forwarded-For. NUMBA_CACHE_DIR: shap's JIT would
# otherwise try to cache into the read-only site-packages.
ENV FOOTBALLIQ_PUBLIC=1 \
    FOOTBALLIQ_TRUST_PROXY=1 \
    NUMBA_CACHE_DIR=/tmp/numba \
    PORT=8080

EXPOSE 8080

# One worker: the state is ~1 GB of DataFrames per process, and the free tiers
# this targets give one or two vCPUs. Concurrency comes from FastAPI's thread
# pool for the sync endpoints.
CMD ["sh", "-c", "exec uvicorn footballml.api.app:app --host 0.0.0.0 --port ${PORT} --workers 1 --no-proxy-headers --no-server-header"]
