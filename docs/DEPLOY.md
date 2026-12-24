# Deploying FootballIQ

The pipelines stay at home. They scrape, hold API keys and write 900 MB of raw
data, and scraping from a datacenter address is both more likely to be blocked
and harder to defend under the sources' terms. What goes to the cloud is a
**read-only copy of what the site serves**: the processed tables, one model and
the static web app.

```
 home PC (Windows, scheduled)                    cloud (free tiers)
 ─────────────────────────────                   ──────────────────────────────
 weekly / daily pipelines                        Cloudflare Pages
   scrape, rate, train, score                      web/dist  (static, CDN)
        │                                              │ fetch, CORS-limited
 pipelines.export_bundle                         Google Cloud Run
   allowlisted files + model + checksums  ──►      FOOTBALLIQ_PUBLIC=1 container
        │ docker build / gcloud deploy               no scraping, no writes,
                                                     no admin, no keys
```

## Why this combination

| Option | Cost | Verdict |
|---|---|---|
| **Cloudflare Pages** (site) | Free, no card | Static hosting on a CDN, custom headers via `web/public/_headers`. |
| **Google Cloud Run** (API) | Free tier: 180,000–240,000 vCPU-seconds and 2M requests a month (check the live pricing page) | Scales to zero, so an idle portfolio costs nothing. Needs a billing account with a card. Cap it (below) so it cannot cost money. First request after idle waits for a cold start, likely 10–30 s, because the API loads ~1 GB of tables. |
| Render free | Free | 512 MB RAM. The API measured ~380 MB resident and ~1.07 GB committed: too tight. |
| Hugging Face Spaces (Docker) | Paid plan needed for Docker Spaces as of 2026 | Was the classic free ML demo host; no longer free for this. |
| Oracle Always Free | Free | Card needed; idle machines (CPU p95 under 20% for 7 days) can be reclaimed, which describes a portfolio site exactly. |
| Hetzner CX22 | ~€4–5 a month | The cheapest always-on option, with no cold start. The same image runs there behind Caddy. |

## Steps

### 1. Build the bundle (at home)

```bash
python -m pipelines.export_bundle          # -> deploy/bundle/, ~60 MB
python -m pipelines.export_bundle --verify
```

It copies an **allowlist** of processed files, the football-data CSVs the
accuracy page compares against, the team-name config and the current model;
writes the model's SHA-256 sidecar; and writes `MANIFEST.sha256` over every
file. A new file in `data/` — a cache, a backup, a pickle, a key — is never
shipped by accident, because nothing is shipped that is not named.

### 2. Build and deploy the API to Cloud Run

One-time: create a Google Cloud project with billing enabled, install the
`gcloud` CLI, then:

```bash
gcloud run deploy footballiq-api \
  --source . \
  --region europe-west1 \
  --memory 2Gi --cpu 1 \
  --min-instances 0 --max-instances 1 \
  --concurrency 8 --timeout 60 \
  --allow-unauthenticated \
  --set-env-vars FOOTBALLIQ_CORS_ORIGINS=https://<your-site>.pages.dev
```

`--source .` builds the `Dockerfile` with Cloud Build. **`--max-instances 1`
is the cost cap**: one instance at most can run, so the bill is bounded by one
instance-month even under a flood. Also set a budget alert (Billing → Budgets)
at a small amount.

### 3. Build and deploy the site to Cloudflare Pages

```bash
cd web
VITE_API_URL=https://footballiq-api-<hash>.run.app npm run build
npx wrangler pages deploy dist --project-name footballiq
```

Then, in `web/public/_headers`, replace `https://*.run.app` in `connect-src`
with the API's exact origin and redeploy, so the page can talk to nothing else.

### 4. Weekly update

After the weekly job at home: `export_bundle`, then `gcloud run deploy` again.
A deploy is a new immutable revision, so there is no reload endpoint to expose:
`/admin/reload` is off in public mode.

### Keeping it private

The site republishes ratings derived from EA and FBref data and statistics from
the free API plans (see [DATA.md](../DATA.md)). Until each source's terms for
public display are checked, share it with reviewers only: **Cloudflare Access**
(free for up to 50 users) puts an email one-time-code login in front of the
Pages site. For the API, use `--no-allow-unauthenticated` and have only the
site's origin call it through Access, or accept that the JSON is reachable by
anyone who finds the URL.

## Threat model

Every protection below lives in `src/footballml/api/security.py` or
`src/footballml/registry.py` and is tested in `tests/test_security.py`.

| Risk | What could happen | Protection |
|---|---|---|
| Admin endpoint exposed | Anyone triggers `/admin/reload` | Loopback-only at home; **refused** in public mode unless `FOOTBALLIQ_ADMIN_TOKEN` (≥32 chars, compared in constant time) is set. Loopback is not trusted in public mode because behind a proxy every request is loopback. |
| Cross-site use | Any web page scripts visitors' browsers against the API | CORS lists exact origins; a wildcard is refused at startup. No credentials are ever allowed. |
| CPU exhaustion | `/predict` costs ~7.7 s of CPU per call | Per-client limit (6/min live, 300/min reads), at most 2 predictions at once (503 beyond), request bodies capped at 16 KB, team names capped at 80 characters. A distributed flood belongs at the edge: Cloudflare in front, and `--max-instances 1` caps the bill. |
| Spoofed client address | A client rotates `X-Forwarded-For` to dodge the limit | The address is read from the right of the header, counting only the configured trusted proxy hops. |
| Regex injection | `?search=(a+)+$` hangs a worker; `?search=(` was a 500 | Player search is a literal match. |
| Malicious model file | The model is a pickle; unpickling runs code | SHA-256 sidecar verified before loading; required in public mode. The image is built from a manifest-checked bundle, and the server never downloads a model. |
| Writable server | A bug or an attacker modifies served data | Public mode writes nothing; the image's files are root-owned and not writable by the unprivileged user (uid 10001) the API runs as. |
| Scraping from the cloud | IP blocks, terms violations, a long scrape inside a request | Public mode never scrapes: no warmer thread, and the fixture board is the one scored at home. |
| Secrets leaking | API keys in the image | The bundle allowlist contains no keys and no raw scrapes; `.dockerignore` is an allowlist too. Keys stay in the home PC's environment. |
| Clickjacking, sniffing | Site framed or content misread | `X-Frame-Options: DENY`, `frame-ancestors 'none'`, `nosniff`, HSTS, a strict CSP on API responses and on the site (`web/public/_headers`). |
| Dependency drift | A new scikit-learn cannot load the model | Exact versions in `deploy/requirements.txt`, matching the training environment; bump them only with a retrain. |
| Gambling context | Readers take probabilities as advice | Footer states it is not betting advice; Discover compares with bookmakers for evaluation only. |
