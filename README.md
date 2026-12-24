# Football-ML-engine

A match predictor for the top five European leagues and the Champions League,
with the player and team rating systems that feed it.

It forecasts **how many goals each side will score** rather than classifying
home/draw/away, and derives everything else — win probabilities, scorelines,
over/under, both-teams-to-score — from the resulting distribution.

**In one minute.** Two gradient-boosted Poisson regressors (home and away goal
rates) on leak-safe rolling form, Elo and squad-strength features, joined by a
Dixon-Coles correction and temperature-calibrated. Judged by a season-by-season
walk-forward backtest against the base rate and the bookmakers: it closes 88% of
the gap between the two. Every headline figure is recomputed in CI from a
committed results file, the leakage invariant runs in CI on a synthetic world
with the real data's shape, and the whole pipeline runs end to end from a clean
clone with `python -m pipelines.demo`. Read [docs/RESULTS.md](docs/RESULTS.md)
for the numbers and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design.

```
  football-data.co.uk  (results, odds)  ─┐
  Understat            (xG)             ├─> ratings ─> features ─> model ─> site
  FBref                (player stats)   │
  EA FC exports        (player ratings) ─┘
```

## How good is it

Measured by walk-forward backtest over **20,507 matches**, seasons 2015/16 to
2026/27 — each season predicted by a model trained only on earlier ones, so
nothing has seen its own result:

| | RPS | Accuracy |
|---|---|---|
| base rate | 0.2302 | 44.1% |
| **this model** | **0.1992** | **53.1%** |
| the bookmakers | 0.1950 | 53.9% |

The baseline is the **base-rate forecast** — each season's training-set
home/draw/away frequencies, roughly 44/25/31, on every fixture. Its accuracy is
the same as always picking the home side, because home is always its most likely
outcome, but its RPS is that of the whole distribution and is the number worth
beating.

**9.0 points of accuracy above the baseline**, covering **88%** of the distance
from guessing to the bookmaker benchmark — which stays 0.0041 RPS ahead on the
matches both priced, and is a strong benchmark rather than a theoretical
ceiling: it prices team news, lineups and injuries, none of which this model
sees.

Every figure in that table is recomputed from a committed file on every CI run,
so it can be checked from a clean clone rather than taken on trust:

```bash
pip install -e .
python -m pipelines.report      # headline, calibration by outcome and league, draws
```

`results/backtest_predictions.csv.gz` holds one row per backtested match: the
forecast, the base-rate forecast it was judged against, the result and the
closing Bet365 prices. `tests/test_published_results.py` fails if this table or
[docs/RESULTS.md](docs/RESULTS.md) quotes a number that file does not support.

RPS — ranked probability score, lower is better — is the headline metric rather
than accuracy, because accuracy only asks whether the top pick came in. RPS
scores the whole distribution, so being confidently wrong costs more than being
unsure and wrong. The site explains it in full on the Prediction Accuracy tab.

**Calibration** matches the bookmakers': expected calibration error about 0.01
for each outcome, calibration slopes 1.02–1.07 (the market's are 1.08–1.16). Two
caveats, both shown in full in [docs/RESULTS.md](docs/RESULTS.md):

- **Draws are slightly under-forecast** — 24.5% predicted against 25.0%
  observed, short in 9 of 12 seasons, and squeezed: the largest draw probability
  the model ever gives is 0.37 where the market goes to 0.45. A single
  temperature cannot correct one outcome on its own.
- **A draw is almost never the top pick** (0.01% of matches; the market, 0.03%),
  so the "predicted outcome" is never a draw although a quarter of matches end
  level. That is how 1X2 probabilities work rather than a defect, and it is why
  RPS, not accuracy, is the headline.

By league, one of fifteen league-outcome cells is beyond two standard errors —
La Liga away wins over-forecast by 1.6 points — which is about what chance alone
produces at that many cells.

## Running it

### From a clean clone, on any OS

The match history is built from scraped and licensed sources and is not in the
repository (see [DATA.md](DATA.md)). Everything that does not need it runs
anywhere with Python 3.12 or 3.13:

```bash
pip install -e ".[model,api,dev]"
pytest                          # the data-dependent tests skip; the leakage tests do not
python -m pipelines.report      # every published figure, from the committed results
python -m pipelines.demo        # the whole pipeline on a synthetic league, ~1 minute
```

`pipelines.demo` generates a world with the real data's shape — promoted sides,
an xG feed that starts partway through, European ties, squad ratings — then
builds features, walks forward and checks the model beats the base rate.

### The live site (the home install, Windows)

Two processes, and it needs both — the page is served by Vite on **8443**, and
every tab reads the API on **8000**:

```powershell
.\scripts\start_site.ps1
```

Then open **http://localhost:8443**. Safe to run twice: it starts only what is
not already listening. It is registered to run at login; remove that with

```powershell
Remove-Item "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\Startup\FootballML.lnk"
```

Both bind to localhost. For a public deployment — a read-only container, no
scraping, no keys — see [docs/DEPLOY.md](docs/DEPLOY.md).

### After changing feature code, restart the API — do not reload it

`POST /admin/reload` re-reads the data files and the model artifact but **not
the code**. Retrain after adding a feature and the running server gets a model
expecting columns its own feature builder cannot produce. It now refuses such a
reload and keeps serving the previous model rather than breaking every
prediction, so the failure is loud — but the fix is a restart, not another
retrain.

## The tabs

| Tab | What it answers |
|---|---|
| **Match Predictor** | Who wins the next round, with the model's own reasoning per fixture. A settled match also carries how likely that result was given the chances it produced |
| **Discover** | Where we disagree with the bookmakers, where we are most certain, which outsiders we back |
| **Player Ratings** | How good was this player that season, and what did he actually do |
| **Player Similarity** | Who plays like him, on EA's attributes and on our own percentiles |
| **Team Strength** | Squad quality by line, with each club's Elo history |
| **Projected Tables** | Where everyone finishes, from simulating the rest of the season |
| **Prediction Accuracy** | Were we right — against the bookmakers and against guessing |
| **What If?** | Any two clubs, scored live |

## Keeping it current

Two jobs, and the split is between work that is expensive and work that is
urgent.

**`pipelines/weekly.py`, Mondays** — the full rebuild: fetch results,
rebuild player ratings and squad strength, retrain, settle last week's
predictions and forecast the next round, reproject the tables, refresh the
European correction, reload the API. About twenty minutes.

**`pipelines/daily.py`, every morning, half an hour after the weekly's slot** —
the smallest chain that puts
a played match on the site correctly: fetch results, and *only if something new
arrived*, settle it, re-simulate the tables and reload. About six minutes, or
twenty seconds on a day when football-data has published nothing.

```powershell
python -m pipelines.weekly               # the whole job
python -m pipelines.weekly --only train  # one step
python -m pipelines.daily                # the fast refresh
python -m pipelines.daily --force        # rebuild even with no new matches
.\scripts\register_daily.ps1 -At 10:30   # register the daily task
```

The daily job deliberately skips `build_players` (7m 21s of whole-season
numbers that barely move in a day) and `train` — not to save the minute, but
because retraining mints a model version, and doing that every morning would
fill `/models` with near-identical rows and scatter the live track record
across seven versions a week. Between Mondays the site already serves
predictions from the last weekly model; the daily job keeps that true and
refreshes only what the new *results* change.

**It never fills a gap with a partial row.** If football-data has not published
a match, the tables wait rather than showing an approximation. That matters
because the projection simulates from the full feature table — shots, xG and
all — and a row missing half its features would quietly distort it.

Both jobs end by running the monitoring checks (`pipelines.healthcheck`):
results and xG freshness, model age, live RPS against the backtest's, and
whether the published accuracy describes the served data. They are logged,
written to `logs/health.json`, published on the API's `/health`, and shown on
the site as a status badge and banner — the Understat outage of November 2026
was found by reading a match card a week in, and would now have been flagged
the first morning.

Individual stages are ordinary modules — `build_dataset`, `build_players`,
`build_squad_strength`, `train`, `backtest`, `score_upcoming`,
`project_season`, `validate_european`.

## Reading the code

**[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** is the guide: the five
stages, the leak-safety rule and the test that enforces it, why the model
predicts goal rates, what actually drives the predictions, and how a change is
measured before it ships.

**[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)** is the companion: where every
published number comes from. Each constant, the formula it sits in, and the
measurement that chose it — including the ones that argued against the change
they justify.

**[`EXPERIMENTS.md`](EXPERIMENTS.md)** is what the model's predictive power
actually rests on, measured rather than asserted: an ablation ladder over every
feature family, a Shapley attribution over all sixteen coalitions, and **six
hypotheses that were tested and not adopted** — squad size, positional quotas,
extended Elo, a Champions League projection, conditional Dixon-Coles rho, and
whether a defender's rating is really his club's. Negative results get the same
room as positive ones, and three of the experiments record bugs in their own
first run. It opens with the difference between sufficiency, attribution and
necessity, because confusing those is how the first version of its own headline
came out wrong.

**[`docs/PROTOCOLS.md`](docs/PROTOCOLS.md)** holds the pre-registrations: the
hypothesis, the arms and the acceptance criteria written down *before* the run,
left unedited afterwards. The two most recent experiments were run under it, and
one of its figures is what caught a bug in the other.

**[`docs/INTERVIEW.md`](docs/INTERVIEW.md)** is the three other files answering
for themselves: the questions this project should expect and the answers it can
defend, from "what is it" to "you are 0.0042 behind the bookmakers, is that a
modelling failure". Every figure in it is reproducible from the repository, and
the questions it answers worst are the ones it states plainly.

### Where to start

**The docstrings are the documentation.**
`src/footballml/models/match_model.py` is 318 lines whose value is the module
docstring and the comment over `DEFAULT_GBM_PARAMS`; the docstring of
`src/footballml/features/elo.py` is a research note carrying a 150-combination
sweep. Read the bodies and skip those and the project looks thinner than it is.

Concept density is uneven, so this is an order rather than a list. About 2,800
of the ~31,000 lines in `src/` and `pipelines/` carry the match model —
features, model, calibration, evaluation and the backtest. Much of the rest is
the player-rating system and the site, which are a product built on top of the
model rather than part of it: squad strength is about 6% of the model's
attribution, and [EXPERIMENTS.md](EXPERIMENTS.md) measures how little the
predictions depend on it.

1. **The shape** — [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), start to
   finish, once.
2. **The core**, and the three answers worth having —
   `src/footballml/models/match_model.py` (module docstring and
   `DEFAULT_GBM_PARAMS`), `src/footballml/models/dixon_coles.py` in full,
   `src/footballml/features/rolling.py` (`prev_window` — the `.shift(1)` before
   the roll is the load-bearing line), and `tests/test_leakage.py`
   (`test_truncation_invariance`). Model shape, one coherent probability object,
   leak safety.
3. **What drives it** — the module docstring of
   `src/footballml/features/elo.py`. Skim `src/footballml/features/build.py` for
   `DEFAULT_WINDOWS` and the stem lists; skip the assembly.
4. **How it is judged** — `src/footballml/models/evaluate.py`, then
   `pipelines/backtest.py`, then [`EXPERIMENTS.md`](EXPERIMENTS.md) **starting
   from its "Reading an attribution number" section**, without which the rest of
   that file parses wrongly.
5. **The player half** — `config/player_rating.yaml` *before*
   `src/footballml/players/rating.py`, since the YAML holds the decisions and
   the sweeps that chose them; then
   `src/footballml/players/team_strength.py`.

Reference rather than reading: `src/footballml/players/fifa.py`,
`src/footballml/players/fbref.py`, `src/footballml/ingest/`,
`src/footballml/api/schemas.py` and most of `web/`.

[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) is not a step in that path but a
companion to it — read §7 beside the Elo code, §8 beside the ratings, §5 beside
the metrics.

Two conventions worth knowing before opening anything:

**Every feature describes what was knowable before kick-off**, and it is
enforced rather than trusted. `tests/test_leakage.py` rebuilds the whole feature
table from truncated data and demands every column match, so a feature that can
see the future fails the suite without anyone writing a test for it. It runs in
CI on a synthetic world (and on the real history where it exists), and one test
plants a leak on purpose to show the check catches it.

**Bookmaker odds are never model inputs.** They are the evaluation benchmark —
a model that predicts the market by reading the market has learned nothing — and
`feature_columns` excludes them explicitly, with a test.

Decisions are recorded where they were made. A docstring that looks unusually
long is usually carrying a measurement, often one that argued against the change
it sits beside.

## Testing

```bash
pytest -q
ruff check src pipelines tests && ruff format --check src pipelines tests
mypy src
cd web && npx tsc --noEmit
```

CI runs all of it on Python 3.12 and 3.13, rebuilds the published figures from
the committed results, runs the synthetic end-to-end demo, and type-checks and
builds the site.

## Deployment and security

[docs/DEPLOY.md](docs/DEPLOY.md): the recommended free deployment (static site
on Cloudflare Pages, the API as a read-only container on Google Cloud Run), the
bundle exporter that decides what leaves this machine, and the threat model —
what each protection in `footballml.api.security` stops and how it is tested.

## Data and licensing

The code is MIT-licensed ([LICENSE](LICENSE)). The data is not ours to license:
[DATA.md](DATA.md) lists every source, how it is obtained, what its terms allow,
and the one derived file the repository redistributes.

## How this was built

This project was built with an AI coding assistant (Claude Code) as a pair
programmer, and the commit history says so: most commits carry its co-author
line. The questions and the judgement were the author's — which hypotheses to
test, what a football-literate reader would find wrong in an output, and the
rule that a change ships only if the walk-forward RPS does not get significantly
worse. Several bugs recorded in [EXPERIMENTS.md](EXPERIMENTS.md) were found that
way, by checking a rating or a table against knowledge of the sport. The
assistant wrote most of the code and first drafts of the documents. The safeguard
against plausible-but-wrong output is the same one the model relies on: claims
are measured and tested in CI rather than asserted.

## Stack

Python 3.13 (3.12 supported), pandas, numpy, scipy, scikit-learn (one estimator:
`HistGradientBoostingRegressor`), FastAPI, React 19 + Vite + Tailwind v4.
`soccerdata` is an optional `ingest` extra — it pulls Selenium, and the API and
training paths stay installable without a browser stack.
