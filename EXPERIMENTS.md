# Experiments

Measurements that answer a question once and write down the answer. Nothing here
runs on a schedule and nothing the site serves depends on it.

Results that changed the production model live in the docstring of the thing they
changed — that is deliberate, so a constant and its justification cannot drift
apart. This file is for experiments whose output is a *finding* rather than a
code change.

---

# Reading an attribution number

**This section exists because the first version of the ablation ladder below was
reported wrongly, and the mistake is one anybody would make.** It governs how to
read everything in this file.

The ladder measured Elo at **93.4%** of the model's gain. That number is
correct, and it is not the answer to "how much of the model's strength comes
from Elo" — which is what it was presented as. It is the answer to "what does
Elo add when it is the *first* thing added". Every family recovers ~90% of the
gain on its own, so whichever went first was always going to post that figure.

Three different questions, three different measurements, all true at once:

| question | measurement | Elo's answer |
|---|---|---|
| Is it **sufficient**? | the family alone, against `base` | **93%** of the total gain |
| What is its **fair share**? | Shapley, over all orderings | **26.5%** |
| Is it **necessary**? | leave-one-out from the full model | **+0.00052**, about 1.7% |

Elo is nearly sufficient, moderately credited, and barely necessary. Those do not
conflict: `form`, `xg` and `squad` can each stand in for most of what it does, so
removing it costs little while having it alone gets you most of the way.

**The general rule: a marginal contribution measured at the end of a nested
sequence is a lower bound on a family's worth, never its value.** Quoting a
ladder share as an attribution is the error. This is not a quirk of this project
— it is the same reason SHAP exists rather than "drop a feature and re-measure".

### Then why run a ladder at all

It answers a question Shapley does not, and the two should not be swapped:

1. **The engineering question.** "I already have Elo and form — is it worth
   building and maintaining 94 xG columns?" That is marginal contribution, and
   the ladder's +0.00014 is the right answer. Shapley's 25.3% is the *wrong*
   answer to it, and would justify work that buys nothing.
2. **Cost.** The ladder is six runs, leave-one-out four more. Shapley is 2^n —
   sixteen here, but 256 at eight families. The ladder is the cheap scout.
3. **Its shape is itself diagnostic.** A steep first step and a flat tail *is* a
   redundancy signature; complementary families would descend steadily. The
   right reaction to "rung one takes 93% and the rest are flat" is *"would any
   first family do that?"* — which is the question Shapley answers, and which
   should have been asked before the 93.4% was written down as a headline.
4. **Diminishing returns are real.** The ladder correctly shows the model is
   saturated after the first family, which is what decides where to stop.

So: the ladder for *what to build next*, leave-one-out for *what to delete*,
Shapley for *what to credit*. Reaching for whichever flatters a family is the
only way to get this wrong.

---

# Ablation ladder

**Purpose.** The project had three ablations on record and all three were
negative: a goals-based attack/defence Elo that gained nothing, dropping 34
near-duplicate features, and a name-matching tier. Each says "this change does
not help". None says what the model's predictive power actually rests on.

This measures the other direction: start from almost nothing and add one feature
family at a time, so every family's contribution is a number with an interval
around it rather than an assumption.

## Feature families

Defined in [`src/footballml/experiments/ablation.py`](src/footballml/experiments/ablation.py),
and grouped by **where the data comes from**. That is the only boundary that is
not an opinion — "attacking features" would be a judgement call with an arguable
answer for every borderline case, while provenance has a fact behind it.

| family | provenance | columns |
|---|---|---|
| `base` | the fixture list alone — which league, how much rest | 6 |
| `elo` | the Elo walk over results | 3 |
| `form` | football-data.co.uk results and match stats, rolled over 5 and 19 matches | 120 |
| `xg` | Understat: xG, npxG, deep completions, PPDA | 94 |
| `squad` | FBref + EA player ratings aggregated to a team | 12 |
| | **total** | **235** |

Exactly the production model's 235 inputs. Two allocations have any give and
both are stated rather than buried:

- **`xg_overperformance`** (goals minus xG) mixes two sources and could argue for
  either. It cannot be computed without Understat, so it is `xg`.
- **`matches_used_last_{w}`** is window *metadata* — how many matches the window
  found — not a measurement of a team. It goes to `form`, which produces it.

`league_code` sits in `base` because it is knowable before kick-off and is what
lets the two goal models learn that Serie A and the Bundesliga score at different
rates. It is why `base` is not exactly the base rate.

**The partition is enforced, not assumed.** `family_of` raises on any column it
cannot place, so a new feature breaks the experiment instead of silently falling
outside it. `tests/test_ablation.py` asserts exhaustiveness and disjointness
against the real built feature table.

## The ladder

| rung | families |
|---|---|
| 1 | `base` |
| 2 | `base` + `elo` |
| 3 | `base` + `elo` + `form` |
| 4 | `base` + `elo` + `form` + `xg` |
| 5 | `base` + `elo` + `form` + `xg` + `squad` |
| 6 | **`full`** — every production column, verbatim |

Rung 6 is deliberately *not* defined as the union of the five families. It is the
production column list as `feature_columns` returns it, so if the partition ever
stops being exhaustive the two rungs disagree and that shows up as a non-zero
difference — rather than the experiment quietly measuring a subset of the real
model while claiming to cover it.

### Secondary: leave-one-family-out

A nested ladder measures *marginal contribution given everything before it*,
which credits whichever family arrives first with information a later one would
also have carried. `elo` and `form` are both built from match results, so they
overlap heavily, and the ladder alone cannot separate them.

Leave-one-out measures the opposite bound: drop one family from the full model
and see what is lost that nothing else replaces. Reading the two together is the
only honest way to talk about an individual family's worth — a family can look
large in the ladder and near-zero on removal, which means its information was
available elsewhere.

## Methodology

Identical to production in every respect except which columns the model may see.
The experiment calls `pipelines.backtest.run_backtest` — the same function that
produces the committed backtest — rather than reimplementing it.

| | |
|---|---|
| evaluation | walk-forward: train on `Season < s`, predict `s`, advance |
| test seasons | 12, from 1516 |
| matches | 20,013 (identical fixtures for every rung, asserted) |
| model | two Poisson `HistGradientBoostingRegressor`s, home and away |
| hyperparameters | production `DEFAULT_GBM_PARAMS`, **fixed across rungs** |
| `random_state` | 7, as in production |
| post-processing | Dixon-Coles, `rho` refitted per rung on its own training data |
| calibration | temperature, fitted on accumulated out-of-sample predictions |
| missing values | untouched — handled natively by the booster |
| benchmarks | base-rate forecast and de-vigged B365 closing odds |

**Hyperparameters are fixed to production deliberately, and this shapes the
interpretation.** They were tuned for the full 235-feature model, so a
six-feature rung runs on a learning budget chosen for something much larger.
Retuning each rung would answer a different question — "the best model obtainable
from this family set" — which is not what a marginal-contribution experiment is
for. The question here is what each family adds *to the model we ship*, so the
budget stays fixed and the lower rungs should be read as a floor rather than as
the best those features could do.

### Paired bootstrap

`footballml.models.evaluate.paired_bootstrap`, the same method used for every
other accept/reject decision in the project.

Per-match RPS is computed for both models on the **same fixtures in the same
order** — checked by `align`, which fails rather than silently mispairing — and
the per-match differences are resampled 10,000 times with a fixed seed. The
reported interval is the 2.5th to 97.5th percentile of the resampled mean
difference.

Pairing is what makes an effect this small measurable at all. Football matches
differ enormously in how predictable they are, and that between-match variance
swamps the difference between two models; differencing within a fixture cancels
the shared difficulty. **A difference is only called real when the interval
excludes zero.** A point estimate with an interval straddling zero is reported as
no difference, however suggestive its sign.

Sign convention throughout: `delta = variant − baseline` on RPS, so **negative
means the variant is better**.

## Metrics

Reported per rung: RPS (calibrated and pre-calibration), log loss, Brier,
accuracy, match count, and the difference in each against both the previous rung
and `base`.

All four are means over fixtures, so pooled values are computed from the pooled
predictions rather than by averaging per-season scores — which would weight a
250-match season like an 1,826-match one.

## Running it

```bash
python -m pipelines.ablation_ladder
```

Roughly 45 minutes: ten walk-forward runs of 12 seasons each. `--quick` starts at
2324 for a smoke test (not a result), `--no-leave-one-out` skips the secondary
pass, `--n-boot` sets the resample count.

Outputs to `experiments/ablation_ladder/`: `results.csv`, `bootstrap_results.csv`,
`per_season.csv`, `config.json` (git revision, dataset size, model config, the
exact column list per family), `run.log`, `rps_ladder.png`,
`marginal_contribution.png`.

Also `predictions.csv.gz` — every rung's per-match probabilities — so a subgroup
question can be answered with a paired bootstrap instead of another 45 minutes of
walk-forward. It is gitignored at ~7MB and is exactly reproducible by re-running,
the whole pipeline being deterministic given `random_state=7`.

Plots need `pip install -e ".[experiments]"`; without matplotlib the run writes
the CSVs and skips them.

## Results

20,013 matches, 12 walk-forward seasons from 1516. Benchmarks on the same
fixtures: base-rate forecast **0.2301**, bookmakers **0.194984**.

| rung | features | RPS | RPS (pre-cal.) | log loss | Brier | accuracy |
|---|---|---|---|---|---|---|
| `base` | 6 | 0.229878 | 0.230060 | 1.071651 | 0.648091 | 44.02% |
| `+elo` | 9 | 0.201212 | 0.201148 | 0.987199 | 0.588366 | 52.49% |
| `+form` | 129 | 0.199467 | 0.199427 | 0.981867 | 0.584596 | 52.90% |
| `+xg` | 223 | 0.199330 | 0.199252 | 0.981409 | 0.584327 | 52.89% |
| `+squad` | 235 | 0.199176 | 0.199098 | 0.980907 | 0.583937 | 52.94% |
| **`full`** | 235 | **0.199176** | 0.199098 | 0.980907 | 0.583937 | 52.94% |

Calibration moves RPS by less than 0.0002 at every rung, and never changes a
conclusion, so everything below is on the calibrated numbers.

### Marginal contribution

Paired bootstrap, 10,000 resamples. Negative favours the larger model.

| step | ΔRPS | 95% CI | share of total gain | |
|---|---|---|---|---|
| `base` → `+elo` | **−0.02867** | [−0.03041, −0.02691] | **93.4%** | significant |
| `+elo` → `+form` | **−0.00175** | [−0.00239, −0.00109] | 5.7% | significant |
| `+form` → `+xg` | −0.00014 | [−0.00049, +0.00023] | 0.4% | — |
| `+xg` → `+squad` | −0.00015 | [−0.00032, +0.00001] | 0.5% | — |
| `+squad` → `full` | +0.00000 | [+0.00000, +0.00000] | 0.0% | — |

Total `base` → `full`: **−0.03070** [−0.03248, −0.02885].

### Leave-one-family-out

Dropping one family from the full model. Positive means removal hurt.

| dropped | features left | RPS | ΔRPS | 95% CI | |
|---|---|---|---|---|---|
| `elo` | 232 | 0.199696 | **+0.00052** | [+0.00018, +0.00086] | significant |
| `form` | 115 | 0.199816 | **+0.00064** | [+0.00018, +0.00109] | significant |
| `xg` | 141 | **0.199075** | −0.00010 | [−0.00045, +0.00023] | — |
| `squad` | 223 | 0.199330 | +0.00015 | [−0.00001, +0.00032] | — |

### Does `full` reproduce production?

Yes, exactly. The `full` rung scores **0.199176** against **0.199176** for the
committed `data/processed/backtest_predictions.csv` — a difference of
**8.3e-17**, which is floating-point identity rather than agreement. The ladder
runs the production pipeline, not a copy of it.

`full` is also bit-identical to `base+elo+form+xg+squad` (Δ exactly 0.00000),
which is the partition-completeness check passing: the five families really are
all 235 features.

## Interpretation

> **Superseded in part — read the Shapley section below before quoting this.**
> The 93.4% is real but is a property of Elo being added *first*, not of Elo.
> Every family recovers ~90% of the gain on its own, so whichever led the ladder
> was always going to post that number. Averaged over all orderings the four
> families are roughly equal and `form` is marginally the largest.

One feature family of three columns carries 93.4% of the total improvement over
a base-rate forecast when it is added first. The remaining 232 features split
the last 6.6% between them.

The tempting reading — "this model is essentially a well-tuned Elo" — does not
survive the Shapley attribution. What the ladder does establish is weaker and
still useful: **by the time the model has Elo, almost nothing else moves it**,
which is a statement about redundancy among all four families rather than about
Elo's primacy.

**`form` is small but real.** +5.7% on the ladder, and it survives removal from
the full model (+0.00064, interval excludes zero) — so it carries something no
other family replaces, which Elo's own docstring predicted: Elo is slow by
construction and cannot express that a side has changed recently.

**`xg` looks worthless pooled, and that number is an artefact.** 94 features —
40% of the model — with an interval spanning zero in both directions. Removing
all of them even gives the *lowest RPS of any rung in the experiment* (0.199075
against 0.199176).

The per-season breakdown says this is not a flat nothing but a sign flip:

| season | `+form` | `+form+xg` | Δ |
|---|---|---|---|
| 1516 | 0.2038 | 0.2059 | **+0.00211** |
| 1617 | 0.1935 | 0.1955 | **+0.00201** |
| 1718 | 0.1954 | 0.1954 | +0.00003 |
| 1819 | 0.1965 | 0.1966 | +0.00010 |
| 1920 | 0.2039 | 0.2039 | +0.00007 |
| 2021 | 0.2041 | 0.2027 | −0.00134 |
| 2122 | 0.1999 | 0.2001 | +0.00016 |
| 2223 | 0.2024 | 0.2016 | −0.00072 |
| 2324 | 0.1939 | 0.1930 | −0.00088 |
| 2425 | 0.1997 | 0.1971 | **−0.00260** |
| 2526 | 0.2008 | 0.2002 | −0.00061 |

xG hurts in the earliest test seasons and helps in the most recent ones, and the
cause is in the data rather than the model: **Understat coverage begins in
1415.** Predicting 1516 means training on 1011–1415, where four of five seasons
carry no xG at all, so the features are overwhelmingly missing in training and
the model fits noise. By 2425 there are ten seasons of xG behind it.

So the pooled verdict averages over test seasons in which the family barely
existed. Splitting on how many xG seasons were available *in training* — five or
fewer against six or more, which is the median and also the midpoint of the
backtest — both halves are significant, in opposite directions:

| | n | adding xG | | removing xG | |
|---|---|---|---|---|---|
| 1516–1920 (≤5 xG seasons in training) | 9,029 | **+0.00087** [+0.00029, +0.00145] | worse | **−0.00086** [−0.00142, −0.00030] | better |
| 2021–2627 (≥6) | 10,984 | **−0.00097** [−0.00141, −0.00049] | better | **+0.00052** [+0.00009, +0.00093] | worse |
| pooled | 20,013 | −0.00014 [−0.00049, +0.00023] | — | −0.00010 [−0.00045, +0.00023] | — |

The two analyses agree, which they need not have: adding xG helps in the late
era by about as much as removing it hurts there, and the early era says the
reverse. **The pooled "no effect" is two real effects of opposite sign
cancelling**, not an absence of one.

*This split is post-hoc* — it was run after seeing the per-season table, and a
subgroup chosen that way is a hypothesis rather than a confirmed result. Three
things argue it is not an artefact of looking: the split rule comes from a fact
about the data (Understat begins in 1415) that is independent of any outcome;
both halves clear zero individually; and the two independent comparisons agree in
sign and rough magnitude. It should still be confirmed on data this experiment
has not touched before it is leaned on.

Both measurements were subsequently rerun on the late era alone — see the final
section — where xG passes the ladder *and* the leave-one-out test, both clear of
zero. That is a stronger result than the pooled one, and it is **still the same
matches**, so it does not discharge this caveat.

**The practical reading: xG earns its place in the only era that matters.** In
the recent half, adding it is worth −0.00097 — comparable to the entire `form`
family's pooled marginal contribution (−0.00175) and *larger* than the GBM
retune that was adopted on a −0.00124 interval. The live model trains on twelve
seasons of xG and so sits firmly in that regime.

It also means the headline backtest number **understates the model as it is
shipped today**: 0.1992 is pooled across seasons in which the model was
handicapped by data that did not yet exist.

**`squad` is not significant in either direction here**, consistent with the 5.9%
of attributed SHAP movement it carries and with the decision in
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) §12 not to build a player-level
what-if. Its leave-one-out interval ([−0.00001, +0.00032]) only just includes
zero, so "too small to resolve at this sample size" is a fairer reading than
"worthless".

Read that alongside the Shapley section, which puts `squad` at 19.8% with an
interval well clear of zero: it carries real information and is redundant with
the other three. Both facts hold, and it is the *redundancy* — not an absence of
signal — that makes a per-player perturbation meaningless.

### Unexpected

1. **A pooled null that was two significant effects cancelling.** On the full
   backtest xG does nothing measurable; split by how much xG the model had to
   train on, both halves clear zero in opposite directions. This is the single
   most useful thing the experiment found, and it is invisible to the headline
   number. It is also a warning about the other null results here: `squad`'s
   interval is tight enough to make a hidden sign flip unlikely, but nothing in
   this experiment rules one out.
2. **The last two rungs are not significant, yet the model is better with
   them.** `+xg` and `+squad` both improve the point estimate while straddling
   zero. Accumulated, they are 0.9% of the total gain. This is what
   diminishing returns looks like when measured honestly rather than asserted.
3. **RPS and accuracy disagree at the xG step.** Adding xG improves RPS
   (0.199467 → 0.199330) while accuracy falls very slightly (52.90% → 52.89%) —
   a clean demonstration of why the project leads on RPS. The distribution got
   better while the argmax did not.

### Follow-ups this raises

1. **Does training before 1415 help or hurt?** — **measured and answered below.
   It helps.** The lead did not pan out.
2. **Should the headline backtest start later?** Weakened by that result. The
   early seasons are not an artefact of feeding the model data it cannot use;
   they are seasons in which xG genuinely had not accumulated yet. Leaving the
   headline at the full 12 seasons is the conservative and correct choice.
3. **A Shapley attribution over family subsets** — **done, see below.** It took
   16 runs rather than 32, because `base` is a floor rather than a player, and it
   changed the headline: the families are roughly equal, not Elo-dominated.

## Limitations

1. **Marginal contribution is order-dependent, and here that dominates the
   result.** The ladder's numbers are "what this family adds given the ones
   before it", not a unique contribution. All four families are different views
   of the same match results and overlap heavily, so whichever is added first
   absorbs the shared information — which is exactly what happened. Leave-one-out
   is run alongside for the opposite bound, and the Shapley section below
   resolves it properly. **Do not quote a ladder share as a family's value.**
2. **Hyperparameters are fixed to the production model**, so lower rungs are not
   independently optimised. See above.
3. **Families are groups of columns, not of information.** Dropping `xg` leaves
   `form`, which still carries shots and results — a correlated, coarser view of
   the same matches. No ablation here isolates a *concept*, only a source.
4. **One data vintage — but there is no seed variance to worry about.**
   `random_state` is *inert* at this data size: sklearn uses it only to
   subsample when choosing bin thresholds, and only above 200,000 rows, where
   training has 25–29k. Seeds 7, 123 and 999 give bit-identical predictions.
   So re-running reproduces every number here exactly rather than approximately,
   and a multi-seed robustness check would print the same figure five times. The
   remaining vintage caveat is the data, not the estimator.
5. **The test fixtures are shared with every other decision in this project.**
   These 20,013 matches have now been used to accept or reject many changes, so
   the usual multiple-comparisons caveat applies to the collection of findings,
   not to any single interval.
6. **The era split for xG is post-hoc.** It was run after the per-season table
   suggested it. The split rule is principled and independent of the outcome, and
   both halves clear zero in opposite directions, but it is a hypothesis to
   confirm on untouched data rather than a settled result. Every other number in
   this document was specified before the run.
7. **A null here means "too small to resolve at 20,013 matches", not "zero".**
   `squad`'s leave-one-out interval is [−0.00001, +0.00032]; the true effect
   could be a third of `form`'s and this experiment could not tell.

---

# Training window A/B

**Purpose.** The ablation ladder found that xG hurts in test seasons 1516–1920
and helps from 2021 on, because Understat begins in 1415 and the early
walk-forward trains on seasons where 94 of the 235 features are missing
outright. That suggested an obvious production change: the model trains from
1011, so **are those four pre-xG seasons helping, because more rows is more rows
— or hurting, because the rows are missing 40% of the feature set?**

| arm | trains on |
|---|---|
| **A** | every season before the test season — production, unchanged |
| **B** | seasons in `[1415, test)` — the xG era only |

Identical in every other respect, predicting the same 20,013 fixtures across the
same 12 test seasons, so the comparison is paired.

## Pre-specified endpoints

Written into the module docstring *before the run*, because this experiment has
an obvious way to fool itself: the ladder had already shown the two eras differ,
so picking the favourable era afterwards would be choosing the answer.

- **Primary** — pooled RPS, paired bootstrap, adopted only if the interval
  excludes zero in arm B's favour. The same gate every other change has faced.
- **Secondary, reported either way** — the ladder's era split. Expected to move,
  since arm B discards most of the early seasons' training data and almost none
  of the late seasons'. For understanding, not for deciding.

`run_backtest` gained a `train_from` argument for this. It defaults to `None`,
and `tests/test_ablation.py` asserts that the default path is byte-identical to
production — otherwise the A/B would be measuring its own change.

## Results

| arm | train_from | median train rows | RPS | log loss | Brier | accuracy |
|---|---|---|---|---|---|---|
| **A** | all | 19,072 | **0.199176** | 0.980907 | 0.583937 | **52.94%** |
| B | 1415 | 11,768 | 0.200075 | 0.983729 | 0.585895 | 52.55% |

Paired bootstrap, 10,000 resamples; **positive favours arm A**:

| subset | n | ΔRPS | 95% CI | |
|---|---|---|---|---|
| **PRIMARY pooled** | 20,013 | **+0.00090** | [+0.00047, +0.00133] | significant |
| secondary early 1516–1920 | 9,029 | +0.00141 | [+0.00058, +0.00223] | significant |
| secondary late 2021–2627 | 10,984 | +0.00048 | [+0.00009, +0.00087] | significant |

**Verdict: rejected. Production keeps all history.**

## Per season

The pooled figure above is a weighted mean of these, and reproduces from them to
5.3e-17 — so the table and the headline cannot disagree.

| season | n | A (all) | B (1415) | Δ | A train | B train | B keeps |
|---|---|---|---|---|---|---|---|
| 1516 | 1826 | 0.2059 | 0.2079 | **+0.00196** | 9,130 | 1,826 | 20% |
| 1617 | 1826 | 0.1952 | 0.1972 | **+0.00201** | 10,956 | 3,652 | 33% |
| 1718 | 1826 | 0.1951 | 0.1954 | +0.00025 | 12,782 | 5,478 | 43% |
| 1819 | 1826 | 0.1964 | 0.1975 | +0.00109 | 14,608 | 7,304 | 50% |
| 1920 | 1725 | 0.2034 | 0.2052 | **+0.00175** | 16,434 | 9,130 | 56% |
| 2021 | 1826 | 0.2023 | 0.2031 | +0.00080 | 18,159 | 10,855 | 60% |
| 2122 | 1826 | 0.2003 | 0.2003 | −0.00001 | 19,985 | 12,681 | 63% |
| 2223 | 1826 | 0.2019 | 0.2021 | +0.00016 | 21,811 | 14,507 | 67% |
| 2324 | 1752 | 0.1927 | 0.1931 | +0.00048 | 23,637 | 16,333 | 69% |
| 2425 | 1752 | 0.1973 | 0.1975 | +0.00017 | 25,389 | 18,085 | 71% |
| 2526 | 1752 | 0.1999 | 0.2012 | +0.00128 | 27,141 | 19,837 | 73% |
| 2627 | 250 | 0.2027 | 0.2033 | +0.00059 | 28,893 | 21,589 | 75% |

**Eleven of twelve seasons are worse under arm B**, and the twelfth is tied at
−0.00001. Sign test, two-sided: **p = 0.0063**.

Note what the last three columns show. Arm B always discards exactly the same
**7,304 rows** — seasons 1011–1314, four times 1,826 — so the absolute loss is
constant while the *share* it represents falls from 80% of the training set in
1516 to 25% by 2627.

The harm falls roughly in step: mean Δ is **+0.00131** across the first six
seasons against **+0.00045** across the last six. Spearman between the harm and
the share of rows kept is **−0.47**, the direction the row-loss explanation
predicts — but **p = 0.124**, so with twelve seasons this is suggestive and not
established, and it is reported as such.

## Interpretation

**The hypothesis was wrong, and not marginally.** Arm B is worse on every metric
and in every subset, including the late era where xG is fully mature and arm B
discards almost nothing. The per-season table makes that a stronger claim than a
single interval can: eleven of twelve seasons move the same way, so the verdict
cannot be the work of one unusual season. That last row is the one that settles it: if pre-xG rows
were harmful, dropping them should have helped most where their absence costs
least, and instead it still hurt by +0.00048 with an interval clear of zero.

The reason is that **missing is not the same as harmful.** The booster handles
NaN natively, so a 2011 row with no xG still teaches it everything else — Elo,
form, shots, rest — and simply abstains on the xG splits. Those rows are
partial, not poisoned. Removing them costs 7,304 training rows, 38% of the
median training set, and that loss comfortably outweighs any benefit from a
cleaner feature matrix.

It also sharpens what the ladder actually found. xG underperforming in early
test seasons is **not** a fixable data-curation problem. It is that there was not
yet enough xG history to learn from, and the only remedy for that is time, which
has already happened: the live model has twelve seasons of it.

So both experiments point the same way on the production model — **change
nothing** — while explaining a result that looked like it demanded a change.

## Running it

```bash
python -m pipelines.training_window_ab
```

About nine minutes. Outputs to `experiments/training_window_ab/`: `results.csv`,
`bootstrap_results.csv`, `per_season.csv`, `config.json`.

## Limitations

1. **One cutoff tested.** 1415 is the principled one — it is exactly where
   Understat begins — but the result does not establish that *no* cutoff helps.
   A weighting scheme that keeps old rows at reduced influence was not tried.
2. **Fewer rows and fewer xG-less rows are confounded.** Arm B changes both at
   once, so this measures the net effect of the change a practitioner would
   actually make, not the isolated effect of either. Separating them would need
   an arm that drops a matched number of *recent* rows instead.
3. **Same shared test set** as everything else in this project; the
   multiple-comparisons caveat under the ladder applies here too.

---

# Shapley attribution over feature families

**Purpose.** The ladder and leave-one-out disagreed, and neither is a family's
value. This runs **every** coalition of the four families — 16 walk-forward
backtests, `base` present throughout as the floor — and averages each family's
marginal contribution over all orderings. That is the unique attribution
satisfying efficiency, symmetry, dummy and linearity.

Value function is *gain*: `v(S) = RPS(base) − RPS(S)`, so `v(∅) = 0` and the
values sum to the full model's improvement over `base`.

Intervals are exact, not approximate. A Shapley value is a linear combination of
mean per-match differences, so it rewrites as the mean of a per-match quantity
and the project's usual paired bootstrap applies to that directly.

## Results

Efficiency holds: the four values sum to **0.03070**, the measured total gain.

| family | Shapley value | 95% CI | share | |
|---|---|---|---|---|
| **`form`** | **+0.00873** | [+0.00807, +0.00938] | **28.4%** | significant |
| `elo` | +0.00815 | [+0.00755, +0.00874] | 26.5% | significant |
| `xg` | +0.00776 | [+0.00714, +0.00836] | 25.3% | significant |
| `squad` | +0.00607 | [+0.00559, +0.00653] | 19.8% | significant |

All sixteen coalitions:

| coalition | features | RPS |
|---|---|---|
| `(base only)` | 6 | 0.229878 |
| `elo` | 9 | 0.201212 |
| `form` | 126 | 0.200359 |
| `xg` | 100 | 0.201585 |
| `squad` | 18 | 0.206690 |
| `elo+form` | 129 | 0.199467 |
| `elo+xg` | 103 | 0.200063 |
| `elo+squad` | 21 | 0.201103 |
| `form+xg` | 220 | 0.200118 |
| `form+squad` | 138 | 0.199544 |
| `xg+squad` | 112 | 0.200799 |
| `elo+form+xg` | 223 | 0.199330 |
| `elo+form+squad` | 141 | **0.199075** |
| `elo+xg+squad` | 115 | 0.199816 |
| `form+xg+squad` | 232 | 0.199696 |
| `elo+form+xg+squad` | 235 | 0.199176 |

## Interpretation

**This overturns the ladder's headline, and the ladder was the misleading one.**

| family | ladder share | Shapley share | ladder significant | Shapley significant |
|---|---|---|---|---|
| `elo` | **93.4%** | 26.5% | yes | yes |
| `form` | 5.7% | **28.4%** | yes | yes |
| `xg` | 0.4% | 25.3% | **no** | **yes** |
| `squad` | 0.5% | 19.8% | **no** | **yes** |

Averaged over all orderings the four families are **roughly equal**, every one
of them significant, and `form` is marginally the largest — not `elo`.

The singleton coalitions say why. Each family, **on its own**, gets most of the
way to the full model:

| family alone | RPS | gain | % of the full model's gain |
|---|---|---|---|
| `form` (126) | 0.200359 | 0.029520 | **96%** |
| `elo` (9) | 0.201212 | 0.028666 | **93%** |
| `xg` (100) | 0.201585 | 0.028294 | **92%** |
| `squad` (18) | 0.206690 | 0.023189 | 76% |

So whichever family the ladder happened to add first was always going to show
~93%, and everything after it was always going to look negligible. **Elo was not
special; it was first.** Had `form` led the ladder it would have scored 96%.

The redundancy can be put as one number. The solo gains sum to **0.109669**; the
four families combined deliver **0.030702**. Only **28% survives combination** —
about **72% of what each family carries is already present in the others**.

That is not surprising once stated: Elo, rolling form, xG rates and squad
ratings are four different views of the same match results. They are substitutes
far more than complements, which is exactly the structure a nested ladder cannot
express and a Shapley value is built for.

**`squad` is rehabilitated, with a caveat.** The ladder could not distinguish it
from zero; here it is 19.8% of the attributed gain with an interval comfortably
clear of zero, and alone it reaches 76% of the full model's gain from 18
columns. Both results are correct and they answer different questions: squad
quality carries real predictive information, *and* by the time the model has
Elo, form and xG it adds almost nothing on top. The first fact does not license
a feature that prices individual players; the second is still why
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) §12 declines one.

**The best coalition is not the full model.** `elo+form+squad` scores 0.199075
on 141 features against 0.199176 for all 235 — consistent with the ladder's
finding that `full-minus-xg` was the best rung there. Pooled across the whole
backtest, the xG family is carrying its weight only in the recent era.

### What this means for how the model is described

"This model is essentially a well-tuned Elo" was the ladder's reading and it is
**not supported**. The defensible statement is:

> Four largely redundant views of match results, any one of which recovers
> ~90% of the model's edge on its own, combined for a last ~7% that none of
> them reaches alone.

### Unexpected

1. **A 9-column family and a 126-column family are worth the same.** `elo` and
   `form` differ by a factor of fourteen in width and by 2 percentage points in
   Shapley share. Feature count is not a proxy for contribution anywhere in this
   table.
2. **Every family is significant under Shapley; two were not under the ladder.**
   The ladder's nulls were an artefact of position, not evidence of absence —
   which is the general warning: a marginal contribution measured at the end of
   a nested sequence is a lower bound on a family's worth, never its value.

## Running it

```bash
python -m pipelines.shapley_families
```

About 30 minutes for 16 walk-forward runs. Outputs to
`experiments/shapley_families/`: `coalitions.csv`, `shapley.csv`, `config.json`,
`shapley_values.png`.

## Limitations

1. **`base` is a floor, not a player.** The attribution is over the four
   quality-bearing families; league identity and rest are in every coalition.
   Including them would be 32 runs and a degenerate `v(∅)`.
2. **Shapley answers "value averaged over orderings", which is not "value to
   the model as built".** For a deletion decision, leave-one-out is the relevant
   number and it is far smaller. These do not conflict; they answer different
   questions, and quoting whichever flatters a family would be the error.
3. **Hyperparameters fixed to production** for all 16 coalitions, as in the
   ladder. A 9-feature coalition runs a budget tuned for 235.
4. **Same shared test set** as every other decision here.

---

# What a frozen holdout could and could not do

The obvious objection to everything in this file is that these 20,013 matches
have gated many decisions, so the headline is not an untouched estimate. That is
correct, and it is the project's real remaining evaluation weakness. The usual
remedy — freeze the last two seasons, never experiment on them — does not work
here, and the arithmetic is worth writing down so it is not proposed again.

2025/26 and 2026/27 are **2,002 matches, 10% of the backtest**. Intervals scale
with 1/sqrt(n), so they widen by sqrt(20013/2002) = **3.16x**. Applying that to
the effects this project has actually measured:

| change | on 20,013 | on a 2,002-match holdout | |
|---|---|---|---|
| GBM retune, the largest ever adopted | −0.00124 [−0.00158, −0.00090] | [−0.00231, −0.00017] | still clears |
| `form`, ladder step | −0.00175 [−0.00239, −0.00109] | [−0.00381, +0.00031] | **does not clear** |
| xG, late era | −0.00097 [−0.00141, −0.00050] | [−0.00241, +0.00047] | **does not clear** |

So a frozen historical holdout could confirm the headline RPS and almost nothing
else. It could not have adjudicated two of this project's three largest
findings, and it would cost two seasons of training data to buy that.

**The project already has the better instrument, and it is prospective rather
than merely unused.** `store.py` is append-only, stamped with the model version
and never rewritten, so a prediction cannot be regenerated after the fact. That
is a stronger guarantee than an untouched historical slice, because the matches
had not been played when the forecast was recorded.

Its limitation is sample, not design: **16 settled predictions**, first recorded
2026-09-15. At roughly 50–60 settled matches a week in season it needs most of a
season to say anything useful about the headline, and it will never resolve a
0.0001-level change. That is a reason to keep recording and wait, not a reason
to carve up history.

---

# The same two measurements, on the xG era only

**Purpose.** The ladder found xG's contribution is not constant across the
backtest — significantly harmful in 1516–1920, significantly helpful from 2021.
If that is right, both the ladder and the Shapley attribution should look
different when the test set is restricted to the modern era, and the ladder
should change more than the Shapley.

**Design.** Training is left exactly as production: all history from 1011. The
training-window A/B already showed that restricting it is significantly worse,
so the only change here is which seasons are *tested* — 2021 onward, 10,984
matches, the same split used for the era analysis above. Everything else is
untouched.

```bash
python -m pipelines.ablation_ladder   --start-season 2021 --out-dir experiments/ablation_ladder_xg_era
python -m pipelines.shapley_families  --start-season 2021 --out-dir experiments/shapley_families_xg_era
```

## Ladder

| rung | features | RPS | Δ vs previous | |
|---|---|---|---|---|
| `base` | 6 | 0.231043 | — | |
| `+elo` | 9 | 0.202262 | **−0.02878** [−0.03101, −0.02657] | significant |
| `+form` | 129 | 0.200230 | **−0.00203** [−0.00280, −0.00125] | significant |
| `+xg` | 223 | 0.199260 | **−0.00097** [−0.00141, −0.00050] | **significant** |
| `+squad` | 235 | 0.199212 | −0.00005 [−0.00028, +0.00018] | — |

Leave-one-out: `elo` **+0.00055** [+0.00012, +0.00097] significant, `xg`
**+0.00052** [+0.00010, +0.00093] significant, `form` +0.00039 [−0.00008,
+0.00087] not significant, `squad` +0.00005 [−0.00018, +0.00028] not
significant.

## xG, the two eras side by side

| | full backtest (20,013) | xG era (10,984) |
|---|---|---|
| ladder `+xg` step | −0.00014 [−0.00049, +0.00023] — | **−0.00097** [−0.00141, −0.00050] **significant** |
| leave-one-out `xg` | −0.00010 [−0.00045, +0.00023] — | **+0.00052** [+0.00010, +0.00093] **significant** |
| `full-minus-xg` RPS | **0.199075** (best rung in the experiment) | 0.199731 (against 0.199212 for full) |

Pooled, dropping all 94 xG columns gave the *best* number in the experiment. On
the modern era the same deletion is clearly harmful, and both tests now agree in
the same direction. Same features, same code, different test seasons.

## Shapley, the two eras side by side

Efficiency holds in the xG era: the values sum to **0.03183**, the measured total
gain. All four families significant in both eras.

| family | full backtest | xG era | change |
|---|---|---|---|
| `elo` | 26.5% | 25.1% | −1.5 pts |
| `form` | 28.4% | 26.6% | −1.8 pts |
| **`xg`** | 25.3% | **27.4%** | **+2.1 pts** |
| `squad` | 19.8% | 21.0% | +1.2 pts |

Each family alone, as a share of its era's total gain:

| era | `elo` | `form` | `xg` | `squad` |
|---|---|---|---|---|
| full backtest | 93% | 96% | 92% | 76% |
| xG era | 90% | 94% | **95%** | 80% |

## Interpretation

**The era finding holds, and on the measurement that matters it is now
unambiguous.** In the modern era xG passes both tests — adding it helps,
removing it hurts, both intervals clear of zero — where pooled it passed
neither.

**The ladder moved a lot and the Shapley barely moved, which is the point of
having both.** xG's ladder step went from indistinguishable from zero to
significant, a roughly sevenfold change in the point estimate; its Shapley share
moved 2.1 points. They are measuring different things, exactly as the opening
section says:

- the **ladder** measures marginal value *in the model as built*, which depends
  on what else is available and on the era — so it is the number that should
  move, and does;
- the **Shapley** measures a family's share of credit given the redundancy
  structure, and that structure has not changed, so it should be stable — and is.

**The redundancy is unchanged, if anything slightly stronger.** Every family
still recovers 80–95% of the gain alone, with xG now essentially tied with form
as the best single family. So the summary stands: four largely substitutable
views of match results. What the era changes is *which* of them carries the
marginal load, not that they overlap.

`+squad` remains non-significant on the ladder in both eras, and significant in
both Shapley attributions. Nothing about the era split touches the reasoning in
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) §12.

## Limitations

1. **This is not independent confirmation of the era effect.** The split was
   chosen post-hoc from the pooled run, and this rerun uses the same matches, the
   same features and the same model. It confirms that the effect is large enough
   to dominate a measurement restricted to that era — which was not guaranteed —
   but it cannot confirm the split itself. Only seasons this project has not
   tested can do that, and by construction they do not exist yet.
2. **Smaller sample.** 10,984 matches against 20,013, so every interval here is
   wider than its pooled counterpart. The `+squad` step and `form`'s
   leave-one-out are both non-significant in this era and significant or
   near-significant pooled, which is at least partly sample size rather than a
   finding.
3. **Hyperparameters remain fixed to production**, as in both parent
   experiments.

---

# The defending sub-rating

## Why

A reader asked why Arsenal, the best defence in Europe, rate 79.6, and why
William Saliba reads 32 for "Defending". Measuring it produced something worse
than the question. Across 859 team-seasons, the minutes-weighted back-line
aggregate against that club's own defensive record:

| back-line aggregate of | vs goals conceded | vs xG conceded |
|------------------------|-------------------|----------------|
| full `rating`          | **-0.533**        | -0.531         |
| `fifa_overall` (EA)    | -0.516            | -0.492         |
| `sub_involvement`      | -0.499            | -0.499         |
| **`sub_defending`**    | **+0.097**        | **+0.102**     |

`sub_defending` is not weak, it is **backwards**: teams whose defenders rank
higher on "defending" concede more. It was 62% of a centre-back's composite, and
every one of its five inputs reduces to three raw counts — tackles won,
interceptions, fouls — because `clean_challenge_rate` and `ball_won_per_foul`
are derived from those same three. It counts defensive *actions*, and a defender
makes more of them when his side defends worse. `_add_possession_adjusted` is
meant to remove that bias and under-corrects.

New inputs are not available. FBref now serves tackles, clearances, blocks and
errors with every cell blank in every season checked (the numbers are recorded
beside `DEFENSIVE_VOLUME_METRICS` in `src/footballml/players/ingest.py`), and a
paid provider was declined.

## What was run

`pipelines/defending_sweep.py`, two independent ways to fix it, over the same
20,074 walk-forward fixtures (1516-2627):

- **`share`** — cut the weight on a backwards signal. CB `defending` from 0.62
  down to 0, the freed weight redistributed across involvement, creation and
  finishing in their existing proportions.
- **`outcome`** — give defenders what the goalkeeper already has. `GK` is rated
  97% on outcomes (`goals_against_per90: -2.0`, `clean_sheet_pct`) while the
  centre-backs in front of him were rated 0% on them. Adds a `team_defence`
  sub-rating built from the club's own `xGAgainst`, `GoalsAgainst` and clean
  sheet rate, taken out of `defending`.

Judged on both: walk-forward RPS with a paired bootstrap (10,000 resamples,
seed 7), and the back line against the **next** season's goals conceded — next,
not same, because that is the only direction the model reads strength, and
because a same-season figure would mark the `outcome` variant's own homework.

### Two runs were measured and thrown away

**Run 1 — the club-name join.** `add_team_defence` joined the player frame's
Understat club spellings ("Manchester City", "Atletico Madrid", "Paris Saint
Germain") against the match history's football-data spellings ("Man City",
"Ath Madrid", "Paris SG"). A left join does not fail when it matches nothing,
it fills NaN, so **26.6% of defenders silently had no team-defence value** —
worst at Milan, Atletico, PSG, both Manchester clubs and Athletic, which is the
worst possible place for it to fail. `add_team_strength` has carried
`load_aliases("understat")` for exactly this reason all along. That run chose
`team_defence: 0.30` at delta -0.00045, CI [-0.00063, -0.00027], comfortably
significant. **Superseded in full; none of its numbers appear below.**

**Run 2 — the peak was ignoring zero weights.** `peak_weight: 0.15` blends in a
player's best sub-rating, and it took the maximum over *every* defined
sub-rating, including ones weighted zero. So a weight of zero kept a group out
of the composite but not out of the published rating. The tell was that
rebuilding moved **807 of 3,904 full backs** by up to 4 points with no
full-back weight and no full-back sub-rating changed: a left back at a
mean-defence club was being credited for being outstanding at his club's clean
sheets. It meant run 2's `baseline` was never production behaviour — it already
carried part of the effect being measured — and it reversed the full-back
conclusion entirely. **Superseded in full.**

The fix narrows the peak to the sub-ratings a role is actually weighted on
(`_peak_over_rated_sub_ratings`). In isolation it leaves every outfield role
bit-identical to production and moves only keepers, through their zero-weighted
`workload`: 459 of 1,799 move, mean delta -0.001, worst case 5 points.

Everything below is run 3, on a join at **100%** of 34,739 player-seasons and a
peak that respects a zero weight.

## Results

| variant | CB defending | team_defence | RPS | delta | 95% CI | defence vs next GA |
|---------|--------------|--------------|-----|-------|--------|--------------------|
| share-0.62 *(the setting this replaced)* | 0.62 | 0.00 | 0.19911 | -0.00001 | [-0.00014, +0.00013] | -0.440 |
| share-0.45 | 0.45 | 0.00 | 0.19917 | +0.00005 | [-0.00008, +0.00019] | -0.458 |
| share-0.30 | 0.30 | 0.00 | 0.19906 | -0.00006 | [-0.00020, +0.00008] | -0.468 |
| share-0.15 | 0.15 | 0.00 | 0.19918 | +0.00006 | [-0.00008, +0.00020] | -0.478 |
| share-0.00 | 0.00 | 0.00 | 0.19914 | +0.00003 | [-0.00011, +0.00017] | -0.486 |
| outcome-0.15 | 0.47 | 0.15 | 0.19913 | +0.00002 | [-0.00012, +0.00015] | -0.490 |
| **outcome-0.30** *(shipped; the baseline here)* | 0.32 | 0.30 | 0.19912 | — | — | **-0.523** |
| outcome-0.45 | 0.17 | 0.45 | 0.19908 | -0.00003 | [-0.00017, +0.00010] | -0.544 |

**Not one variant is significant on RPS, and the whole table spans 0.00012.**
The baseline here is the shipped setting, so `outcome-0.30` is the same
configuration measured twice and returns a delta of exactly 0.00000 — the
determinism check — as do `baseline` and `cb-0.30-only` when the second stage
re-runs them in a separate process. `share-0.62` is the configuration this
change replaced, which is the comparison that matters: +0.00001 on RPS,
-0.440 to -0.523 on defensive validity.

The defence correlation is monotone in both families, which is the one result
that has held across all three runs and both defects.

## Defensive validity, split by role

Full-back weights are identical in the first three rows, so `FB only` acts as a
control and should not move — and does not.

| variant | CB only | FB only | CB+FB+D | EA agreement (CB) | EA agreement (FB) |
|---|---|---|---|---|---|
| baseline | -0.381 | -0.396 | -0.433 | +0.778 | +0.815 |
| share-0.00 | -0.463 | -0.396 | -0.477 | +0.803 | +0.815 |
| **outcome-0.30** | **-0.544** | -0.396 | -0.526 | **+0.833** | +0.815 |
| cb-0.30+fb-0.30 | -0.544 | -0.509 | -0.559 | +0.833 | +0.829 |

xGA and npxGA agree: `outcome-0.30` reaches -0.558 and -0.531 on the CB line.
It improves in **all five leagues on all three outcome measures** — Bundesliga
-0.645 to -0.661, Premier League -0.433 to -0.517, Ligue 1 -0.325 to -0.395,
Serie A -0.594 to -0.665, La Liga -0.531 to -0.621.

That EA's independently scouted `fifa_overall` also moves closer, +0.778 to
+0.833, is the part hardest to explain as fitting our own second metric.

## The RPS numbers this section used to carry were not RPS

Everything above was re-measured on 2026-10-18. Until then this section
reported scores near **0.365**, against the figure `evaluate.py` documents for a
naive base rate — **0.22**. That gap was noticed twice and explained away as "a
different normalisation". It was not.

`pipelines/defending_sweep.py` scored through `rps_per_match` with integer
outcome labels:

```python
truth = preds["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
```

`_one_hot` encodes outcomes by comparing against the strings `'H'`, `'D'`, `'A'`.
Integers match none of them, so every indicator row came back zero and RPS
reduced to

    (p_H**2 + (p_H + p_D)**2) / 2

— a function of the forecast that never reads the result. Measured on the 827
scored European ties: 0.36316 with integer labels, **0.36316 after randomly
shuffling every outcome**, and 0.36316 from the closed form above. Correctly
scored, the same forecasts give 0.21691, and 0.24877 when shuffled.

So the sweep ranked its arms by how little probability they placed on a home
win. Every RPS figure, delta, confidence interval and per-season breakdown this
section previously carried measured that and nothing else, including a
`cb-0.30+fb-0.30` result reported as significant at -0.00046.

**What survived.** The decision did. It was taken on the defensive-validity
correlations in the section above, which come from `pandas.corr` and never
touched the broken metric — and it was taken *because* RPS could not separate
the arms, which the corrected numbers confirm far more emphatically than the
broken ones did. Nothing else in the repo was affected: `ablation_ladder`,
`training_window_ab`, `shapley_families`, `league_adjust` and `evaluate.py`
itself all pass the raw `FTR` column, so the site's published backtest figure,
the cross-league holdout and the accuracy page were never wrong.

**What changed on the corrected numbers.** Two claims this section made are
withdrawn:

- *"`outcome-0.45` predicts significantly worse."* It does not. It is -0.00003
  against the shipped setting, nominally the best RPS in the table, and not
  significant. It remains unshipped on the ceiling argument alone.
- *"The full-back extension's gain fails to replicate season by season."* There
  was no gain to replicate: fb-0.30 is +0.00001, not significant. The
  per-season table that carried this argument has been deleted rather than
  recomputed, because the argument no longer needs it.

**What the corrected table says instead.** Nine arms spanning
**0.19906 to 0.19918** — a total spread of 0.00012 — with not one interval
excluding zero. Against the setting it replaced, the shipped change is
+0.00001. The measurement floor recorded elsewhere in this file was, if
anything, generous: RPS cannot distinguish any of these configurations, which is
why the choice rests entirely on defensive validity.

`_one_hot` now raises on any label that is not one of `OUTCOMES`, naming the
offenders, and `tests/test_ablation.py` pins both that and the property the bug
removed — that shuffling the outcomes must change the score.

## Decision

**Ship `CB team_defence: 0.30` with `defending: 0.32`. Leave full backs at
zero.** The centre-back case rests on defensive validity, which replicates
across every league and every outcome measure, with RPS neutral — not a gain,
and no evidence of harm.

**Why not the full-back extension**, despite better aggregates on every line.
Its only advantage over the centre-back change was the RPS gain, and that is the
claim that failed the consistency check. What is left is a validity gain bought
at a steep editorial price: the full-back pool is 0.38, so taking 0.30 leaves a
full back rated **8% on ball-winning and 30% on his club's clean sheets**. It
was also the worst variant before the peak fix, so its case depends entirely on
that fix, and 0.30 is the edge of the tested grid. It is a reasonable product
decision, not a statistical conclusion, and it should be taken as one.

**Why not `share-0.00`.** It is the worst of the four on RPS and clearly worse
on validity (-0.463 against -0.544), and it leaves a centre-back's composite
made entirely of involvement, creation and finishing — **no defensive content at
all** — behind a bar the page labels "Ball-winning". It also moves the wrong
clubs: Werder Bremen's back line *improves* from 66.5 to 69.0, rank 51st to
36th. What it does establish, and it is the more important finding, is that
deleting 62% of a centre-back's composite does not make the model worse. That is
what a backwards signal looks like from the other side.

**Why not 0.45.** It buys the best correlation of the `outcome` arm, -0.544, and
predicts no better. Past some point the club's record crowds out what the rating
knows about the player.

## What it does to the published ratings

2025/26, the last completed season:

| defender | club `team_defence` | before | after |
|---|---|---|---|
| William Saliba (Arsenal) | 98 | 79 | **85** |
| Gabriel (Arsenal) | 98 | 80 | **85** |
| Rúben Dias (Manchester City) | 90 | 77 | **83** |
| Alessandro Bastoni (Inter) | 95 | 84 | **87** |
| Marquinhos (PSG) | 96 | 77 | **81** |
| Virgil van Dijk (Liverpool) | 59 | 79 | **83** |
| Marc Guehi (Crystal Palace) | 53 | 83 | **81** |
| Tiago Gabriel (Lecce) | 41 | 65 | **62** |

Arsenal's back line goes 77.0 to 79.6, 7th to 4th of 96, and their
`strength_defence` 79.6 to 82.8, second only to Bayern. Every full back is
unchanged. The distribution barely moves: CB mean 68.46 to 68.43, sd 6.74 to
7.23, p95 80 to 82.

## Limitations

1. **It is not a prediction gain, and is not claimed as one.** The RPS delta is
   -0.00010 with a CI including zero, and the variant that did reach
   significance failed to replicate season by season. `strength_defence` ranks
   93rd of 125 features in the match model; the case is that the published
   ratings stop being indefensible.
2. **`team_defence` is a club number and cannot be read as an individual
   contribution.** Saliba and Gabriel both take Arsenal's 98 and both land on
   85; it separates Arsenal's back line from Werder Bremen's and cannot separate
   teammates. It makes a player's rating depend partly on who he plays with,
   which is a real change to what the number means and is not how EA's ratings
   work.
3. **Marc Guehi pays for it**, 83 down to 81 — a well-regarded defender charged
   for a leaky side, the mirror image of the Van Dijk complaint that started
   this. That is the honest cost of a club-level component, not a bug.
4. **The weight was chosen post-hoc from thirteen variants across three runs**,
   so any winning margin is optimistically biased. The parts that do not depend
   on the choice are the monotone correlation trend, the 15-of-15 league and
   metric consistency, and the `share-0.00` result.
5. **The second metric is the one that decided it**, and it is a correlation
   against an outcome the component is partly built from, one season removed.
   Next-season framing and the full-back control guard against the obvious
   failure; they do not make it causal evidence about individual defenders.
6. **Hyperparameters fixed to production**, as in every other experiment here.
7. **The baseline levels are not interchangeable with older notes.** The -0.489
   in `config/player_rating.yaml` came from 1,052 completed team-seasons with a
   different aggregation. Every number above comes from one function applied
   identically across variants, so the comparisons hold; the levels do not.

## Second stage: do full backs want the same thing?

They share the centre backs' defending definition exactly, so they share its
defect. Measured on top of the chosen setting, via `--stage fb --cb-share 0.30`:

| variant | CB team_defence | FB team_defence | RPS | delta | 95% CI | defence vs next GA |
|---------|-----------------|-----------------|-----|-------|--------|--------------------|
| **cb-0.30 only** *(shipped; the baseline here)* | 0.30 | 0.00 | 0.19912 | — | — | -0.523 |
| cb-0.30 + fb-0.15 | 0.30 | 0.15 | 0.19915 | +0.00003 | [-0.00009, +0.00016] | -0.541 |
| cb-0.30 + fb-0.30 | 0.30 | 0.30 | 0.19913 | +0.00001 | [-0.00012, +0.00014] | **-0.554** |

Before the peak fix this table ran the other way: every step toward full backs
improved the correlation and made RPS worse, monotonically. That was an artefact
of the leak — FB `team_defence` was already reaching every variant including
baseline, so adding weight was partly double-counting.

With the leak closed and the metric fixed, the full-back extension is
**RPS-neutral** — +0.00001 against the shipped setting, not significant — while
the correlation climbs to **-0.554**, which is exactly the ceiling a team's own
previous conceding reaches.

That is the whole case against it, and it is stronger than the one this section
used to make. An earlier draft rejected fb-0.30 because a *significant* RPS gain
failed to replicate season by season; that gain was an artefact of the integer
labels and never existed. Another draft argued that reaching the ceiling was
evidence the rating was decaying into "last season's goals conceded", and
treated the RPS gain as evidence against that reading. With the gain gone,
nothing opposes it: the rating converges on the club's own record and buys
no prediction for doing so.

The honest cost is also unchanged and is the easier argument anyway. The
full-back pool is 0.38, so taking 0.30 would leave a full back rated **8% on
ball-winning and 30% on his club's clean sheets** — the variant in which a
published number is least about the player it names.

The weight is left at zero and the definition kept in the `FB` block, so the
measurement can be repeated rather than re-derived.

---

# How many players should a team rating be built from?

## Why

`team_strength(method="best_n")` aggregates each club's top 15 players by
rating, and the twelve `squad` features the match model reads come out of it —
as do the team ratings the site publishes. **That 15 had never been measured.**
No table, no RPS figure, no correlation anywhere in this file or in
`config/player_rating.yaml`, unlike `peak_weight`, `rho_`, the training window
and the defending weight, which all carry their evidence beside them. The
library default said `14` while production passed `15`: two unexplained numbers
that disagreed, and nothing called the 14.

## What was run

`pipelines/squad_size_sweep.py`, over the same 20,074 walk-forward fixtures.
`best_n ∈ {13, 14, 15, 16, 17}` — bracketing the shipped value rather than
extending one way, because a monotone trend either side of it is believable
where a single better neighbour is not. Players are ingested and **rated once**
for every arm: `best_n` selects from the ratings and changes nothing upstream of
them.

A second arm at 15 runs as a determinism control and came back **bit-identical**
to baseline on every metric, which is what makes the rest of the table readable.

The gate was declared before the run, because two earlier sweeps here produced
"significant" winners that did not survive: ship only on beating 15 across the
next-season correlations, without regressing RPS beyond its interval, and
improving in most of the eleven seasons that can move.

## Results

| best_n | RPS | delta | 95% CI | atk>GF | def>GA | ovr>pts |
|--------|-----|-------|--------|--------|--------|---------|
| 13 | 0.19913 | +0.00001 | [-0.00013, +0.00015] | 0.7325 | -0.5196 | 0.7546 |
| 14 | 0.19922 | +0.00010 | [-0.00003, +0.00024] | 0.7353 | -0.5231 | **0.7563** |
| **15** *(shipped)* | 0.19912 | — | — | **0.7408** | -0.5232 | 0.7562 |
| 16 | 0.19904 | -0.00007 | [-0.00021, +0.00007] | 0.7384 | -0.5280 | 0.7543 |
| 17 | 0.19905 | -0.00007 | [-0.00021, +0.00008] | 0.7331 | **-0.5316** | 0.7555 |

Attack and overall are correlations against the next season's goals for and
points, so higher is better; defence is against goals conceded, so lower is.

## Decision: nothing ships, and that is the result

No setting beats 15 on the correlations, so the gate is not met. RPS spans
**0.00018** across the whole sweep with not one interval excluding zero, and the
two arms with a nominal edge improve in 6 of the 11 seasons that can move — a
coin flip.

> **Superseded in part — read the replication section below before quoting the
> shape of this table.** The three bullets that follow described the *ordering*
> across sizes. A full re-run reproduces the decision and not the ordering: the
> per-size differences turn out to be inside the run-to-run noise.

**The three correlations disagree, and on the first run 15 sat at an optimum on
one of them:**

- **Attack peaked exactly at 15** and fell away in both directions, 0.7325 →
  0.7353 → **0.7408** → 0.7384 → 0.7331.
- **Defence improved monotonically with squad size**, -0.5196 at 13 through
  -0.5316 at 17, apparently not levelled off at the edge of the sweep.
- **Overall is flat**, spanning 0.002, with 14 ahead of 15 by 0.0002.

That read as: adding players keeps helping the back line while starting to hurt
the attack. **Neither of the first two reproduced.**

## Replication: the decision holds, the ordering does not

The sweep was re-run end to end on 2026-10-18 evening. **The decision
reproduces and the shape of the table does not.**

| best_n | RPS first | RPS re-run | atk first | atk re-run | def first | def re-run |
|---|---|---|---|---|---|---|
| 13 | 0.19913 | 0.19912 | 0.7325 | 0.73119 | -0.5196 | -0.52137 |
| 14 | 0.19922 | 0.19916 | 0.7353 | 0.73225 | -0.5231 | -0.52572 |
| **15** | 0.19912 | 0.19916 | **0.7408** | 0.73817 | -0.5232 | -0.52646 |
| 16 | 0.19904 | 0.19914 | 0.7384 | **0.73882** | -0.5280 | **-0.53303** |
| 17 | 0.19905 | 0.19906 | 0.7331 | 0.73241 | **-0.5316** | -0.53045 |

**What holds.** No arm beats 15 on the correlations; no RPS interval excludes
zero; the RPS column still spans under 0.0002; nothing ships. Every conclusion
in this section's Decision survives.

**What does not.** Both trends this section built a narrative on:

- *"Attack peaks exactly at 15 and falls away either side"* -- in the re-run it
  peaks at **16** (0.73882 against 15's 0.73817).
- *"Defence improves monotonically with squad size and had not levelled off at
  17"* -- in the re-run the best is **16** (-0.53303) and 17 is **worse**
  (-0.53045), so it is neither monotonic nor still climbing.

The largest single-cell move between the two runs is **0.0030** on attack, which
is larger than most of the gaps between adjacent sizes. **The per-size ordering
is inside the run-to-run noise and should not be read.** The claim this table
supports is "nothing beats 15", not "15 is a local optimum on attack".

**The cause was found, and it is not what this paragraph originally said.** It
guessed at float reduction order under the booster's threading. That is now
**withdrawn**: a stage-by-stage bisection shows the pipeline is bit-identical
across separate processes through the entire backtest, and the divergence is at
**stage 1, the ingest** -- the season in progress is re-fetched live on every
run and grows during the day. See *"Why the squad-size sweep did not replicate"*
at the end of this file.

**This weakens the stated motivation for the positional-quota experiment**,
which cited the two trends as its reason to exist. That experiment's own
conclusion is unaffected -- it ran its own arms and rejected all of them -- but
its premise was a pattern that does not replicate. Recorded here rather than
quietly left in place.

## What this opens

> The reasoning below was written after the first run and is left as it stood,
> because it is what sent the positional-quota experiment to be built. Its
> premise — the two trends — does not replicate.

The defence trend is the loose end, and it points at something the sweep was
deliberately scoped to exclude. `best_n` takes the top N **by rating with no
positional quota** — a club could in principle contribute fifteen attackers, and
`strength_defence` would be computed from whoever was left. A larger N dilutes a
thin attacking line more than a defensive one, which is exactly the shape of the
two trends above.

Testing a per-line minimum is therefore the next experiment, and it now has a
reason rather than a hunch behind it.

## Limitations

1. **RPS decides nothing here**, as in the defending sweep: 0.00018 across nine
   arms. The correlations carried the gate, and they declined to pick a winner.
2. **Five points, chosen in advance.** A finer grid around 15 would be fitting
   noise; the bracket exists to show a trend, not to find a maximum.
3. **The correlations are not independent of each other** — all three are
   computed from the same strength frame against the same club-seasons — so
   "attack peaks at 15" and "defence keeps rising" are two views of one
   selection rule, not two experiments.
4. **`mean_players` tops out below the cap**: 16.95 at `best_n=17`, because some
   clubs have fewer rated players than that. The largest arms are therefore
   slightly weaker treatments than their label suggests.
5. **Hyperparameters fixed to production**, as everywhere else in this file.

---

# Why the Champions League is not projected forward

## The question

The site simulates domestic seasons to a projected table but stops at single
Champions League ties. The reason usually offered is the knockout draw. That is
not the obstacle — a draw is an ordinary Monte Carlo, and
`src/footballml/projection.py` already simulates fixtures vectorised across
10,000 seasons.

The obstacle is coverage. A tie is predictable only when both clubs are in the
big five, because `big_five_only` (`src/footballml/ingest/european.py`) drops the
rest: a club outside England, Spain, Germany, Italy or France has no squad
rating, no form and no xG here, and `config/team_aliases.yaml` cannot even name
it, since `derive_aliases` works from domestic fixtures.

| | |
|---|---|
| European results on disk | 4,007 |
| kept (both clubs rateable) | **829** |
| dropped | **3,178** |
| distinct clubs that cannot be rated | **180** |
| dropped ties with *no* rateable side | **1,409** |

So a forward simulation would be inventing two thirds of its own inputs. Before
building one, the prerequisite was measured: **is Elo, which needs only results,
good enough to stand in where the other features are missing?**

## What was run

`pipelines/european_elo_reach.py`. `european_dropped.csv` has kept `FTHG`/`FTAG`
all along and `european_elo_rows` converts whatever frame it is handed, so the
results needed were already on disk.

Two Elo walks over the same domestic history, differing only in which European
results they learn from:

- **production** — domestic + `european_matches.csv`, which is exactly what
  `add_elo(extra=...)` is given today.
- **extended** — domestic + kept + `european_dropped.csv`.

Both are scored by a one-feature logistic head mapping the Elo gap to H/D/A,
**fitted per season on domestic matches strictly earlier than that season's
first tie**. An earlier draft fitted one head on all 29,190 domestic matches and
applied it to every season, so a 2017 tie was scored by a calibration that had
seen 2024; the ratings were always pre-match, the calibration was not. Removing
that changed the headline by 0.00014, so the look-ahead was negligible — but it
was not knowable in advance.

## Result 1: Elo reaches all 180 clubs, and ranks them recognisably

| | n | mean | sd | spread | more than 50 from 1500 |
|---|---|---|---|---|---|
| big five | 72 | 1538.7 | **96.7** | 465.5 | 61.1% |
| everyone else | 180 | 1481.9 | **31.5** | 200.8 | 17.8% |

Strongest outside the big five: Sporting CP 1583, Benfica 1554, Olympiacos 1549,
Bodø/Glimt 1543. Weakest: Malmö 1382, Bordeaux 1389, Rosenborg 1414.

**But covered is not known.** Their spread is three times tighter, because
`SEASON_REGRESSION` pulls every rating a quarter of the way back to 1500 each
summer and these clubs play six to eight European matches a year. Only 17.8% of
them are more than 50 points from the start value, against 61.1% of the big five.

## Result 2: the extended walk is better where it can be checked

On the 827 ties the full model also predicts — the same fixtures in both arms,
asserted rather than assumed:

| predictor | RPS |
|---|---|
| full model (form, xG, squad strength, Elo) | 0.21691 |
| Elo alone, **production** walk | 0.21760 |
| Elo alone, **extended** walk | **0.21621** |
| base rate | 0.23282 |

| comparison | delta | 95% CI | |
|---|---|---|---|
| extended vs production | **-0.00139** | [-0.00274, -0.00008] | significant |
| extended vs full model | -0.00071 | [-0.00391, +0.00248] | not significant |

Per season, the extension improves **8 of 10**, and one of the two exceptions is
+0.00005 — a tie. The gains are largest in the most recent seasons
(2425 -0.00271, 2526 -0.00330), which fits the mechanism: the longer the record,
the better the extra ties anchor the ratings.

Two readings, and the second is the one to hold:

1. **Elo alone is not worse than the whole model on European ties.** That is
   consistent with what this file already records — the model keeps about half
   its usual edge across a league boundary, because Elo is the only feature that
   crosses one.
2. **The result is suggestive, not established.** 827 ties is a fortieth of the
   walk-forward backtest; the interval's upper bound is -0.00008, and the season
   record gives p ≈ 0.055. This project has twice been misled by a bootstrap at
   smaller effect sizes.

## Result 3: the ties production cannot score at all

Production's walk never meets these clubs, so it has no rating for them — not a
poor prediction, no prediction. The extended walk scores all 3,178:

| | Elo (extended) | base rate |
|---|---|---|
| at least one unrateable club (3,178) | **0.20554** | 0.23188 |
| *neither* side rateable (1,417) | **0.22024** | 0.22789 |

So Elo carries real information when one side is a big-five club, and very
little when neither is — exactly where the compressed spread in Result 1
predicts it would fail.

## Decision: possible, and not being built

A league-phase projection is **feasible** — more so than the coverage numbers
suggest, because the features we lack were not buying much on these ties anyway.
It is not being built, for reasons that are about the product rather than the
modelling:

- Two thirds of its matches would rest on a predictor with **no edge worth the
  name** where neither club is rateable (0.22024 against 0.22789).
- Form would be frozen from the day of the projection through to May, a
  limitation `pipelines/project_season.py` already documents for a domestic
  season and which is far worse over nine months of a European campaign.
- The machinery it needs does not exist: `remaining_fixtures` reconstructs a
  fixture list by assuming a double round-robin, which a 36-team league phase is
  not; nothing encodes seeding, bracket topology, two-legged aggregates or
  penalties; and `fetch_schedule` discards the `round` column on the one path
  that returns unplayed fixtures.

A number on the page that says "Arsenal 23% to reach the quarter-finals" would
be indefensible in a way the measurement above is not.

## The finding worth keeping is about Elo, not the Champions League

**Production's Elo should probably learn from every European result, not only
the big-five ones.** That is a one-line change to what `add_elo` receives as
`extra=`, and it is worth -0.00139 on cross-league ties.

It is **not shipped here**, because it would change the `elo` feature for every
*domestic* match too — Elo is a single zero-sum pool — and that needs a full
walk-forward backtest, which this experiment did not run. The gain measured here
is on 827 European ties; the risk is on 20,074 domestic ones. That is the next
experiment, and it has a clear hypothesis and a clear way to be wrong.

## Limitations

1. **827 ties.** A fortieth of the backtest. The interval nearly touches zero.
2. **The season record is 8 of 10 with p ≈ 0.055**, which is the honest summary:
   consistent direction, not a settled result.
3. **Elo-only is not the model.** Result 2 says Elo matches the full model *on
   European ties*, not in general; the same comparison domestically would be
   nothing like this.
4. **The base rate is estimated in-sample** on each population it scores, which
   flatters it — deliberately, so that beating it means something.
5. **Nothing here touches the domestic backtest**, so no claim about the live
   model's accuracy follows from any of it.

---

# Should Elo learn from the European results the model cannot predict?

## Hypothesis

Elo is the only feature that crosses a league boundary: its updates are
zero-sum, so without European ties the five leagues are five pools each anchored
at 1500. Production feeds it `european_matches.csv` — **829 ties where both
clubs are in the big five**. Another **3,178** sit on disk unused, involving 180
clubs dropped by `big_five_only` because they have no squad rating, no form and
no xG.

Elo needs none of those. It needs results, and `european_dropped.csv` has kept
`FTHG`/`FTAG` all along. Measured separately (previous section): feeding them in
improves an Elo-only predictor on the ties where the full model can also be
scored, **0.21760 to 0.21621, -0.00139 [-0.00274, -0.00008], better in 8 of 10
seasons**.

That is the upside. The risk is larger and entirely domestic: Elo is **one
pool**, so changing what it learns from changes the `elo` feature on all 20,074
walk-forward fixtures, not only the 827 European ones.

**So this was framed as a non-inferiority test, not a search for a gain**, with
the bar fixed in `pipelines/extended_elo_ab.py` before the run:

> ship if the upper CI bound on the domestic RPS delta is **< +0.0005** *and*
> the arm is neutral-or-better in **>= 6 of the 11 movable seasons**;
> inconclusive counts as no-ship.

+0.0005 is the measurement floor established elsewhere in this file — the
defending sweep spanned 0.00012 across nine arms and the squad-size sweep
0.00018, neither significant on the same fixtures.

## Arms

The dropped ties are mostly **not** Champions League, which shaped the design:

| | kept | dropped |
|---|---|---|
| UCL | 569 | 839 |
| UEL | 236 | **1,616** |
| UECL | 24 | 723 |

| arm | Elo learns from |
|---|---|
| **production** | domestic + kept (829) — exactly what `add_elo(extra=...)` receives today |
| **extended** | domestic + kept + all dropped (4,007) |
| **extended-no-uecl** | domestic + kept + dropped UCL/UEL (3,284) |

The third arm was declared in the source before the run, not sliced out
afterwards: the Conference League is the newest and weakest competition and the
likeliest source of noise.

## Results: domestic walk-forward, 20,074 fixtures, retrained per fold

| arm | European ties | RPS | delta | 95% CI | significant |
|-----|---------------|-----|-------|--------|-------------|
| production | 829 | 0.19925 | — | — | — |
| extended | 4,007 | 0.19934 | **+0.00010** | [-0.00009, +0.00028] | no |
| extended-no-uecl | 3,284 | 0.19930 | +0.00006 | [-0.00012, +0.00023] | no |

Both arms are **nominally worse** domestically. Neither difference is
significant, and both upper bounds sit inside the non-inferiority margin.

By movable season — 1516 excluded because that fold trains with the strength
features absent and no arm can move it:

| arm | neutral-or-better seasons | neutral-or-better leagues |
|---|---|---|
| extended | **5 of 11** | 2 of 5 |
| extended-no-uecl | 6 of 11 | 2 of 5 |

The adverse leagues are Ligue 1 (+0.00039) and Serie A (+0.00020) for the full
extension.

## Verdict: no-ship, both arms

**`extended` fails the bar outright** at 5 of 11 seasons.

**`extended-no-uecl` meets the bar — and still should not ship**, for a reason
the bar did not cover: **it is not the arm the European benefit was measured
on.** The -0.00139 was measured for the all-dropped extension. The no-UECL
variant's European upside is *unmeasured*. So the two arms each fail a different
necessary condition:

| arm | European upside | domestic bar |
|---|---|---|
| extended | measured, -0.00139 | **fails** |
| extended-no-uecl | **unmeasured** | meets |

Neither has both halves, so neither ships. That is a gap in how the criteria
were written, not a licence to pick the survivor after the fact: the honest
reading is that the experiment answered the question it asked and the question
was one condition short.

Independently of that technicality, the trade is poor on sample size. The
possible gain is on 827 European ties; the possible cost is on 20,074 domestic
ones, and the domestic direction is adverse in both arms and in three of five
leagues.

## What would change the answer

Score `extended-no-uecl` on the European ties the way the all-dropped arm was
scored. If it keeps most of the -0.00139 while holding 6 of 11 domestic seasons,
it would satisfy both conditions and the decision would be live again. That is a
~5 minute run and is the obvious follow-up; it is not done here because the
result above does not justify continuing on its own momentum.

## A production hazard this surfaced

`validate_european` caches its feature frame keyed on `strength_fingerprint` —
**squad strength only**. Elo is not in the key. So if the extended walk ever
ships, every cached European feature would be silently stale until something
unrelated changed the strength file. Shipping this would have to extend that
fingerprint, and that is now written down rather than waiting to be discovered.

## Limitations

1. **Non-inferiority, not equivalence.** "No detectable harm" at a margin of
   0.0005 is a statement about this harness's resolution, not about the change
   being free.
2. **The counting bug this run started with.** The first pass credited the
   unmovable 1516 fold as neutral-or-better, which turned 5 of 11 into 6 of 11
   and a failing arm into a passing one. Fixed, and pinned by
   `test_a_group_no_arm_can_move_is_not_counted_as_a_pass`.
3. **Same-day ordering.** `_walk` orders by date, not kickoff time, so a
   same-day European result can inform a same-day domestic match. True in
   production today; this change would widen the exposure. Not measured.
4. **The European side was not re-scored with the full model.**
   `validate_european` scores with the production model, so substituting
   arm-specific Elo at inference would be a train/serve mismatch, and retraining
   per arm for Europe costs ~60 minutes each. The Elo-only comparison from the
   previous section is cited instead, with its own limitations.
5. **Hyperparameters fixed to production**, as everywhere else here.

---

# Does picking fifteen players without a positional floor distort team strength?

## Hypothesis

`team_strength(method="best_n")` takes each club's top 15 by rating and nothing
else. There is no formation and no per-line minimum, so in principle a club's
fifteen could be attack-heavy and `strength_defence` computed from whoever
remains.

The squad-size sweep pointed here. Across 13-17 the three next-season
correlations disagreed in a specific way — attack peaked at 15 and fell away
either side, while defence improved monotonically and had not levelled off at
17. The natural reading was **dilution**: a larger N adds marginal attackers to
a line that has few real ones, while the back line keeps gaining useful players.

If that were right, a per-line floor should buy the defensive gain *without*
the attacking cost. **It is not right**, and the way it fails is more
informative than the hypothesis would have been.

## Arms

Three quotas, declared in `pipelines/positional_quota_ab.py` before the run:

| arm | floor | places left free |
|-----|-------|------------------|
| production | none | 15 |
| formation | 1 GK, 4 def, 3 mid, 3 att | 4 |
| balanced | 1 GK, 3 def, 3 mid, 2 att | 6 |
| full | 2 GK, 5 def, 5 mid, 3 att | 0 |

A quota is a **floor, never a cap**: each line takes its minimum of its own best
first, then the remaining places go to the best players left regardless of line.
A club whose six best players are defenders still fields them.

## How the arms are kept comparable

Selection happens *outside* `team_strength`, and the result is passed back as
`method="squad"`, which aggregates whatever it is given. Every arm therefore
runs production's exact line aggregation, weighting and `MIN_RATED_PLAYERS`
gate, and the only thing that varies is which fifteen players go in. Nothing in
`src/footballml/players/` was touched.

The baseline arm selects the top fifteen by rating, which must reproduce
`method="best_n"` exactly. **That equality is asserted at runtime** and held to
within 1e-9 across all 1,172 team-seasons; if it had not, no arm would have been
readable.

## The bar, fixed before the run

> ship if `def>GA` improves by **>= 0.010**, *and* neither `atk>GF` nor
> `ovr>pts` degrades by more than **0.005**, *and* the domestic RPS upper CI
> bound is **< +0.0005** with **>= 6 of 11** movable seasons neutral-or-better.

0.010 is the entire 13-to-17 range of `def>GA` from the squad sweep, so it asks
a quota to be worth as much as the whole squad-size axis.

## Results

| arm | atk>GF | def>GA | ovr>pts | RPS | delta | 95% CI | movable seasons |
|-----|--------|--------|---------|-----|-------|--------|-----------------|
| production | **0.74082** | -0.52319 | **0.75615** | 0.19912 | — | — | — |
| formation | 0.73435 | -0.52919 | 0.75617 | 0.19913 | +0.00001 | [-0.00012, +0.00014] | 6/11 |
| balanced | 0.73633 | -0.52524 | 0.75556 | 0.19915 | +0.00003 | [-0.00010, +0.00016] | 4/11 |
| full | 0.72657 | **-0.53261** | 0.75505 | 0.19913 | +0.00001 | [-0.00013, +0.00016] | 5/11 |

## Verdict: no-ship, all three

Every arm fails, and the pattern is the finding:

| arm | defence gain | attack cost | ratio |
|-----|--------------|-------------|-------|
| balanced | +0.0020 | -0.0045 | 1 : 2.3 |
| formation | +0.0060 | -0.0065 | 1 : 1.1 |
| full | +0.0094 | **-0.0142** | 1 : 1.5 |

**The quotas work, and the trade is bad.** Each one moves `def>GA` in the
predicted direction, so the dilution mechanism is real. None does it for free:
the attacking cost rises with the defensive gain, and `full` — which comes
closest to the defensive threshold at +0.0094 — pays about one and a half times
that in attack. `ovr>pts`, the summary that matters most for the published
rating, is flat to slightly declining throughout. RPS is unmoved and
non-significant in every arm.

## What this settles about squad size

Raising `best_n` and imposing a per-line floor are two different ways of giving
the back line more representation, and **both help defence and hurt attack at
comparable ratios**. The opposing trends in the squad-size sweep are therefore
not a dilution artefact that a floor can correct — they are a genuine trade-off
in how many players stand for each line, and `best_n=15` with no quota sits at a
reasonable compromise on it.

That closes the open question the squad-size sweep left behind.

## Why the mild quotas barely moved anything

Production's selection is already close to balanced: per club-season it averages
**5.31 defence, 4.86 attack, 3.14 midfield and 1.06 goalkeepers**. The starved
-line pathology is easy to construct — a club with twelve rated forwards
contributes twelve attackers, three defenders and *no goalkeeper*, which
`tests/test_positional_quota_ab.py` pins — but it is rare in real squads, so a
1-4-3-3 floor seldom binds and `balanced` is nearly a no-op.

## Limitations

1. **Three quotas, not a search.** They were chosen to span mild-to-total and
   declared in the source first. A finer grid would be fitting noise: the whole
   `ovr>pts` column spans 0.0011.
2. **RPS decides nothing here**, as in every strength-shaped experiment in this
   file: four arms spanning 0.00003, none significant.
3. **The correlations are not independent.** All three come from one strength
   frame against the same club-seasons, so "defence up, attack down" is two
   views of one selection rule rather than two results.
4. **Lines, not positions.** The quota operates on the four lines
   `LINE_BY_ROLE` defines, so it cannot express "at least two centre-backs" as
   distinct from "at least two full-backs".
5. **Hyperparameters fixed to production**, as everywhere else here.

---

# Does every league want the same Dixon-Coles rho?

## Hypothesis

`rho` is a single scalar fitted in `MatchPredictor.fit` and applied to all five
leagues. Profiling the Dixon-Coles likelihood per league on the committed
backtest put the Bundesliga at **-0.1297 [-0.1784, -0.0787]**, an interval that
**excludes the shipped -0.0566**, with rho also trending from -0.038 in the
lowest total-lambda quartile to -0.070 in the highest.

So one rho across five leagues was an undocumented assumption rather than a
measured choice. The question is whether conditioning it survives out of sample.

Pre-registered in `docs/PROTOCOLS.md` before the run.

## What was run

`pipelines/conditional_rho_ab.py`, **18,212 fixtures over 11 movable folds**.
The earliest backtest season is excluded as a scored fold: there is no earlier
out-of-sample data from which to fit a causal rho for it, so no arm can be read
there -- the same convention the extended-Elo experiment uses.

| arm | rho |
|---|---|
| production | one global rho |
| per-league | rho per league |
| shrunk | per-league rho, empirical-Bayes toward the pooled value |
| per-lambda | rho linear in predicted total goals |

**Every rho is fitted on strictly earlier folds**, routed through
`fit_rho_within_fold`, which raises on any index overlap and names the
offending rows. Verified two ways: the guard fires on a deliberately leaky
split (1,826 overlapping rows reported), and all 11 real folds are asserted
disjoint with the training maximum season strictly below the scored one.

The **production arm reproduces the shipped scalar exactly** -- -0.0566 on the
final fold, matching `METHODOLOGY.md` -- so the deltas are against the live
configuration rather than a re-implementation of it.

## Results

> **Every figure in this section is from the corrected run.** This experiment
> was executed twice: the first run carried a shrinkage bug described in full
> below, and **none of its numbers appear anywhere in this section or in any
> table above.** The only figures the invalid run produced that are quoted
> anywhere are the zeros that revealed the bug, and they appear solely inside
> the bug section, labelled as such.
>
> `per-league` and `per-lambda` do not route through the broken function and
> their figures are **identical across both runs**, which is itself the evidence
> that the fault was confined to one arm.

### Pooled, 18,212 fixtures

| arm | logLik/match | delta | 95% CI | RPS | dRPS | exact% |
|---|---|---|---|---|---|---|
| production | -2.910518 | -- | -- | 0.19838 | -- | 12.876 |
| per-league | -2.910381 | +0.000137 | [-0.000210, +0.000489] | 0.19839 | +0.000012 | 12.832 |
| **shrunk** | -2.910434 | **+0.000084** | [-0.000057, +0.000225] | 0.19838 | -0.000000 | 12.860 |
| per-lambda | -2.910681 | -0.000163 | [-0.000484, +0.000154] | 0.19838 | +0.000004 | 12.893 |

Every interval includes zero.

### Per league, which is where the hypothesis lived

*Corrected run.*

| league | n | per-league | shrunk | per-lambda |
|---|---|---|---|---|
| **D1** | 3,096 | **+0.001263** | +0.000397 | +0.000915 |
| E0 | 3,859 | -0.000016 | +0.000013 | -0.000631 |
| F1 | 3,531 | -0.000172 | -0.000029 | -0.000398 |
| I1 | 3,850 | -0.000122 | -0.000011 | -0.000190 |
| SP1 | 3,876 | -0.000070 | +0.000103 | -0.000317 |
| **better** | | **1 of 5** | 3 of 5 | 1 of 5 |

| arm | seasons better |
|---|---|
| per-league | 7 of 11 |
| shrunk | 6 of 11 |
| per-lambda | 4 of 11 |

### Exact score, against the pre-declared 0.25pp tolerance

| arm | decline (pp) | 95% paired CI | passes |
|---|---|---|---|
| per-league | +0.0439 | [-0.0933, +0.1757] | yes |
| shrunk | +0.0165 | [-0.0439, +0.0824] | yes |
| per-lambda | -0.0165 | [-0.1592, +0.1263] | yes |

### RPS, which was not assumed insensitive

| arm | dRPS | 95% CI |
|---|---|---|
| per-league | +0.000012 | [-0.000010, +0.000034] |
| shrunk | -0.000000 | [-0.000009, +0.000008] |
| per-lambda | +0.000004 | [-0.000014, +0.000021] |

Rho **does** move RPS -- the intervals are not degenerate -- but at roughly two
orders of magnitude below the 0.0005 floor.

## Verdict: no-ship, all three arms

The kill condition fired exactly as written: *per-league rho fitted on training
folds fails to beat the global rho out of sample -- the heterogeneity is
in-sample noise.*

The shape of the failure is the finding. The per-league fit **is** large and
stable: D1 takes -0.1281 against SP1's -0.0309 on the final fold, more than a
factor of four apart. Out of sample that buys **+0.001263 in the Bundesliga and
a small loss in every other league**, netting +0.000137 pooled with an interval
straddling zero. The one league whose heterogeneity motivated the experiment is
the one league that gains, and it does not clear its own interval.

`shrunk` is the best-behaved arm -- 6 of 11 seasons, 3 of 5 leagues, the
tightest interval -- and still fails both likelihood criteria. That is the
expected ordering and is what a correctly-specified shrinkage should produce.

## The invalid first run: the bug, and what it looked like

**The first execution reported `shrunk` as exactly 0.000000 against production
on all 18,212 fixtures and all five leagues** -- not approximately, identically.

The shrinkage factor was `1 - (k - 2) / (k * spread)` with **no sampling
variance in it**, implicitly setting sigma^2 = 1. Rho deviations are ~0.07, so
`spread` is ~0.001, `(k-2)/(k*spread)` is ~556, and the factor hit its floor of
zero on every fold. **The `shrunk` arm was production in disguise.**

It was caught because a delta of exactly zero across three metrics and five
leagues is not a result, it is an identity -- the same tell as the RPS bug
earlier in this file, where a score that did not change under a shuffled outcome
was not measuring the outcome.

Replaced with empirical-Bayes shrinkage taking each league's sampling variance
from the curvature of its own likelihood, `tau^2` by method of moments. The
variances are now a **required argument**: omitting them applies no shrinkage at
all rather than shrinking by an assumed one.

**The whole experiment was then re-executed end to end**, and every number in
the Results section above comes from that second run. `per-league` and
`per-lambda` do not route through `shrink`: their log-likelihoods, intervals,
season counts, league counts, RPS and exact-score figures are **byte-identical
between the two runs**, which confirms the fault was confined to the one arm
rather than to the harness. The invalid run's `shrunk` column -- +0.000000
everywhere, 0 of 11 seasons, 0 of 5 leagues -- is superseded and is recorded
here only as the evidence that found the bug.

Pinned by `test_shrinkage_is_partial_not_total` and
`test_omitting_the_variances_applies_no_shrinkage`.

## Limitations

1. **Rho is fitted on earlier folds' out-of-sample predictions, not on each
   fold's own training set.** Production fits rho in-sample inside
   `MatchPredictor.fit`. Refitting the GBMs per arm would cost hours for a
   parameter that moves four cells; the production arm reproducing -0.0566
   exactly is the evidence that this substitution is faithful, but it is a
   substitution.
2. **Eleven folds, not twenty thousand independent matches.** Matches inside a
   season share a model fit, so the paired bootstrap's effective sample is
   nearer 11 than 18,212 and every interval here is narrower than the
   experiment earns. The per-season and per-league counts are reported for that
   reason.
3. **`per-lambda` is linear in total lambda**, which the quartile profile
   (-0.038 to -0.070) suggested but did not establish. A non-linear form was
   not tried, and trying one now would be fitting the answer.
4. **The 2627 fold is 275 fixtures**, a part-season, and contributes a full
   season-level vote in the counts above.
5. **Hyperparameters and all production configuration fixed**, as everywhere
   else in this file.

---

# Does a defender's rating travel with him?

## Hypothesis

A centre back's rating correlates **+0.67** with his own club's defensive
record, and `config/player_rating.yaml` gives **CB `team_defence: 0.30`**
against **FB `0.0`** -- so 30% of a centre back's composite *is* his club's
expected goals against, goals against and clean-sheet rate.

If the number is about the player it should predict his next EA assessment
equally well whether or not he changes club. If it is about the side he just
left, it should attenuate on transfer.

Pre-registered in [`docs/PROTOCOLS.md`](docs/PROTOCOLS.md) before execution,
criteria declared as constants in `pipelines/rating_travel_ab.py`.

## Sample

Requiring a *rated* season at `t+1` would condition on the player clearing the
450-minute gate at his new club -- post-transfer information, selecting for
successful transfers. EA's exports are the whole worldwide database, so the
outcome is recovered without that condition.

| | n | share |
|---|---|---|
| eligible player-seasons | 20,474 | |
| tier 1 -- production matcher placed him at `t+1` | 14,133 | 69.0% |
| tier 2 -- raw edition, normalised name + age +/-1.5, unique | 4,851 | 23.7% |
| **recovered** | **18,984** | **92.7%** |
| unrecovered | 1,490 | 7.3% |

| role | n | movers | stayers | players |
|---|---|---|---|---|
| CB | 3,726 | 1,347 | 2,379 | 1,137 |
| FB | 3,182 | 1,144 | 2,038 | 1,033 |

Predictor `performance_rating` (not `rating`, which is half `fifa_overall` and
would have EA predicting itself); outcome the within-edition standardised move;
`z(fifa_overall_t)` plus age, age^2, minutes and `measured_share` as controls,
with season and origin-league fixed effects; bootstrap clustered on **player**.

## Results

**The power gate passes.** Stayer slopes are clearly non-zero and no bootstrap
replicate flips their sign, so the ratio is interpretable.

| role | stayer | mover | delta | ratio | 90% Fieller |
|---|---|---|---|---|---|
| CB | **+0.1404** [+0.1277, +0.1531] | +0.1385 [+0.1218, +0.1556] | -0.0019 [-0.0197, +0.0160] | 0.986 | [0.883, 1.096] |
| FB | **+0.0940** [+0.0810, +0.1067] | +0.0848 [+0.0661, +0.1027] | -0.0092 [-0.0301, +0.0116] | 0.903 | [0.731, 1.095] |

**No contamination.** Both delta intervals include zero; neither role meets the
declared contamination condition.

### Equivalence, at all three declared bound pairs

| role | [0.85, 1.18] | [0.80, 1.25] | [0.90, 1.11] |
|---|---|---|---|
| CB | **equivalent** | equivalent | inconclusive |
| FB | inconclusive | inconclusive | inconclusive |

### The rank specification disagrees in sign

| role | z-score delta | rank delta |
|---|---|---|
| CB | **-0.0019** | **+0.0037** [-0.0003, +0.0079] |
| FB | **-0.0092** | **+0.0014** [-0.0036, +0.0061] |

Both intervals include zero, but the point estimates point opposite ways.

### Robustness

| arm | CB delta | FB delta |
|---|---|---|
| headline | -0.0019 | -0.0092 |
| age cap, 30 and under | -0.0051 | -0.0092 |
| excluding `fifa_overall_t >= 88` | +0.0011 | -0.0092 |

## Verdict: inconclusive

Two independent pre-declared triggers fire.

1. **Scale dependence.** The protocol says: *"If the z-score and rank
   specifications disagree in sign, the result is reported as scale-dependent
   and inconclusive."* They disagree, for both roles.
2. **Threshold dependence.** CB is equivalent at the declared and loose bounds
   and not at the strict one. The protocol says a verdict that flips across the
   bounds *"depends on the threshold rather than on the data"* and is reported
   as inconclusive.

**This is not a null dressed as caution.** What can be said positively: no
contamination was detected on any specification, and CB's attenuation is bounded
within about 13% at 90% confidence. What cannot be said is that the rating is
*demonstrably* unattenuated, because two scales of the same outcome disagree on
the sign of an effect they both call indistinguishable from zero.

## Missingness: the treatment is missing too

An unrecovered player has **no `t+1` record at all**, so both the outcome and
mover status are unobserved for all 1,490. The unrecovered are older (std. diff
+0.57), played less (-0.58) and were rated lower (-0.37); recovery is balanced
across the two roles (CB 93.0%, FB 93.3%), which is what protects the contrast.

**IPW does not solve this, and is not presented as solving it.** It identifies
the estimand only under recovery independent of treatment *and* outcome given
the pre-transfer covariates, and mover status is unobservable exactly when
recovery fails. It moves the two roles in opposite directions:

| role | unweighted delta | IPW delta |
|---|---|---|
| CB | -0.0019 | -0.0032 [-0.0219, +0.0150] |
| FB | -0.0092 | -0.0114 [-0.0320, +0.0091] |

### Pattern-mixture grid, and the tipping point

`pi` is the assumed mover share among the unrecovered; the observed share among
the recovered is ~0.34. Cells are the travel ratio.

| pi | CB, MAR | CB, decline | CB, adverse | FB, MAR | FB, decline | FB, adverse |
|---|---|---|---|---|---|---|
| 0.00 | 1.039 | 0.960 | 1.039 | 0.937 | 0.882 | 0.937 |
| **0.33** | 0.944 | 0.943 | 1.075 | 0.909 | 0.956 | 0.960 |
| 0.50 | 0.970 | 0.966 | 1.026 | 0.892 | 0.948 | 0.982 |
| 0.67 | 0.917 | 0.982 | 1.048 | 0.902 | 0.965 | 1.003 |
| 1.00 | 0.900 | 1.017 | 1.017 | **0.849** | 0.993 | 0.993 |

**There is no tipping point inside the grid for CB.** Its ratio stays above the
0.85 bound at **every** assumed mover share and every imputation, including the
extreme anchor where *every* unrecovered player is assumed to have moved
(0.900 under MAR, 1.017 under the decline imputation). FB ranges 0.849 to 1.003
and touches the bound only in that same extreme cell; it is inconclusive
throughout on its interval regardless.

**Robust across scenarios:** no contamination detected, for either role, and
CB's equivalence verdict survives the entire grid.
**Driven by assumptions:** nothing in the headline.

## The finding that was not the hypothesis

The decomposition says the club content is **overwhelmingly present** and
**does not break on transfer**.

| | projection R^2 | stayer slope, raw | stayer slope, residualised |
|---|---|---|---|
| CB | **0.526** [0.434, 0.652] | +0.1404 | **+0.0347** |
| FB | 0.095 [0.045, 0.137] | +0.0940 | +0.0568 |

The three club aggregates explain **52.6% of a centre back's performance
rating** against **9.5%** of a full back's -- the asymmetry `team_defence: 0.30`
against `0.0` predicts, and larger than expected. Removing them costs CB **75%**
of its power to predict EA's next move, against 40% for FB.

And yet:

| role | delta | delta residualised | difference |
|---|---|---|---|
| CB | -0.0019 | +0.0130 [-0.0068, +0.0325] | -0.0150 |
| FB | -0.0092 | -0.0068 [-0.0280, +0.0142] | -0.0024 |

**The predicted pattern does not appear.** `delta_res` was supposed to shrink
toward zero for CB and move little for FB; instead CB's is already ~0 and the
residualised version is if anything positive.

So a centre back's rating is **half his club's defensive record, and travels
anyway**. The most economical reading is that club defensive quality is a
*legitimate* predictor of how a defender will next be assessed -- not a
contaminant that evaporates when he leaves. This is mechanism-consistent
evidence against the hypothesis, not proof: the residual is orthogonal to three
club numbers in one season, not to "the player".

### CB versus FB

`delta_CB - delta_FB = +0.0040 [-0.0230, +0.0317]` -- no difference detected.
As pre-declared this was corroboration rather than identification in any case:
the roles also differ 0.32 to 0.07 on creation weight, in the same direction.

## The EA-free outcome agrees, and is the strongest single result

Does a better-rated defender arriving predict his new club conceding fewer
goals? Difference-in-differences on single-arrival club-seasons, league-season
fixed effects, controlling previous goals conceded.

| role | minutes floor | n | d(GA/match) per sd of arrival rating | 95% CI |
|---|---|---|---|---|
| CB | 900 | 306 | -0.0670 | [-0.1033, -0.0333] |
| **CB** | **1,500** | **259** | **-0.0827** | **[-0.1218, -0.0464]** |
| CB | 2,000 | 196 | -0.0735 | [-0.1167, -0.0336] |
| FB | 900 | 257 | -0.0522 | [-0.0973, -0.0113] |
| FB | 1,500 | 196 | -0.0437 | [-0.0958, -0.0009] |
| FB | 2,000 | 127 | -0.0461 | [-0.1347, +0.0182] |

A centre back one standard deviation better predicts about **0.08 fewer goals
conceded per match** at his new club -- roughly three goals over a season --
significant at all three thresholds, and containing no EA data at all.

**Corroborating only, as declared.** It conditions on post-transfer minutes, so
it estimates a conditional-on-playing effect; it attributes a team outcome to
one arrival; and it cannot control managerial change, sub-threshold signings or
departures.

## The invalid first run: a filter that destroyed a fold

**This experiment was executed twice.** Every figure above is from the second
run. The first was invalidated by a sample-construction bug found during a
consistency review of the documentation, not by any test.

`build_sample` excludes 2025/26 as a **predictor** season, because its own `t+1`
edition is still being populated. The tier-1 lookup -- "did the production
matcher already place this player in edition `t+1`?" -- was built from that same
filtered frame. So 2025/26 rows were absent from the lookup, and the
**2024/25 -> 2025/26 pairs lost tier 1 entirely**.

A season can be ineligible to be predicted *from* while remaining perfectly good
to be predicted *to*. Conflating the two cost a fold:

| predictor season | recovered, first run | recovered, corrected |
|---|---|---|
| 1415-2122 | 93.6-96.8% | unchanged |
| 2223 | 78.8% | 78.8% |
| 2324 | 94.2% | 94.2% |
| **2425** | **36.2%** | **79.6%** |
| **all** | **88.9%** | **92.7%** |

The damage was not only in volume. What survived in that fold was whatever the
raw name-and-age match happened to find, which favours distinctively-spelled
names -- a heavily selected third of a season entering a model with season fixed
effects that absorb a level shift but not a composition shift.

**No conclusion changed, and two moved in the same direction.** CB's delta went
-0.0037 to -0.0019 and FB's -0.0119 to -0.0092, both closer to zero; the
equivalence verdicts, the scale disagreement and the decomposition were
unaffected. The pattern-mixture grid became **more** robust: CB previously
crossed the 0.85 bound in one extreme cell and now clears every cell.

Found by reading the documents against each other. `docs/PROTOCOLS.md` recorded
92.7% recovery from the pre-run feasibility audit and the write-up said 88.9%;
the protocol was right and the executed code was wrong. Pinned now by
`test_a_season_ineligible_as_predictor_still_serves_as_an_outcome`, which
asserts both halves -- that the restricted lookup reproduces the failure, and
that the unrestricted one fixes it.

**The 2223 fold is a separate matter and is not a bug.** Its 78.8% is genuine
coverage: of the 660 players needing a raw-edition lookup, 339 simply do not
appear in EA's 2023/24 export under any spelling. That edition carries 15,845
rows against 18,533 the year before. It is reported rather than repaired.


## Decision

**Nothing ships. No production weight is changed.** The contamination hypothesis
is not supported, the equivalence claim is scale- and threshold-dependent, and
the corroborating evidence points away from contamination. There was no
candidate reweighting to put through the `def_vs_ga` / `ovr_vs_pts` / RPS
guards, so they were not run.

## Limitations

1. **Not point-identified.** Both treatment and outcome are missing for 7.3% of
   cases, and the recovery model cannot condition on mover status. The grid
   bounds the sensitivity; it does not remove the assumption.
2. **Movers are not randomly assigned.** Clubs buy on information we do not
   have, and matching on age, rating and minutes cannot remove that.
3. **EA is an external proxy, not ground truth** -- lagged, noisy, and partly
   driven by club prestige, which is the contamination being tested.
4. **Low power by construction.** The effect hunted is a difference between two
   small numbers.
5. **The residual is not "the player"** -- club and player quality are genuinely
   correlated, so the projection removes real signal alongside any
   contamination.
6. **The EA-free outcome conditions on post-treatment minutes.**
7. **Recovery is uneven across folds** -- 93-97% in eight seasons, 78.8% in
   2223 and 79.6% in 2425, driven by how completely EA's 2324 and 2526 exports
   cover our players. Season fixed effects absorb a level shift, not a
   composition one.
8. **Production weights, hyperparameters and all configuration fixed.**

---

# Why the squad-size sweep did not replicate

A diagnostic, not an experiment. No production code, configuration or artifact
was changed; nothing was re-run until the cause was found.

## The claim under investigation

The sweep's re-run produced a different ordering, and the first write-up
attributed the drift to "between-process variation", naming float reduction
order under the booster's threading as the likely candidate. **That attribution
was wrong**, and the diagnostic below is what it takes to say so.

## Stage-by-stage bisection

The pipeline was hashed at every stage and run in two separate processes on the
same pinned inputs.

| stage | content |
|---|---|
| 1 | `fetch_player_seasons` |
| 2 | `rate_players` |
| 3 | `team_strength(best_n=15)` |
| 4 | `load_team_match_history` |
| 5 | `build_match_features` |
| 6 | one isolated `MatchPredictor` fit, goal rates and `rho_` |
| 7 | the full 20,074-fixture walk-forward |

**Every stage was bit-identical across processes**, through the goal rates
(`sum=2707.067700576960`), `rho_` (`-0.057776969593556`), the scoreline
probabilities and RPS to nine decimals (`0.199159864`).

> **Confirmed: given fixed inputs, the pipeline is deterministic end to end,
> including the two gradient-boosted fits per fold.** Seeds, thread counts and
> numerical reductions are exonerated. The floating-point attribution in the
> previous write-up is withdrawn -- it was a hypothesis stated as a cause.

## Where the runs actually diverge: stage 1

Running the same hash script again twenty-five minutes later:

| | first | later |
|---|---|---|
| player-seasons | 34,769 | **34,773** |
| of which 2026/27 | 2,195 | **2,199** |
| team-seasons | 1,172 | **1,173** |
| `atk>GF` at `best_n=15` | 0.73817 | **0.73947** |

`fetch_player_seasons` caches **finished seasons only** -- `data/cache/players`
holds 1415 through 2526 and nothing for 2627. The season in progress is fetched
live from Understat on every run, and Understat rewrote its 2026 league files
at 20:03 while this diagnostic was running.

> **Confirmed: the experiment's inputs are not pinned. The harness is
> reproducible; its inputs are not.**

## The part that makes it worth fixing

The in-progress season should be inert here. It supplies **3 of 1,173**
team-seasons, and `_season_outcomes` excludes it outright -- its clubs have a
median of 6 matches played against a 20-match floor, so **0** of them get an
outcome row. Dropping its strength rows from the correlation changes the result
by **0.00000**, which was verified directly.

It is not inert. Rating the frame with it, against rating only finished seasons:

| | `atk>GF` | `def>GA` | `ovr>pts` |
|---|---|---|---|
| with the in-progress season | 0.73947 | -0.52705 | 0.75556 |
| without it | 0.73844 | -0.52394 | 0.75501 |
| **difference** | **+0.00103** | **-0.00311** | **+0.00054** |

**0.0031 is the same order as the gaps the sweep was trying to resolve between
adjacent squad sizes.** That is why the ordering moved while the decision did
not.

### The propagation path, found 2026-10-19 evening

This was left open. Comparing the two rated frames row by row, **`rating`,
`performance_rating`, `fifa_overall` and `measured_share` are identical for
every one of the 32,574 finished-season players**, and EA match coverage is
identical to four decimals (91.3459%). Yet the selected squads differed, and the
first write-up recorded the path as unidentified rather than guessing at it.

It is the **tie-break**, and no column at all.

`rating` is an integer on the 0-99 scale -- **47 distinct values across 34,778
player-seasons** -- so the cut at `best_n` almost always falls inside a tie.
Nimes 2018/19 has 18 rated players and two tied on 53 at the fifteenth place, a
midfielder with 1,767 minutes and a winger with 2,134. `team_strength` ranked
them with `sort_values("rating", ascending=False)`, whose **default quicksort is
not stable**, so which of the two made the squad was decided by the input
array's layout. Adding the in-progress season's rows changes that layout, the
partitioning differs, and settled squads are re-selected. `_weighted_mean`
weights by minutes, so swapping two equally-rated players with very different
minutes moves the line.

Measured on the saved ratings, dropping in-progress rows from the frame:

| rows dropped | finished team-seasons moved | largest line change |
|---|---|---|
| 1 | 0 of 1,174 | 0 |
| **4** | **260 of 1,173** | **5.57** |
| 20 | 253 of 1,173 | 6.18 |
| 100 | 268 of 1,171 | 4.68 |

Four rows is precisely the growth observed above (34,769 -> 34,773). The
`strength_overall` change reaches 1.26 points for a single club; the correlation
drift of 0.0031 is what survives averaging over 1,170 team-seasons.

> **Confirmed: the path is the unstable sort at the `best_n` cut, not a leaking
> column. This is the production path** -- `build_players --team-method` defaults
> to `best_n` -- **not only the research harness.**

**Fixed** by ranking on a total order, `rating` then `minutes` then `Player`,
with `kind="stable"`. Minutes second is `select_eleven`'s existing rule rather
than an arbitrary tiebreak. Finished-season strength is then bit-identical under
dropping 1, 4, 20, 100 or 500 in-progress rows, and under a full shuffle of the
input rows. It moves 291 of 1,174 team-seasons against the values production
holds today, mean 0.099 and max 6.36 -- but those values were whichever side of
a coin toss quicksort landed on, so this replaces an arbitrary choice with a
justified one rather than a correct one with a different one.

### What this does *not* establish

The three long weeklies (190, 71 and 229 minutes) are **not** attributed to it.
The European feature cache is keyed on a hash of completed-season
`team_strength.csv`, so this mechanism does move that key -- but 12 October's
full 438-matchday rebuild is independently explained by two EA name-matching
commits (`237c749`, `feeac40`) landing between the 5 October weekly, which
scored in **40 seconds** on a warm cache, and the 12 October one. That is a
legitimate ratings change and exactly what the fingerprint exists to catch. How
often the tie-break alone would have invalidated it was not observed, only shown
to be possible.

## Run-to-run variance, quantified

| condition | runs | result |
|---|---|---|
| same process, two arms (`baseline` vs `control-15`) | every sweep | bit-identical |
| separate processes, same input vintage | 2 | bit-identical through RPS, 9 d.p. |
| separate processes, same vintage, correlations only | 3 | identical to 5 d.p. |
| separate processes, **vintage changed underneath** | 2 | `atk` moved 0.00130 |
| separate processes, **pinned** | 3 | identical, input hash `b0143f0d45ca` |

**Within a vintage the variance is exactly zero.** All of the observed drift is
between vintages.

## The fix

`pipelines/vintage.py` -- research-harness only, 4 functions, no import from
`src/footballml` (asserted by a test).

- `pin_finished_seasons` drops the season in progress, so a run depends only on
  files that are not moving. It is a no-op out of season and idempotent.
- `fingerprint` and `describe_inputs` print each input frame's row count and
  content hash beside the results, so the next discrepancy is a one-line diff
  rather than an evening of bisection.

Verified: three further processes, pinned, produce an identical input hash
(`b0143f0d45ca`), identical strength hashes per arm and identical correlations
to five decimals.

Pinning costs the experiment nothing it was measuring -- the dropped season
feeds no outcome pair -- and it removes the only input that moves.

## Recommendations

1. **Harnesses print their input fingerprint**, and a published table carries
   it. Two tables that disagree should be diagnosable from their headers.
2. **Pin the in-progress season out of any experiment whose outputs are
   correlations over finished seasons.** It cannot contribute and demonstrably
   perturbs.
3. **Differences below ~0.003 on these correlations are not findings** unless
   both runs are pinned to the same vintage. The existing RPS floor of 0.0005
   has no counterpart on the correlation side, and this is the first measurement
   of what that floor should be.
4. **Treat an unreplicated ordering as noise.** The squad-size decision ("nothing
   beats 15") replicated across every vintage tested; only the ordering moved.

---

# How likely was that result, given the chances the match produced?

A display feature, measured before it was published rather than after. It is
not a model change: nothing here touches a feature, a weight or an artifact,
and the only decision riding on it is whether a block goes on a match card.

**Not pre-registered, and it could not honestly have been.** `docs/PROTOCOLS.md`
is for experiments *"specified but not yet run"* whose criteria are *"fixed
before any result exists"*. These numbers were produced while deciding whether
the feature was worth building at all. The bar was the defending sweep's rather
than a sweep's — *"published ratings are defensible, not about prediction"* —
and there was no ship/no-ship RPS gate to move.

## The question

The site shows what the model said before kick-off. It says nothing about
whether the result matched the game. Given the chances both sides actually
created, how likely was the result that happened?

Same-match xG into the existing Dixon-Coles matrix, outcome probabilities out.
It is a **retrodiction**: it reads the match's own xG and so could never have
been computed beforehand.

## What was run

21,933 matches, 2014-08-08 to 2026-10-19, all five leagues, home perspective.
7,306 further matches are excluded because Understat's shot data starts in
2014/15. `rho` is the serving model's, −0.056735.

## Results

| | RPS | points at the result |
|---|---|---|
| retrodiction, xG | **0.1641** | **60.3%** |
| retrodiction, npxG | 0.1704 | 58.9% |
| the model, before kick-off | 0.1992 | 53.0% |
| base rate | 0.2297 | 44.2% |

**Penalties stay in.** The xG/npxG gap of 0.0063 is **12.6× the 0.0005
measurement floor**, so this is measured rather than editorial — and a penalty
is the clearest chance in football, so excluding it would make a 1-0 penalty
win read as a near-total fluke.

### Calibration, pooled

| band | n | said | happened | gap |
|---|---|---|---|---|
| 0.0–0.1 | 8,230 | 0.055 | 0.045 | −0.010 |
| 0.1–0.2 | 12,469 | 0.154 | 0.148 | −0.006 |
| 0.2–0.3 | 15,503 | 0.248 | 0.252 | +0.005 |
| 0.3–0.4 | 9,279 | 0.345 | 0.334 | −0.011 |
| 0.4–0.5 | 5,917 | 0.447 | 0.449 | +0.001 |
| 0.5–0.6 | 4,612 | 0.548 | 0.546 | −0.002 |
| 0.6–0.7 | 3,668 | 0.648 | 0.659 | +0.011 |
| 0.7–0.8 | 3,060 | 0.748 | 0.772 | +0.024 |
| 0.8–0.9 | 2,099 | 0.846 | 0.874 | +0.029 |
| 0.9–1.0 | 962 | 0.936 | 0.951 | +0.015 |

### Calibration conditional on the half-time state — the finding that matters

The pooled table above is **misleading on its own**, and reading only it was
the first mistake made here. Half-time scores joined from `data/raw/*.csv`
(21,930 of 21,933 matched), 0.1–0.2 band — the band where the feature's claim
lives:

| subset | n | said | happened | gap |
|---|---|---|---|---|
| all | 21,930 | 0.154 | 0.148 | −0.006 |
| level at half time | 8,963 | 0.154 | 0.174 | **+0.019** |
| a lead at half time | 12,967 | 0.154 | 0.132 | **−0.022** |
| 2+ lead at half time | 3,677 | 0.152 | **0.066** | **−0.087** |

The pooled figure is good because the two halves cancel. In a match already two
goals apart at half time the retrodiction calls a result ~15% likely that
happens ~6.6% of the time — it **overstates how fluky those results were**, by
four to nine points. That is state dependence with a sign and a magnitude: a
side two goals up stops needing chances, so its xG understates it.

**What this does and does not support.** The half-time score is itself partly a
function of the result, so part of the degradation is mechanical conditioning
rather than bias. The load-bearing finding is the **monotone ordering and the
sign flip**, not the absolute gaps.

**Two measurements were run and discarded**: calibration split by final margin
and by total goals. Both condition directly on the outcome, which makes the
gaps (up to 0.35) meaningless. They are recorded here because they were run,
not because they show anything.

The clean in-match state change does not break it. Red card: n=3,827, RPS
0.1647, max calibration gap 0.046. No red card: n=18,106, RPS 0.1640, max gap
0.030.

### Does the model's rho belong here?

It was fitted against the model's pre-match rates, not against same-match xG,
and `# Does every league want the same Dixon-Coles rho?` above already shows
rho trends with scoring level. Measured max |change| in the probability of the
observed result, across 21,933 matches:

| rho | max change | mean |
|---|---|---|
| 0 | 0.0154 | 0.0062 |
| −0.10 | 0.0117 | 0.0047 |
| −0.0779 (MLE refit on same-match xG) | 0.0057 | 0.0023 |

The whole objection is worth at most 1.5 points anywhere in the plausible
range. The serving model's rho is used; the refit is reported as a sensitivity
and deliberately not adopted, since fitting it on the scorelines being judged
would make the published number in-sample.

## What the page shows, and what it does not

Published: the three probabilities, the chances that produced them, and the
probability of the result that happened — floored at `<1%`, because three
matches of 21,933 fall below that and the lowest calibration band is 0–0.1, so
there is no measurement behind a smaller number.

**Not published: the RPS ladder.** 0.1641 against the model's 0.1992 on a match
card reads as "the xG model is better, so why is it not the model?" — which
implies a factor the prediction does not use, the same reason head-to-head
records are not shown.

One match in 21,933 is gated out entirely: Bastia 0-3 Lyon, 2017-04-16,
abandoned after crowd trouble and awarded, both sides on 0.00 xG. The gate is a
floor on combined xG at 0.1; the 0.1% quantile of that quantity is 0.431, so it
catches the degenerate case and nothing genuine.

## Limitations

- xG is a model, not ground truth.
- Penalties are included and are Bernoulli, not Poisson, so their variance is
  misspecified.
- An own goal carries ~0 xG, so an own-goal match reads as flukier than it was.
- State dependence, quantified above.
- The xG feed lags the results feed by a day or two, so the newest matches on
  the page carry no retrodiction at all. The card says so rather than leaving a
  gap.

# Does the published team rating need EA's squad list?

## Why, and the premise that turned out to be false

The worry, as it was put: *"imagine saying that Barcelona still have Messi when
in reality he moved to PSG, or Real Madrid without Cristiano Ronaldo."* The
published team rating is a squad rating, the squad changes every summer, and
nothing on the page said which summer it described.

**It describes the right one.** `team_strength.csv` is built from the players
who turned out for that club *in that season*, and Understat files a player
under the club he actually played for, so the roster behind a published rating
is already correct:

| club-season | top of the rated squad |
|---|---|
| Barcelona 2021/22 | Jordi Alba 91, Pique 81, ter Stegen 81, **Aubameyang 81** |
| Paris Saint-Germain 2021/22 | Mbappe 92, **Messi 90**, Neymar 90 |
| Real Madrid 2024/25 | **Mbappe 93**, Modric 87, Vinicius 87 |

Messi is absent from Barcelona 2021/22 and present at PSG. Ronaldo sits under
Manchester United in 2021/22. And Barcelona 2021/22 carries Aubameyang, who
signed in *January* -- so the published rating is more current than any
September roster could be.

What is stale is the **model feature**, which joins season `S`'s rating onto
season `S+1`'s matches. That is not a defect: `tests/test_strength_leakage.py::
test_match_never_sees_its_own_season` requires it, and it is why a promoted
club's strength feature is `NaN`.

So the question this section actually answers is the one left standing: an EA
edition is a per-season roster we are not using -- what would it buy?

## What was built

`footballml.players.ea_squads` resolves each club-season to its EA club label
from the players we have already matched one at a time, because EA renames
clubs between editions (`Paris SG` to `Paris Saint-Germain` and back) and
`config/team_aliases.yaml` carries errors that would hand us the wrong squad
(`Falkirk -> Swansea`; `FC Barcelona B -> Barcelona`). Three rules, each from a
failure measured without it:

- **History first.** A plurality vote alone resolved PSG 26/27 to
  `Stade Rennais FC` 7 against `Paris SG` 6, wrecking both squads.
- **A vote needs three players.** Spezia 2020/21 has 22 rated players scattered
  one vote each *because Spezia is not in the 2021 edition at all*, and the
  naive rule rated its squad as Milan's.
- **A label belongs to one club.** The history rule's own fallback reintroduced
  that collision from the other side.

Audit over 1,266 big-five club-seasons: **1,264 resolved** (928 by history, 336
by vote), **0** labels claimed by two clubs, **0** reserve sides resolved, squad
sizes median 30 (IQR 27-33). The two failures are Roma and Spezia 2020/21, both
genuinely absent from that export. Six club-seasons are inflated by bare-name
collisions between real clubs (`Everton` 2022/23 holds 57 players, Everton FC
plus Everton de Vina del Mar); they are left alone because the contamination
does not reach the selection -- the best-fifteen cut-off sits at 75-81 overall
while the Chilean squad tops out at 73.

`footballml.players.squad_rating` then rates that roster: a prior rated season
where one exists, otherwise EA's `overall` read off the published
`fifa_on_our_scale` curve for that `(role, season)`; weighted by the player's
*previous* season minutes; aggregated by `team_strength`'s own `best_n`
selection and `OVERALL_LINES` weighting, so the two columns differ by their
roster and by nothing else.

## Results

Next-season validity, on the 980 club-seasons every arm covers. Two factors,
crossed: whose roster, and how fresh the player ratings are.

| arm | roster | player ratings | atk>GF | def>GA | ovr>pts |
|---|---|---|---|---|---|
| **A** (shipped) | ours -- who turned out | same season | **0.7440** | **-0.5417** | **0.7726** |
| C | EA's September squad | same season | 0.7371 | -0.5263 | 0.7627 |
| B (published as `PRE`) | EA's September squad | season before | 0.6971 | -0.4752 | 0.7211 |
| F | ours -- who turned out | season before | 0.6926 | -0.4649 | 0.7128 |

Read down the pairs and the decomposition is unambiguous:

- **Swapping the roster costs almost nothing.** A to C is -0.007 / -0.015 / -0.010.
- **Swapping to last season's ratings costs everything.** A to F is -0.051 /
  -0.077 / -0.060, twenty times the measurement floor of 0.003.
- EA's squad list is if anything the *better* roster once both arms are stale:
  B beats F on all three.

So the pre-season rating is weaker for the reason a forecast is always weaker
than a measurement, and **not** because EA's squad list is wrong. Where both
exist the two agree closely: correlation 0.947, mean gap -0.14 points, quartiles
-1.3 to +1.1.

### What it buys: the season in progress

| season | pre-season rating | measured rating |
|---|---|---|
| 2024/25 | 96 clubs | 96 clubs |
| 2025/26 | 96 clubs | 96 clubs |
| **2026/27** | **96 clubs** | **18 clubs** |

A club needs eleven players past the 450-minute gate before `team_strength`
will rate it (`MIN_RATED_PLAYERS`), which is most of the way into a season.
Eight weeks in, the measured rating covers 18 of 96 clubs; the pre-season one
covers all 96 from matchweek one. That, not transfer correctness, is what this
work is for.

## Decision: published as a second column, never as a replacement

- It goes on the Team Strength page as `PRE`, beside `OVR`, with the page
  stating that it is a September snapshot, that it misses January transfers,
  and what it scores on the three correlations.
- A row shows one rating or the other, never a mix of their lines: the two are
  built from different squads, so a defence from one beside an attack from the
  other would describe a team that never existed.
- It orders the table **only** when the measured rating covers less than
  `SEASON_COVERAGE` (75%) of the season's clubs, and the page says so when it
  does. A table ordered by a projection and presented as a measurement is the
  one failure here a reader could not detect.
- **No model feature.** Removing squad strength from the model entirely costs
  +0.00015 RPS [-0.00001, +0.00032] over 20,013 matches, which does not clear
  zero, so there is no prediction to be gained. The hard-gate conditions were
  checked and hold: `team_strength.csv` byte-identical
  (`8f70cab7a30b8a68399ea2f20e25c980`), the feature table byte-identical at
  29,324 x 243, and walk-forward RPS unchanged.

## Prior art, finally recorded

`docs/ARCHITECTURE.md` lists *"dropping transferred players from squad
strength"* among the measured-and-rejected changes and promises each rejection
is recorded beside the thing it concerns. **It was not** -- not in
`team_strength.py`, not here, not in git history. The numbers, so nobody re-runs
it:

| variant | atk>GF | def>GA | ovr>pts |
|---|---|---|---|
| all rated players (shipped) | 0.6593 | -0.4390 | 0.6743 |
| leavers dropped | 0.6539 | -0.4398 | 0.6634 |

It failed because dropping leavers only removes information: the fifteen
carried forward average **71.56** and the subset who actually stay average
**71.80**, a difference of -0.24, so leavers are not systematically worse and
removing them is pure variance. The arrivals were the untested half -- **2.9**
traceable arrivals into a top fifteen per team-season, rated **70.11** at their
old club against **71.62** for the squad they join, mean -1.51 but standard
deviation 4.25 and range -20 to +10.7. Arm C above is that half tested: the
arrivals are worth -0.010 on `ovr>pts`, not the gain the spread suggested.

## Limitations

- **A September snapshot.** Every January transfer is invisible to the `PRE`
  column, and the measured column is the one that catches them.
- A player with no prior rated season -- a youth player, a signing from outside
  the big five, anyone under the minutes gate -- is rated on EA's opinion alone,
  mapped through our scale. That is 4 of the 15 on average, and the published
  `squad_from_history` says how many for each club so a reader can discount a
  promoted side's number appropriately.
- The EA curve is **clamped**, not extrapolated: a 95-rated player in a
  `(role, season)` pool topping out at 91 is rated as a 91. Our own data has
  nothing to say above its own range.
- Two club-seasons have no `PRE` rating at all, and the honest reason is that
  EA's 2021 export has no Roma and no Spezia.
- The arms above are one data vintage. The squad-size sweep's own replication
  failure says the *ordering* of correlations this close can move between
  vintages; the gaps here are 0.05-0.08, which is twenty times that
  sensitivity, so the decomposition is safe even though a 0.007 difference in
  it would not be.

# Should the model fall back to the pre-season squad rating?

**No. The gap is real, the fallback fills 99.3% of it with a value that
genuinely carries signal, and the match model still cannot use it.** Pooled
RPS moved **-0.00001 [-0.00022, +0.00021]** on 20,194 walk-forward fixtures,
and **-0.00020 [-0.00067, +0.00027]** on the 5,375 fixtures it can actually
touch. Both straddle zero; the secondary criterion improved on 2 of 3 lines.
The default is the status quo, so `preseason` stays off.

## Why

`add_team_strength` joins the **previous** season's measured strength and
leaves the rest NaN, and the rest is not a rounding error. Counting team-sides
in `matches_all.csv` whose season *and* its predecessor are inside Understat's
coverage, across 1516-2627:

| | team-sides |
|---|---|
| total | 40,334 |
| no previous-season measured strength | **5,674 (14.1%)** |
| of those, covered by the current season's pre-season rating | **5,636 (99.3%)** |

Steady at 13-15% in every single season, and the clubs are not random:

| club | affected team-sides |
|---|---|
| Metz | 134 |
| Frosinone | 123 |
| Troyes | 122 |
| Norwich | 114 |
| Burnley | 114 |
| Fulham | 114 |
| Valladolid | 114 |

Promoted and yo-yo sides. The measured rating *structurally* cannot reach
them: a club that was in Ligue 2 last season has no top-flight season to
measure. This is not a coverage bug to be fixed by better name matching.

It is live, too, not only historical. For 2026/27, `team_strength.csv` carries
**36** of the 96 clubs -- the minutes gate means most are unrated this early --
while `squad_strength.csv` carries all **96**. Fourteen of those 96 have no
2025/26 measured row at all, so the site serves Coventry, Hull, Ipswich,
Schalke, Le Mans, Malaga and seven others with no squad strength whatever.

`squad_strength.csv` has existed since the published squad rating shipped, and
the model never read it.

## The leak, which is the whole risk

The fallback joins a **season-S** rating onto a **season-S** match. That is the
one place in the feature build where a match reads its own season on purpose,
so a leak here would inflate the backtest and look exactly like the change
working. Two things make it safe, and both are now pinned by tests in
`tests/test_strength_leakage.py` rather than argued:

- **Rated players.** `squad_rating._latest_before` takes the most recent
  `(rating, minutes)` *strictly before* `season`, and `include_current=False`
  is the default that `pipelines.build_squad_strength` relies on. A test
  asserts the default on both `squad_strength` and `rosters`, because flipping
  it would leak into the model through this fallback without a single call site
  changing.
- **Unrated players.** A youth player or a signing from outside the big five is
  placed by mapping EA's `overall` through the published `fifa_on_our_scale`
  curve for his `(role, season)`. That curve is the *rank of EA overalls within
  that pool* -- EA's September judgement and nothing else. No performance data
  reaches it. A test feeds `_curves` a `rating` column deliberately
  anti-correlated with the curve and asserts the mapping comes back monotone in
  EA's overall.

What does remain is a **roster-composition anachronism**, and it is worth
stating rather than hiding: EA ships an edition in September, after one or two
matchdays and after the window shuts, so for those fixtures the roster is a few
weeks ahead of what was knowable. It is **269 of the 5,674 filled team-sides
(4.7%)** within a fortnight of a season's first match and 638 (11.2%) within
five weeks, and it carries no information about any result -- EA's ratings are
set before a ball is kicked. It was left uncorrected deliberately: withholding
the fallback from the opening weeks removes it from precisely the fixtures
where a promoted side has no form either, which is where it could help most.
Since the measured result is "no effect", the anachronism cannot be what is
holding the result up.

## The design, chosen before the run

`home_`/`away_strength_*` are **filled, not replaced** -- a side with a
measured rating keeps it untouched -- and two new columns,
`home_`/`away_strength_is_preseason`, record where each side's number came
from. 237 features instead of 235.

Verified mechanically: switching the fallback on moves exactly the 12 squad
columns (four per side plus their four diffs), every move is NaN to a value,
and **no existing value changes**. Strictly additive.

The alternative was to pass the pre-season rating as its own four columns and
leave the measured ones NaN. Rejected on the shape of the data: that leaves the
measured columns NaN on 14% of team-sides *and* adds four columns populated on
only 14%, which is what a gradient booster handles worst -- too few rows in any
leaf to earn a split, for exactly the clubs the fallback exists to cover. The
flag is the cheaper way to let the model learn that the two populations have
different error, which is the real objection to blending them.

Filling is **whole-row**, never column-by-column. 1,113 team-sides have a
measured rating whose `strength_goalkeeper` is NaN, mostly 2015/16 where FBref
served no `keeper` table. Patching that one column from EA would mix a measured
attack with a projected keeper inside a single row -- the thing the flag exists
to let the booster avoid -- and it is a different gap, with a different answer.
A marker column on each join decides this, rather than testing which values
happen to be NaN.

## Pre-specified endpoints

Fixed in `pipelines/preseason_fallback_ab.py`'s docstring before the run, with
the expectation stated up front that pooled RPS would probably not resolve it:
the whole `squad` family, all twelve columns on every fixture, is worth
**-0.00015 [-0.00032, +0.00001]** in the ablation ladder above and does not
clear zero. This change does not add a family; it raises one family's coverage
from 86% to 99%.

    ship         an RPS interval excludes zero on the better side; or
                 both RPS intervals straddle zero (no harm, upper bound within
                 the +0.0005 measurement floor) AND validity improves on all
                 three lines
    no-ship      an RPS interval excludes zero on the worse side, or validity
                 degrades on any line
    inconclusive -> no-ship; the default is the status quo

Endpoint 2 -- the subgroup where the change can act at all -- was declared
there, with its mask defined as `home_` or `away_strength_is_preseason`, so it
could not be re-cut afterwards once the headline disappointed.

## Determinism

`pipelines.backtest --all-leagues` was run twice unchanged before anything was
built: **bit-identical**, pooled RPS 0.19911 on n=20,194 against a market
0.19498. The A/B's `baseline` arm reproduces that 0.19911 exactly, and its
`control` arm -- `baseline` a second time -- came back with a maximum per-match
difference of **0.0**. So the movements below are the change and not drift.

## Results

| arm | n | RPS | accuracy |
|---|---|---|---|
| baseline | 20,194 | 0.19911 | 53.03% |
| control | 20,194 | 0.19911 | 53.03% |
| fallback | 20,194 | 0.19911 | 53.05% |

| endpoint | n | ΔRPS | 95% CI | |
|---|---|---|---|---|
| 1. pooled | 20,194 | **-0.00001** | [-0.00022, +0.00021] | straddles zero |
| 2. fixtures with a filled side | 5,375 | **-0.00020** | [-0.00067, +0.00027] | straddles zero |
| the 14,819 it cannot touch directly | 14,819 | +0.00006 | [-0.00017, +0.00030] | straddles zero |

The third row is not zero because both arms retrain on a different feature set,
so the fallback perturbs every fixture a little. That it is the same size as
the targeted effect is itself the finding.

Per season, neutral-or-better in **5 of 12**: a coin flip.

| season | n | ΔRPS | | season | n | ΔRPS |
|---|---|---|---|---|---|---|
| 1516 | 1,826 | -0.00060 | | 2122 | 1,826 | -0.00047 |
| 1617 | 1,826 | +0.00002 | | 2223 | 1,826 | +0.00016 |
| 1718 | 1,826 | +0.00060 | | 2324 | 1,752 | +0.00028 |
| 1819 | 1,826 | +0.00010 | | 2425 | 1,752 | -0.00005 |
| 1920 | 1,725 | -0.00017 | | 2526 | 1,752 | +0.00020 |
| 2021 | 1,826 | -0.00020 | | 2627 | 431 | +0.00030 |

### Endpoint 3: next-season validity

| strength as the model reads it | `atk>GF` | `def>GA` | `ovr>pts` |
|---|---|---|---|
| measured only (baseline) | +0.7379 | -0.5288 | +0.7556 |
| with pre-season fallback | +0.7361 | **-0.5518** | **+0.7594** |
| improvement | **-0.0018** | +0.0230 | +0.0038 |

Two of three. `def>GA` improves clearly and `ovr>pts` slightly; `atk>GF` gets
marginally worse, which fails the criterion as declared.

## Interpretation

**The fallback values are not noise.** Split by population -- the diagnostic
`validity_by_population` prints, which is why the pooled row above can be read
at all:

| population | `atk>GF` | `def>GA` | `ovr>pts` | n |
|---|---|---|---|---|
| pre-season, on the rows it **fills** | +0.6319 | -0.5089 | +0.6944 | 186 |
| pre-season, on rows already covered | +0.7354 | -0.5081 | +0.7475 | 671 |
| measured, on its own rows | +0.7379 | -0.5288 | +0.7556 | 672 |

On the clubs it covers, the pre-season rating points the right way on all three
lines. Weaker than the measured rating on established clubs, which is what a
promoted side ought to look like -- they are genuinely less predictable -- but
clearly informative.

That also explains the pooled `atk>GF` dip. The rows the fallback adds are a
*harder* population, not a wrong one, and a pooled correlation cannot tell
those two apart. Read on its own, -0.0018 looks like the fallback degrading the
feature; read beside the split, it is the arithmetic of adding 186 rows that
correlate at +0.63 to 672 that correlate at +0.74.

So the honest conclusion is not "the pre-season rating is bad". It is that
**the model already knows this from somewhere else.** Elo crosses league
boundaries and accumulates over years, so a promoted side arrives with a rating
earned in the division below; and the 19-match form window rolls over the
summer by design, so August fixtures are not starting from nothing either.
Squad strength was already the weakest of the four feature families
(-0.00015, not significant); improving its coverage on the 14% of team-sides
where two stronger features are already doing the work has nothing left to add.

## What was deliberately not done

**No tuning.** The flag-plus-fill design was declared before the run and
measured once. A second arm -- value without the flag, or the pre-season rating
as separate columns, or the fallback restricted to October onward -- would very
likely have found a configuration whose interval sits on the good side of zero,
on a metric whose floor is 0.0005 and whose point estimates here span 0.00026.
That is not a measurement, it is a search. The code is kept off by default so
the question has a recorded answer instead of being re-opened.

## Limitations

- **The pooled RPS cannot resolve an effect this size, and was not expected
  to.** 0.0005 is this harness's floor; the targeted interval is 0.00094 wide
  on 5,375 fixtures. A real gain of 0.0002 on a quarter of the fixtures would
  be invisible here. The claim is "not detectable", not "exactly zero".
- **One data vintage.** The arms are exactly reproducible within it and the
  squad-size sweep's own replication failure shows figures this close can move
  between vintages.
- **Endpoint 3 as declared was the pooled correlation**, and pooling two
  populations of different difficulty is a confounded statistic. The split is a
  diagnostic added to explain the pooled number, not a replacement criterion --
  had it been declared as the criterion, the verdict would still be no-ship,
  because the primary endpoint is RPS and RPS did not move.
- **Hyperparameters are the full model's**, tuned for 235 features. The
  fallback arm runs 237 on the same budget, so a tiny cost from the extra
  capacity is bundled into its delta. It is not retuned, for the same reason
  the ablation ladder does not retune its rungs: that would answer a different
  question.
- The 186 team-seasons behind the filled-population correlations are the subset
  with a comparable finished season; the full fill is 261 team-seasons.

# Filling the Understat gap with Dribble's match xG (2026-12-22)

**Question.** Understat has been unreachable since 2 Nov 2026, so the last 2026/27
team-match xG in the history is 31 Oct. Dribble (dribble360.com, licensed Opta
data) publishes a free weekly Kaggle sample of match-level xG for the current
season. Does filling the gap with it help the match model?

**Agreement with Understat** (429 matches both cover, 15 Aug to 31 Oct): team-match
correlation 0.934, mean absolute difference 0.28, Dribble about 7% lower
(scale 1.076); team-level season means 0.975 for and 0.952 against; all 724
Dribble matches name the same score as our history. Calibration was fitted on
those pre-outage matches only.

**Test (pass mark written first).** Last walk-forward fold, 2026/27, predictions
from a model trained on earlier seasons; per-match RPS filled minus unfilled,
paired, 4,000-draw bootstrap, 90% interval. Fill only where xG was missing (590
team-match rows, 31 Oct to 19 Dec).

| | n | unfilled | filled | difference | 90% interval |
|---|---|---|---|---|---|
| all 2026/27 | 742 | 0.2014 | 0.2014 | -0.0000 | [-0.0004, +0.0004] |
| since 1 Nov | 310 | 0.2032 | 0.2030 | -0.0001 | [-0.0011, +0.0008] |

**Verdict: safe, not shown to help.** The interval sits across zero and inside the
0.0005 floor. Rolling xG uses `min_periods=1`, so a gap averages over fewer matches
rather than going missing, which is why it costs so little. Not wired into the
pipeline: it adds a manual weekly download (Kaggle needs a login) and a licence
that reserves "models in production" for paid plans, for no measurable gain. Only
total xG exists, so npxG, PPDA and deep completions would stay empty regardless.

# Advanced player metrics (2026-12-22)

Per-90 values and role percentiles for 61 figures (value of every action, chance
creation, progression, duels, discipline, goalkeeping, physical) from PitchAPI's
two free seasons, in `player_advanced.csv`. **Descriptive only; OVR and the match
model never read it** (four defensive figures later joined OVR; see the next entry). Blended into the performance rating they moved a squad
check by +0.011 (90% [-0.004, +0.024]), no demonstrated effect, and two seasons
cannot be validated by walk-forward RPS. Figures that do not repeat between
seasons (correlation under 0.40) are marked `~`, not hidden. See
`docs/ADVANCED-METRICS.md` for coverage against Scout Lab's 82 figures.

# Which new metrics belong in the rating (2026-12-23)

**Question.** Do any of PitchAPI's figures make player ratings better, and should
they join the performance half of OVR? The earlier check (squads against goal
difference, one season pair) could not tell. PitchAPI's per-match files allow a
sharper one: who actually played.

**Design, written before the run.** Rate players on one set of matches with the
production code (`rate_players`, the shipped config, the 50/50 EA blend), feeding
it per-90 inputs rebuilt from PitchAPI's match files. Then, for each *later*
match, take each side's minutes-weighted rating of the players who played, and
correlate the home-minus-away gap with the match's xG difference (goal difference
second). Two folds with no shared matches: 2025/26 to 10 Jan -> the rest of
2025/26 (885 matches), and all of 2025/26 -> 2026/27 to 13 Dec (699; the model's
own timing). Eight candidate groups, each added as a sub-rating at 0.20 of the
composite (0.50 for "all"), weights = season-to-season repeatability. **Pass:**
better in both folds, pooled 95% interval above zero, pooled goal-difference gain
not negative. Bootstrap over matches, 2,000 draws.

**How good the ratings are** (correlation of line-up gap with xG difference):

| | fold A | fold B |
|---|---|---|
| bookmakers (closing prices) | 0.522 | 0.552 |
| **OVR** | **0.469** | **0.497** |
| PitchAPI's own match ratings, averaged | 0.449 | 0.502 |
| performance half alone | 0.461 | 0.489 |
| EA alone | 0.422 | 0.460 |

The rebuilt OVR scores 0.497 against the published rating's 0.499 in fold B, so
the harness is faithful. The 50/50 blend beats either half in both folds. With
each club's fixed strength removed (only rotation and absences left), every
rating falls to about 0.09: the ratings know the club far better than who is on
the pitch, and EA alone is worst at that.

**Candidates** (gain over OVR, correlation points):

| group | fold A | fold B | pooled [95%] | goals pooled [95%] | |
|---|---|---|---|---|---|
| defending+ (clearances, blocks, recoveries, dribbled past) | +0.0040 | +0.0023 | +0.0031 [+0.0004, +0.0061] | +0.0006 [-0.0025, +0.0037] | **pass** |
| all figures at 0.50 | +0.0027 | +0.0037 | +0.0032 [-0.0005, +0.0068] | +0.0050 [+0.0015, +0.0085] | near miss |
| duels | -0.0009 | +0.0034 | +0.0012 [-0.0029, +0.0054] | +0.0010 | no |
| ball security | -0.0006 | +0.0028 | +0.0011 [-0.0034, +0.0054] | +0.0046 | no |
| creating+ | -0.0008 | +0.0013 | +0.0003 [-0.0012, +0.0018] | -0.0003 | no |
| progression | -0.0025 | +0.0027 | +0.0001 [-0.0029, +0.0029] | +0.0032 | no |
| value (xT, VAEP) | -0.0024 | +0.0023 | -0.0001 [-0.0030, +0.0030] | +0.0005 | no |
| keeper goals prevented (0.30 of GK) | -0.0007 | -0.0000 | -0.0003 [-0.0016, +0.0009] | -0.0003 | no |

**Afterwards, exploratory.** The pass holds with unrated players counted at the
10th or 50th percentile instead of the 25th (+0.0042, +0.0031, both intervals
above zero). On the ~450 matches where both sides are 80%+ rated it is +0.0032
with an interval across zero (a third of the sample). It is mostly centre backs
(+0.0021 [+0.0005, +0.0037]); recoveries and clearances carry it, and
`dribbled_past` **alone predicts worse** (-0.0091 [-0.0143, -0.0035]). It was
kept because the group was tested whole: removing it now would be choosing on the
test matches. With club effects removed the gain disappears (-0.0017 and
-0.0069, both across zero), so it separates clubs' defences, not team-mates.

**Shipped** as `defensive_work` for CB, FB, DM and MID (0.25 against the existing
1.00, i.e. 0.20 of the composite), from `players/pitch_defending.py`. PitchAPI
covers 2025/26 on; `supplementary_sub_ratings` leaves it out of earlier seasons'
weights instead of counting it unmeasured, so they are rated exactly as before
(asserted on 1516, 2021, 2425 and 2526 without the figures). `build_players`
re-rates the covered seasons from their published inputs, and `fetch_pitchapi`
now runs before it in the weekly.

**Checks on the production path.**
- The old config re-rates the published 2025/26 and 2026/27 rows identically
  except one player in each (Mazraoui, Muharemovic: 1 point, before any change).
- 37% of rated players move by 1 point, 8-11% by 2, under 2% by 3 or more, at
  most 6 (Pepelu 2025/26). Forwards, attacking midfielders and keepers do not move.
- Line-up check with the published-path ratings, fold B: 0.4986 -> 0.5000,
  +0.0014 [-0.0017, +0.0046]. Same matches as the test, so a check, not evidence.
- Walk-forward RPS, strength rebuilt from each: 2025/26 identical (strength is
  joined from the previous season); 2026/27, 744 matches, 0.20158 -> 0.20159,
  +0.00001 [-0.00014, +0.00017]. Nothing broke, and nothing is claimed for
  prediction.

**Limits.** The gain is small, about a twentieth of the distance to the
bookmakers. Two seasons only. Confirm on 2026/27's January to May matches,
which no part of this has seen, before changing the group; the same rule then
decides whether `dribbled_past` leaves.

