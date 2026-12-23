# Advanced player metrics

What is stored, where it comes from, what it can and cannot be used for, and how it
lines up with the 82 figures Scout Lab (scoutlab.streamlit.app) tracks.

## What is stored

`data/processed/player_advanced.csv`, one row per linked rated player and season,
built by `pipelines.build_advanced` from the PitchAPI download in
`data/raw/pitchapi/` (refreshed by `pipelines.fetch_pitchapi`, both optional steps in
the weekly run). 61 figures, each as a per-90 value (or a percentage) and a 0-99
percentile within the player's role and season. `advanced_metrics.json` holds the
catalogue: definition, group, how well the figure repeats from one season to the
next, and a `noisy` flag below 0.40.

Coverage: 2025/26 and 2026/27 only. PitchAPI's free plan refuses older seasons
(HTTP 403), and a paid plan was ruled out. 2026/27 is half played.

## Group scores

A group's score (Finishing 93, Defending and duels 46, ...) is the mean of its
figures' percentiles **weighted by each figure's season-to-season correlation**,
floored at zero. A figure that is mostly the season, not the player, moves the score
little: defensive VAEP (0.12) now carries about a sixth of the weight of
progressive carries (0.77). Figures that could not be measured for repeatability
(physical data, one season only) take the median weight. The weights are in
`advanced_metrics.json` beside each figure.

## What EA's best players share (Discover page)

`what_ea_rewards` in `players/advanced.py`, written into `advanced_metrics.json` by
the build. Inside each position, in the season with the most players on 900+
minutes, every figure that repeats between seasons is rank-correlated with **EA's
overall, not OVR**: OVR's performance half is built from xG chain, xG build-up,
tackles and interceptions, so correlating with it would partly measure OVR against
itself. Each correlation is taken twice, across the whole position and between
team-mates (club averages removed), and only the second can name a line's answer.

A figure must also be measured for two-thirds of the position: a percentage needs
15 attempts, so long-ball accuracy exists for only 42% of forwards (the median plays
13 long balls a season), and on that self-selected subset it led the forwards at
0.42 while through balls, measured on all of them, managed 0.23. The top three are
listed rather than one winner, because resampling clubs swaps the leaders freely
(the top four centre-back figures, 0.19-0.21, each came first in 22-32% of draws).

2025/26: xG chain lines up with EA at 0.45-0.52 across the league and 0.03-0.24
between team-mates, so involvement in attacks is mostly the club. What survives is
passing the ball forward, modestly: progressive pass distance (midfielders 0.37,
full-backs 0.42), shot-creating actions (wingers 0.30), through balls (forwards
0.23), passes into the final third (centre-backs 0.21).

## What it is not

* **Not part of OVR, with one exception.** Four defensive figures (clearances,
  blocks, recoveries, times dribbled past) became the `defensive_work`
  sub-rating for centre backs, full backs and midfielders, after a line-up test
  in which they were the only one of eight groups to pass. Everything else here
  stays descriptive: action values, progression, duels, creation and ball
  security did not improve the rating. See EXPERIMENTS.md, "Which new metrics
  belong in the rating".
* **Not a match-model feature.** The model trains on seasons from 2014 and two
  seasons of these figures cannot be validated by walk-forward RPS.
* **Not Scout Lab's data.** Its app is view-only, states no source and no licence.
  Nothing was copied from it. Only the public glossary's definitions were used to
  decide which of our own figures resemble which of theirs.

## Coverage of Scout Lab's 82 figures

**Same (13)** -- Total VAEP, xThreat Created, xGChain, Through Ball Passes,
Progressive Carries, Progressive Passes, Carries to Final Third, Passes to Final
Third, Long Pass%, npxG, Shots, Successful Dribbles, Aerial Win Probability.
Definitions differ in detail (a different model produces them), so values are not
interchangeable, only comparable in ordering.

**Close (about 20)** -- Offensive and Defensive Action VAEP (we have both halves),
Open Play xA (we have all xA), Deep Completions / Deep Carries / Deep Zone
Involvement (passes into the box, carries into the box, touches in the box),
Fields Gained and its carry and pass parts (progressive distances), Final Third
Entries (two figures, not summed), Progressive Actions (two figures), xT Buildup
(xG build-up, a different model), OP Cross% (all crosses), npxGOT, npxG per Shot,
Def. Ground Win Probability (all ground duels), Box Defending and Own-Half
Defending (blocks, clearances, tackles), High Press (recoveries), Athleticism index
(distance, sprints, top speed; Premier League 2026/27 only).

**Not available (about 50)** -- needs event coordinates or a model we do not have:
Adjusted Plus-Minus (all three; built from match results, so also circular for
prediction), Profile Score, every Receiving figure (no pass-receiver data), Deep
Shot and Deep Zone counts as defined, Big Chance involvement, Pass VAEP, Carry VAEP,
Cross VAEP, Shot VAEP, Pass and Carry xThreat, xPass Overperformance, xDribble
Overperformance, "won versus expected" for ground and aerial duels, open-play and
set-piece xG/xA splits, Forward Pass%, counter-press, xThreat Prevented, share of
team progression, shot-ending carries.

## Figures Scout Lab does not show, which we added

Discipline and errors (fouls committed, errors leading to a goal, penalties conceded), fouls won, goalkeeping (save %, goals prevented, high
claims, sweeper actions, pass accuracy), carries and carry volume, line-breaking
passes, corners taken, chances created, goal-creating actions.

## Known weak spots

* Percentiles are within `(season, role)` among rated players with at least 270
  measured minutes, so a half season has fewer qualifiers than a full one.
* Defensive counts are scaled to a side with half the ball, clamped to opponent
  possession of 30-70%.
* 14 figures repeat poorly between 2025/26 and 2026/27 and carry a `~`: VAEP (all,
  attacking, defensive), xG on target, shots on target %, xG per shot, goal-creating
  actions, cross accuracy, take-on success %, blocks, ground duels won %, aerials won
  %, save %, goals prevented.
* PitchAPI's creation figures (xAG, xG chain, xG build-up) arrived as zeros for about
  half of matches from September 2026 until it repaired them; those matches are
  treated as missing, not zero (`footballml.ingest.pitchapi`).
