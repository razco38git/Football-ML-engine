# Data sources

The code is MIT-licensed; the data is not ours to license. None of it is in
this repository except `results/backtest_predictions.csv.gz`, described last.

| Source | What it supplies | How it is obtained | Terms |
|---|---|---|---|
| football-data.co.uk | Results, match statistics, Bet365 closing odds | Season CSVs, downloaded | Free to use; credit the source |
| Understat | Per-match xG (down since 2 Nov 2026) | Its JSON pages, via `soccerdata` | No published licence: not redistributed |
| FBref (Sports Reference) | Player season statistics, schedules | Pages, via `soccerdata`, rate-limited | Sports Reference terms: not redistributed |
| EA SPORTS FC ratings | Player attribute ratings | Exports of past editions | EA's property: not redistributed |
| PitchAPI | Defensive actions per player | Free-plan API key | Check the plan's terms before public display |
| Bzzoiro | Current-season player statistics | Free-plan API token | Check the plan's terms before public display |

Bot protection is never evaded: no proxy rotation, no CAPTCHA solving, no
browser-fingerprint spoofing. A source that refuses a request is reported as
down, not worked around.

**Redistributed here:** `results/backtest_predictions.csv.gz` — per match: the
league, date, teams, final score, this model's and the base rate's
probabilities, and Bet365's closing odds, all of the non-model columns from
football-data.co.uk. It exists so every published figure can be checked from a
clean clone.

**A public deployment** serves ratings derived from EA and FBref data and
statistics from the API providers. Before making one public rather than sharing
an unlisted link with reviewers, check each source's terms for public display;
docs/DEPLOY.md describes how to keep a deployment private.
