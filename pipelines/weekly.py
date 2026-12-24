"""Weekly refresh: results, ratings, model, predictions, and the live site.

The Prediction Accuracy page tells readers its record grows a few matches per
week. Nothing made that true. On 2026-09-22 the match data was eight days old,
eighteen pre-kickoff predictions sat unsettled, and refreshing them surfaced a
crash that had silently broken every prediction path for days. A site nobody
feeds goes stale quietly, which is the worst way for it to happen.

This runs the existing pipelines in the one order that works, and refuses to
half-finish::

    python -m pipelines.weekly
    python -m pipelines.weekly --only score_upcoming
    python -m pipelines.weekly --skip build_players

Order is not arbitrary:

1. ``build_dataset`` fetches results. Everything below reads them.
2. ``build_players`` rebuilds player ratings and ``team_strength.csv``, and
   ``build_squad_strength`` the published extras beside them.
3. ``train`` retrains on the new matches -- and reads the strength file, so it
   must come after step 2.
4. ``score_upcoming`` settles predictions whose matches were played, then
   forecasts the coming round using ``registry.load()``, so it must come after
   step 3 to use the model just trained.
5. ``project_season`` simulates every remaining fixture into a projected table,
   also on the freshly trained model.
6. ``fetch_european`` pulls any new UEFA results, then ``validate_european``
   scores every European tie with the model from step 3 and
   ``fit_league_adjustment`` refits the cross-league correction. All three must
   follow the retrain, because the offsets describe *that* model's residual
   error on those ties and do not transfer to another.
7. ``reload`` tells a running API to re-read all of it.

Step 6 sounds expensive and is not. Building features for 438 European
matchdays takes ~92 minutes, but a past tie's features are built from the
domestic matches *before* it and history does not move, so
``validate_european`` caches them. In a normal week it rebuilds nothing and
only re-scores; in a European week it builds the handful of new matchdays.

Each step is timed and logged to ``logs/weekly-<date>.log`` as well as stdout,
because a scheduled run nobody watched still has to be readable afterwards.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"

#: Where the API listens. Matches the uvicorn invocation in the README.
API_URL = "http://127.0.0.1:8000"

logger = logging.getLogger("weekly")


@dataclass(frozen=True)
class Step:
    """One pipeline invocation.

    `required` decides what a failure costs. A required step failing stops the
    run, because a half-built dataset masquerading as a complete one is the
    thing this job exists to prevent. An optional step failing is logged, the
    run continues, and the site still gets its fresh data -- the run then exits
    non-zero so the failure is not silent.
    """

    name: str
    args: tuple[str, ...]
    why: str
    required: bool = True


#: The weekly run, in dependency order. See the module docstring.
STEPS: tuple[Step, ...] = (
    Step("build_dataset", (), "fetch match results"),
    # 1415 is the earliest season that can be rated at all -- Understat has no
    # data before it -- and it was added after this step was written. Left at
    # 1516 the weekly run would quietly delete a season from the ratings file
    # every Monday, and the only sign would be a gap in the season dropdown.
    # Optional, and the reasoning is the `Step` docstring's own test: does a
    # failure here leave a half-built dataset masquerading as a complete one?
    # It cannot. `_write_csv` writes to a temp file and replaces, and the only
    # failure mode seen -- Understat unreachable -- happens during the fetch,
    # before anything is written. Verified on 2026-11-03: the step died after
    # 44s and both `player_ratings.csv` and `team_strength.csv` still carried
    # their previous timestamps, untouched.
    #
    # So what is on disk after a failure is a complete, self-consistent, older
    # pair of files -- exactly what `--skip build_players` leaves. Stopping the
    # chain for that forfeits the retrain, the scoring, the projections and the
    # reload to protect a number `daily.py` describes as moving "slowly enough
    # that a day makes no visible difference". The same morning's run proved
    # the rest does not need it: `--skip build_players` completed all nine
    # other steps.
    #
    # This is the gap `build_dataset`'s carry-forward left open. That fix stops
    # an Understat outage killing step 1, and this step is step 2 with the same
    # hard dependency -- on 2026-11-03 build_dataset sailed through and the run
    # died here anyway. Left required, every weekly during an outage stops at
    # step 2 of 11, which is how the model went nine days without a retrain.
    #
    # Deliberately *not* paired with `--understat-from-cache`. That flag exists
    # and would rebuild from the stored payload, but it would publish a file
    # stamped today describing matches it never saw -- `fetch_player_seasons`
    # says so itself: such a rebuild "must not be presented as including
    # matches played since". Carrying xG forward was safe because the gap
    # stayed visible as NaN; here it would not be.
    # Before `build_players`, which reads it: the `defensive_work` sub-rating
    # (clearances, blocks, recoveries, dribbled past) comes from these match
    # files. Optional all the same. The download needs `PITCHAPI_KEY`; without
    # it the fetch says so and the ratings use the last download, which stays
    # true of the matches it covers -- staleness, not corruption.
    Step("fetch_pitchapi", (), "download new match statistics", required=False),
    Step(
        "build_players",
        ("--start-season", "1415"),
        "rebuild player ratings and team strength",
        required=False,
    ),
    # Published numbers only -- the model never reads either file it writes, so
    # a failure here costs a stale second column on one page and must not stop
    # the retrain. Straight after `build_players` because it reads nothing else
    # and the two should never describe different vintages of the ratings.
    Step(
        "build_squad_strength",
        (),
        "rebuild the pre-season squad rating and the rating insights",
        required=False,
    ),
    # The profiles' build follows `build_players` because it links to that
    # file's players. Display only, so optional.
    Step(
        "build_advanced",
        (),
        "rebuild the advanced player profiles",
        required=False,
    ),
    Step("train", (), "retrain on the new matches"),
    Step("score_upcoming", (), "settle played predictions, forecast the next round"),
    Step("project_season", (), "simulate the rest of the season for each league"),
    # Reporting, not publication, which is why it sits here rather than earlier.
    #
    # It depends on `build_dataset` and `build_players` and on **nothing else**:
    # every fold fits its own model on the seasons before the one it scores, so
    # `registry` is never read and `train` is not a prerequisite. Placing it
    # after the publication path means a three-minute re-score does not delay
    # the model the site is waiting for; placing it before `validate_european`
    # keeps the domestic reference line that step prints from quoting last
    # week's numbers.
    #
    # Optional: a failed backtest costs a stale accuracy page, which the page
    # now says out loud, and must never cost the reload.
    Step(
        "backtest",
        ("--all-leagues", "--save-predictions"),
        "re-score the walk-forward history",
        required=False,
    ),
    # The cross-league correction has to follow `train`: the offsets describe
    # that model's residual error on European ties, so a retrain makes the old
    # ones stale. `validate_european` caches the features it builds -- a past
    # tie's features cannot change -- so in most weeks it only scores, and only
    # in European weeks does it build anything.
    # Optional. These drive a headless browser against FBref, comfortably the
    # most fragile thing in the job, and they only refine a correction that
    # applies to European ties. Letting a scraper outage block `reload` would
    # mean a week of fresh domestic data sitting on disk while the site served
    # the old model -- a worse failure than the staleness this job prevents.
    Step("fetch_european", (), "pull any new UEFA results", required=False),
    Step("validate_european", (), "score European ties with the new model", required=False),
    Step("fit_league_adjustment", (), "refit the cross-league correction", required=False),
)

#: Not a pipeline module -- handled in-process, see `reload_api`.
RELOAD = "reload"


def _configure_logging(verbose: bool, name: str = "weekly") -> Path:
    """Log to stdout and to a dated file. Returns the file path.

    `name` separates the jobs. The daily refresh reuses this, and writing both
    into `weekly-<date>.log` would interleave two runs in one file and make a
    daily failure read as a weekly one -- on a day when the weekly job had not
    run at all.
    """
    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / f"{name}-{datetime.now(UTC):%Y-%m-%d}.log"

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    handlers.append(logging.FileHandler(path, encoding="utf-8"))
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )
    return path


def run_step(step: Step) -> float:
    """Run one pipeline, streaming its output into our log.

    Raises:
        subprocess.CalledProcessError: If the pipeline exits non-zero. The
            caller stops the run: continuing would leave some files refreshed
            and others not, which reads as a successful update.
    """
    logger.info("--> %s (%s)", step.name, step.why)
    started = time.monotonic()

    # `sys.executable`, not "python": under Task Scheduler the PATH is not the
    # one an interactive shell gets, and a bare "python" would either miss the
    # virtualenv or not exist at all.
    # One merged stream rather than two. A pipeline's own logging goes to
    # stderr, its prints to stdout, and its dependencies choose for themselves;
    # keeping them apart meant guessing which one carried the sentence that
    # said what actually happened.
    # The child has to agree with the `encoding="utf-8"` we decode it with.
    # Without this it encodes stdout with `locale.getpreferredencoding()` --
    # cp1255 on this machine -- and `pipelines/__init__.py` has to rescue it by
    # replacing every accented character with a question mark. Saying utf-8 on
    # both sides keeps the real names in the log.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    completed = subprocess.run(
        [sys.executable, "-m", f"pipelines.{step.name}", *step.args],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    elapsed = time.monotonic() - started
    output = completed.stdout or ""

    for line in output.splitlines():
        logger.debug("    %s", line)
    if completed.returncode != 0:
        for line in output.splitlines()[-25:]:
            logger.error("    %s", line)
        raise subprocess.CalledProcessError(completed.returncode, step.name, output)

    # Discarding a successful step's output is how a run that did nothing reads
    # exactly like a run that did everything -- the failure this whole module
    # exists to prevent. The tail is enough to say what happened: "stored 48
    # predictions", or "next fixture is 9 October".
    for line in _summary_lines(output):
        logger.info("    %s", line)

    logger.info("    done in %s", _duration(elapsed))
    return elapsed


#: Lines of a successful step's log to carry up into the weekly log.
SUMMARY_LINES = 8

#: Levels that are carried up wherever they appear, not just from the tail.
#:
#: Matched on a word boundary so "no errors" and "WARNINGS:" do not qualify a
#: line that is not a log record.
_FLAGGED = re.compile(r"\b(?:WARNING|ERROR)\b")


def _summary_lines(output: str | None) -> list[str]:
    """A step's warnings and errors, then the tail of its log.

    The tail alone is not enough, and the gap was expensive. On 2026-10-19
    `build_dataset` dropped 17 played matches -- every Bundesliga and Serie A
    fixture of that round -- because their shooting rows came back without the
    columns the model reads. It said so, in a `WARNING` naming the leagues and
    the count. That line sat ninety minutes and several hundred lines before
    the end of a run that finished with a coverage table, so the tail kept the
    table and discarded the only sentence that explained the run.

    A step that *fails* already has its last 25 lines logged at ERROR. This is
    for the worse case: a step that succeeds while quietly throwing work away.

    Flagged lines keep their original order and come first; the tail follows
    exactly as it was, repeats and all. A flagged line already in the tail is
    not repeated above it, so a clean run -- or one whose only warning is its
    last line -- gets precisely the summary it got before.
    """
    lines = [line.strip() for line in (output or "").splitlines() if line.strip()]
    tail = lines[len(lines) - SUMMARY_LINES :] if SUMMARY_LINES else []
    in_tail = set(tail)
    earlier = lines[: len(lines) - len(tail)]
    flagged = [line for line in earlier if _FLAGGED.search(line) and line not in in_tail]
    return [*flagged, *tail]


def report_health() -> None:
    """Log the monitoring checks at the end of a run. Never changes its outcome.

    The checks describe the site, not this run: a source that has been down
    for a month fails them every day, and turning that into a failed job would
    retry a run that did its own work correctly. So they are logged -- a
    warning per check that is not ``ok`` -- and written to ``logs/health.json``
    by `pipelines.healthcheck`, which is where a scheduled task or a person
    looks.
    """
    try:
        from pipelines import healthcheck

        checks = healthcheck.gather()
        healthcheck.write(checks)
    except Exception:  # noqa: BLE001 - a broken health report must not break the job
        logger.exception("Could not run the health checks")
        return
    for check in checks:
        log = logger.info if check.status == "ok" else logger.warning
        log("health %-9s %-4s %s", check.name, check.status, check.detail)


def reload_api(url: str = API_URL, timeout: float = 120.0) -> bool:
    """Ask a running API to re-read the files this run rewrote.

    A stopped API is not a failure -- the files are on disk and the next start
    picks them up. Only a running-but-broken one is worth shouting about.

    Returns:
        True if the site picked up the new data, or is not running. False when
        it is running and *refused*, which means the site is still serving the
        previous model and somebody has to act.
    """
    logger.info("--> %s (tell the site to pick up the new data)", RELOAD)
    try:
        # The admin route accepts loopback callers on a home install; if a
        # token has been configured (see `footballml.api.security`), send it.
        headers = {}
        token = os.environ.get("FOOTBALLIQ_ADMIN_TOKEN", "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        with urlopen(  # noqa: S310 - fixed localhost URL
            Request(f"{url}/admin/reload", method="POST", headers=headers), timeout=timeout
        ) as response:
            logger.info("    API reloaded: %s", response.read().decode("utf-8")[:200])
        return True
    except HTTPError as exc:
        # The API is alive and said no. Almost always: it has been running since
        # before the feature code changed, so it cannot build what the model we
        # just trained expects. Retraining again will not help -- it needs a
        # restart. Silence here would leave the site on a stale model while the
        # run reported success, which is the failure this whole job exists to
        # prevent.
        body = exc.read().decode("utf-8", errors="replace")[:400]
        logger.error(
            "    API refused the reload (HTTP %d): %s",
            exc.code,
            body,
        )
        logger.error(
            "    The site is still serving the previous model. Restart the API "
            "so it runs the current feature code, then rerun `--only reload`.",
        )
        return False
    except URLError as exc:
        logger.warning("    API not reachable (%s) -- it will load on next start", exc.reason)
        return True


def _duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    names = [step.name for step in STEPS] + [RELOAD]
    parser.add_argument(
        "--only",
        choices=names,
        action="append",
        help="Run just this step. Repeatable. Useful for rerunning one failure.",
    )
    parser.add_argument(
        "--skip",
        choices=names,
        action="append",
        default=[],
        help="Skip this step. Repeatable.",
    )
    parser.add_argument("--api-url", default=API_URL)
    parser.add_argument("--verbose", action="store_true", help="Log pipeline output too.")
    args = parser.parse_args()

    log_path = _configure_logging(args.verbose)
    wanted = set(args.only) if args.only else set(names)
    wanted -= set(args.skip)

    logger.info("Weekly refresh starting; logging to %s", log_path.name)
    started = time.monotonic()

    # Waits rather than giving up, unlike the daily job: this is the run that
    # must not be skipped, and the only thing it can be waiting for finishes in
    # a few minutes. A schedule offset is not a lock -- both missed triggers
    # fired four seconds apart on 2026-10-12 after the machine spent the
    # morning switched off.
    from pipelines._awake import keep_awake
    from pipelines._lock import holder, refresh_lock

    # Outside the refresh lock, so the wait for a daily run to finish is
    # covered too: ten minutes of waiting is long enough to idle into sleep,
    # and sleeping there would hold this process on the doorstep while the
    # window to run closes.
    with (
        keep_awake("weekly"),
        refresh_lock("weekly", wait_seconds=LOCK_WAIT_SECONDS) as acquired,
    ):
        if not acquired:
            logger.error(
                "Another refresh has held the lock for over %.0f minutes (%s). "
                "Not starting: two runs rewriting data/processed at once can "
                "leave a half-written table that every later stage reads as "
                "real. Investigate that run, then rerun this one.",
                LOCK_WAIT_SECONDS / 60,
                holder() or "unknown",
            )
            return 1
        code = _run(args, wanted, log_path, started)
        report_health()
        return code


#: How long the weekly run waits for a daily run to finish. The daily job's
#: longest path is about six and a half minutes.
LOCK_WAIT_SECONDS = 600.0


def _run(args: argparse.Namespace, wanted: set[str], log_path: Path, started: float) -> int:
    ran: list[str] = []
    failed_optional: list[str] = []

    for step in STEPS:
        if step.name not in wanted:
            logger.info("--> %s skipped", step.name)
            continue
        try:
            run_step(step)
        except subprocess.CalledProcessError as exc:
            if step.required:
                logger.error(
                    "%s failed (exit %d). Stopping: a partial refresh looks like a "
                    "complete one, and the site would serve a mix of old and new. "
                    "Fix it, then rerun just this step with --only %s",
                    step.name,
                    exc.returncode,
                    step.name,
                )
                return 1
            logger.error(
                "%s failed (exit %d). Continuing: it is optional, and stopping "
                "here would leave freshly built data unpublished. Rerun it with "
                "--only %s once the cause is fixed.",
                step.name,
                exc.returncode,
                step.name,
            )
            failed_optional.append(step.name)
            continue
        ran.append(step.name)

    if RELOAD in wanted:
        if not reload_api(args.api_url):
            logger.error(
                "Stopping: every file was refreshed, but the running site is "
                "still serving the old model. That is exactly the mix of old "
                "and new this job refuses to leave behind."
            )
            return 1
        ran.append(RELOAD)

    logger.info(
        "Weekly refresh finished in %s (%s)",
        _duration(time.monotonic() - started),
        ", ".join(ran) or "nothing to do",
    )
    if failed_optional:
        # The site is up to date, so this is not a failed refresh -- but
        # something did fail, and a job that exits 0 after an error is a job
        # nobody will ever look at again.
        logger.error(
            "Finished, but %d optional step(s) failed: %s",
            len(failed_optional),
            ", ".join(failed_optional),
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
