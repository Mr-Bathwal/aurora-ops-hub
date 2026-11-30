# =====================================================================================
# FILE: collector.py  -  BACKGROUND METRIC COLLECTION (a thread inside the API)
# =====================================================================================
# KEYWORDS: daemon THREAD, threading.Event (stop signal), interval loop (5 minutes), per-host
# failure isolation,
#           never-die loop, monotonic clock, retention pruning (once a day), status endpoint
# (visible failure).
# WHY INSIDE THE API: an external cron job is a second thing to install and forget; a monitoring
# product that does
# not collect its own telemetry does not deserve the name. It records history so trends can answer
# 'is this normal?'.
# CROSS-Q (brief): WHY a daemon thread inside the API and not an external cron job?  A: a monitoring
# product whose monitoring depends on someone remembering to configure cron will eventually not be
# monitoring. WHY isolate each host's failure?  A: one unreachable host must never stop the others
# from being sampled (the error is recorded against that host). WHY a minimum interval and a stop
# Event?  A: protect against a tiny interval hammering hosts, and allow a clean shutdown. WHY prune
# once a day?  A: the metrics table would otherwise grow forever. WHY SQLite WAL is OK for
# concurrent writers here?  A: the collector and the API write through the same short transactions.
# HONEST NOTES: with several uvicorn workers each process would run its own collector (multiplying
# writes) - run one worker or set ITOPS_COLLECT=0 on all but one; default interval 5 minutes
# (ITOPS_COLLECT_INTERVAL, minimum 30 s).
"""Background metric collection.

Until now history only grew when somebody happened to look at a host, which makes a trend as
good as how often an operator clicked. That is backwards: the whole value of a baseline is that
it was being recorded *before* anyone suspected a problem.

This is a daemon thread inside the API rather than an external cron entry, for one reason that
matters more than elegance: an external scheduler is a second thing to install, configure and
forget to turn on, and a monitoring product whose monitoring depends on someone remembering to
set up a cron job will eventually be found not monitoring. The platform collects its own
telemetry or it does not deserve the name.

Three properties it has to have, and each is a real failure mode avoided:

  * One slow or dead host must not stall the others. Each host is collected independently and
    a failure is recorded against that host, not raised.
  * It must never take the API down. The loop catches everything; a collector that crashes the
    web server is worse than no collector.
  * It must be safe to run alongside operator-triggered checks. Both paths write to the same
    metrics table through the same function, and SQLite in WAL mode handles that.
"""

# os: read settings from environment variables.
import os
# threading: the background thread and its stop Event.
import threading
# time: monotonic clock for measuring how long a cycle took.
import time
# traceback: format an error for the status endpoint.
import traceback
# datetime: timestamps for 'last run'.
from datetime import datetime, timezone

# Default: collect every 300 seconds (5 minutes).
DEFAULT_INTERVAL_SECONDS = 300          # five minutes
# Never faster than every 30 seconds, whatever the setting.
MIN_INTERVAL_SECONDS = 30
# Prune old data every 288 cycles = once a day at the default interval.
PRUNE_EVERY_N_CYCLES = 288              # once a day at the default interval

# The collector thread (None until started).
_thread: threading.Thread | None = None
# An Event is a thread-safe flag: set() asks the loop to stop and also WAKES it from a wait.
_stop = threading.Event()
# Status shown by GET /api/collector: running?, cycles, last run, last error and host counts.
_state: dict = {"running": False, "cycles": 0, "last_run": None,
                "last_error": None, "hosts_ok": 0, "hosts_failed": 0}


# interval_seconds: read the interval from ITOPS_COLLECT_INTERVAL.
def interval_seconds() -> int:
    try:
        # int() of the environment value (or the default).
        value = int(os.environ.get("ITOPS_COLLECT_INTERVAL", DEFAULT_INTERVAL_SECONDS))
    # Not a number: fall back to the default.
    except ValueError:
        return DEFAULT_INTERVAL_SECONDS
    # Never below the minimum.
    return max(MIN_INTERVAL_SECONDS, value)


# is_enabled: ITOPS_COLLECT=0 turns the collector off (for tests, or all but one worker).
def is_enabled() -> bool:
    """On by default. Opting out is for tests and for the second process in a multi-worker
    deployment — see the note in `start()`."""
    return os.environ.get("ITOPS_COLLECT", "1").lower() not in ("0", "false", "no")


# _collect_once: one pass over every host that could answer.
def _collect_once() -> tuple[int, int]:
    """One pass over every host that could plausibly answer. Returns (ok, failed)."""
    # Lazy imports avoid circular imports at startup.
    import hosts as hosts_repo
    import metrics as metrics_repo
    from db import get_conn
    from transport import TransportError, transport_for

    # This thread's database connection.
    conn = get_conn()
    # Select hosts to collect from.
    rows = conn.execute(
        # 'pending' hosts are skipped on purpose: an agent that never enrolled would build a backlog
        # of queued jobs that floods it later.
        # 'pending' hosts are skipped deliberately: an agent host that has never enrolled has
        # nothing listening, and queuing a job for it every five minutes would build a backlog
        # that floods the agent the moment it finally connects.
        "SELECT id, org_id, name, connection_type FROM hosts "
        "WHERE status IN ('online', 'error')"
    ).fetchall()

    # Counters for the cycle.
    ok = failed = 0
    # Loop over the hosts.
    for row in rows:
        # Stop early if shutdown was requested.
        if _stop.is_set():
            break
        # Convert the row to a dict.
        host = dict(row)
        # FAILURE ISOLATION: each host is in its own try/except, so one dead host cannot stall the
        # others.
        try:
            # transport_for picks local/ssh/agent; snapshot() is one round trip.
            snap = transport_for(host).snapshot()
            # Store the numbers in the metrics table (this builds the history for trends).
            metrics_repo.record_snapshot(host["org_id"], host["id"], snap)
            # Mark the host online.
            hosts_repo.set_host_status(host["id"], "online", None)
            ok += 1
        # Expected failure: the machine is off or the agent is stopped.
        except TransportError as exc:
            # Expected: the machine is off, or the agent is stopped. Record it against the
            # host so the inventory shows why, and carry on to the next one.
            # Record WHY on the host row (first 400 characters), then continue.
            hosts_repo.set_host_status(host["id"], "error", str(exc)[:400])
            failed += 1
        # Any other error is also contained.
        except Exception as exc:
            hosts_repo.set_host_status(host["id"], "error", f"collector: {exc}"[:400])
            failed += 1
    # Return how many succeeded and failed.
    return ok, failed


# _loop: the thread's main function.
def _loop() -> None:
    import metrics as metrics_repo

    # Mark as running for the status endpoint.
    _state["running"] = True
    # Run until the stop Event is set.
    while not _stop.is_set():
        # time.monotonic is not affected by clock changes, so it measures durations correctly.
        started = time.monotonic()
        # Everything in one try so nothing can end the loop.
        try:
            # One cycle.
            ok, failed = _collect_once()
            # Update the shared status dictionary.
            _state.update({"hosts_ok": ok, "hosts_failed": failed, "last_error": None,
                           "last_run": datetime.now(timezone.utc).isoformat()})
            # Count the cycle.
            _state["cycles"] += 1
            # Once a day...
            if _state["cycles"] % PRUNE_EVERY_N_CYCLES == 0:
                # ...delete readings older than the retention period (90 days).
                metrics_repo.prune()
        # NEVER-DIE LOOP: record the error and carry on. A collector that dies silently after one
        # bad night is worse than one that logs.
        except Exception:
            # Nothing in a collection cycle is allowed to end the loop. Record and continue —
            # a collector that dies silently after one bad night is worse than one that logs.
            # Keep the last 3 frames of the traceback for the status endpoint.
            _state["last_error"] = traceback.format_exc(limit=3)

        # Wait out the rest of the interval.
        # Wait out the remainder of the interval, but wake immediately on shutdown so the
        # process does not hang for five minutes on Ctrl+C.
        # How long this cycle took.
        elapsed = time.monotonic() - started
        # Event.wait(timeout) sleeps but wakes IMMEDIATELY when stop() is called, so Ctrl+C does not
        # hang for five minutes.
        _stop.wait(max(1.0, interval_seconds() - elapsed))
    # Loop ended: not running any more.
    _state["running"] = False


# start: called by api.py on application startup.
def start() -> None:
    """Launch the collector.

    Daemon thread so it never blocks interpreter exit. Note for deployment: with multiple
    uvicorn workers each process would run its own collector and multiply the write rate by
    the worker count. Run a single worker, or set ITOPS_COLLECT=0 on all but one."""
    # `global`: assign to the module-level _thread variable.
    global _thread
    # Disabled by setting: record why and return.
    if not is_enabled():
        _state["last_error"] = "disabled via ITOPS_COLLECT"
        return
    # Already running: do nothing (idempotent).
    if _thread and _thread.is_alive():
        return
    # Clear the stop flag.
    _stop.clear()
    # Create a DAEMON thread (it never blocks interpreter exit), named for debugging.
    _thread = threading.Thread(target=_loop, name="itops-collector", daemon=True)
    # Start it.
    _thread.start()


# stop: called by api.py on shutdown.
def stop() -> None:
    # Ask the loop to stop (and wake it).
    _stop.set()
    # Wait up to 5 s for the thread to finish.
    if _thread:
        _thread.join(timeout=5)


# status: what GET /api/collector returns. A collector that silently stopped must be visible from
# outside.
def status() -> dict:
    return {**_state, "enabled": is_enabled(), "interval_seconds": interval_seconds()}


# collect_now: force one cycle immediately (POST /api/collector/run).
def collect_now() -> dict:
    """Force a cycle immediately, for an operator who does not want to wait for the timer."""
    # Run a pass now.
    ok, failed = _collect_once()
    # Update the status dictionary.
    _state.update({"hosts_ok": ok, "hosts_failed": failed,
                   "last_run": datetime.now(timezone.utc).isoformat()})
    # Return the counts.
    return {"hosts_ok": ok, "hosts_failed": failed}
