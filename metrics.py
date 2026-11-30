# =====================================================================================
# FILE: metrics.py  -  HISTORY, TRENDS AND PER-HOST THRESHOLDS ("is this reading NORMAL?")
# =====================================================================================
# KEYWORDS: time series in SQLite, baseline, TREND DIRECTION (first third vs last third of the
# window), min / max /
#           average / p95 (nearest-rank percentile), anomalies, per-host thresholds (warn / crit),
# UPSERT
#           (INSERT ... ON CONFLICT DO UPDATE), retention (90 days), deterministic arithmetic (NO
# LLM here).
# IDEA: 'memory is at 74%' is not information. History makes it information. The LLM may EXPLAIN a
# trend, it never
#       DETECTS one.
# CROSS-Q (brief): WHY keep history at all?  A: a single reading can't tell a normal 74% from a leak
# that climbed from 40%; trends need data. WHY deterministic arithmetic and not the LLM?  A:
# detecting a trend is maths (the model only EXPLAINS it), so results are repeatable and testable.
# WHY columns, not a key-value (metric, value) table?  A: every sample writes all metrics at once -
# one insert, no pivot when reading. WHY per-host thresholds?  A: a database server at 90% memory is
# healthy, a web server at 90% is in trouble. WHY not just compare first and last sample?  A:
# ordinary jitter would report a rise whenever the last sample lands high (see the comment on
# trends).
# HONEST NOTES: data lives in SQLite (fine for this scale, not a time-series database);
# sufficient_data=false is returned until enough samples exist.
"""Metric history, trends, and per-host thresholds.

The point of this module is one question a snapshot cannot answer: **is this normal?**

"Memory is at 74%" is not information. Memory at 74% on a host that has sat at 72% for a month
is fine. Memory at 74% on a host that was at 40% on Monday is a leak, and it will page someone
at 3am on Saturday. Same reading, opposite meaning, and the difference is entirely history.

Everything here is deterministic arithmetic over stored numbers. No model is involved in
deciding whether something is trending — the LLM's job is to explain a trend, never to detect
one by eyeballing a list of readings.
"""

# datetime helpers for time windows.
from datetime import datetime, timedelta, timezone

# Database helpers.
from db import get_conn, tx, utcnow

# Keep 90 days of readings, so nobody discovers a 4 GB database in eight months.
# Enough history to see a working week, at a resolution that survives a year of polling
# without anyone thinking about it. SQLite handles this table size without complaint; the
# retention exists so nobody discovers a 4 GB database in eight months.
# RETENTION_DAYS used by prune().
RETENTION_DAYS = 90

# Default warning level: 85%.
DEFAULT_WARN_PCT = 85.0
# Default critical level: 95%.
DEFAULT_CRIT_PCT = 95.0

# Fewer than 5 samples cannot describe a trend: it would be noise dressed as a finding.
# Below this many samples, "the trend is up" is noise dressed as a finding.
# Minimum number of readings.
MIN_SAMPLES_FOR_TREND = 5

# A metric must move by MORE than this across the window before it counts as a direction instead of
# jitter.
# A metric has to move by more than this across the window before it is called a direction
# rather than jitter. CPU in particular wanders several points between any two reads.
# 5 percentage points.
TREND_SIGNIFICANCE_PCT = 5.0


# --- writing ---
# --- writing -------------------------------------------------------------------------------

# record_snapshot: store the numeric spine of one snapshot as one row. Called by the collector, the
# snapshot endpoint and the health agent.
def record_snapshot(org_id: str, host_id: str, snap: dict) -> None:
    """Extract the numeric spine of a snapshot into the time series.

    Silently tolerant of missing probes: a host where `connections` needs elevation still has
    perfectly good CPU and memory readings, and refusing to store those because one probe
    was unavailable would lose the history that matters most."""
    # num(): safely dig a number out of the nested snapshot dictionary (for example cpu -> percent).
    def num(*path, default=None):
        # Start at the top of the snapshot.
        node = snap
        # Follow each key in the path.
        for key in path:
            # If a level is missing or not a dict...
            if not isinstance(node, dict):
                # ...return the default (None). A missing probe does not stop the other readings
                # being stored.
                return default
            # Step one level deeper.
            node = node.get(key)
        # Only real numbers count.
        return node if isinstance(node, (int, float)) else default

    # Insert in a transaction.
    with tx() as c:
        # One INSERT with ten values: host, org, time, cpu, memory, disk, swap, processes, threads,
        # uptime.
        c.execute(
            "INSERT INTO metrics (host_id, org_id, recorded_at, cpu, memory, disk, swap, "
            "process_count, thread_count, uptime_seconds) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (host_id, org_id, utcnow(),
             num("cpu", "percent"), num("memory", "percent"), num("disk", "percent"),
             num("swap", "percent"), num("process_count", "processes"),
             num("process_count", "threads"), num("uptime", "uptime_seconds")),
        )


# prune: delete readings older than the retention period.
def prune(days: int = RETENTION_DAYS) -> int:
    # The cutoff timestamp.
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    # Delete in a transaction.
    with tx() as c:
        cur = c.execute("DELETE FROM metrics WHERE recorded_at < ?", (cutoff,))
    # Return how many rows were removed.
    return cur.rowcount


# --- reading ---
# --- reading -------------------------------------------------------------------------------

# The only metric names that may be queried. This whitelist protects the f-string SQL below from
# injection.
_METRIC_COLUMNS = ("cpu", "memory", "disk", "swap", "process_count",
                   "thread_count", "uptime_seconds")


# series: the raw time series for one metric (newest first).
def series(host_id: str, metric: str, hours: int = 24, limit: int = 500) -> list[dict]:
    # Reject unknown metric names (SQL-injection guard).
    if metric not in _METRIC_COLUMNS:
        raise ValueError(f"Unknown metric '{metric}'.")
    # Start of the window.
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    conn = get_conn()
    # The column name is inserted with an f-string, which is safe ONLY because of the whitelist
    # above; the VALUES still use ? parameters.
    rows = conn.execute(
        f"SELECT recorded_at, {metric} AS value FROM metrics "
        f"WHERE host_id = ? AND recorded_at >= ? AND {metric} IS NOT NULL "
        f"ORDER BY recorded_at DESC LIMIT ?",
        (host_id, since, limit),
    ).fetchall()
    # Return a list of dictionaries.
    return [dict(r) for r in rows]


# _percentile: the nearest-rank percentile.
def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank. With the sample counts here, interpolating between neighbours would be
    false precision on top of readings that are already ±1%."""
    # Empty list.
    if not values:
        return 0.0
    # Sort ascending.
    ordered = sorted(values)
    # Index of the p-th percentile, kept inside the list bounds.
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * len(ordered)) - 1))
    # Return that element.
    return ordered[idx]


# trend: baseline statistics plus a DIRECTION for one metric over a window.
def trend(host_id: str, metric: str, hours: int = 24) -> dict:
    """Baseline statistics plus a direction, for one metric over one window.

    `direction` compares the first third of the window against the last third rather than
    first-sample-to-last: two readings can differ by ten points from ordinary jitter, and a
    trend built on the endpoints alone reports a rise every time the last sample happens to
    land high."""
    # Fetch the series.
    points = series(host_id, metric, hours=hours)
    # Keep only real values.
    values = [p["value"] for p in points if p["value"] is not None]
    # Too few samples.
    if len(values) < MIN_SAMPLES_FOR_TREND:
        # Say so explicitly (sufficient_data False) instead of inventing a trend.
        return {"metric": metric, "window_hours": hours, "samples": len(values),
                "sufficient_data": False,
                "note": f"Need at least {MIN_SAMPLES_FOR_TREND} readings to describe a trend."}

    # series() returns NEWEST first, so reverse it to get oldest-first.
    # series() returns newest-first; reverse so "first third" means oldest.
    # Chronological list.
    chrono = list(reversed(values))
    # A third of the window (at least one reading).
    third = max(1, len(chrono) // 3)
    # Average of the FIRST third (the early baseline).
    early = sum(chrono[:third]) / third
    # Average of the LAST third (the late baseline).
    late = sum(chrono[-third:]) / third
    # The change between them.
    delta = late - early

    # WHY thirds and not first-vs-last sample: two single readings can differ by ten points from
    # jitter, and endpoints alone report a rise whenever the last sample lands high.
    if abs(delta) < TREND_SIGNIFICANCE_PCT:
        # Change smaller than 5 points: stable.
        direction = "stable"
    # Bigger and positive: rising.
    elif delta > 0:
        direction = "rising"
    # Bigger and negative: falling.
    else:
        direction = "falling"

    # Return the statistics.
    return {
        "metric": metric,
        "window_hours": hours,
        "samples": len(values),
        "sufficient_data": True,
        # The most recent value.
        "current": chrono[-1],
        # Lowest value in the window.
        "min": round(min(values), 1),
        # Highest value in the window.
        "max": round(max(values), 1),
        # Average.
        "avg": round(sum(values) / len(values), 1),
        # 95th percentile: a value the metric is below 95% of the time (the host's own normal
        # ceiling).
        "p95": round(_percentile(values, 95), 1),
        # The early baseline.
        "baseline_early": round(early, 1),
        # The late baseline.
        "baseline_late": round(late, 1),
        "change": round(delta, 1),
        # 'rising', 'falling' or 'stable'.
        "direction": direction,
    }


# summary: trends for the four metrics worth trending, in one call.
def summary(host_id: str, hours: int = 24) -> dict:
    """Trends for every metric worth trending, in one call."""
    return {m: trend(host_id, m, hours) for m in ("cpu", "memory", "disk", "swap")}


# anomalies: findings that ONE reading cannot produce.
def anomalies(host_id: str, hours: int = 24) -> list[dict]:
    """Findings a single reading cannot produce.

    Disk is called out separately from CPU and memory: CPU spiking and settling is a Tuesday,
    but disk only ever goes one way, so a rising disk trend is a date with an outage that can
    be calculated in advance."""
    # Collect findings here.
    found = []
    # Check each metric.
    for metric in ("cpu", "memory", "disk", "swap"):
        # Compute its trend.
        t = trend(host_id, metric, hours)
        # Skip metrics without enough history.
        if not t.get("sufficient_data"):
            continue
        # A rising trend...
        if t["direction"] == "rising":
            # ...is a WARNING for memory and disk (disk only ever grows, so a rising disk is an
            # outage you can date); only INFO for CPU and swap.
            level = "WARNING" if metric in ("memory", "disk") else "INFO"
            # Add a finding.
            found.append({
                "metric": metric, "level": level, "kind": "rising_trend",
                # (Text uses '->' not an arrow character, because these strings reach Windows
                # consoles where cp1252 would crash on it.)
                # ASCII only. A '->' arrow rather than '→' because these strings reach Windows
                # consoles and log files, where the default cp1252 codec raises
                # UnicodeEncodeError on the arrow and takes the whole write down with it.
                # Human-readable detail.
                "detail": (f"{metric} has risen {t['change']}% over {hours}h "
                           f"({t['baseline_early']}% -> {t['baseline_late']}%)."),
            })
        # Another anomaly: the current value is above the host's own 95th percentile (needs at least
        # 20 samples).
        if t["current"] > t["p95"] and t["samples"] >= 20:
            found.append({
                "metric": metric, "level": "INFO", "kind": "above_baseline",
                "detail": (f"{metric} is at {t['current']}%, above its own 95th percentile "
                           f"of {t['p95']}% for the last {hours}h."),
            })
    # Return all findings.
    return found


# --- per-host thresholds ---
# --- per-host thresholds ---------------------------------------------------------------------

# get_thresholds: this host's warn/crit values, or the defaults.
def get_thresholds(host_id: str) -> dict:
    conn = get_conn()
    # Read the host_settings row.
    row = conn.execute("SELECT warn_pct, crit_pct FROM host_settings WHERE host_id = ?",
                       (host_id,)).fetchone()
    # Use the host's value if set, otherwise the default.
    warn = row["warn_pct"] if row and row["warn_pct"] is not None else DEFAULT_WARN_PCT
    crit = row["crit_pct"] if row and row["crit_pct"] is not None else DEFAULT_CRIT_PCT
    # Return floats plus a flag saying whether anything was customised.
    return {"warn": float(warn), "crit": float(crit),
            "customised": bool(row and (row["warn_pct"] is not None
                                        or row["crit_pct"] is not None))}


# set_thresholds: validate and save.
def set_thresholds(host_id: str, warn: float | None, crit: float | None,
                   notes: str | None = None) -> dict:
    # The warning level must be BELOW the critical level.
    if warn is not None and crit is not None and warn >= crit:
        raise ValueError("The warning threshold must be below the critical threshold.")
    # Each value must be a percentage greater than 0 and at most 100.
    for value in (warn, crit):
        if value is not None and not (0 < float(value) <= 100):
            raise ValueError("Thresholds must be a percentage between 0 and 100.")
    # Save in a transaction.
    with tx() as c:
        # UPSERT: INSERT, and if the host already has a row (ON CONFLICT(host_id)) UPDATE it.
        # `excluded.x` means the value that was being inserted.
        c.execute(
            "INSERT INTO host_settings (host_id, warn_pct, crit_pct, notes, updated_at) "
            "VALUES (?,?,?,?,?) ON CONFLICT(host_id) DO UPDATE SET "
            "warn_pct=excluded.warn_pct, crit_pct=excluded.crit_pct, "
            "notes=excluded.notes, updated_at=excluded.updated_at",
            (host_id, warn, crit, notes, utcnow()),
        )
    # Return the saved values.
    return get_thresholds(host_id)
