# =====================================================================================
# FILE: backend/probes.py  -  THE "SENSORS": FUNCTIONS THAT ACTUALLY READ A MACHINE (CPU, RAM, disk,
# network, processes, Windows posture)
# =====================================================================================
# KEYWORDS: psutil (cross-platform system stats library), STANDALONE module (stdlib + psutil only),
# a registry dict PROBES (name -> function), run_probe() = safe dispatcher,
#           snapshot() = one round trip of cheap probes, posture() = slow PowerShell checks,
# evaluate() = thresholds computed IN CODE (not by the LLM).
# WHO CALLS THIS: (1) agents.py tools when the target is THIS machine, (2) itops_agent.py on a
# customer server (it imports this same file), (3) transport.py over SSH (copies this file and runs
# it).
# CROSS-Q (WHY ONE STANDALONE FILE?): so there is exactly ONE definition of 'memory used' for local,
# SSH and agent targets - two copies would drift. It must not import db/agents or it could not be
# shipped to a customer.
"""Host inspection primitives — the code that actually touches a machine.

Deliberately standalone: stdlib plus psutil, no imports from the rest of this project. That
constraint is the whole point. This same file runs in two very different places —

  * inside the API process, when the target is the local host, and
  * inside `itops_agent.py` on a customer's server, where nothing else from this codebase
    exists —

and the moment it grew a dependency on `db` or `agents` it would stop being shippable to a
customer. Two files to install instead of one is a cheap price for having exactly one
implementation of "what is this machine's memory usage", rather than two that drift.

Every probe returns a plain dict, never a formatted string. Formatting for the LLM happens
server-side in `agents.py`; keeping the wire format structured means the same reading can also
go into a metrics table, a threshold comparison, or a chart without being re-parsed out of
English.
"""

# stdlib imports: platform (OS name), re (regex to pull numbers out of PowerShell text), shutil
# (find the powershell binary), subprocess (run PowerShell), datetime (uptime maths).
import platform
import re
import shutil
import subprocess
from datetime import datetime

# psutil = the one third-party dependency: reads CPU / memory / disk / network / processes the same
# way on Windows, Linux and macOS.
import psutil

# Version stamp sent in `facts` so the server can tell which probe build an agent is running.
PROBE_VERSION = "1.1.0"

# Detect Windows once at import time (cheap) - the posture probes are Windows-only.
_IS_WINDOWS = platform.system() == "Windows"
# Root of the filesystem to measure: C:\ on Windows, / elsewhere.
_ROOT = "C:\\" if _IS_WINDOWS else "/"


# ---- core resource probes: each returns a PLAIN DICT (never a formatted string) so the same
# reading can feed an LLM, a metrics table, a threshold check or a chart ----
# --- core resource probes -----------------------------------------------------------------

# cpu(): overall utilisation + per-core + core counts + load average.
def cpu() -> dict:
    # interval=0.5 = psutil samples for half a second, because CPU % is a DIFFERENCE between two
    # instants (interval=None would return 0.0 on the first call).
    overall = psutil.cpu_percent(interval=0.5)
    return {
        "percent": overall,
        # per_core with interval=None reuses the sample just taken (no extra wait).
        "per_core": psutil.cpu_percent(interval=None, percpu=True),
        # logical = hardware threads; physical = real cores (can be None on some systems).
        "logical_cores": psutil.cpu_count(),
        "physical_cores": psutil.cpu_count(logical=False),
        # load_avg only exists on Unix-like systems, so guard with hasattr (Windows has no
        # getloadavg) - returns None there.
        "load_avg": list(psutil.getloadavg()) if hasattr(psutil, "getloadavg") else None,
    }


# memory(): RAM usage. `percent` is what thresholds use; GB values are for humans (bytes / 1024**3,
# rounded).
def memory() -> dict:
    # psutil.virtual_memory() returns a named tuple: total, available, used, percent...
    m = psutil.virtual_memory()
    # `available` (not `free`) is the useful number: memory the OS could hand out, including
    # reclaimable cache.
    return {"percent": m.percent, "total_gb": round(m.total / 1024 ** 3, 2),
            "used_gb": round(m.used / 1024 ** 3, 2),
            "available_gb": round(m.available / 1024 ** 3, 2)}


# swap(): swap / pagefile usage.
def swap() -> dict:
    s = psutil.swap_memory()
    # total == 0 means no swap configured: report that explicitly so 0% is not mistaken for 'healthy
    # swap'.
    if s.total == 0:
        return {"configured": False, "percent": 0.0}
    return {"configured": True, "percent": s.percent,
            "total_mb": s.total // 1024 ** 2, "used_mb": s.used // 1024 ** 2}


# disk(): usage of the root volume only (the main disk).
def disk() -> dict:
    d = psutil.disk_usage(_ROOT)
    return {"mount": _ROOT, "percent": d.percent,
            "total_gb": round(d.total / 1024 ** 3, 2),
            "used_gb": round(d.used / 1024 ** 3, 2),
            "free_gb": round(d.free / 1024 ** 3, 2)}


# partitions(): every mounted volume with its own usage.
def partitions() -> dict:
    out = []
    # all=False skips pseudo filesystems (proc, tmpfs...) so only real disks are listed.
    for p in psutil.disk_partitions(all=False):
        # Reading a mount can fail (CD drive with no disc, permissions)...
        try:
            u = psutil.disk_usage(p.mountpoint)
            out.append({"device": p.device, "mount": p.mountpoint, "fstype": p.fstype,
                        "percent": u.percent, "total_gb": round(u.total / 1024 ** 3, 2),
                        "free_gb": round(u.free / 1024 ** 3, 2)})
        # ...so catch PermissionError/OSError per partition and report 'unreadable' instead of
        # failing the whole probe.
        except (PermissionError, OSError):
            out.append({"device": p.device, "mount": p.mountpoint, "error": "unreadable"})
    return {"partitions": out}


# disk_io(): cumulative bytes / operations read and written since boot.
def disk_io() -> dict:
    io = psutil.disk_io_counters()
    # disk_io_counters() returns None on some platforms/containers -> say 'not available' instead of
    # crashing.
    if io is None:
        return {"available": False}
    return {"available": True, "read_mb": round(io.read_bytes / 1024 ** 2, 1),
            "write_mb": round(io.write_bytes / 1024 ** 2, 1),
            "read_ops": io.read_count, "write_ops": io.write_count}


# network(): cumulative bytes sent/received plus error and drop counters (errors/drops hint at a bad
# link).
def network() -> dict:
    n = psutil.net_io_counters()
    return {"sent_mb": round(n.bytes_sent / 1024 ** 2, 1),
            "recv_mb": round(n.bytes_recv / 1024 ** 2, 1),
            "err_in": n.errin, "err_out": n.errout,
            "drop_in": n.dropin, "drop_out": n.dropout}


# connections(): count of TCP/UDP sockets grouped by state (ESTABLISHED, TIME_WAIT...).
def connections() -> dict:
    try:
        # net_connections often needs elevated privileges (esp. macOS/Linux as non-root)...
        conns = psutil.net_connections(kind="inet")
    # ...so AccessDenied is converted to a clear 'available: False' result, not an exception.
    except (psutil.AccessDenied, PermissionError):
        return {"available": False, "reason": "requires elevated privileges"}
    # Counter = a dict that counts occurrences (import is local because only this function needs
    # it).
    from collections import Counter
    # Count sockets by status; skip entries without a status.
    counts = Counter(c.status for c in conns if c.status)
    return {"available": True, "total": len(conns), "by_status": dict(counts)}


# listening_ports(): which ports the machine is listening on (open services) and which process owns
# each.
def listening_ports() -> dict:
    try:
        conns = psutil.net_connections(kind="inet")
    except (psutil.AccessDenied, PermissionError):
        return {"available": False, "reason": "requires elevated privileges"}
    out = []
    # Walk all sockets...
    for c in conns:
        # ...keep only LISTEN ones (servers waiting for connections).
        if c.status != "LISTEN":
            continue
        name = None
        # Find the owning process name from the PID (may fail if the process exited or access is
        # denied).
        if c.pid:
            try:
                name = psutil.Process(c.pid).name()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        # One row per listening socket: address, port, pid, process name.
        out.append({"ip": c.laddr.ip, "port": c.laddr.port, "pid": c.pid, "process": name})
    # Cap at 100 rows: bounded output so a busy server cannot flood the LLM / wire.
    return {"available": True, "count": len(out), "ports": out[:100]}


# interfaces(): network adapters, whether each is up, and its IPv4/IPv6 addresses.
def interfaces() -> dict:
    addrs, stats = psutil.net_if_addrs(), psutil.net_if_stats()
    out = []
    for name, addr_list in addrs.items():
        # stats may lack an adapter that addrs lists, so check membership before reading isup.
        up = stats[name].isup if name in stats else None
        ips = [a.address for a in addr_list if a.family.name in ("AF_INET", "AF_INET6")]
        out.append({"name": name, "up": up, "addresses": ips})
    return {"interfaces": out}


# top_processes(): the heaviest processes by CPU and by memory (default 5 each).
def top_processes(limit: int = 5) -> dict:
    procs = []
    # process_iter yields Process objects; asking for specific attrs makes psutil fetch them
    # efficiently in one go.
    for p in psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent"]):
        # A process can disappear or be protected between listing and reading it - swallow those two
        # errors per process.
        try:
            procs.append(p.info)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    # Sort by CPU descending and keep the top `limit`. `or 0` handles None values.
    by_cpu = sorted(procs, key=lambda x: x.get("cpu_percent") or 0, reverse=True)[:limit]
    by_mem = sorted(procs, key=lambda x: x.get("memory_percent") or 0, reverse=True)[:limit]
    # Small formatter: keep just name, pid and one rounded metric per row.
    fmt = lambda rows, key: [
        {"name": r.get("name"), "pid": r.get("pid"), key: round(r.get(key) or 0, 1)}
        for r in rows
    ]
    return {"by_cpu": fmt(by_cpu, "cpu_percent"), "by_memory": fmt(by_mem, "memory_percent")}


# process_count(): number of running processes; thread total is OPT-IN because counting threads is
# slow.
def process_count(include_threads: bool = False) -> dict:
    """Process count is free; the thread total is not.

    Measured on Windows with ~380 processes: `len(psutil.pids())` is instant, while walking
    every process for `num_threads` took **4.77 seconds** — on its own, two thirds of the
    entire snapshot's 7.4s. Each process is a separate OS handle open, query and close, and
    the cost scales with how busy the machine is, which is exactly when you least want a
    monitoring agent taking five seconds of it.

    So the thread total is opt-in. Nothing in a health check needs it: process count answers
    "is something forking out of control", and a thread total that costs five seconds to
    obtain is a worse trade than not having it."""
    # len(psutil.pids()) is instant - this is the cheap part.
    result = {"processes": len(psutil.pids())}
    # Only walk every process for thread counts when explicitly asked (measured at ~4.8 s on Windows
    # with ~380 processes). CROSS-Q: WHY opt-in? A monitoring agent must not burn seconds of a busy
    # machine.
    if include_threads:
        threads = 0
        for p in psutil.process_iter(["num_threads"]):
            try:
                threads += p.info.get("num_threads") or 0
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        result["threads"] = threads
    return result


# uptime(): time since boot, as days/hours/minutes plus total seconds.
def uptime() -> dict:
    # boot_time() is an epoch timestamp -> datetime.
    boot = datetime.fromtimestamp(psutil.boot_time())
    delta = datetime.now() - boot
    # divmod splits the remaining seconds into hours and a remainder (then minutes).
    hours, rem = divmod(delta.seconds, 3600)
    return {"days": delta.days, "hours": hours, "minutes": rem // 60,
            "boot_time": boot.isoformat(), "uptime_seconds": int(delta.total_seconds())}


# battery(): laptop battery state; servers usually have none.
def battery() -> dict:
    try:
        # sensors_battery() can raise AttributeError (platform lacks it) or return None (no battery)
        # - both mean 'present: False'.
        b = psutil.sensors_battery()
    except (AttributeError, NotImplementedError):
        return {"present": False}
    if b is None:
        return {"present": False}
    return {"present": True, "percent": b.percent, "plugged_in": b.power_plugged}


# temperature(): hardware sensor readings; many OSes (Windows) do not expose them, so unavailable is
# a normal answer.
def temperature() -> dict:
    try:
        temps = psutil.sensors_temperatures()
    except (AttributeError, NotImplementedError):
        return {"available": False, "reason": "not supported on this platform"}
    if not temps:
        return {"available": False, "reason": "no sensor exposed to the OS"}
    # Flatten {chip: [entries]} into a list of {chip, label, celsius}; skip zero/empty readings.
    readings = [{"chip": chip, "label": e.label or "core", "celsius": e.current}
                for chip, entries in temps.items() for e in entries if e.current]
    return {"available": bool(readings), "readings": readings}


# logged_in_users(): who has a session on the machine (name, terminal, since when).
def logged_in_users() -> dict:
    return {"users": [
        {"name": u.name, "terminal": u.terminal or "console",
         "since": datetime.fromtimestamp(u.started).isoformat()}
        for u in psutil.users()
    ]}


# ---- Windows posture probes: audit questions ('is it patched? any brute force?') that resource
# graphs never answer ----
# --- Windows-specific posture probes ---------------------------------------------------------
#
# These are the checks an auditor asks for and live resource graphs never answer. Each degrades
# to {"available": False} off Windows rather than raising, so the same probe set is safe to run
# Each one returns {'available': False} off Windows instead of raising, so the same probe list is
# safe to run on a Linux host.
# against a Linux host — the agent reports what it can and says so about the rest.

# _powershell(): the ONE place that runs PowerShell. Returns (ok, text).
def _powershell(script: str, timeout: int = 25) -> tuple[bool, str]:
    # Not Windows, or no powershell executable -> (False, message) so callers degrade gracefully.
    if not _IS_WINDOWS or not shutil.which("powershell"):
        return False, "PowerShell is not available on this host."
    try:
        # subprocess.run with a LIST of args (no shell=True) = no shell injection;
        # -NoProfile/-NonInteractive keep it fast and prompt-free.
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            # capture_output=True collects stdout/stderr; timeout stops a hung PowerShell;
            # shell=False is explicit about not using a shell.
            capture_output=True, text=True, timeout=timeout, shell=False,
        )
    # Timeout and missing-binary are expected failures -> returned as (False, reason).
    except subprocess.TimeoutExpired:
        return False, f"Timed out after {timeout}s."
    except FileNotFoundError:
        return False, "PowerShell not found."
    # Success: combine stdout and stderr into one stripped string.
    return True, ((proc.stdout or "") + (proc.stderr or "")).strip()


# pending_reboot(): is a reboot waiting? A server pending a reboot for weeks is an unnoticed
# incident.
def pending_reboot() -> dict:
    """A server that has been waiting to reboot for three weeks is a live incident nobody has
    noticed. Windows records this in three separate places and agrees with itself in none of
    them, so all three are checked."""
    # Windows-only check.
    if not _IS_WINDOWS:
        return {"available": False, "reason": "Windows-only check"}
    # PowerShell script: test three registry keys that signal a pending reboot; output 'PENDING:
    # ...' or 'NONE'. (Windows records this in three places, so all three are checked.)
    ok, out = _powershell(
        "$k=@("
        "'HKLM:\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Component Based Servicing\\RebootPending',"
        "'HKLM:\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\WindowsUpdate\\Auto Update\\RebootRequired',"
        "'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Session Manager\\PendingFileRenameOperations');"
        "$r=@(); foreach($p in $k){ if(Test-Path $p){$r+=$p} }; "
        "if($r.Count -gt 0){'PENDING: '+($r -join '; ')}else{'NONE'}"
    )
    # PowerShell failed -> propagate the reason.
    if not ok:
        return {"available": False, "reason": out}
    # reboot_pending = True when the output starts with PENDING.
    return {"available": True, "reboot_pending": out.startswith("PENDING"), "detail": out}


# windows_updates(): patch level - the first question in a compliance review.
def windows_updates() -> dict:
    """Patch level. The first question in any compliance review, and nothing else here
    answers it."""
    if not _IS_WINDOWS:
        return {"available": False, "reason": "Windows-only check"}
    # Get-HotFix lists installed patches; we print the count and the 3 most recent.
    ok, out = _powershell(
        "$s=(Get-HotFix | Sort-Object InstalledOn -Descending | Select-Object -First 3 "
        "| ForEach-Object { \"$($_.HotFixID) $($_.InstalledOn)\" }) -join ' | '; "
        "$c=(Get-HotFix | Measure-Object).Count; \"COUNT=$c RECENT=$s\"", timeout=40,
    )
    if not ok:
        return {"available": False, "reason": out}
    # Regex pulls the integer after COUNT= out of the text (None if the format changed).
    m = re.search(r"COUNT=(\d+)", out)
    return {"available": True, "hotfix_count": int(m.group(1)) if m else None, "detail": out}


# failed_logins(hours): failed Windows logons (Security event 4625) in the last N hours - a spike =
# brute force in progress.
def failed_logins(hours: int = 24) -> dict:
    """Security event 4625. A spike here is a brute-force attempt in progress, and no
    resource metric will ever show it."""
    if not _IS_WINDOWS:
        return {"available": False, "reason": "Windows-only check"}
    # int(hours) forces a number into the script (CROSS-Q: prevents injecting text into the
    # PowerShell command).
    ok, out = _powershell(
        f"$t=(Get-Date).AddHours(-{int(hours)}); "
        # Get-WinEvent with a filter hashtable on log + event id + start time; SilentlyContinue = no
        # error when there are none.
        "$e=Get-WinEvent -FilterHashtable @{LogName='Security';Id=4625;StartTime=$t} "
        "-ErrorAction SilentlyContinue; "
        "if($e){\"COUNT=$($e.Count)\"}else{'COUNT=0'}", timeout=40,
    )
    if not ok:
        return {"available": False, "reason": out}
    m = re.search(r"COUNT=(\d+)", out)
    # count falls back to 0 if the text could not be parsed.
    count = int(m.group(1)) if m else 0
    return {"available": True, "window_hours": hours, "failed_logins": count,
            # Honest note in the payload: reading the Security log usually needs an elevated
            # process.
            "note": "Reading the Security log usually requires an elevated process."}


# scheduled_task_failures(): tasks that ran in the last 7 days and ended with a non-zero result
# (e.g. the backup job that silently stopped).
def scheduled_task_failures() -> dict:
    """The backup job that silently stopped running three weeks ago lives here."""
    if not _IS_WINDOWS:
        return {"available": False, "reason": "Windows-only check"}
    ok, out = _powershell(
        "$f=Get-ScheduledTask | Get-ScheduledTaskInfo -ErrorAction SilentlyContinue "
        "| Where-Object { $_.LastTaskResult -ne 0 -and $_.LastRunTime -gt (Get-Date).AddDays(-7) }; "
        "if($f){ 'FAILED=' + $f.Count + ' :: ' + (($f | Select-Object -First 5 "
        "| ForEach-Object { $_.TaskName }) -join ', ') } else { 'FAILED=0' }", timeout=45,
    )
    if not ok:
        return {"available": False, "reason": out}
    m = re.search(r"FAILED=(\d+)", out)
    return {"available": True, "failed_count": int(m.group(1)) if m else 0, "detail": out}


# time_sync(): clock source / last sync (w32tm). Clock skew breaks Kerberos and log correlation.
def time_sync() -> dict:
    """Clock skew quietly breaks Kerberos authentication and makes log correlation across
    hosts meaningless. Cheap to check, invisible until it bites."""
    if not _IS_WINDOWS:
        return {"available": False, "reason": "Windows-only check"}
    # Select-String filters the w32tm output to the two useful lines.
    ok, out = _powershell("w32tm /query /status 2>&1 | Select-String 'Source|Last Successful'")
    if not ok:
        return {"available": False, "reason": out}
    # Output truncated to 600 chars to keep payloads small.
    return {"available": True, "detail": out[:600]}


# certificate_expiry(days): certificates in the machine store that expire within N days.
def certificate_expiry(days: int = 60) -> dict:
    """Certificates expire on a schedule everyone knows and nobody watches."""
    if not _IS_WINDOWS:
        return {"available": False, "reason": "Windows-only check"}
    ok, out = _powershell(
        # int(days) again guards the script from injection.
        f"$d=(Get-Date).AddDays({int(days)}); "
        "$c=Get-ChildItem Cert:\\LocalMachine\\My -ErrorAction SilentlyContinue "
        "| Where-Object { $_.NotAfter -lt $d }; "
        "if($c){ 'EXPIRING=' + $c.Count + ' :: ' + (($c | Select-Object -First 5 "
        "| ForEach-Object { \"$($_.Subject) expires $($_.NotAfter.ToString('yyyy-MM-dd'))\" }) "
        "-join '; ') } else { 'EXPIRING=0' }", timeout=35,
    )
    if not ok:
        return {"available": False, "reason": out}
    m = re.search(r"EXPIRING=(\d+)", out)
    return {"available": True, "window_days": days,
            "expiring_count": int(m.group(1)) if m else 0, "detail": out}


# facts(): static identity - hostname, OS family/version, CPU architecture, Python and probe
# version.
def facts() -> dict:
    return {"hostname": platform.node(), "os_family": platform.system(),
            "os_version": platform.release(), "machine": platform.machine(),
            "python": platform.python_version(), "probe_version": PROBE_VERSION}


# ---- registry: map a NAME to a FUNCTION so tools / agents / the API can run any probe by string
# ----
# --- registry ---------------------------------------------------------------------------------

# posture(): the six audit checks in ONE call.
def posture() -> dict:
    """The six audit-facing checks, in one round trip.

    Kept out of `snapshot()` deliberately: each shells out to PowerShell and costs seconds,
    where every probe in the snapshot is an in-process psutil read. Bundling them here means a
    full health check is two dispatches rather than seven, without making the cheap path pay
    for the expensive one."""
    # Kept OUT of snapshot() on purpose: each shells out to PowerShell (seconds), while snapshot
    # probes are in-process psutil reads. CROSS-Q: WHY separate? the cheap path should not pay for
    # the expensive one.
    # Dict comprehension: {probe_name: result} using run_probe so one failing check cannot break the
    # rest.
    return {name: run_probe(name) for name in
            ("pending_reboot", "windows_updates", "failed_logins",
             "scheduled_task_failures", "time_sync", "certificate_expiry")}


# PROBES: the registry (name -> function).
PROBES = {
    "posture": posture,
    "cpu": cpu, "memory": memory, "swap": swap, "disk": disk, "partitions": partitions,
    "disk_io": disk_io, "network": network, "connections": connections,
    "listening_ports": listening_ports, "interfaces": interfaces,
    "top_processes": top_processes, "process_count": process_count, "uptime": uptime,
    "battery": battery, "temperature": temperature, "logged_in_users": logged_in_users,
    "pending_reboot": pending_reboot, "windows_updates": windows_updates,
    "failed_logins": failed_logins, "scheduled_task_failures": scheduled_task_failures,
    "time_sync": time_sync, "certificate_expiry": certificate_expiry,
    "facts": facts,
}


# run_probe(name, **kwargs): the SAFE dispatcher - nothing escapes it as an exception.
def run_probe(name: str, **kwargs) -> dict:
    # Look up the function by name.
    fn = PROBES.get(name)
    # Unknown name -> a helpful error listing the valid names (useful to an LLM that guessed wrong).
    if fn is None:
        return {"error": f"Unknown probe '{name}'. Known: {', '.join(sorted(PROBES))}"}
    # Call it with any keyword arguments (e.g. limit=10)...
    try:
        return fn(**kwargs)
    # ...and convert ANY exception into an {'error': ...} dict. CROSS-Q: WHY? one broken probe must
    # not kill a whole health check; errors become data the agent can report.
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


# vitals(): the 3-number summary (CPU, memory, disk %) that the dashboard polls frequently.
def vitals() -> dict:
    """The three-number summary the dashboard polls."""
    return {"cpu": psutil.cpu_percent(interval=0.3),
            "memory": psutil.virtual_memory().percent,
            "disk": psutil.disk_usage(_ROOT).percent}


# snapshot(): every CHEAP probe in a single call.
def snapshot() -> dict:
    """Everything cheap, in one round trip.

    This is why remote health checks are viable at all: dispatching 21 individual jobs to an
    agent would mean 21 poll cycles and the better part of a minute. One snapshot is one
    round trip, and the expensive PowerShell probes stay opt-in."""
    # WHY (cross-Q): 21 separate remote jobs would mean 21 agent poll cycles (~a minute); one
    # snapshot = one round trip.
    return {name: run_probe(name) for name in
            ("facts", "cpu", "memory", "swap", "disk", "partitions", "disk_io", "network",
             "connections", "top_processes", "process_count", "uptime", "battery",
             "temperature", "logged_in_users", "interfaces")}


# ---- threshold evaluation: findings are computed in PYTHON, then handed to the LLM pre-classified
# ----
# --- threshold evaluation -----------------------------------------------------------------
#
# WHY (cross-Q): an LLM asked to compare numbers can state a wrong comparison fluently (observed:
# '80.7% is above the 85% threshold'). So code decides OK/WARNING/CRITICAL; the model only explains.
# Comparing a number to a threshold is arithmetic, and an LLM asked to do arithmetic will
# eventually get it wrong in a way that reads perfectly fluently. Observed in testing: a model
# handed 80.7% and a stated 85% threshold reported "80.7%, which is above the warning threshold
# of 85%" — confidently, in an otherwise correct report.
#
# So the model is not asked. Findings are computed here, in Python, and handed to it
# pre-classified; its job is to explain them, which is the part it is actually good at.

# Defaults: warn at 85%, critical at 95%.
DEFAULT_THRESHOLDS = {"warn": 85.0, "crit": 95.0}


# _level(): the actual comparison - >= crit is CRITICAL, >= warn is WARNING, else OK.
def _level(value: float, warn: float, crit: float) -> str:
    if value >= crit:
        return "CRITICAL"
    if value >= warn:
        return "WARNING"
    return "OK"


# evaluate(): turn a snapshot dict into a list of explicit findings + an overall status. Pure and
# deterministic (same input -> same output).
def evaluate(snap: dict, thresholds: dict | None = None) -> dict:
    """Turn a snapshot into explicit findings. Pure, deterministic, no model involved."""
    # Merge caller thresholds over the defaults (later keys win).
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    # Force floats so strings from JSON cannot break comparisons.
    warn, crit = float(t["warn"]), float(t["crit"])
    findings = []

    # Loop over the three headline metrics: CPU, memory and disk.
    for key, label in (("cpu", "CPU"), ("memory", "Memory"), ("disk", "Disk")):
        # `or {}` protects against a missing/None block.
        block = snap.get(key) or {}
        pct = block.get("percent")
        # Only numeric values count (isinstance check) - an error dict has no percent.
        if isinstance(pct, (int, float)):
            findings.append({"metric": key, "label": label, "value": pct,
                             "level": _level(pct, warn, crit),
                             "threshold_warn": warn, "threshold_crit": crit})

    # Swap counts only when swap is actually configured.
    swap = snap.get("swap") or {}
    if swap.get("configured") and isinstance(swap.get("percent"), (int, float)):
        findings.append({"metric": "swap", "label": "Swap", "value": swap["percent"],
                         "level": _level(swap["percent"], warn, crit),
                         "threshold_warn": warn, "threshold_crit": crit})

    # Partitions: only report ones already at/above the warning level (keeps the list short).
    for part in (snap.get("partitions") or {}).get("partitions", []):
        pct = part.get("percent")
        if isinstance(pct, (int, float)) and pct >= warn:
            findings.append({"metric": "partition", "label": f"Partition {part.get('mount')}",
                             "value": pct, "level": _level(pct, warn, crit),
                             "threshold_warn": warn, "threshold_crit": crit})

    # Boolean posture findings: present = a WARNING (no threshold).
    # Posture findings are boolean, not thresholded — present means not OK.
    reboot = snap.get("pending_reboot") or {}
    if reboot.get("available") and reboot.get("reboot_pending"):
        findings.append({"metric": "pending_reboot", "label": "Pending reboot",
                         "value": True, "level": "WARNING"})

    # Failed scheduled tasks > 0 -> WARNING.
    tasks = snap.get("scheduled_task_failures") or {}
    if tasks.get("available") and (tasks.get("failed_count") or 0) > 0:
        findings.append({"metric": "scheduled_task_failures", "label": "Failed scheduled tasks",
                         "value": tasks["failed_count"], "level": "WARNING"})

    # Expiring certificates > 0 -> WARNING.
    certs = snap.get("certificate_expiry") or {}
    if certs.get("available") and (certs.get("expiring_count") or 0) > 0:
        findings.append({"metric": "certificate_expiry", "label": "Certificates expiring",
                         "value": certs["expiring_count"], "level": "WARNING"})

    # 10 or more failed logins in the window -> WARNING (a small number is normal noise).
    logins = snap.get("failed_logins") or {}
    if logins.get("available") and (logins.get("failed_logins") or 0) >= 10:
        findings.append({"metric": "failed_logins", "label": "Failed logon attempts",
                         "value": logins["failed_logins"], "level": "WARNING"})

    # List the checks that could not run (available is False) so the report can say what was NOT
    # checked.
    unavailable = [k for k, v in snap.items()
                   if isinstance(v, dict) and v.get("available") is False]

    # Overall status = worst level among findings (CRITICAL > WARNING > HEALTHY).
    levels = [f["level"] for f in findings]
    overall = "CRITICAL" if "CRITICAL" in levels else "WARNING" if "WARNING" in levels else "HEALTHY"
    # Return findings + status + unavailable checks + the thresholds used.
    return {"overall_status": overall, "findings": findings,
            "checks_unavailable": unavailable, "thresholds": t}


# Script mode: `python3 probes.py snapshot` prints JSON. The SSH transport copies this single file
# to a server and runs it, instead of maintaining a second shell implementation (parsing
# `top`/`free`) that could disagree with this one.
if __name__ == "__main__":
    # Runnable standalone so the SSH transport can copy this one file to a target and execute
    # it there, instead of maintaining a second implementation in shell that parses `top` and
    # `free` and disagrees with this one about what "memory used" means.
    #
    #     python3 probes.py snapshot
    #     python3 probes.py cpu
    # Local aliases (_json, _sys) keep the module namespace clean when it is imported.
    import json as _json
    import sys as _sys

    # First CLI argument chooses what to run (default snapshot).
    _what = _sys.argv[1] if len(_sys.argv) > 1 else "snapshot"
    # Print one line of JSON to stdout (the caller parses it).
    print(_json.dumps(snapshot() if _what == "snapshot" else run_probe(_what)))
