# =====================================================================================
# FILE: agents.py  -  THE THREE SPECIALIST ReAct AGENTS AND THEIR 33 TOOLS (CV keywords)
# =====================================================================================
# WHAT IT IS: the model (Groq, Llama 3.3 70B), the TOOLS (plain Python functions the model may call)
# and three
# ReAct agents built from them. Read this file in this order:
#   1) line ~20  `llm`  the one shared model
#   2) line ~24  @tool functions  = the System Health tools (psutil readings, a fixed allow-list of
# diagnostics)
#   3) line ~278 the AST SANDBOX  (_validate_ast + _exec_in)  = how model-written code is made safe
#   4) line ~552 System Health agent   (18 tools)  READ-ONLY
#   5) line ~609 Log Analyzer agent     (7 tools)  READ-ONLY + a path guard so it can never read
# .env
#   6) line ~863 Backup & DR agent      (8 tools)  the ONLY agent that can change anything
# KEYWORDS: ReAct (reason + act loop), create_react_agent, @tool (docstring = what the model reads),
# system
#           prompt, allow-list, shell=False, AST sandbox, defence in depth, least privilege, self-
# expanding tools,
#           Groq, Llama 3.3 70B, temperature 0.
# NOTE: this module also has Windows-specific pieces (C:\ disk path, a Windows diagnostic menu). The
# host-aware,
#       cross-platform path is health_agent.py + probes.py + transport.py.
# ast: Python's own syntax-tree parser. Used to INSPECT model-written code before running it (the
# sandbox).
# CROSS-Q (brief) - AGENTS: WHY LangChain @tool functions + a ReAct agent?  A: the model decides
# WHICH read-only probe to call and in what order, observes the text result, and repeats until it
# can write the report (reason + act loop); each tool is plain Python the LLM can't change. WHY
# temperature 0?  A: repeatable behaviour. WHY return strings (errors included)?  A: the LLM reads
# tool output as text, so a clear message ('Access denied - run as administrator') lets it explain a
# gap instead of crashing the run. WHY three agents (health, log, backup) and not one?  A: least
# privilege and focus - only Backup & DR has tools that change anything; each agent gets a small,
# relevant tool list and its own prompt. WHY an allow-list of diagnostic commands?  A: the model
# picks a NAME from a fixed menu; it can never type a command.
# CROSS-Q (brief) - SANDBOX: WHY an AST allow-list (deny by default) and not a substring blocklist?
# A: blocklists are routinely bypassed; parsing the code and permitting only listed node types means
# anything unforeseen is rejected. WHY restricted builtins + proxied os + secret-hiding environ?  A:
# shrink what permitted syntax can reach. WHY a thread with a timeout?  A: so a runaway loop can't
# hang the request. WHY one _exec_in for all domains?  A: the security boundary has one
# implementation to keep correct.
# HONEST LIMITS (say these yourself): (1) it is NOT a true sandbox - no memory/CPU cap, and Python
# can't kill a thread, so after the 10 s timeout the daemon thread may keep running; (2) the allow-
# list limits Python SYNTAX and builtins, not what the permitted libraries can do: from reading the
# code, calls such as psutil.Process(pid).terminate() use only allowed node types and aren't in the
# blocklist, and os.walk/listdir can read directory names; (3) it targets a single-user local tool -
# real multi-tenant execution would need a container/VM (the comment above _BLOCKED says so).
import ast
# hashlib: SHA-256 checksums of backup files (integrity manifest).
import hashlib
# json: custom-tool storage and backup manifests.
import json
# os: files, paths, environment.
import os
# platform: OS information exposed to the sandbox.
import platform
# re: regular expressions (argument validation, log searching).
import re
# shutil: copy and delete folders for the Backup agent.
import shutil
# subprocess: runs the allow-listed diagnostic commands.
import subprocess
# threading: runs sandboxed code in a thread so it can be timed out.
import threading
# types: part of the sandbox helpers.
import types as _types
# psutil: cross-platform library that reads CPU, memory, disk, network and processes from the OS.
import psutil
# datetime: timestamps, backup ages.
from datetime import datetime, timedelta
# dotenv: loads GROQ_API_KEY from the .env file into the environment.
from dotenv import load_dotenv
# ChatGroq: LangChain's wrapper for the Groq API (very fast LLM inference).
from langchain_groq import ChatGroq
# tool decorator and StructuredTool: turn a Python function into something the model can CALL.
from langchain_core.tools import tool, StructuredTool
# Message types: SystemMessage (instructions) and HumanMessage (the question).
from langchain_core.messages import HumanMessage, SystemMessage
# create_react_agent: LangGraph's prebuilt ReAct loop.
from langgraph.prebuilt import create_react_agent

# Read GROQ_API_KEY (and other settings) from .env into the process environment.
load_dotenv()
# THE MODEL: Llama 3.3 70B on Groq. temperature=0 makes answers as repeatable as possible. All three
# agents share this one object.
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# TOOLS: each @tool function below is one thing the model is ALLOWED to do. This list is the agent's
# whole permission set.
# ---------- TOOLS the agent is allowed to use ----------

# @tool turns the function into a LangChain tool. The DOCSTRING becomes the description the model
# reads to decide when to call it.
@tool
def get_cpu_usage() -> str:
    """Returns the current CPU usage as a percentage, plus per-core breakdown."""
    # psutil.cpu_percent(interval=1) measures CPU over 1 s (an instant reading would be
    # meaningless).
    overall = psutil.cpu_percent(interval=1)
    # Per-core percentages (interval=None reuses the previous measurement).
    per_core = psutil.cpu_percent(interval=None, percpu=True)
    core_str = ", ".join(f"Core{i}: {v}%" for i, v in enumerate(per_core))
    # Tools return PLAIN TEXT because that is what goes back into the model's context.
    return f"CPU usage: {overall}% overall | Per-core: [{core_str}]"

# Next tool: memory.
@tool
def get_memory_usage() -> str:
    """Returns the current memory (RAM) usage."""
    # virtual_memory() gives total, used and percent.
    mem = psutil.virtual_memory()
    # Integer division by 1024**3 converts bytes to gigabytes.
    return f"Memory usage: {mem.percent}% ({mem.used // (1024**3)} GB of {mem.total // (1024**3)} GB used)"

# Next tool: disk usage.
@tool
def get_disk_usage() -> str:
    """Returns the current disk usage of the main drive."""
    # Windows path (C:\). On Linux/macOS this would be '/'. The host-aware version (probes.py)
    # handles both.
    disk = psutil.disk_usage("C:\\")   # use "/" instead of "C:\\" on Mac/Linux
    return f"Disk usage: {disk.percent}% ({disk.used // (1024**3)} GB of {disk.total // (1024**3)} GB used)"

# Next tool: swap (overflow memory used when RAM is full).
@tool
def get_swap_usage() -> str:
    """Returns swap / virtual memory usage. Swap is overflow space used when RAM is full."""
    swap = psutil.swap_memory()
    # total == 0 means no swap is configured.
    if swap.total == 0:
        return "Swap: not configured on this system."
    return (f"Swap usage: {swap.percent}% "
            f"({swap.used // (1024**2)} MB of {swap.total // (1024**2)} MB used)")

# Next tool: network traffic counters.
@tool
def get_network_stats() -> str:
    """Returns network traffic stats: bytes sent/received and any errors or dropped packets."""
    net = psutil.net_io_counters()
    # Convert bytes to megabytes (divide by 1024**2).
    mb_sent = net.bytes_sent / (1024**2)
    mb_recv = net.bytes_recv / (1024**2)
    # One readable line: totals plus error and dropped-packet counters (non-zero counters hint at
    # network trouble).
    return (f"Network — Sent: {mb_sent:.1f} MB | Received: {mb_recv:.1f} MB | "
            f"Errors (in/out): {net.errin}/{net.errout} | "
            f"Dropped packets (in/out): {net.dropin}/{net.dropout}")

# @tool wraps the function as a LangChain tool: its name, DOCSTRING (what the LLM reads to decide
# when to call it) and type hints form the tool's schema.
@tool
def get_active_connections() -> str:
    """Returns the count of active network connections grouped by status (ESTABLISHED, LISTEN, etc.)."""
    # Listing connections can need administrator rights.
    try:
        conns = psutil.net_connections(kind="inet")
    # No permission -> return a readable message (the LLM passes it on) instead of crashing.
    except psutil.AccessDenied:
        return "Access denied — run as administrator to read connection list."
    # Counter tallies how many connections are in each state (ESTABLISHED, LISTEN, TIME_WAIT...).
    from collections import Counter
    counts = Counter(c.status for c in conns if c.status)
    # Build 'STATE: count' text sorted by state name.
    summary = ", ".join(f"{status}: {n}" for status, n in sorted(counts.items()))
    return f"Active network connections: {len(conns)} total | {summary}"

@tool
def get_top_processes() -> str:
    """Returns the top 5 processes consuming the most CPU and the top 5 consuming the most RAM."""
    # Collect info dicts for every process.
    procs = []
    # process_iter(fields) yields each process with those fields pre-fetched (faster than asking one
    # by one).
    for p in psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent"]):
        # A process can exit or deny access mid-iteration: skip it.
        try:
            procs.append(p.info)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    # Top 5 by CPU %, highest first (None counts as 0).
    top_cpu = sorted(procs, key=lambda x: x["cpu_percent"] or 0, reverse=True)[:5]
    # Top 5 by memory %.
    top_mem = sorted(procs, key=lambda x: x["memory_percent"] or 0, reverse=True)[:5]
    # Format each list as 'name (value%)' joined with ' | '.
    cpu_str = " | ".join(f"{p['name']} ({p['cpu_percent']}%)" for p in top_cpu)
    mem_str = " | ".join(f"{p['name']} ({p['memory_percent']:.1f}%)" for p in top_mem)
    return f"Top CPU: [{cpu_str}]\nTop RAM: [{mem_str}]"

@tool
def get_system_uptime() -> str:
    """Returns how long the computer has been running since its last restart."""
    # Boot time (epoch seconds) -> datetime.
    boot_time = datetime.fromtimestamp(psutil.boot_time())
    # Uptime = now - boot time (a timedelta).
    uptime = datetime.now() - boot_time
    days = uptime.days
    # divmod splits the leftover seconds into whole hours and the remainder; minutes = remainder //
    # 60.
    hours, remainder = divmod(uptime.seconds, 3600)
    minutes = remainder // 60
    # Readable result with the last boot time.
    return (f"System uptime: {days}d {hours}h {minutes}m "
            f"(last boot: {boot_time.strftime('%Y-%m-%d %H:%M')})")

@tool
def get_disk_io() -> str:
    """Returns disk read/write activity — how much data is being read from and written to the disk."""
    io = psutil.disk_io_counters()
    # Some systems expose no disk counters (None).
    if io is None:
        return "Disk I/O counters not available on this system."
    # Total bytes read/written since boot, converted to MB.
    read_mb  = io.read_bytes  / (1024**2)
    write_mb = io.write_bytes / (1024**2)
    return (f"Disk I/O — Total read: {read_mb:.1f} MB | Total written: {write_mb:.1f} MB | "
            f"Read ops: {io.read_count} | Write ops: {io.write_count}")

@tool
def get_cpu_temperature() -> str:
    """Returns CPU temperature if the hardware sensor is accessible."""
    # Temperature sensors are platform-specific, so wrap in try/except.
    try:
        temps = psutil.sensors_temperatures()
        # No sensors found: common on Windows without extra drivers.
        if not temps:
            return "CPU temperature: sensor not available on this system (common on Windows without third-party drivers)."
        # Flatten chips and their entries into 'chip/label: value C' strings.
        results = []
        for chip, entries in temps.items():
            for entry in entries:
                if entry.current:
                    results.append(f"{chip}/{entry.label or 'core'}: {entry.current}°C")
        return "CPU temperatures: " + (", ".join(results) if results else "no readings available")
    # psutil.sensors_temperatures() doesn't exist on every OS.
    except AttributeError:
        return "CPU temperature: psutil.sensors_temperatures() not supported on this OS."

@tool
def get_running_processes_count() -> str:
    """Returns total number of running processes and threads on the system."""
    # Number of process ids.
    proc_count = len(psutil.pids())
    # Sum thread counts over all processes (skipping missing values).
    thread_count = sum(p.num_threads() for p in psutil.process_iter(["num_threads"])
                       if p.info.get("num_threads"))
    return f"Running processes: {proc_count} | Total threads: {thread_count}"

@tool
def check_service_status(service_name: str) -> str:
    # Windows services only (the tool description says so).
    """Checks whether a named Windows service is running. Input: the exact service name (e.g. 'wuauserv', 'Spooler')."""
    try:
        # psutil.win_service_get exists only on Windows -> AttributeError elsewhere.
        svc = psutil.win_service_get(service_name)
        info = svc.as_dict()
        return (f"Service '{service_name}': status={info['status']}, "
                f"start_type={info['start_type']}, "
                f"pid={info.get('pid', 'N/A')}")
    # Not Windows.
    except AttributeError:
        return "Service checks are only supported on Windows."
    # Unknown service name.
    except psutil.NoSuchProcess:
        return f"Service '{service_name}' not found."
    # Anything else: return the error text.
    except Exception as e:
        return f"Could not check service '{service_name}': {e}"

@tool
def get_battery_status() -> str:
    """Returns battery percentage, plugged-in status, and time remaining (laptops only)."""
    try:
        # Battery info (None on desktops).
        batt = psutil.sensors_battery()
    # Not supported on this OS.
    except AttributeError:
        return "Battery status: not supported on this system."
    # No battery detected.
    if batt is None:
        return "Battery status: no battery detected (desktop system)."
    # Plugged in or on battery?
    plugged = "plugged in" if batt.power_plugged else "on battery"
    # psutil uses special values for 'unlimited' / 'unknown' remaining time.
    if batt.secsleft in (psutil.POWER_TIME_UNLIMITED, psutil.POWER_TIME_UNKNOWN, -1, -2):
        remaining = "unknown"
    else:
        # Remaining time as hours and minutes.
        remaining = f"{batt.secsleft // 3600}h {(batt.secsleft % 3600) // 60}m remaining"
    return f"Battery: {batt.percent}% ({plugged}, {remaining})"

@tool
def get_logged_in_users() -> str:
    """Returns the list of users currently logged into the system and their session start times."""
    # Logged-in sessions from psutil.
    users = psutil.users()
    if not users:
        return "No logged-in users found."
    # One line per user: name, terminal and session start time.
    lines = [
        f"{u.name} on {u.terminal or 'console'} since "
        f"{datetime.fromtimestamp(u.started).strftime('%Y-%m-%d %H:%M')}"
        for u in users
    ]
    return "Logged-in users:\n" + "\n".join(lines)

@tool
def get_network_interfaces() -> str:
    """Returns every network interface (adapter) and its IP addresses, plus which ones are up."""
    # Addresses and up/down stats per interface.
    addrs = psutil.net_if_addrs()
    stats = psutil.net_if_stats()
    lines = []
    for name, addr_list in addrs.items():
        # Interface state: True (UP), False (DOWN) or unknown.
        state = stats[name].isup if name in stats else None
        state_str = "UP" if state else "DOWN" if state is False else "unknown"
        # Keep only IPv4 / IPv6 addresses.
        ips = [a.address for a in addr_list if a.family.name in ("AF_INET", "AF_INET6")]
        lines.append(f"{name} [{state_str}]: {', '.join(ips) if ips else 'no IP'}")
    return "Network interfaces:\n" + "\n".join(lines)

# Example of a defensive tool: listening ports and which process owns each.
@tool
def get_listening_ports() -> str:
    """Returns all ports currently in LISTEN state and the process name/PID bound to each."""
    try:
        # net_connections lists sockets; kind='inet' means IPv4 and IPv6.
        conns = psutil.net_connections(kind="inet")
    # Some OSes need administrator rights to see other processes' sockets: return a clear message
    # instead of crashing.
    except psutil.AccessDenied:
        return "Access denied — run as administrator to read listening ports."
    # Keep only sockets in the LISTEN state (servers waiting for connections).
    listening = [c for c in conns if c.status == "LISTEN"]
    if not listening:
        return "No listening ports found."
    lines = []
    # For each listening socket, find the owning process name (if any).
    for c in listening:
        proc_name = "unknown"
        # Not every socket has an owning process id.
        if c.pid:
            try:
                # Look up the process name from its pid.
                proc_name = psutil.Process(c.pid).name()
            # The process may have exited or be protected: ignore.
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        lines.append(f"{c.laddr.ip}:{c.laddr.port} — {proc_name} (pid {c.pid})")
    return f"Listening ports ({len(lines)}):\n" + "\n".join(lines)

# ALLOW-LIST of diagnostic commands (SECURITY). The model can pick a command NAME from this menu but
# can never type its own command.
# ---------- Fixed-allowlist diagnostic commands ----------
# Every entry is an argv LIST, never a shell string, so there is no shell-injection surface.
# Every entry is a real argv list (never a shell string), so there is no shell-injection
# surface even for the entries that splice in a caller-supplied, regex-validated argument.
# Regex for the only extra argument allowed (hostname or IP for ping/nslookup): letters, digits,
# dot, dash, underscore, 1-64 chars.
_DIAG_ARG_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")

# Dictionary: command name -> (argv list, needs_argument?).
_DIAG_COMMANDS = {
    # ipconfig /all: full network adapter details (Windows).
    "ipconfig":        (["ipconfig", "/all"], False),
    "netstat":         (["netstat", "-ano"], False),
    "tasklist":        (["tasklist"], False),
    "systeminfo":      (["systeminfo"], False),
    # More fixed commands: ARP table, routing table, drivers and Wi-Fi status (all read-only; every
    # entry is a fixed argv list, no shell).
    "arp":             (["arp", "-a"], False),
    "route":           (["route", "print"], False),
    "driverquery":     (["driverquery"], False),
    "wifi_status":     (["netsh", "wlan", "show", "interfaces"], False),
    # A PowerShell call with a FIXED command string: -NoProfile for speed, no user input is ever
    # spliced in.
    "defender_status": (["powershell", "-NoProfile", "-Command",
                          "Get-MpComputerStatus | Select-Object AntivirusEnabled,"
                          "RealTimeProtectionEnabled,AntivirusSignatureLastUpdated | Format-List"], False),
    "firewall_status": (["netsh", "advfirewall", "show", "allprofiles", "state"], False),
    # recent_errors: a FIXED PowerShell command that reads the last 5 System-log events.
    "recent_errors":   (["powershell", "-NoProfile", "-Command",
                          "Get-WinEvent -LogName System -MaxEvents 5 -ErrorAction SilentlyContinue "
                          "| Select-Object TimeCreated,LevelDisplayName,Message | Format-List"], False),
    # ping and nslookup are the only two that accept an argument, validated by the regex above.
    # The boolean (second tuple item) says whether the command accepts the validated argument.
    "ping":            (["ping", "-n", "2"], True),
    "nslookup":        (["nslookup"], True),
}

# The tool the model uses to run one of the menu commands.
@tool
# Two parameters: the command name, and an optional hostname/IP.
def run_diagnostic_command(command: str, argument: str = "") -> str:
    """Runs a fixed Windows diagnostic command. command: ipconfig, netstat, tasklist,
    systeminfo, arp, route, driverquery, wifi_status, defender_status, firewall_status,
    recent_errors, ping, nslookup. argument: hostname/IP, only for ping/nslookup."""
    # Look the name up in the allow-list.
    entry = _DIAG_COMMANDS.get(command)
    # Unknown name: tell the model the valid options.
    if entry is None:
        return f"Unknown command '{command}'. Valid options: {', '.join(sorted(_DIAG_COMMANDS))}."
    # Unpack the argv list and whether it needs an argument.
    argv, needs_arg = entry
    # Only ping/nslookup need one.
    if needs_arg:
        # VALIDATE the argument with the regex before it goes anywhere near a process.
        if not argument or not _DIAG_ARG_RE.match(argument):
            return "This command requires a valid hostname/IP argument (letters, digits, '.', '-', '_' only)."
        # Append the validated argument as ONE separate argv item (so it cannot become a second
        # command).
        argv = argv + [argument]
    # Run it with a 15 s timeout.
    try:
        # shell=False: no shell parsing. capture_output collects stdout/stderr as text.
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=15, shell=False)
    # Program not found on this OS.
    except FileNotFoundError:
        return f"Command '{argv[0]}' is not available on this system."
    # Took longer than 15 s.
    except subprocess.TimeoutExpired:
        return f"'{command}' timed out after 15 seconds."
    # Combine stdout and stderr.
    output = (proc.stdout or "") + (proc.stderr or "")
    # Return at most 4,000 characters, so a huge output cannot fill the model's context.
    return output.strip()[:4000] or f"'{command}' produced no output (exit code {proc.returncode})."

@tool
def get_disk_partitions() -> str:
    # Partitions: one line per drive with usage in GB.
    """Lists all disk partitions/drives and their usage (useful when there are multiple drives)."""
    parts = psutil.disk_partitions(all=False)
    lines = []
    # Walk each partition.
    for p in parts:
        try:
            usage = psutil.disk_usage(p.mountpoint)
            lines.append(
                f"{p.device} ({p.fstype}) at {p.mountpoint}: "
                f"{usage.percent}% used — {usage.used // (1024**3)} GB / {usage.total // (1024**3)} GB"
            )
        # Optical/removable drives can raise PermissionError: report instead of crash.
        except PermissionError:
            lines.append(f"{p.device}: permission denied (likely CD/removable drive)")
    return "Disk partitions:\n" + "\n".join(lines)

# SELF-EXPANDING TOOLS + THE SANDBOX. The agent may WRITE a small Python snippet when no tool fits,
# and even SAVE it as a new tool. Everything below is how that is made safe.
# ---------- Self-expanding custom check tools ----------
#
# Defense in depth, in order:
#  1. AST validation (_validate_ast) — the real boundary. Rejects imports, defs, dunder
#     attribute access (blocks the classic `().__class__.__base__.__subclasses__()` sandbox
#     escape) and any name not on an explicit allow-list, *before* the code ever runs.
#  2. A restricted __builtins__ dict with no exec/eval/compile/open/getattr/__import__ — even
#     if something slipped past step 1, the names simply aren't there to call.
#  3. `os` is replaced by a read-only proxy exposing only inspection helpers (no os.system,
#     os.remove, etc. — those attributes don't exist on the proxy at all, so there is nothing
#     for a bypass to call). os.environ is exposed as a *copy* with anything that looks like a
#     secret (KEY/SECRET/TOKEN/PASSWORD/CREDENTIAL) redacted, since the real process env holds
#     GROQ_API_KEY.
#  4. A short substring pre-filter catches obvious junk cheaply before we even parse.
#  5. A daemon-thread timeout bounds runaway loops.
# None of these layers is sufficient alone (see the research this was based on — substring
# blocklists and RestrictedPython-style checks are routinely bypassed on their own); together
# they're the right amount of isolation for a single-user local tool. True untrusted/multi-tenant
# (honest limit) real untrusted or multi-tenant execution would need a container/VM sandbox such as
# Docker, E2B or gVisor.
# execution would need a real container/VM sandbox (Docker, E2B, gVisor) instead.

# Access to Python's builtins module, used to build the restricted builtins table.
import builtins as _builtins_mod
# collections.Counter is handed to snippets as a helper.
import collections as _collections

# LAYER 4: a cheap SUBSTRING PRE-FILTER. Obvious junk (open(, subprocess, requests...) is rejected
# before any parsing.
_BLOCKED = [
    # Substring patterns rejected before parsing (cheap first filter; NOT the real boundary).
    "open(", "__import__(", "subprocess", "os.system", "os.popen",
    "shutil", "requests", "urllib", "http.client", "socket.connect",
    "socket.bind", "eval(", "compile(", "exec(",
]

# LAYER 2: the ONLY builtins a snippet may use. Everything else (exec, eval, open, getattr,
# __import__) is simply not there.
_ALLOWED_BUILTINS = {
    # Allowed builtins: basic types and pure helpers only.
    "len", "str", "int", "float", "bool", "list", "dict", "tuple", "set",
    "sorted", "reversed", "round", "min", "max", "sum", "abs",
    "range", "enumerate", "zip", "isinstance", "type", "print",
    "format", "repr", "any", "all",
}
# Build the restricted builtins dictionary from that list.
_SAFE_BUILTINS = {k: getattr(_builtins_mod, k) for k in _ALLOWED_BUILTINS}

# Environment variable names containing these words are hidden from snippets, because the real
# environment holds GROQ_API_KEY.
_SECRET_ENV_MARKERS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "PWD", "CREDENTIAL")


# LAYER 3: _SafeOS is a READ-ONLY PROXY for the os module: only inspection helpers exist on it.
class _SafeOS:
    """Read-only subset of the os module — inspection helpers only, nothing that writes,
    deletes, spawns processes, or touches the raw (secret-bearing) environment."""
    # os.path is safe (string manipulation).
    path = os.path
    sep = os.sep
    linesep = os.linesep
    name = os.name
    # cpu_count, getcwd, listdir, getlogin and walk are read-only.
    cpu_count = staticmethod(os.cpu_count)
    getcwd = staticmethod(os.getcwd)
    listdir = staticmethod(os.listdir)
    getlogin = staticmethod(os.getlogin)
    # os.walk can list directory names (read-only, but it does reveal the file layout).
    walk = staticmethod(os.walk)

    # A property, so `os.environ` is computed on access.
    @property
    # Returns a COPY of the environment, never the real one.
    def environ(self) -> dict:
        return {
            # Keep only variables whose names do NOT contain KEY, SECRET, TOKEN, PASSWORD, PWD or
            # CREDENTIAL.
            k: v for k, v in os.environ.items()
            if not any(marker in k.upper() for marker in _SECRET_ENV_MARKERS)
        }


# One shared instance of the proxy.
_safe_os = _SafeOS()

# The GLOBALS a snippet starts with: restricted builtins plus psutil, the safe os, platform,
# datetime, re and Counter. No imports are allowed, so these are all it gets.
# Everything a snippet may use by name: restricted builtins, psutil, the safe os proxy, platform,
# datetime, re and Counter.
_SAFE_GLOBALS: dict = {
    "__builtins__": _SAFE_BUILTINS,
    "psutil":   psutil,
    "os":       _safe_os,
    "platform": platform,
    "datetime": datetime,
    "re":       re,
    "Counter":  _collections.Counter,
}

# Names that must never resolve inside a snippet (exec, eval, open, getattr, vars...). Catches
# tricks like comprehensions or shadowed names.
# Names that must never resolve inside a snippet even though they aren't builtins we handed
# out — catches attempts to reach them via comprehension tricks or shadowed imports.
_BLOCKED_NAMES = {
    "exec", "eval", "compile", "open", "__import__", "input", "getattr", "setattr",
    "delattr", "vars", "globals", "locals", "dir", "help", "breakpoint", "exit", "quit",
    "memoryview", "__builtins__",
}

# LAYER 1 (the REAL boundary): a DENY-BY-DEFAULT ALLOW-LIST of syntax-tree node types. Anything not
# listed (imports, function/class definitions, with, global, lambda, try-finally tricks...) is
# rejected.
_ALLOWED_AST_NODES = (
    # ALLOWED NODE TYPES: statements (assignment, expression), names/constants/calls/attributes,
    # containers, operators, simple control flow and comprehensions. NOT allowed: import,
    # def/class/lambda, with, global/nonlocal/del, await, raise, return.
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign,
    ast.Load, ast.Store, ast.Name, ast.Constant, ast.Call, ast.Attribute,
    ast.Subscript, ast.Slice,
    ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.And, ast.Or, ast.Not, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.UAdd, ast.USub,
    ast.If, ast.IfExp, ast.For, ast.While, ast.Break, ast.Continue, ast.Pass,
    ast.comprehension, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp,
    ast.JoinedStr, ast.FormattedValue, ast.Starred, ast.keyword, ast.Try, ast.ExceptHandler,
)


# _validate_ast: returns an error text if the snippet does anything outside the allowed subset,
# otherwise None.
def _validate_ast(code: str) -> str | None:
    """Returns an error string if the snippet does anything outside the allowed subset,
    or None if it's clean. This is the actual security boundary, not the substring list."""
    # Parse the model's code into a syntax tree WITHOUT running it.
    # Parse only; nothing runs at this stage.
    try:
        tree = ast.parse(code, mode="exec")
    # Invalid Python: report the syntax error.
    except SyntaxError as exc:
        return f"syntax error: {exc}"
    # Walk every node in the tree.
    for node in ast.walk(tree):
        # No imports at all.
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return "imports are not allowed"
        # No defining functions, classes or lambdas.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return "defining functions/classes/lambdas is not allowed"
        # No `with` statements (no file or resource handling).
        if isinstance(node, (ast.With, ast.AsyncWith)):
            return "'with' statements are not allowed"
        # No global, nonlocal or del.
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.Delete)):
            return "global/nonlocal/del are not allowed"
        # No attribute whose name starts with two underscores. This blocks the classic sandbox
        # escape ().__class__.__base__.__subclasses__().
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"access to dunder attribute '{node.attr}' is not allowed"
        # No use of the blocked names (exec, eval, open, getattr...).
        if isinstance(node, ast.Name) and node.id in _BLOCKED_NAMES:
            return f"use of '{node.id}' is not allowed"
        # Finally: the node type must be on the allow-list, otherwise reject.
        if not isinstance(node, _ALLOWED_AST_NODES):
            return f"disallowed syntax: {type(node).__name__}"
    # Clean: return None (no error).
    return None


# _exec_in: the ONE function that runs a snippet. Every domain (health, log, backup) goes through
# it, so the security boundary has a single implementation to keep correct.
def _exec_in(code: str, sandbox_globals: dict, blocked: list, timeout: int = 10) -> str:
    """Run code string safely against a *specific* domain's globals/blocklist: substring
    pre-filter, AST validation, restricted globals, timeout. Shared by every domain's sandbox
    so the security boundary only has one implementation to keep correct."""
    # Run the substring pre-filter first (cheap).
    for pat in blocked:
        if pat in code:
            return f"Safety check failed: '{pat}' is not allowed."
    # Then the AST validation (the real check).
    ast_error = _validate_ast(code)
    if ast_error:
        return f"Safety check failed: {ast_error}."
    # A small box shared with the worker thread to carry back the result or the error.
    box: dict = {"result": None, "error": None}

    # Inner function that actually executes the code.
    def _run() -> None:
        try:
            # Local namespace for the snippet's variables.
            local: dict = {}
            # exec runs the validated code with a COPY of the safe globals (so globals stay clean).
            # This is the only exec in the project and the code reaching it has passed all earlier
            # layers.
            # exec(code, copy-of-globals, local): runs the validated code. Safe only because of the
            # layers above (AST allow-list, restricted builtins, proxied os).
            exec(code, dict(sandbox_globals), local)  # copy so globals stay clean
            # The snippet must leave its answer in a variable called `result`.
            box["result"] = local.get(
                "result",
                "Code ran but no 'result' variable was set. Add: result = '…' at the end.",
            )
        # Any runtime error is captured, not raised.
        except Exception as exc:
            box["error"] = str(exc)

    # LAYER 5: run in a DAEMON THREAD so it can be abandoned if it hangs.
    # daemon=True: the thread won't block interpreter shutdown.
    t = threading.Thread(target=_run, daemon=True)
    t.start()
    # Wait at most `timeout` seconds (10 by default).
    # join(timeout) waits up to the limit and then returns whether or not the thread finished.
    t.join(timeout=timeout)
    # Still alive after the timeout: a runaway loop.
    # Still running = timed out. HONEST NOTE: Python cannot kill a thread, so a runaway loop may
    # keep running in the background.
    if t.is_alive():
        return "Custom check timed out after 10 seconds."
    # The snippet raised an error: report it as text to the model.
    if box["error"]:
        return f"Custom check error: {box['error']}"
    # Success: return the result as text.
    return str(box["result"])


# Project folder path, used to find the saved-tools JSON files.
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# Tool names must be short_snake_case, so a saved name can never smuggle in anything odd.
_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


# _make_custom_tool_kit: a FACTORY that builds one domain's trio of tools (run, save, list) plus a
# startup loader. It lets each agent grow its OWN tool library independently.
def _make_custom_tool_kit(
    file_name: str,
    sandbox_globals: dict,
    reserved_names: set,
    available_desc: str,
    extra_blocked: list = (),
    run_name: str = "run_custom_check",
    save_name: str = "save_custom_tool",
    list_name: str = "list_custom_tools",
):
    """Builds one domain's self-expanding trio (run/save/list) plus a startup loader, all backed
    by their own JSON file and their own sandbox globals — but sharing the same _exec_in security
    boundary as every other domain. This is what lets each agent (System Health, Log Analyzer,
    Backup & DR) grow its own tool library independently instead of one shared, ever-growing bag."""
    # Where this domain's saved tools are stored (a JSON file).
    custom_file = os.path.join(_PROJECT_ROOT, file_name)
    # This domain's blocklist: the common one plus any extra patterns.
    blocked = _BLOCKED + list(extra_blocked)

    # Tool 1: run_custom_check - execute a snippet right now.
    def run_custom_check(python_code: str) -> str:
        # Delegates to the shared _exec_in boundary.
        return _exec_in(python_code, sandbox_globals, blocked)
    # The tool's DESCRIPTION (what the model reads): no import statements, no dunder attributes, the
    # answer must be stored in `result`.
    run_custom_check.__doc__ = (
        f"Execute a custom Python check when no built-in tool covers the request. "
        f"{available_desc} are already available as globals — do NOT write import statements, "
        f"they will be rejected. No dunder attributes (__class__ etc). The snippet MUST store "
        f"its answer in a variable named 'result'."
    )

    # Tool 2: save_custom_tool - keep a useful snippet as a permanent new tool.
    def save_custom_tool(name: str, description: str, code: str) -> str:
        # Validate the name.
        if not _TOOL_NAME_RE.match(name):
            return "Cannot save: name must be short_snake_case (letters, digits, underscore, starting with a letter)."
        # Do not let a custom tool replace a built-in one.
        if name in reserved_names:
            return f"Cannot save: '{name}' is already a built-in tool name — pick a different name."
        # The same substring checks apply when SAVING, so unsafe code is never stored.
        for pat in blocked:
            if pat in code:
                return f"Cannot save: '{pat}' is not allowed."
        # And the same AST validation applies when saving.
        ast_error = _validate_ast(code)
        if ast_error:
            return f"Cannot save: {ast_error}."
        # Load the existing saved tools.
        existing: dict = {}
        if os.path.exists(custom_file):
            try:
                with open(custom_file, "r", encoding="utf-8") as fh:
                    # Read the tools already saved for this domain (JSON file) so a new one is
                    # ADDED, not overwritten.
                    existing = json.load(fh)
            # Unreadable/corrupt file -> start from an empty set.
            except Exception:
                pass
        # Add the new tool (description + code).
        existing[name] = {"description": description, "code": code}
        # Write the JSON file back.
        try:
            with open(custom_file, "w", encoding="utf-8") as fh:
                json.dump(existing, fh, indent=2)
        except Exception as exc:
            # Disk/permission problem while saving -> return the error as text for the LLM.
            return f"Failed to save: {exc}"
        # It auto-loads on the next server restart.
        return f"Custom tool '{name}' saved. It will auto-load on the next server restart."
    save_custom_tool.__doc__ = (
        "Permanently save a new check so it auto-loads on every future server start. "
        "name: short_snake_case (e.g. 'check_port_8080'), must not clash with a built-in tool "
        "name. description: one sentence. code: same rules as the run tool, must set 'result'."
    )

    # Tool 3: list_custom_tools - show what has been saved.
    def list_custom_tools() -> str:
        if not os.path.exists(custom_file):
            return "No custom tools saved yet."
        try:
            # Open this domain's JSON file of saved custom tools.
            with open(custom_file, "r", encoding="utf-8") as fh:
                saved: dict = json.load(fh)
        # Missing/corrupt file -> a readable error.
        except Exception as exc:
            return f"Could not read custom tools file: {exc}"
        # Nothing saved yet.
        if not saved:
            return "No custom tools saved yet."
        # One line per saved tool: name and one-sentence description.
        lines = [f"Saved custom tools ({len(saved)} total):"]
        for n, info in saved.items():
            lines.append(f"  • {n}: {info['description']}")
        return "\n".join(lines)
    # Set the docstring at runtime: the LLM reads it to decide when to call the tool (each domain
    # gets its own wording).
    list_custom_tools.__doc__ = "List all permanently saved custom tools in this domain."

    # load_startup_tools: at server start, rebuild saved snippets into real tools.
    def load_startup_tools() -> list:
        """At startup: read this domain's JSON file and return LangChain Tool objects."""
        if not os.path.exists(custom_file):
            return []
        # Startup loader: read saved tools from disk and rebuild them as real tools for the agent.
        try:
            with open(custom_file, "r", encoding="utf-8") as fh:
                saved: dict = json.load(fh)
        except Exception:
            # No file / unreadable -> no extra tools.
            return []
        # Each saved tool becomes a callable that re-runs its stored snippet through the SAME
        # _exec_in boundary.
        loaded = []
        # Each saved entry becomes a StructuredTool.
        for tool_name, info in saved.items():
            code = info["code"]
            desc = info["description"]

            # A closure so each tool keeps its OWN code string (avoids the late-binding bug in
            # loops).
            def _make(c: str):
                # The tool body: run the saved code through the same sandbox.
                def _fn() -> str:
                    return _exec_in(c, sandbox_globals, blocked)
                return _fn

            # Register it as a LangChain tool with the saved description.
            loaded.append(StructuredTool.from_function(func=_make(code), name=tool_name, description=desc))
        return loaded

    # Wrap the three functions as tools with their descriptions.
    run_tool = StructuredTool.from_function(func=run_custom_check, name=run_name, description=run_custom_check.__doc__)
    save_tool = StructuredTool.from_function(func=save_custom_tool, name=save_name, description=save_custom_tool.__doc__)
    list_tool = StructuredTool.from_function(func=list_custom_tools, name=list_name, description=list_custom_tools.__doc__)
    # Return the three tools, the loader and the file path.
    return run_tool, save_tool, list_tool, load_startup_tools, custom_file


# Create the SYSTEM HEALTH domain's kit. `sandbox_globals` gives it
# psutil/os/platform/datetime/re/Counter.
run_custom_check, save_custom_tool, list_custom_tools, _load_custom_tools, _CUSTOM_TOOLS_FILE = _make_custom_tool_kit(
    file_name="custom_tools.json",
    sandbox_globals=_SAFE_GLOBALS,
    # reserved_names: built-in tool names that a saved tool may not reuse.
    reserved_names={
        "get_cpu_usage", "get_memory_usage", "get_disk_usage", "get_swap_usage",
        "get_network_stats", "get_active_connections", "get_top_processes",
        "get_system_uptime", "get_disk_io", "get_cpu_temperature",
        # reserved_names: built-in tool names that a saved custom tool may NOT reuse (prevents
        # shadowing a real tool).
        "get_running_processes_count", "check_service_status", "get_battery_status",
        "get_logged_in_users", "get_network_interfaces", "get_listening_ports",
        "run_diagnostic_command", "get_disk_partitions", "run_custom_check",
        "save_custom_tool", "list_custom_tools",
    },
    # available_desc is shown to the LLM: the only names a snippet may use.
    available_desc="psutil, os, platform, datetime, re, Counter",
)

# --- THE SYSTEM HEALTH AGENT (read-only): 18 built-in tools plus the custom-tool trio ---
# ---------- The System Health agent ----------
# Rebuild any previously saved custom tools at startup.
_startup_custom_tools = _load_custom_tools()

# The complete list of tools this agent may call.
health_tools = [
    get_cpu_usage,
    get_memory_usage,
    get_disk_usage,
    # The health agent's tool list (every tool the ReAct loop may call), plus any custom tools saved
    # earlier (loaded at start-up).
    get_swap_usage,
    get_network_stats,
    get_active_connections,
    get_top_processes,
    get_system_uptime,
    get_disk_io,
    get_cpu_temperature,
    get_running_processes_count,
    check_service_status,
    get_disk_partitions,
    get_battery_status,
    get_logged_in_users,
    get_network_interfaces,
    get_listening_ports,
    run_diagnostic_command,
    run_custom_check,
    save_custom_tool,
    list_custom_tools,
    # Plus the saved custom tools.
    *_startup_custom_tools,
]
# BUILD THE ReAct AGENT: create_react_agent(model, tools) returns a compiled LangGraph loop: the
# model THINKS, CALLS a tool, READS the result, repeats, then answers.
system_health_agent = create_react_agent(llm, health_tools)

# THE SYSTEM PROMPT: tells the agent to pick in order (1 built-in tool, 2 allow-listed diagnostics,
# 3 a custom check), when to save a tool, and to flag > 85% as WARNING and > 95% as CRITICAL. (The
# host-aware agent in health_agent.py takes severity from CODE instead.)
HEALTH_SYSTEM_PROMPT = (
    "You are a System Health monitoring agent. Never refuse a check for lack of a tool — "
    "pick in this order: "
    "1. A built-in tool, if one covers it (fastest, most reliable). "
    "2. run_diagnostic_command, for common Windows admin/network checks it lists. "
    "3. run_custom_check — write a psutil/os/platform/datetime/re/Counter snippet that sets "
    "'result'. This is the catch-all for anything not covered above. "
    "After a custom check proves useful and reusable (not a one-off with hardcoded specifics "
    "like a PID), call save_custom_tool right away — don't wait to be asked. Use "
    "list_custom_tools first if unsure whether an equivalent already exists. "
    "For a full health check run: cpu, memory, disk, swap, network_stats, uptime, top_processes. "
    "For a specific question, run only the relevant tool(s). "
    "Flag metrics above 85% as WARNING, above 95% as CRITICAL. "
    "End every report with overall status: HEALTHY / WARNING / CRITICAL."
)

# run_system_health: runs the agent for the CLI menu and the orchestrator.
def run_system_health(query: str = "Check the system health and give me a full report."):
    # try/except so a model or network problem returns text instead of crashing.
    try:
        # agent.invoke({'messages': [...]}) runs the whole ReAct loop.
        result = system_health_agent.invoke({
            "messages": [
                # The system message (rules) goes first.
                SystemMessage(content=HEALTH_SYSTEM_PROMPT),
                # Then the operator's question.
                HumanMessage(content=query)
            ]
        })
    # Any failure (rate limit, malformed tool call) becomes a readable message.
    except Exception as exc:
        return f"The agent hit an error mid-run and couldn't finish this request: {exc}"
    # The last message in the history is the agent's final answer.
    return result["messages"][-1].content

# --- THE LOG ANALYZER AGENT (read-only) ---
# ---------- TOOLS for the Log Analyzer agent ----------
#
# Every log tool reads file *content* straight into the LLM's context — unlike the System
# Health sandbox (which never touches the filesystem), this one has to. So every read here goes
# through _safe_log_path: no absolute paths, no '..' escapes out of the project directory, and no
# filenames that look like secrets/config (env, key, secret, credential, password, token). Without
# this, a plain `read_log_file('.env')` would have handed GROQ_API_KEY straight to the model.
# Logs may only be read from the project folder.
_LOG_ROOT = _PROJECT_ROOT
# File names containing these words are refused (they look like secrets).
_SECRET_FILENAME_MARKERS = ("env", "secret", "credential", "password", "pwd", "token", "key")


# _safe_log_path: the PATH GUARD every log tool calls first.
def _safe_log_path(filename: str):
    """Resolves filename against the project root. Returns (path, None) or (None, error_message)."""
    # Reject empty names, absolute paths and null bytes.
    if not filename or os.path.isabs(filename) or "\x00" in filename:
        return None, f"Access denied: '{filename}' must be a relative path within the project."
    # normpath collapses '..' segments so escapes are visible.
    candidate = os.path.normpath(os.path.join(_LOG_ROOT, filename))
    # After normalising, the path must still be INSIDE the project folder.
    if candidate != _LOG_ROOT and not candidate.startswith(_LOG_ROOT + os.sep):
        return None, "Access denied: path escapes the project directory."
    # Just the file name, lower-case.
    base = os.path.basename(candidate).lower()
    # The name without its extension.
    stem = base.rsplit(".", 1)[0]
    # Hidden files and secret-looking names (env, key, token, password...) are refused. Without
    # this, read_log_file('.env') would hand the API key to the model.
    if base.startswith(".") or any(m in stem for m in _SECRET_FILENAME_MARKERS):
        return None, f"Access denied: '{filename}' looks like a secret/config file, not a log."
    # Must exist and be a regular file.
    if not os.path.isfile(candidate):
        return None, f"File '{filename}' not found."
    # Return the safe absolute path and no error.
    return candidate, None


# Example log tool: read the most recent lines of a file.
@tool
def read_log_file(filename: str) -> str:
    """Reads a log file and returns its most recent lines. Input is the log file name
    (relative to the project directory — no absolute paths, no '..')."""
    # Always resolve through the guard first.
    path, err = _safe_log_path(filename)
    # If the guard refused, return its message to the model.
    if err:
        return err
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    # Keep only the last 100 lines so the model's context is not overloaded.
    return "".join(lines[-100:])   # keep only the last 100 lines so we don't overload the model

@tool
def list_log_files(directory: str = ".") -> str:
    """Lists log-like files (.log, .txt) in a directory under the project root, with size and
    last-modified time. Use this to discover what log files are actually available."""
    # Path jail, step 1: reject absolute paths and any '..' segment.
    if os.path.isabs(directory) or ".." in directory.replace("\\", "/").split("/"):
        return "Access denied: directory must be relative, within the project."
    # Step 2: normalise and join onto the log root.
    dir_path = os.path.normpath(os.path.join(_LOG_ROOT, directory))
    # Step 3 (defence in depth): the final path must still be inside the root.
    if dir_path != _LOG_ROOT and not dir_path.startswith(_LOG_ROOT + os.sep):
        return "Access denied: path escapes the project directory."
    if not os.path.isdir(dir_path):
        return f"Directory '{directory}' not found."
    entries = []
    # List only .log/.txt files, sorted by name.
    for name in sorted(os.listdir(dir_path)):
        if not name.lower().endswith((".log", ".txt")):
            continue
        full = os.path.join(dir_path, name)
        if not os.path.isfile(full):
            continue
        # Size in KB and last-modified time, for each file.
        size_kb = os.path.getsize(full) / 1024
        mtime = datetime.fromtimestamp(os.path.getmtime(full)).strftime("%Y-%m-%d %H:%M")
        entries.append(f"{name} ({size_kb:.1f} KB, modified {mtime})")
    if not entries:
        return f"No .log/.txt files found in '{directory}'."
    return "Log files:\n" + "\n".join(entries)

@tool
def tail_log_file(filename: str, lines: int = 100) -> str:
    """Reads the last N lines of a log file (default 100, max 500). Use this instead of
    read_log_file when you need more or fewer lines than the fixed default."""
    # _safe_log_path validates the filename (inside the log root, not a secret file) and returns
    # (path, error).
    path, err = _safe_log_path(filename)
    if err:
        return err
    # Clamp the number of lines to 1..500 so the model can't ask for a whole huge file.
    n = max(1, min(lines, 500))
    # errors='replace' keeps odd bytes from crashing the read.
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        # Take the last n lines.
        content = f.readlines()
    return "".join(content[-n:])

@tool
def get_log_file_info(filename: str) -> str:
    """Returns size, last-modified time, and total line count for a log file."""
    path, err = _safe_log_path(filename)
    if err:
        return err
    # Size, modification time and line count of one log file.
    size_kb = os.path.getsize(path) / 1024
    mtime = datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        line_count = sum(1 for _ in f)
    return f"'{filename}': {size_kb:.1f} KB, {line_count} lines, last modified {mtime}."

@tool
def count_log_levels(filename: str) -> str:
    """Counts occurrences of common log severity levels (CRITICAL, ERROR, WARNING/WARN, INFO,
    DEBUG) in a log file. Good for a quick 'how bad is this log' summary."""
    path, err = _safe_log_path(filename)
    if err:
        return err
    # Counters for each severity.
    counts = {"CRITICAL": 0, "ERROR": 0, "WARNING": 0, "INFO": 0, "DEBUG": 0}
    # Case-insensitive regex for whole-word levels; WARN and WARNING are both matched.
    pattern = re.compile(r"\b(CRITICAL|ERROR|WARN(?:ING)?|INFO|DEBUG)\b", re.IGNORECASE)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                # Normalise the level; fold WARN into WARNING.
                level = m.group(1).upper()
                level = "WARNING" if level.startswith("WARN") else level
                counts[level] += 1
    summary = ", ".join(f"{k}: {v}" for k, v in counts.items())
    return f"Log level counts for '{filename}': {summary}"

@tool
def search_log_pattern(filename: str, pattern: str, max_matches: int = 20) -> str:
    """Searches a log file for a regex pattern and returns matching lines with line numbers.
    Use this to find specific errors, IDs, IPs, or any text the built-in tools don't cover."""
    path, err = _safe_log_path(filename)
    if err:
        return err
    try:
        # Compile the model's regex; a bad pattern returns a clear error instead of crashing.
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        return f"Invalid regex pattern: {exc}"
    matches = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, start=1):
            # Collect 'L<line number>: text' for matching lines.
            if regex.search(line):
                matches.append(f"L{i}: {line.rstrip()}")
                # Stop at max_matches (clamped to 1..100).
                if len(matches) >= max(1, min(max_matches, 100)):
                    break
    if not matches:
        return f"No matches for '{pattern}' in '{filename}'."
    return f"{len(matches)} match(es):\n" + "\n".join(matches)

@tool
def get_log_time_range(filename: str) -> str:
    """Finds the first and last timestamp present in a log file (recognizes common formats:
    ISO 8601, 'YYYY-MM-DD HH:MM:SS', syslog-style). Useful to know what time window a log covers."""
    path, err = _safe_log_path(filename)
    if err:
        return err
    # Two timestamp shapes: ISO/'YYYY-MM-DD HH:MM:SS' and syslog-style 'Mon 12 10:11:12'.
    ts_pattern = re.compile(
        r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}|"
        r"\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}"
    )
    # Remember the first and the last timestamp seen.
    first, last = None, None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = ts_pattern.search(line)
            if m:
                if first is None:
                    first = m.group(0)
                last = m.group(0)
    if first is None:
        return f"No recognizable timestamps found in '{filename}'."
    return f"'{filename}' spans from '{first}' to '{last}' (first/last timestamp seen)."

# ---------- Self-expanding custom check tools for the Log Analyzer ----------
# Unlike the System Health sandbox, this one needs file content — so instead of exposing raw
# open()/os file-read primitives (which would need their own path-safety checks re-implemented
# inside the AST-validated snippet, easy to get wrong), it exposes a single trusted helper,
# read_lines(), that already goes through _safe_log_path before touching disk. The snippet
# itself never gets an unrestricted file handle.
# Helper injected INTO the sandbox: lets custom log checks read files without raw open() (same jail
# and size clamp as the tools).
def _log_read_lines(filename: str, max_lines: int = 200):
    """Sandbox-only helper bound into custom log checks: reads up to max_lines from a log file,
    enforcing the same root/secret-file restrictions as the read_log_file tool."""
    path, err = _safe_log_path(filename)
    if err:
        return [err]
    # At most 1000 lines per call.
    n = max(1, min(max_lines, 1000))
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.readlines()[-n:]


# Globals for log custom checks: restricted builtins, safe os, re, datetime, Counter and read_lines.
_LOG_SAFE_GLOBALS: dict = {
    "__builtins__": _SAFE_BUILTINS,
    "os": _safe_os,
    "re": re,
    "datetime": datetime,
    "Counter": _collections.Counter,
    "read_lines": _log_read_lines,
}

# Build this domain's run / save / list trio with its own JSON file and its own sandbox globals.
(
    run_custom_log_check, save_custom_log_tool, list_custom_log_tools,
    _load_log_custom_tools, _LOG_CUSTOM_TOOLS_FILE,
) = _make_custom_tool_kit(
    file_name="custom_tools_log.json",
    sandbox_globals=_LOG_SAFE_GLOBALS,
    reserved_names={
        "read_log_file", "list_log_files", "tail_log_file", "get_log_file_info",
        "count_log_levels", "search_log_pattern", "get_log_time_range",
        "run_custom_log_check", "save_custom_log_tool", "list_custom_log_tools",
    },
    available_desc=(
        "os (read-only), re, datetime, Counter, and read_lines(filename, max_lines=200) "
        "for log file content"
    ),
    run_name="run_custom_log_check",
    save_name="save_custom_log_tool",
    list_name="list_custom_log_tools",
)
# Reload tools saved in earlier runs.
_startup_log_custom_tools = _load_log_custom_tools()

# --- BUILD THE LOG ANALYZER AGENT ---
# ---------- The Log Analyzer agent ----------
# Its tools: 7 built-in log tools plus the custom-check trio.
log_tools = [
    read_log_file,
    list_log_files,
    tail_log_file,
    # (tail of the log agent's tool list)
    get_log_file_info,
    count_log_levels,
    search_log_pattern,
    get_log_time_range,
    run_custom_log_check,
    save_custom_log_tool,
    list_custom_log_tools,
    *_startup_log_custom_tools,
]
# ReAct agent built from the same shared `llm` and these tools.
log_analyzer_agent = create_react_agent(llm, log_tools)

# Its system prompt: pick built-in tools first, the custom check as a catch-all, always count errors
# and warnings, list the most important issues in plain English.
LOG_SYSTEM_PROMPT = (
    "You are a Log Analyzer agent. Never refuse a request for lack of a tool — pick in order: "
    "1. A built-in tool if one covers it (read_log_file, list_log_files, tail_log_file, "
    "get_log_file_info, count_log_levels, search_log_pattern, get_log_time_range). "
    "2. run_custom_log_check — the catch-all for anything not covered above (custom pattern "
    "extraction, cross-file correlation, time-window filtering, etc): write a snippet using "
    "os/re/datetime/Counter and the read_lines(filename) helper — never raw open/import — that "
    "sets 'result'. "
    "After a custom check proves useful and reusable, call save_custom_log_tool right away — "
    "don't wait to be asked. Use list_custom_log_tools first if unsure whether one already exists. "
    "Always count errors/warnings, list the most important issues in plain English, and suggest "
    "what to look into. Keep it concise."
)

# run_log_analyzer: used by the chain and the orchestrator. `request` carries the operator's own
# words.
def run_log_analyzer(filename="sample.log", request: str | None = None):
    """Analyse a log file. `request` is what the operator actually asked, when there is one.

    It is appended rather than replacing the instruction because the agent still has to do the
    same job — read the file, count the levels — and a free-form request substituted for the
    task would let 'is the disk ok?' produce a run that never opens the log at all. Given as
    context, it steers which findings get emphasised without changing what gets inspected.
    """
    # The base task: analyse the log file.
    # Default task text for the Log Analyzer.
    task = f"Analyze the log file named '{filename}' and give me a summary."
    # If the operator typed something, add it as CONTEXT (not a replacement) so the agent still does
    # the same job.
    # Optional operator request: appended as context, not substituted (see the docstring).
    if request and request.strip():
        # Appended context: lead with what speaks to the operator's problem; say so plainly if
        # nothing relates.
        task += (
            f"\n\nThe operator described the problem this way: \"{request.strip()}\"\n"
            "Lead with whatever in the log speaks to that, then cover the rest. "
            "If nothing in the log relates to it, say so plainly rather than inventing a link."
        )
    # Run the agent.
    # Run the ReAct agent: SystemMessage (rules) + HumanMessage (task); the agent loops tool-call ->
    # observation until it answers.
    try:
        # The same invoke pattern as the other agents.
        result = log_analyzer_agent.invoke({
            "messages": [
                SystemMessage(content=LOG_SYSTEM_PROMPT),
                HumanMessage(content=task)
            ]
        })
    # Fail soft with a readable message.
    # Any failure becomes a text message, so the API still gets a response.
    except Exception as exc:
        return f"The agent hit an error mid-run and couldn't finish this request: {exc}"
    # The last message in the returned list is the agent's final answer.
    return result["messages"][-1].content

# --- THE BACKUP & DR AGENT (the ONLY agent that can change anything) ---
# ---------- TOOLS for the Backup & DR agent ----------
#
# DR best practice (3-2-1-1-0: multiple copies, verified integrity, zero errors on restore test)
# is why create_backup now writes a checksummed manifest instead of just copying files — a
# backup nobody has verified is unrestorable is not a backup. It's also why the split below
# matters: creating/restoring/deleting backups are real, reviewed, fixed tools; nothing that
# writes, restores, or deletes ever goes through the self-expanding sandbox below — only
# read-only reporting does. Least-privilege agent design: separate the tools that can act from
# the tools that can only observe, and never let free-form generated code be the one taking the
# destructive action.
# Folder where backups are written.
# Where backups live (relative to the working directory) and the name of the checksum manifest
# inside each backup.
_BACKUPS_DIR = "backups"
# Name of the checksum manifest stored inside each backup.
_MANIFEST_NAME = "_manifest.json"


# _hash_file: SHA-256 of a file, read in 64 KB chunks so big files never fill memory.
# SHA-256 of a file, read in 64 KB chunks (constant memory for big files).
def _hash_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# _backup_dirs: list existing backups, newest first.
# List backup folders, newest first (by modification time).
def _backup_dirs() -> list:
    if not os.path.isdir(_BACKUPS_DIR):
        return []
    return sorted(
        (d for d in os.listdir(_BACKUPS_DIR) if d.startswith("backup_")
         and os.path.isdir(os.path.join(_BACKUPS_DIR, d))),
        key=lambda d: os.path.getmtime(os.path.join(_BACKUPS_DIR, d)),
        reverse=True,
    )


# create_backup: the tool that makes a timestamped copy PLUS a checksum manifest. A backup nobody
# verified is not a backup.
@tool
def create_backup(source_folder: str) -> str:
    """Creates a timestamped backup copy of a folder into a 'backups' directory, plus a
    checksum manifest used later by verify_backup_integrity. Input is the source folder name."""
    # The source folder must exist.
    if not os.path.isdir(source_folder):
        return f"Error: source folder '{source_folder}' not found."
    # Create the backups folder if needed.
    os.makedirs(_BACKUPS_DIR, exist_ok=True)
    # Timestamp with microseconds, so names are always unique.
    # Microseconds in the name make each backup folder unique.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")   # microseconds = always unique
    dest = os.path.join(_BACKUPS_DIR, f"backup_{timestamp}")
    try:
        # copytree copies the whole folder.
        # copytree copies the whole folder tree into the new backup directory.
        shutil.copytree(source_folder, dest)
    except FileExistsError:
        return "A backup with this name already exists. Skipped to avoid overwriting."
    # Build the manifest: one SHA-256 and size per file.
    files = {}
    # Walk the copy and record a checksum + size for every file: this is the manifest.
    for root, _, filenames in os.walk(dest):
        for fn in filenames:
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, dest)
            files[rel] = {"sha256": _hash_file(full), "size": os.path.getsize(full)}
    # Manifest = source path, creation time and the file table.
    manifest = {
        "source": os.path.abspath(source_folder),
        "created": datetime.now().isoformat(),
        "files": files,
    }
    # Write the manifest as JSON next to the data.
    # Write the manifest JSON into the backup so it can be verified later.
    with open(os.path.join(dest, _MANIFEST_NAME), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return f"Backup created at '{dest}' with {len(files)} file(s), checksummed for later verification."

# check_dr_status: how recent is the newest backup?
@tool
def check_dr_status() -> str:
    """Checks disaster-recovery status by finding the most recent backup and how old it is."""
    # DR status uses the newest backup (backups[0]).
    backups = _backup_dirs()
    if not backups:
        # No backups at all: AT RISK.
        return "DR status: AT RISK — no backups exist yet."
    latest = backups[0]
    # Age of the newest backup in hours.
    # Age of the newest backup in hours.
    age_hours = (datetime.now().timestamp() - os.path.getmtime(os.path.join(_BACKUPS_DIR, latest))) / 3600
    # HEALTHY if under 24 hours old, otherwise AT RISK.
    # Healthy if the newest backup is under 24 hours old.
    status = "HEALTHY" if age_hours < 24 else "AT RISK (last backup over 24h old)"
    return f"Most recent backup: {latest} ({age_hours:.1f} hours ago). Total backups: {len(backups)}. DR status: {status}."

@tool
def list_backups() -> str:
    """Lists every backup with its age, size, and file count — newest first."""
    backups = _backup_dirs()
    if not backups:
        return "No backups exist yet."
    lines = []
    for name in backups:
        path = os.path.join(_BACKUPS_DIR, name)
        # Sum of all file sizes in the backup folder, in MB.
        size_mb = sum(os.path.getsize(os.path.join(r, f))
                      for r, _, fs in os.walk(path) for f in fs) / (1024 ** 2)
        file_count = sum(len(fs) for _, _, fs in os.walk(path))
        # Age in hours from the folder's modification time.
        age_hours = (datetime.now().timestamp() - os.path.getmtime(path)) / 3600
        lines.append(f"{name}: {size_mb:.1f} MB, {file_count} files, {age_hours:.1f}h old")
    return f"{len(backups)} backup(s):\n" + "\n".join(lines)

@tool
def get_backup_details(backup_name: str) -> str:
    """Returns the source folder, creation time, size, and file count for one specific backup."""
    path = os.path.join(_BACKUPS_DIR, backup_name)
    if not os.path.isdir(path):
        return f"Backup '{backup_name}' not found."
    # Newer backups carry a manifest (verifiable); older ones don't.
    manifest_path = os.path.join(path, _MANIFEST_NAME)
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        size_mb = sum(f["size"] for f in manifest["files"].values()) / (1024 ** 2)
        return (f"'{backup_name}': source='{manifest['source']}', created={manifest['created']}, "
                f"{len(manifest['files'])} files, {size_mb:.1f} MB, manifest present (verifiable).")
    file_count = sum(len(fs) for _, _, fs in os.walk(path))
    return f"'{backup_name}': {file_count} files, no manifest (created before integrity tracking — cannot verify)."

@tool
def verify_backup_integrity(backup_name: str) -> str:
    """Recomputes checksums for a backup and compares them against its manifest, catching
    corruption, missing files, or tampering. This is what makes 'we have a backup' meaningful."""
    # Verify: recompute every file's checksum and compare with the manifest.
    path = os.path.join(_BACKUPS_DIR, backup_name)
    if not os.path.isdir(path):
        return f"Backup '{backup_name}' not found."
    manifest_path = os.path.join(path, _MANIFEST_NAME)
    if not os.path.isfile(manifest_path):
        return f"Cannot verify '{backup_name}': no manifest (created before integrity tracking)."
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    # missing = in the manifest but not on disk; corrupted = checksum differs.
    missing, corrupted = [], []
    on_disk = set()
    for root, _, filenames in os.walk(path):
        for fn in filenames:
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, path)
            if rel == _MANIFEST_NAME:
                continue
            on_disk.add(rel)
    for rel, info in manifest["files"].items():
        if rel not in on_disk:
            missing.append(rel)
        elif _hash_file(os.path.join(path, rel)) != info["sha256"]:
            corrupted.append(rel)
    # extra = files on disk that were not in the manifest (reported, not an error).
    extra = on_disk - set(manifest["files"])
    if not missing and not corrupted:
        return f"'{backup_name}': VERIFIED — all {len(manifest['files'])} files intact." + (
            f" ({len(extra)} extra file(s) present, not part of the original backup.)" if extra else "")
    # Report up to 10 names per category.
    parts = [f"'{backup_name}': CORRUPTED."]
    if missing:
        parts.append(f"Missing ({len(missing)}): {', '.join(missing[:10])}")
    if corrupted:
        parts.append(f"Checksum mismatch ({len(corrupted)}): {', '.join(corrupted[:10])}")
    return " ".join(parts)

# restore_backup: a DESTRUCTIVE tool, so it has guards.
@tool
def restore_backup(backup_name: str, destination_folder: str) -> str:
    """Restores a backup's files into destination_folder. Refuses to overwrite an existing
    non-empty destination — restore to a fresh or empty folder to avoid clobbering current data."""
    # Restore: the backup must exist.
    src = os.path.join(_BACKUPS_DIR, backup_name)
    if not os.path.isdir(src):
        return f"Backup '{backup_name}' not found."
    # SAFETY: refuses to restore into a folder that already has files, so it can never overwrite
    # current data.
    # Safety rule: refuse to restore into a non-empty folder so current data can't be overwritten.
    if os.path.exists(destination_folder) and os.listdir(destination_folder):
        return f"Refusing to restore: '{destination_folder}' already exists and is not empty."
    # Copy the backup back, ignoring the manifest file.
    # Copy back the files, skipping the manifest file.
    shutil.copytree(
        src, destination_folder, dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(_MANIFEST_NAME),
    )
    file_count = sum(len(fs) for _, _, fs in os.walk(destination_folder))
    return f"Restored {file_count} file(s) from '{backup_name}' into '{destination_folder}'."

# cleanup_old_backups: deletes old backups to free space.
@tool
def cleanup_old_backups(keep_latest: int = 5) -> str:
    """Deletes the oldest backups beyond keep_latest, freeing disk space. Always keeps at least
    1 backup no matter what's requested — this can never wipe out every backup."""
    # SAFETY: always keeps at least ONE backup, whatever number is requested.
    # Never keep fewer than 1 backup, whatever the model asks for.
    keep = max(1, keep_latest)
    # Newest first, so everything after `keep` is older.
    backups = _backup_dirs()   # newest first
    # Everything beyond the newest `keep` backups.
    to_delete = backups[keep:]
    if not to_delete:
        return f"Nothing to clean up — {len(backups)} backup(s), keeping {keep}."
    for name in to_delete:
        # shutil.rmtree deletes a backup folder.
        # Delete old backups (rmtree = recursive delete) - a real, reviewed destructive tool, not
        # sandbox code.
        shutil.rmtree(os.path.join(_BACKUPS_DIR, name))
    return f"Deleted {len(to_delete)} old backup(s): {', '.join(to_delete)}. Kept the {keep} most recent."

@tool
def get_available_disk_space() -> str:
    """Returns free disk space, useful for checking there's room before creating a new backup."""
    # Free space of the drive holding the working directory.
    usage = psutil.disk_usage(os.path.abspath("."))
    free_gb = usage.free / (1024 ** 3)
    return f"Free disk space: {free_gb:.1f} GB ({100 - usage.percent:.1f}% free, drive {usage.percent}% used)."

# ---------- Self-expanding custom check tools for Backup & DR ----------
# The sandbox for the Backup domain is read-only reporting only (os/datetime/re/Counter):
# create/restore/delete exist ONLY as the fixed tools above.
# Strictly read-only reporting: os.walk/os.path only, no shutil, no write-capable helper of any
# kind. Every action that actually creates/restores/deletes backup data lives in a fixed,
# reviewed tool above — never in LLM-generated code. See the block comment above the tools.
# Globals for backup custom checks (no shutil, no write helpers).
_BACKUP_SAFE_GLOBALS: dict = {
    "__builtins__": _SAFE_BUILTINS,
    "os": _safe_os,
    "datetime": datetime,
    "re": re,
    "Counter": _collections.Counter,
}

(
    run_custom_backup_check, save_custom_backup_tool, list_custom_backup_tools,
    _load_backup_custom_tools, _BACKUP_CUSTOM_TOOLS_FILE,
) = _make_custom_tool_kit(
    file_name="custom_tools_backup.json",
    sandbox_globals=_BACKUP_SAFE_GLOBALS,
    reserved_names={
        "create_backup", "check_dr_status", "list_backups", "get_backup_details",
        "verify_backup_integrity", "restore_backup", "cleanup_old_backups",
        "get_available_disk_space", "run_custom_backup_check", "save_custom_backup_tool",
        "list_custom_backup_tools",
    },
    available_desc="os (read-only, includes os.walk), datetime, re, Counter — read-only reporting only",
    run_name="run_custom_backup_check",
    save_name="save_custom_backup_tool",
    list_name="list_custom_backup_tools",
)
_startup_backup_custom_tools = _load_backup_custom_tools()

# --- BUILD THE BACKUP & DR AGENT ---
# ---------- The Backup & DR agent ----------
# 8 built-in tools (some act: create, restore, cleanup) plus read-only custom checks. LEAST
# PRIVILEGE: nothing that writes, restores or deletes ever goes through the self-expanding sandbox.
# The Backup & DR agent's tool list: 8 fixed tools + the 3 custom-tool tools + any saved custom
# tools.
backup_tools = [
    create_backup,
    check_dr_status,
    list_backups,
    get_backup_details,
    verify_backup_integrity,
    restore_backup,
    cleanup_old_backups,
    get_available_disk_space,
    run_custom_backup_check,
    save_custom_backup_tool,
    list_custom_backup_tools,
    *_startup_backup_custom_tools,
]
# ReAct agent from the shared model and these tools.
# create_react_agent(llm, tools): LangGraph's prebuilt ReAct loop (LLM decides tool calls, tool
# results come back as messages, repeat until a final answer).
backup_dr_agent = create_react_agent(llm, backup_tools)

# System prompt: the custom check is READ-ONLY reporting only; actions must use the dedicated tools;
# a general check = create a backup, verify integrity, then check DR status.
# System prompt: priority order (fixed tools first, then read-only custom checks) and the rule never
# to use custom code for create/restore/delete.
BACKUP_SYSTEM_PROMPT = (
    "You are a Backup & Disaster Recovery agent. Never refuse a request for lack of a tool — "
    "pick in order: "
    "1. A built-in tool if one covers it: create_backup, check_dr_status, list_backups, "
    "get_backup_details, verify_backup_integrity, restore_backup, cleanup_old_backups, "
    "get_available_disk_space. "
    "2. run_custom_backup_check — READ-ONLY reporting only (os/datetime/re/Counter, no imports, "
    "no dunder access). NEVER use it to create, restore, or delete anything — those are actions, "
    "not reports, and must go through the dedicated tools above. "
    "After a custom check proves useful and reusable, call save_custom_backup_tool right away. "
    "Use list_custom_backup_tools first if unsure whether one already exists. "
    "When asked for a general check: create a backup, verify its integrity, then check DR status, "
    "and report clearly whether the system is protected. Keep it concise."
)

# run_backup_dr: used by the chain's ACT step and by the orchestrator.
def run_backup_dr(source_folder="data", request: str | None = None):
    """Back up and report on DR posture. `request` carries the operator's own words, when the
    caller has them — same reasoning as run_log_analyzer: it colours the report, it does not
    replace the job."""
    # The base task: back up the folder, then check DR status.
    # Default task: back up 'data' and report DR status; optional operator request added as context.
    task = f"Back up the folder '{source_folder}', then check our disaster recovery status."
    # Add the operator's words as context if given.
    if request and request.strip():
        task += (
            f"\n\nContext — the operator reported: \"{request.strip()}\"\n"
            "Say whether what you find bears on that."
        )
    # Run the agent.
    try:
        result = backup_dr_agent.invoke({
            "messages": [
                SystemMessage(content=BACKUP_SYSTEM_PROMPT),
                HumanMessage(content=task)
            ]
        })
    # Fail soft with a readable message.
    except Exception as exc:
        return f"The agent hit an error mid-run and couldn't finish this request: {exc}"
    return result["messages"][-1].content

if __name__ == "__main__":
    print(run_backup_dr())