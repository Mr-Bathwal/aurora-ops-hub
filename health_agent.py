# =====================================================================================
# FILE: health_agent.py  -  THE HOST-AWARE SYSTEM HEALTH AGENT (ReAct agent + ContextVar + severity
# in code)
# =====================================================================================
# WHAT IT IS: the System Health ReAct agent, made HOST-AWARE: the same agent runs against ANY host
# through ANY
# transport (local, SSH or agent daemon). This is the file behind POST /api/hosts/{id}/health.
# KEYWORDS: ReAct agent (create_react_agent), CONTEXTVAR (per-request target host), StructuredTool,
# snapshot
#           cache (one round trip), evaluate() = severity decided by CODE not by the LLM, trace,
# thread safety.
# KEY IDEAS TO EXPLAIN:
#   1. TARGET IS AMBIENT: use_host() binds the transport for the current request in a ContextVar.
# The tools read it.
#      Not a module global (two customers' requests would overwrite each other = a cross-tenant
# leak) and not a
#      tool argument (a model that forgets host_id silently reports on the wrong machine).
#   2. THE MODEL EXPLAINS, CODE DECIDES: probes.evaluate() compares numbers with thresholds. The
# prompt tells the
#      model to repeat those verdicts verbatim and never compare numbers itself.
#   3. ONE SNAPSHOT PER RUN: collected once and cached, instead of one round trip per tool call.
# CROSS-Q (brief): WHY an ambient host (ContextVar) instead of a host_id tool argument?  A: the LLM
# would have to pass it correctly on every call, and a forgotten argument would silently inspect the
# WRONG machine - a wrong answer that looks right. WHY ContextVar and not a module global?  A:
# requests run in a thread pool; a global would let two concurrent requests overwrite each other's
# target (a cross-tenant leak). WHY cache one snapshot per run?  A: the agent calls 4-5 tools per
# report - one remote round trip instead of five. WHY compute the verdict (OK/WARNING/CRITICAL) in
# Python?  A: a model must not compare numbers to thresholds; code is authoritative and the prompt
# tells the model to report it verbatim. WHY severity from `status`, not from the report text?  A:
# the prose legitimately contains the words WARNING/CRITICAL even for a healthy host.
# HONEST NOTES: the agent is still an LLM (Groq) - tool choice and prose can vary run to run, but
# the numbers and verdicts come from code; Windows posture checks need an elevated agent.
"""The System Health agent, made host-aware.

`agents.py` builds its tools around direct `psutil` calls, which quietly hard-codes the
assumption that the machine being inspected is the machine running the code. That is correct
for a single-box product and wrong for a fleet — an enrolled server could be enrolled, online,
and answering job requests, and the health agent would still report on the API host.

The fix is not to thread a `host_id` parameter through twenty-one LangChain tools. Tools are
module-level singletons registered once at import; giving each an extra argument means the LLM
has to supply it correctly on every call, and a model that forgets it silently reports on the
wrong machine. A wrong answer that looks right is the worst failure mode available here.

Instead the target is ambient: `use_host()` binds a transport for the duration of a request via
a ContextVar, and the tools read it. ContextVar rather than a module global because uvicorn
runs sync endpoints in a thread pool — a global would let two concurrent requests for different
customers overwrite each other's target, which is a cross-tenant data leak, not a race.

One snapshot per run, cached for that run. The agent typically calls four or five tools per
report; without the cache that is five round trips to a remote host instead of one.
"""

# contextvars: per-request (and per-thread) storage. Each concurrent request sees its OWN value.
import contextvars
# json: tools return compact JSON text because the model reads text.
import json

# LangChain message types: SystemMessage = the agent's instructions, HumanMessage = the operator's
# question.
from langchain_core.messages import HumanMessage, SystemMessage
# StructuredTool: wraps a plain Python function as a tool the model can call (name + description +
# schema).
from langchain_core.tools import StructuredTool
# create_react_agent: LangGraph's prebuilt ReAct loop (think -> call a tool -> read the result ->
# repeat -> answer).
from langgraph.prebuilt import create_react_agent

# `llm` = the shared ChatGroq model (llama-3.3-70b-versatile, temperature 0) defined in agents.py.
from agents import llm
# The transport classes from transport.py: this file never needs to know which kind it is using.
from transport import LocalTransport, Transport, TransportError

# THE CONTEXTVAR: holds the current request's target. default=None means 'nothing bound yet'.
_target: contextvars.ContextVar = contextvars.ContextVar("itops_target", default=None)


# _Target: bundles the transport with everything cached for ONE run.
class _Target:
    """The transport for the current request, plus a per-request snapshot cache."""

    # Constructor receives the transport, a display label and (optionally) the host and org ids.
    def __init__(self, transport: Transport, label: str,
                 host_id: str | None = None, org_id: str | None = None):
        # The transport (local, ssh or agent) that all tools will use.
        self.transport = transport
        # Human-readable host name used in the prompt.
        self.label = label
        # Needed to load per-host thresholds and to record metrics history.
        self.host_id = host_id
        # Needed to scope metrics to the right customer (multi-tenancy).
        self.org_id = org_id
        # Cache slot for the snapshot (None until first collected).
        self._snapshot = None
        # Cache slot for the thresholds.
        self._thresholds = None
        # Every evaluation computed in this run is remembered here. WHY: severity must come from the
        # ARITHMETIC, not from scanning the model's text for the word CRITICAL.
        # Every evaluation computed during this run, so the endpoint can take severity from
        # the arithmetic instead of re-reading it out of the model's prose. Scanning the
        # report for "CRITICAL" classified a healthy host as critical the moment the model
        # wrote the sentence "findings with a level of WARNING or CRITICAL include:".
        # A list of evaluation dictionaries (one per tool call that evaluates).
        self.evaluations: list[dict] = []

    # Ranking used to find the WORST verdict: a host is as unhealthy as its worst finding.
    _RANK = {"HEALTHY": 0, "OK": 0, "WARNING": 1, "CRITICAL": 2}

    # thresholds(): warn/crit percentages for this host.
    def thresholds(self) -> dict:
        """Per-host warn/crit percentages, falling back to the defaults. Cached for the run so
        two tool calls do not hit the database twice for a value that cannot change mid-run."""
        # Compute once per run (cached).
        if self._thresholds is None:
            # Defaults: WARNING at 85%, CRITICAL at 95%.
            self._thresholds = {"warn": 85.0, "crit": 95.0}
            # If this is a registered host, look for its own thresholds (a database server at 90%
            # memory is fine, a web server is not).
            if self.host_id:
                try:
                    # Lazy import of the metrics module.
                    import metrics
                    # Read the per-host values from the database.
                    t = metrics.get_thresholds(self.host_id)
                    # Keep only warn and crit.
                    self._thresholds = {"warn": t["warn"], "crit": t["crit"]}
                # Any failure falls back silently to the defaults.
                except Exception:
                    pass
        # Return the cached thresholds.
        return self._thresholds

    # record_evaluation: remember one evaluation result.
    def record_evaluation(self, evaluation: dict) -> None:
        self.evaluations.append(evaluation)

    # overall_status: the most severe verdict seen across all evaluations.
    def overall_status(self) -> str:
        """Most severe verdict across every evaluation run. Two tool calls each return their
        own status; the host is as unhealthy as its worst finding."""
        # No evaluations were run, so the status is unknown.
        if not self.evaluations:
            return "UNKNOWN"
        # max(..., key=rank): picks HEALTHY < WARNING < CRITICAL using the _RANK table.
        return max((e.get("overall_status", "HEALTHY") for e in self.evaluations),
                   key=lambda s: self._RANK.get(s, 0))

    # snapshot(): ONE round trip that collects every cheap probe, cached for the run.
    def snapshot(self) -> dict:
        # First call only.
        if self._snapshot is None:
            # Ask the transport for the snapshot (local: in-process; agent: one queued job; ssh: one
            # remote run).
            self._snapshot = self.transport.snapshot()
            # Every collection is also a data point. Recording here rather than at the
            # endpoint means the history fills up from ordinary use — nobody has to remember
            # to turn monitoring on, and a host has a baseline by the second time anyone
            # looks at it.
            # Only registered hosts record history.
            if self.host_id and self.org_id:
                # try/except: bookkeeping must never break the health check the operator asked for.
                try:
                    # Lazy import.
                    import metrics
                    # Store the numeric readings (cpu, memory, disk, swap ...) in the metrics table:
                    # this is how the trend history fills up from ordinary use.
                    metrics.record_snapshot(self.org_id, self.host_id, self._snapshot)
                except Exception:
                    # Never let bookkeeping break the health check.
                    # Never let bookkeeping break the health check the operator asked for.
                    pass
        # Return the cached snapshot (on later calls this is instant).
        return self._snapshot

    # probe(): get ONE named probe, preferring the cached snapshot.
    def probe(self, name: str, **kwargs) -> dict:
        # The snapshot may not exist yet.
        snap = self._snapshot
        # If the snapshot already holds this probe and no special arguments were given, reuse it (no
        # extra round trip).
        if snap and name in snap and not kwargs:
            # Return the cached part.
            return snap[name]
        # Otherwise fall through to the transport (a real round trip).
        return self.transport.probe(name, **kwargs)


# use_host: a CONTEXT MANAGER (used with `with use_host(...):`) that binds the target for the
# duration of one request.
class use_host:
    """Context manager binding the machine every tool in this module will inspect."""

    # Build the target when the manager is created.
    def __init__(self, transport: Transport | None = None, label: str = "this server",
                 host_id: str | None = None, org_id: str | None = None):
        # `transport or LocalTransport()`: default to the local machine when none is given.
        self._target = _Target(transport or LocalTransport(), label, host_id, org_id)
        # Will hold the ContextVar token needed to restore the previous value.
        self._token = None

    # __enter__ runs at the start of the `with` block.
    def __enter__(self) -> _Target:
        # ContextVar.set returns a token; keep it so we can undo exactly this change.
        self._token = _target.set(self._target)
        # Return the target so the caller can read evaluations and the status afterwards.
        return self._target

    # __exit__ runs when the block ends, even after an exception.
    def __exit__(self, *exc) -> None:
        # reset(token) restores the previous value, so one request can never leak its target into
        # another.
        _target.reset(self._token)


# _current(): what every tool calls to find out which machine it should inspect.
def _current() -> _Target:
    # Read this request's target from the ContextVar.
    target = _target.get()
    # Nothing bound (a script or a test).
    if target is None:
        # Falling back to local keeps the module usable from a script or a test without
        # ceremony. Every API path binds a target explicitly.
        # Fall back to the local machine so the module works without ceremony. Every API path binds
        # a target explicitly.
        return _Target(LocalTransport(), "this server")
    # Return the bound target.
    return target


# _fmt: convert a dictionary result into compact JSON text for the model.
def _fmt(value) -> str:
    """Probes return dicts; the model reads text. Compact JSON rather than prose because the
    numbers must survive the trip unaltered — a tool that renders '89.2%' as 'high memory
    usage' has already done the judging the report is supposed to show its working for."""
    # default=str makes unusual values (datetimes) serialisable.
    return json.dumps(value, default=str)


# --- tools: functions the model can CALL ---
# --- tools -------------------------------------------------------------------------------

# _probe_tool: a factory that builds a tool for one named probe (cpu, memory, disk ...) so there is
# no copy-paste.
def _probe_tool(probe_name: str, description: str, **fixed):
    # The inner function is what the model actually calls (no arguments).
    def _fn() -> str:
        # try/except: report an unreachable host as TEXT the model can read.
        try:
            # Run the probe through the CURRENT target and format the result.
            return _fmt(_current().probe(probe_name, **fixed))
        except TransportError as exc:
            # Unreachable host: a readable message, not a crash.
            return f"Could not reach the host: {exc}"
    # Give the tool its name, such as get_cpu.
    _fn.__name__ = f"get_{probe_name}"
    # StructuredTool.from_function: wrap the function with a name and a description. The DESCRIPTION
    # is what the model reads to decide when to call it.
    return StructuredTool.from_function(func=_fn, name=f"get_{probe_name}",
                                        description=description)


# get_full_snapshot: the model's FIRST tool for any general check.
def get_full_snapshot() -> str:
    """Every cheap health metric for the target host in one call — CPU, memory, swap, disk,
    partitions, disk I/O, network, connections, top processes, process count, uptime, battery,
    temperature, logged-in users and interfaces. Use this first for any general health check;
    it is a single round trip where the individual tools are one each.

    Also returns an `evaluation` block containing the overall status and every threshold
    breach, already computed. Use those verdicts verbatim — do not re-derive them."""
    # Errors are returned as text.
    # Tool errors are returned as text so the LLM can read them and report 'unavailable' instead of
    # crashing the run.
    try:
        # Lazy import of the probes module.
        import probes
        # Find this request's target.
        target = _current()
        # One snapshot (cached).
        snap = target.snapshot()
        # THE KEY LINE OF THE DESIGN is the next two: severity is computed in CODE.
        # The verdicts travel with the data, so the model never has to compare a number to a
        # threshold. It got that backwards in testing — "80.7%, which is above the warning
        # threshold of 85%" — and a fluent wrong answer is worse than no answer.
        # evaluate(): pure, deterministic arithmetic (value vs threshold) producing findings and an
        # overall_status. No model involved.
        evaluation = probes.evaluate(snap, target.thresholds())
        # Remember it so the endpoint can read the status from the arithmetic later.
        target.record_evaluation(evaluation)
        # Return the data PLUS the evaluation block. The model is told to repeat these verdicts
        # verbatim.
        return _fmt({**snap, "evaluation": evaluation})
    # Unreachable host.
    except TransportError as exc:
        return f"Could not reach the host: {exc}"


# get_metric_trends: lets the model answer 'is this NORMAL for this host?' using stored history.
def get_metric_trends(window_hours: int = 24) -> str:
    """How CPU, memory, disk and swap have moved on this host over a recent window, with
    min/max/average/p95, the change across the window, and a direction of rising, falling or
    stable — plus any anomalies.

    Call this whenever the question is whether a reading is *normal*, when investigating a
    slow degradation, or when a metric looks high but is below its threshold. A single
    reading cannot distinguish a host that has always sat at 74% from one that was at 40%
    on Monday; this can. Returns sufficient_data=false where too little history exists yet."""
    # Find the target.
    # The target host is ambient (set by use_host() for this request) - see the module docstring.
    target = _current()
    # Trends need a registered host with history.
    if not target.host_id:
        return _fmt({"error": "No host bound; trends need a registered host."})
    # Errors are returned as JSON text.
    try:
        # Lazy import.
        import metrics
        # Compact JSON with the window, the stats, the anomalies and the thresholds.
        return _fmt({
            "window_hours": window_hours,
            # metrics.summary: min / max / average / p95 and a direction (rising, falling, stable)
            # per metric.
            "trends": metrics.summary(target.host_id, window_hours),
            # metrics.anomalies: findings a single reading cannot produce (e.g. a RISING disk
            # trend).
            "anomalies": metrics.anomalies(target.host_id, window_hours),
            # The thresholds used, so the model can mention them.
            "thresholds": target.thresholds(),
        })
    except Exception as exc:
        return _fmt({"error": f"Could not read history: {exc}"})


# get_posture_checks: six audit-facing checks (pending reboot, Windows updates, failed logons,
# failed tasks, time sync, certificate expiry). Windows only.
def get_posture_checks() -> str:
    """The six audit-facing checks in one call: pending reboot, Windows Update level, failed
    logon attempts, failed scheduled tasks, time synchronisation and certificate expiry.
    Windows only. Call this alongside get_full_snapshot for any full or general health check —
    resource metrics alone will not reveal a server that has been waiting to reboot for a
    fortnight or a backup task that stopped running. Returns findings already classified."""
    # Errors are returned as text.
    try:
        # Lazy import.
        import probes
        # Target for this request.
        target = _current()
        # One probe named 'posture' returns all six checks.
        result = target.probe("posture")
        # Same pattern: evaluate in code.
        evaluation = probes.evaluate(result, target.thresholds())
        # Record the evaluation.
        target.record_evaluation(evaluation)
        # Return data plus verdicts.
        return _fmt({**result, "evaluation": evaluation})
    except TransportError as exc:
        return f"Could not reach the host: {exc}"


# HEALTH_TOOLS: the full list the agent may use. The three SMART tools come first, then one small
# tool per probe.
HEALTH_TOOLS = [
    # Wrap get_full_snapshot as a tool. `description=__doc__` reuses the docstring as the model-
    # facing description.
    StructuredTool.from_function(func=get_full_snapshot, name="get_full_snapshot",
                                 description=get_full_snapshot.__doc__),
    StructuredTool.from_function(func=get_posture_checks, name="get_posture_checks",
                                 description=get_posture_checks.__doc__),
    # The trend tool.
    StructuredTool.from_function(func=get_metric_trends, name="get_metric_trends",
                                 description=get_metric_trends.__doc__),
    # From here: one tool per probe, created by the _probe_tool factory.
    _probe_tool("cpu", "CPU usage overall and per core, with core counts and load average."),
    _probe_tool("memory", "RAM usage: percent, total, used and available in GB."),
    _probe_tool("swap", "Swap/virtual memory usage, or whether swap is configured at all."),
    # Probe tools are generated by _probe_tool(name, description); the DESCRIPTION is what the LLM
    # reads to decide when to call each tool (good descriptions = better tool selection).
    _probe_tool("disk", "Disk usage of the root/system volume."),
    _probe_tool("partitions", "Every mounted partition with its usage and free space."),
    _probe_tool("disk_io", "Cumulative disk read/write volume and operation counts."),
    _probe_tool("network", "Network bytes sent/received plus error and dropped-packet counters."),
    _probe_tool("connections", "Count of active network connections grouped by TCP state."),
    _probe_tool("listening_ports", "Every listening port with the process and PID bound to it."),
    _probe_tool("interfaces", "Network adapters, whether each is up, and their IP addresses."),
    _probe_tool("top_processes", "Top processes by CPU and by memory."),
    _probe_tool("process_count", "Total running processes and threads."),
    _probe_tool("uptime", "How long the host has been up and when it last booted."),
    _probe_tool("battery", "Battery percentage and charging state (laptops only)."),
    _probe_tool("temperature", "CPU temperature, where the platform exposes a sensor."),
    _probe_tool("logged_in_users", "Users currently logged in and when their session started."),
    # Posture checks: slower, Windows-only, and the ones an auditor actually asks about.
    # --- posture checks: slower, Windows-only, and the ones an auditor actually asks about ---
    _probe_tool("pending_reboot",
                "Whether the host is waiting on a reboot to finish applying updates. Windows only."),
    _probe_tool("windows_updates",
                "Patch level: how many hotfixes are installed and the most recent ones. Windows only."),
    _probe_tool("failed_logins",
                "Failed logon attempts (Security event 4625) in the last 24 hours — a spike "
                "indicates a brute-force attempt. Windows only, needs an elevated agent."),
    _probe_tool("scheduled_task_failures",
                "Scheduled tasks that failed in the last 7 days — catches backup jobs that "
                "silently stopped running. Windows only."),
    _probe_tool("time_sync",
                "Clock synchronisation source and last successful sync. Skew breaks Kerberos "
                "and log correlation. Windows only."),
    _probe_tool("certificate_expiry",
                "Machine certificates expiring within 60 days. Windows only."),
]

# THE SYSTEM PROMPT. Notice the rules it enforces: (1) call BOTH snapshot and posture for a general
# check, (2) the `evaluation` verdicts are computed in code and AUTHORITATIVE, never compare numbers
# yourself, (3) ANSWER THE QUESTION ASKED FIRST, (4) write a complete report with real numbers, (5)
# end with 'Overall status: X' taken verbatim, (6) never estimate or invent a metric.
HEALTH_SYSTEM_PROMPT = (
    "You are a System Health agent inspecting ONE specific host.\n"
    "\n"
    "For any general or full health check, call BOTH get_full_snapshot and "
    "get_posture_checks. Resource metrics alone are not a health check — they will not show a "
    "server pending reboot for a fortnight or a backup task that stopped running. For a "
    "narrow question ('how much disk is free?'), call only the tool that answers it.\n"
    "\n"
    "Both tools return an `evaluation` block with `overall_status` and a `findings` list, "
    "each finding already carrying a `level` of OK, WARNING or CRITICAL. Those verdicts are "
    "computed in code and are authoritative. Report them as given. Never compare a number to "
    "a threshold yourself and never restate a level differently from the one supplied.\n"
    "\n"
    "ANSWER THE QUESTION THAT WAS ASKED FIRST, in one or two sentences, before anything "
    "else. If asked whether memory is trending upward, open by saying whether it is and by "
    "how much. A generic report that never addresses the specific question is a failure "
    "however accurate its numbers.\n"
    "When you called get_metric_trends, state what it found even if the answer is 'stable' — "
    "'memory has held between 73.4% and 73.9% across 7 readings' is the answer, and omitting "
    "it leaves the reader unable to tell whether you checked.\n"
    "\n"
    "Then WRITE A COMPLETE REPORT, not a one-line verdict. Always include:\n"
    "  1. A short paragraph on the host's overall condition.\n"
    "  2. A bulleted list of the key metrics WITH their actual values — CPU, memory (used of "
    "total), disk (used of total, free), swap, uptime, process count. Quote the real numbers.\n"
    "  3. Every finding whose level is WARNING or CRITICAL, spelled out with what it means "
    "and what to do about it.\n"
    "  4. Any check reporting available=false, named, with the reason. An unavailable check "
    "is not a pass.\n"
    "  5. A final line: 'Overall status: X' using evaluation.overall_status verbatim. When "
    "the two tools disagree, take the more severe of the two.\n"
    "\n"
    "Never estimate, never invent a metric you did not read, and never omit a value you were "
    "given."
)

# BUILD THE ReAct AGENT: model + tools -> a compiled LangGraph that loops think -> tool -> observe
# until it can answer.
health_agent = create_react_agent(llm, HEALTH_TOOLS)


# run_health_check: the function the API route calls.
def run_health_check(query: str = "Check this host's health and give me a full report.",
                     transport: Transport | None = None,
                     label: str = "this server",
                     host_id: str | None = None,
                     org_id: str | None = None) -> dict:
    """Run the health agent against one host.

    Returns the report, the tool trace, and — separately from both — the status computed in
    Python. Callers should take severity from `status`, never by reading the prose: the report
    legitimately contains the words WARNING and CRITICAL while explaining what they mean, so
    any substring scan over it misclassifies a healthy host the moment the model writes a
    sentence like "findings with a level of WARNING or CRITICAL include:"."""
    # Local import to avoid a circular import: api.py imports this module at startup.
    # Local import: api.py imports this module at start-up, so importing it at the top would be
    # circular.
    from api import run_with_trace  # local import: api imports this module at startup

    # `with use_host(...)`: bind the target (transport, label, ids) for just this block. `as target`
    # gives access to what was collected.
    with use_host(transport, label, host_id, org_id) as target:
        # run_with_trace (in api.py) runs the agent and converts its message history into a TRACE of
        # tool calls and tool results, plus the final report text.
        trace, report = run_with_trace(health_agent, [
            # System message = the prompt plus which host this is.
            SystemMessage(content=HEALTH_SYSTEM_PROMPT + f"\nThe host is: {label}."),
            # Human message = the operator's question.
            HumanMessage(content=query),
        ])
        # SEVERITY FROM ARITHMETIC: the worst verdict across every evaluation, not a word search in
        # the prose.
        status = target.overall_status()
        # Copy the list of evaluations for the response.
        evaluations = list(target.evaluations)
    # Return report (text), trace (tool calls), status (HEALTHY/WARNING/CRITICAL) and the
    # evaluations.
    return {"report": report, "trace": trace, "status": status, "evaluations": evaluations}
