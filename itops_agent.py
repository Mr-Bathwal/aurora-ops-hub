# =====================================================================================
# FILE: itops_agent.py  -  THE "OUTBOUND-POLLING AGENT DAEMON" (mode 3 of the transport layer, CV
# keyword)
# =====================================================================================
# WHAT IT IS: the small program a customer runs on a server they want managed. It ONLY makes
# OUTBOUND HTTP
# requests: enrol once, then ask the control plane every 3 seconds 'is there any work for me?'.
# KEYWORDS: outbound-only / no inbound port, NAT and firewall friendly, ENROLMENT TOKEN (one hour,
# single use),
#           long-lived AGENT KEY (0600 file), POLLING + exponential BACKOFF, ALLOW-LIST of commands,
#           credential-file refusal, job handlers, httpx.
# FLOW:  python itops_agent.py --server URL --token T
#        1) POST /api/agent/enrol (token -> agent key)   2) loop: GET /api/agent/jobs
#        3) run the job locally   4) POST /api/agent/jobs/result   5) sleep 3 s and repeat.
# CROSS-Q (brief): WHY outbound-only polling and not the server connecting in?  A: no inbound port,
# no firewall rule, works behind NAT - installable without a conversation with the customer's
# security team. WHY a one-time enrolment token that is swapped for a long-lived agent key?  A: a
# copied install command found later in shell history is worthless (1-hour life, single use), and
# only the key hash is stored server-side. WHY an allow-list of commands?  A: a compromised control
# plane can ask for `ipconfig` but never for `rm -rf /` - the daemon can't be turned into a botnet
# node. WHY exponential back-off?  A: a down server isn't hammered by every agent at once. WHY the
# key file with 0600 permissions?  A: only the owner can read it.
# HONEST NOTES: the agent runs with whatever OS rights it was started with (some probes need an
# elevated account); it trusts the server URL given on the command line (use https in production).
"""The Aurora Ops host agent — the program a customer installs on a server they want managed.

    Enrol once, then run:
        python itops_agent.py --server https://ops.example.com --token itops_enrol_xxx

    On subsequent starts the saved key is reused:
        python itops_agent.py --server https://ops.example.com

Design in one line: **it only ever makes outbound requests.** It opens no port, needs no
inbound firewall rule, and works from behind NAT — which is what makes it installable on a
customer's network without a conversation with their security team. The control plane never
connects to this machine; this machine asks the control plane whether there is anything to do.

Three properties worth stating because each is a deliberate limit:

  * The enrolment token is spent immediately and replaced by a long-lived agent key stored at
    0600 in the user's home directory. The token has a one-hour life and one use, so a copy of
    an install command found later in a shell history is worthless.
  * Command execution is allowlisted (ALLOWED_COMMANDS). The control plane can ask for
    `ipconfig`; it cannot ask for `rm -rf /`. A compromised control plane therefore cannot use
    its fleet as a botnet, which is the failure mode that matters most for software like this.
  * File reads are capped and refuse anything that looks like a credential, mirroring the
    server-side rule so the boundary holds even if the caller is trusted.

Dependencies: `psutil` and `httpx`. Both are already required by the server, so a customer
running Python needs nothing exotic.
"""

# argparse: reads the --server and --token command-line flags.
import argparse
# json: payloads and results are JSON.
import json
# os: paths and file permissions.
import os
# platform: reports the OS name, version and hostname to the control plane.
import platform
# stat: permission bit constants, used to make the key file owner-only.
import stat
# subprocess: runs allow-listed commands on this machine.
import subprocess
# sys: exits cleanly on Ctrl+C.
import sys
# time: sleeps between polls.
import time

# Reported to the server at enrolment so the dashboard can show which agent build is running.
AGENT_VERSION = "1.0.0"
# POLL INTERVAL: how often the daemon asks for work when idle (3 seconds).
POLL_INTERVAL_SECONDS = 3
# BACKOFF CAP: when the server is unreachable the wait doubles up to this maximum (60 seconds).
POLL_BACKOFF_MAX_SECONDS = 60
# Where the long-lived agent key is stored: ~/.itops_agent_key in the user's home folder.
KEY_FILE = os.path.join(os.path.expanduser("~"), ".itops_agent_key")

# SECURITY: ALLOW-LIST. These are the ONLY commands the daemon will ever run, whatever the server
# asks.
# The complete set of things a control plane may ask this machine to run. Anything else is
# refused locally, whatever the server says.
# Maps a short command NAME (what the server may request) to the REAL argv that is executed.
ALLOWED_COMMANDS = {
    # Windows: full network adapter configuration.
    "ipconfig": ["ipconfig", "/all"],
    # Windows/Linux: network connections with process ids.
    "netstat": ["netstat", "-ano"],
    # Windows: running processes.
    "tasklist": ["tasklist"],
    # Windows: OS and hardware summary.
    "systeminfo": ["systeminfo"],
    # ARP table (IP to MAC).
    "arp": ["arp", "-a"],
    # Routing table.
    "route": ["route", "print"],
    # Linux/macOS: kernel and OS information.
    "uname": ["uname", "-a"],
    # Linux/macOS: disk usage in human-readable form.
    "df": ["df", "-h"],
    # Linux: memory usage in MB.
    "free": ["free", "-m"],
    # Linux/macOS: process list.
    "ps": ["ps", "aux"],
    # Who is logged in.
    "who": ["who"],
    # How long the machine has been up.
    "uptime": ["uptime"],
# A compromised control plane can NOT ask for `rm -rf /`: it is simply not in this dictionary. So it
# cannot use its fleet as a botnet.
}

# SECURITY: file names containing any of these words are refused, mirroring the server-side rule
# (defence in depth).
SECRET_MARKERS = ("env", "secret", "credential", "password", "pwd", "token", "key")


# Tiny logger. flush=True makes lines appear immediately, which matters when the output is piped to
# a log file.
def _log(msg: str) -> None:
    print(f"[itops-agent] {msg}", flush=True)


# --- key storage ---
# --- key storage ------------------------------------------------------------------------------

# Save the long-lived AGENT KEY that replaces the one-time enrolment token.
def save_key(key: str) -> None:
    # Write the key as text into ~/.itops_agent_key.
    with open(KEY_FILE, "w", encoding="utf-8") as fh:
        fh.write(key)
    # Then restrict the file permissions.
    try:
        # chmod 0600: only the owner can read or write it. This can be a no-op on some Windows
        # filesystems, hence the try/except.
        os.chmod(KEY_FILE, stat.S_IRUSR | stat.S_IWUSR)  # 0600; no-op on some Windows filesystems
    # Permission change not supported here: carry on.
    except OSError:
        pass


# Load the saved key on later starts, so no token is needed again.
def load_key() -> str | None:
    # No key file yet: this machine has not been enrolled.
    if not os.path.exists(KEY_FILE):
        return None
    # Read the key; `or None` turns an empty file into None.
    with open(KEY_FILE, "r", encoding="utf-8") as fh:
        return fh.read().strip() or None


# --- facts about this machine ---
# --- facts about this machine -------------------------------------------------------------------

# Facts sent at enrolment and returned by the 'check' job.
def local_facts() -> dict:
    return {
        # The machine's network name.
        "hostname": platform.node(),
        # 'Windows', 'Linux' or 'Darwin'.
        "os_family": platform.system(),
        # OS release/version string.
        "os_version": platform.release(),
        # The daemon's own version.
        "agent_version": AGENT_VERSION,
    }


# collect_vitals: cpu, memory and disk percentages using psutil.
def collect_vitals() -> dict:
    import psutil
    # Root of the main disk: C:\ on Windows, / elsewhere.
    root = "C:\\" if platform.system() == "Windows" else "/"
    return {
        # cpu_percent(interval=0.3) measures CPU over 0.3 s (a single instant reading would be
        # meaningless).
        "cpu": psutil.cpu_percent(interval=0.3),
        # Percentage of RAM in use.
        "memory": psutil.virtual_memory().percent,
        # Percentage of the root disk in use.
        "disk": psutil.disk_usage(root).percent,
    }


# --- job handlers: one function per job KIND the server can queue ---
# --- job handlers -------------------------------------------------------------------------------

# do_run_command: run an allow-listed command.
def do_run_command(payload: dict) -> dict:
    # The server sends argv, a list like ['ipconfig']. Only the first item (the NAME) is used.
    argv = payload.get("argv") or []
    # Nothing to run.
    if not argv:
        return {"error": "No command supplied."}
    # The requested command NAME.
    name = argv[0]
    # Look the name up in the ALLOWED_COMMANDS dictionary.
    allowed = ALLOWED_COMMANDS.get(name)
    # Not on the list: REFUSE locally. The real command line comes from OUR dictionary, never from
    # the server.
    if allowed is None:
        return {"error": f"Command '{name}' is not on this agent's allowlist."}
    # Run the approved command.
    try:
        # capture_output + text: collect stdout/stderr as text.
        proc = subprocess.run(allowed, capture_output=True, text=True,
                              # timeout is capped at 60 s whatever the server asks. shell=False: no
                              # shell parsing, so no injection.
                              timeout=min(int(payload.get("timeout", 20)), 60), shell=False)
    # The program does not exist on this OS.
    except FileNotFoundError:
        return {"error": f"'{name}' is not available on this system."}
    # The command ran too long.
    except subprocess.TimeoutExpired:
        return {"error": f"'{name}' timed out."}
    # Return the output, trimmed and capped at 20,000 characters so a huge output cannot flood the
    # server.
    return {"output": ((proc.stdout or "") + (proc.stderr or "")).strip()[:20000]}


# do_read_file: read a text file on this machine.
def do_read_file(payload: dict) -> dict:
    # The path the server asked for.
    path = payload.get("path") or ""
    # Just the file name, lower-case.
    base = os.path.basename(path).lower()
    # The name without its extension.
    stem = base.rsplit(".", 1)[0]
    # SECURITY: refuse hidden files (.env) and any name containing env, secret, credential,
    # password, token or key.
    if base.startswith(".") or any(m in stem for m in SECRET_MARKERS):
        # Clear refusal message instead of a silent failure.
        return {"error": f"Refusing to read '{base}' — it looks like a credential file."}
    # Must be a real file.
    if not os.path.isfile(path):
        return {"error": f"File not found: {path}"}
    # Size cap: default 200 KB, never more than 1 MB.
    limit = min(int(payload.get("max_bytes", 200_000)), 1_000_000)
    # errors='replace' so odd bytes cannot crash the read.
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return {"content": fh.read(limit)}


# do_probe: run one NAMED measurement from probes.py.
def do_probe(payload: dict) -> dict:
    """Run one named probe from probes.py. The allowlist is the probe registry itself — the
    control plane can ask for a reading, never for arbitrary code."""
    # Imported lazily so the daemon starts fast.
    import probes
    # The probe name requested.
    name = payload.get("name") or ""
    # ALLOW-LIST again: the probe REGISTRY itself. The control plane can ask for a reading, never
    # for arbitrary code.
    if name not in probes.PROBES:
        return {"error": f"Unknown probe '{name}'."}
    # Run the probe, passing any keyword arguments it takes.
    return probes.run_probe(name, **(payload.get("kwargs") or {}))


# do_snapshot: run every cheap probe in one go (one round trip back to the server).
def do_snapshot(_payload: dict) -> dict:
    import probes
    return probes.snapshot()


# HANDLERS: dispatch table that maps a job KIND to its function. Adding a new job type = adding one
# line here.
HANDLERS = {
    "run_command": do_run_command,
    "read_file": do_read_file,
    "probe": do_probe,
    "snapshot": do_snapshot,
    # vitals and check are tiny, so they are inline lambdas.
    "vitals": lambda _p: collect_vitals(),
    "check": lambda _p: {"ok": True, **local_facts()},
}


# --- main loop ---
# --- main loop ------------------------------------------------------------------------------------

# enrol: trade the one-time ENROLMENT TOKEN for a long-lived AGENT KEY.
def enrol(client, server: str, token: str) -> str:
    # POST /api/agent/enrol. This route is unauthenticated by necessity: the token IS the
    # credential.
    resp = client.post(f"{server}/api/agent/enrol",
                       # Send the token plus the machine's facts.
                       json={"enrol_token": token, **local_facts()}, timeout=20)
    # Anything but 200 means the token was wrong, expired (60 minutes) or already used.
    if resp.status_code != 200:
        detail = resp.json().get("detail", resp.text) if resp.text else resp.status_code
        # Stop the program with a readable reason.
        raise SystemExit(f"Enrolment failed: {detail}")
    # The server returned the agent key (shown ONCE; the server stores only its SHA-256 hash).
    key = resp.json()["agent_key"]
    # Save the key to disk with 0600 permissions.
    save_key(key)
    _log(f"Enrolled successfully. Key saved to {KEY_FILE}")
    return key


# run: the whole life of the daemon.
def run(server: str, token: str | None) -> None:
    # httpx is the HTTP client (lazy import).
    import httpx

    # Remove a trailing slash so URLs join cleanly.
    server = server.rstrip("/")
    # One HTTP client reused for every request (keeps connections open).
    with httpx.Client() as client:
        # Try the saved key first.
        key = load_key()
        # A token was given: this is the first run, so enrol.
        if token:
            key = enrol(client, server, token)
        # No key and no token: nothing to authenticate with.
        if not key:
            raise SystemExit(
                "No agent key found and no --token supplied. Create a host in the dashboard "
                "and run this with the enrolment token it gives you."
            )

        # Every later request proves identity with Authorization: Bearer <agent key>.
        headers = {"Authorization": f"Bearer {key}"}
        _log(f"Polling {server} every {POLL_INTERVAL_SECONDS}s. Ctrl+C to stop.")
        # Current wait time; resets to 3 s after each success.
        backoff = POLL_INTERVAL_SECONDS
        # THE POLLING LOOP: runs until the process is stopped.
        while True:
            try:
                # Ask the server: GET /api/agent/jobs (the server returns the oldest queued job for
                # THIS host, or none).
                resp = client.get(f"{server}/api/agent/jobs", headers=headers, timeout=20)
                # 401 means the key was rejected (host deleted or key reissued).
                if resp.status_code == 401:
                    raise SystemExit("Agent key rejected. Re-enrol with a fresh --token.")
                # Raise for any other HTTP error status.
                resp.raise_for_status()
                # job is a dict {id, kind, payload} or None.
                job = resp.json().get("job")
                # Success: reset the backoff to the normal interval.
                backoff = POLL_INTERVAL_SECONDS
            # Let a deliberate exit (SystemExit) pass through.
            except SystemExit:
                raise
            # Any other error (server restarting, flaky network).
            except Exception as exc:
                # BACKOFF: an unreachable server is normal and must never kill the agent.
                # The control plane being unreachable is normal (restarts, flaky links) and
                # must never kill the agent — back off instead, so a fleet reconnecting after
                # an outage does not arrive as a thundering herd.
                # Log the failure and the wait.
                _log(f"Poll failed ({exc}); retrying in {backoff}s")
                # Wait before retrying.
                time.sleep(backoff)
                # EXPONENTIAL BACKOFF: double the wait up to 60 s, so a fleet reconnecting after an
                # outage does not arrive all at once (thundering herd).
                backoff = min(backoff * 2, POLL_BACKOFF_MAX_SECONDS)
                # Skip the rest of this loop turn and poll again.
                continue

            # No work: sleep one poll interval, then ask again.
            if not job:
                time.sleep(POLL_INTERVAL_SECONDS)
                continue

            # A job arrived: log its id and kind.
            _log(f"Job {job['id']}: {job['kind']}")
            # Find the handler for this job kind.
            handler = HANDLERS.get(job["kind"])
            # Unknown kind: report a failure instead of crashing.
            if handler is None:
                result, status = {"error": f"Unknown job kind '{job['kind']}'."}, "failed"
            # Known kind: run it.
            else:
                # try/except so one bad job never stops the daemon.
                try:
                    # Call the handler with the job's payload.
                    result = handler(job.get("payload") or {})
                    # If the result contains an 'error' key the job counts as failed, otherwise
                    # done.
                    status = "failed" if "error" in result else "done"
                # Unexpected exception inside a handler.
                except Exception as exc:
                    result, status = {"error": str(exc)}, "failed"
            # Report the outcome back to the control plane.
            try:
                # POST /api/agent/jobs/result with the job id, status and result.
                client.post(f"{server}/api/agent/jobs/result", headers=headers,
                            json={"job_id": job["id"], "status": status, "result": result},
                            timeout=20)
            # If posting fails the job simply times out on the server side; the daemon keeps
            # running.
            except Exception as exc:
                _log(f"Could not post result for {job['id']}: {exc}")


# main: command-line entry point.
def main() -> None:
    # Define the flags.
    parser = argparse.ArgumentParser(description="Aurora Ops host agent")
    # --server is required: the control plane URL.
    parser.add_argument("--server", required=True, help="Control plane base URL")
    # --token is only needed on the first run.
    parser.add_argument("--token", help="One-time enrolment token (first run only)")
    # Parse the arguments.
    args = parser.parse_args()
    # Run and shut down cleanly on Ctrl+C.
    try:
        run(args.server, args.token)
    except KeyboardInterrupt:
        _log("Stopped.")
        sys.exit(0)


# Run main() only when started as a script.
if __name__ == "__main__":
    main()
