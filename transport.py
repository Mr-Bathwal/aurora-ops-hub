# =====================================================================================
# FILE: transport.py  -  THE "3-MODE TRANSPORT LAYER (local, SSH, outbound-polling agent daemon)"
# (CV keyword)
# =====================================================================================
# WHAT IT IS: the SEAM between the agents' tools and the machine being inspected. The tools never
# know
# which kind of host they are talking to. The ONLY difference between the three modes is WHO OPENS
# THE CONNECTION:
#   LocalTransport  nobody - same machine. psutil + subprocess in process. Nothing to install.
#   SSHTransport    WE connect OUT to them with paramiko. No install, but we hold a credential that
# opens a
#                   shell (encrypted at rest with Fernet) and we need a network route into their
# estate.
#   AgentTransport  THEY connect out to us. A small daemon (itops_agent.py) POLLS this server every
# 3 s, so it
#                   crosses NAT and outbound-only firewalls. No inbound port is ever opened.
# KEYWORDS: abstraction / seam, polymorphism (base class Transport + 3 subclasses), factory
# (transport_for),
#           pull vs push-pull, job queue in SQLite, blocking wait + timeout, NAT / firewall,
# paramiko, psutil.
# CROSS-Q (brief): WHY a Transport abstraction?  A: agents.py (the LLM tools) must never learn how a
# host is reached; Local/SSH/Agent all answer the same three questions (run a command, read a file,
# give vitals) in the same shape. WHY three transports?  A: they suit different customers - Local =
# this server, SSH = no install on their side but we hold a secret and need a route in, Agent =
# outbound-only polling that survives NAT/firewalls. WHY does AgentTransport block and poll the job
# queue?  A: it lets a request/response API sit on top of an asynchronous channel; the timeout stops
# a request hanging when the machine is off. WHY shell=False + argv lists?  A: no shell parsing
# means no injection via ';' or '&&'. WHY reconnect SSH on every call?  A: the decrypted credential
# then exists only briefly in memory. WHY ship the same probes file to SSH targets?  A: one
# definition of every metric across local, agent and SSH.
# HONEST NOTES: SSH uses paramiko's AutoAddPolicy (trusts an unknown host key on first contact - a
# known gap noted below); SSH targets need python3 + psutil; AgentTransport waits by polling every
# 0.4 s.
"""How a tool actually reaches the machine it is inspecting.

This is the seam the whole multi-host story hangs on. Today `agents.py` calls `psutil` in
process, which silently hard-codes an assumption: the box being inspected is the box running
the code. That is fine for one machine and impossible for a customer's fleet.

A Transport answers three questions for *some* host — run this command, read this file, give
me vitals — and there are three implementations:

  LocalTransport   subprocess + psutil, i.e. exactly what the code does now.
  SSHTransport     the same commands over paramiko, with credentials decrypted per call.
  AgentTransport   queue a job and wait; the agent polls, executes locally, and posts back.

The asymmetry is deliberate. Local and SSH are *pull* — we act, and block until the machine
answers. Agent is *push-pull* — we leave work on a queue and the daemon collects it, which is
the only one of the three that survives NAT and an outbound-only firewall.

Vitals are returned in one shape regardless of transport, so everything upstream stays
transport-blind. That is the point of the abstraction: `agents.py` should never learn which
kind of host it is talking to.
"""

# json: payloads for the job queue are stored as JSON text in SQLite.
import json
# shlex: safely quotes command arguments before they are sent to a remote shell (prevents command
# injection).
import shlex
# time: used for the wait loop deadline and the sleep between polls.
import time
# uuid: makes unique job ids such as job_ab12cd34ef56.
import uuid

# db helpers: get_conn (this thread's SQLite connection), tx (a commit/rollback transaction block),
# utcnow (ISO timestamp).
from db import get_conn, tx, utcnow

# How long an API request will WAIT for an agent to answer a job (45 s). After that the job is
# marked 'expired'.
JOB_WAIT_TIMEOUT_SECONDS = 45
# How often the waiting API thread re-checks the jobs table (every 0.4 s).
JOB_POLL_INTERVAL_SECONDS = 0.4


# TransportError = 'we could not REACH the host'. Different from the host answering with bad news (a
# CRITICAL reading is not an error).
class TransportError(RuntimeError):
    """Reaching the host failed — distinct from the host answering with bad news."""


# BASE CLASS = the interface every transport must implement (this is what makes the layer
# swappable).
class Transport:
    # Overridden by each subclass: 'local', 'ssh' or 'agent'.
    kind = "unknown"

    # run_command: run an allow-listed command on the host and return its text output.
    def run_command(self, argv: list[str], timeout: int = 20) -> str:
        # NotImplementedError: a base-class method that subclasses MUST override.
        raise NotImplementedError

    # read_text_file: read a (size-capped) text file from the host, e.g. a log.
    def read_text_file(self, path: str, max_bytes: int = 200_000) -> str:
        raise NotImplementedError

    # vitals: the three headline numbers (cpu, memory, disk) in ONE shape for every transport.
    def vitals(self) -> dict:
        raise NotImplementedError

    # probe: run one NAMED measurement from probes.py (cpu, memory, disk, network ...). Named probes
    # = an allow-list, never arbitrary code.
    def probe(self, name: str, **kwargs) -> dict:
        """Run one named probe from `probes.PROBES` on this host and return its dict."""
        raise NotImplementedError

    # snapshot: EVERY cheap probe in ONE round trip. This matters most for the agent mode, where
    # each call costs a queue write plus a poll cycle.
    def snapshot(self) -> dict:
        """Every cheap probe in a single round trip.

        The reason this exists rather than looping over `probe()`: against an agent, each call
        is a queue write plus a poll cycle. Twenty-one of those is most of a minute and twenty
        one chances to time out. One snapshot is one round trip."""
        raise NotImplementedError

    # check: 'is the host reachable and what is it?'. Powers the Test connection button and fills in
    # OS facts at enrolment.
    def check(self) -> dict:
        """Prove the host is reachable and report what it is. Used by the 'Test connection'
        button, and by enrolment to fill in OS facts."""
        raise NotImplementedError


# --- MODE 1: LOCAL ---
# --- local -----------------------------------------------------------------------------------

# LocalTransport: the host IS the machine running the API. No network involved.
class LocalTransport(Transport):
    # Identifies this transport in the hosts table and in logs.
    kind = "local"

    # Run a command as a subprocess on this machine.
    def run_command(self, argv: list[str], timeout: int = 20) -> str:
        # Imported inside the method so importing transport.py stays cheap.
        import subprocess
        # try/except turns low-level errors into one friendly TransportError.
        try:
            # subprocess.run with capture_output: collect stdout and stderr as text instead of
            # printing them.
            proc = subprocess.run(argv, capture_output=True, text=True,
                                  # shell=False is a SECURITY choice: arguments are NOT parsed by a
                                  # shell, so no injection via ; or &&. timeout stops a hung
                                  # command.
                                  timeout=timeout, shell=False)
        # The program does not exist on this OS (for example a Windows-only command on Linux).
        except FileNotFoundError:
            # Convert it to TransportError with a readable message.
            raise TransportError(f"Command '{argv[0]}' is not available on this system.")
        # The command ran longer than the timeout.
        except subprocess.TimeoutExpired:
            raise TransportError(f"'{argv[0]}' timed out after {timeout}s.")
        # Return stdout + stderr as one trimmed string.
        return ((proc.stdout or "") + (proc.stderr or "")).strip()

    # Read a log or text file from this machine.
    def read_text_file(self, path: str, max_bytes: int = 200_000) -> str:
        # errors='replace' means odd bytes never crash the read. fh.read(max_bytes) caps the size
        # (200 KB by default).
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(max_bytes)

    # vitals() delegates to probes.py, the SINGLE definition of every metric.
    def vitals(self) -> dict:
        # probes is imported lazily to avoid circular imports and keep startup fast.
        import probes
        return probes.vitals()

    # Run one named probe in this process.
    def probe(self, name: str, **kwargs) -> dict:
        import probes
        return probes.run_probe(name, **kwargs)

    # Collect all cheap probes in one call (psutil reads are fast locally).
    def snapshot(self) -> dict:
        import probes
        return probes.snapshot()

    # check() for local is trivially ok=True plus facts (hostname, OS, version) from probes.facts().
    def check(self) -> dict:
        import probes
        return {"ok": True, **probes.facts()}


# --- MODE 2: SSH ---
# --- ssh -------------------------------------------------------------------------------------

# SSHTransport: WE connect out. Good for a quick trial because nothing is installed on the target.
class SSHTransport(Transport):
    """Connects out per call rather than holding a pool.

    A long-lived SSH connection per host would be faster, but it also means an open shell
    session sitting in memory for every customer machine indefinitely. Reconnecting costs a
    few hundred milliseconds against agent runs measured in seconds, and it keeps the window
    in which a decrypted credential exists as short as possible."""

    # Identifier shown in the hosts table.
    kind = "ssh"

    # Only the host id is kept. Credentials are fetched (and decrypted) PER CALL, never cached on
    # the object.
    def __init__(self, host_id: str):
        # Remember which host row this transport belongs to.
        self.host_id = host_id

    # _client(): open one SSH connection. Called at the start of every operation, closed at the end
    # (no pool).
    def _client(self):
        # paramiko is the Python SSH library (imported lazily because it is only needed for SSH
        # hosts).
        import paramiko
        # get_ssh_credentials decrypts the stored secret (Fernet) just for this call.
        from hosts import get_ssh_credentials
        # creds holds address, port, username, auth_method and the decrypted secret.
        creds = get_ssh_credentials(self.host_id)
        # Create an SSH client object.
        client = paramiko.SSHClient()
        # AutoAddPolicy trusts an unknown host key on first contact. Acceptable for a
        # control plane that owns its inventory; a hardened build should pin the key at
        # enrolment and refuse a change, since silently accepting a new key is exactly
        # what a man-in-the-middle needs.
        # SECURITY NOTE (known gap): AutoAddPolicy trusts an unknown host key the first time. A
        # hardened build would PIN the key at enrolment and refuse a change - otherwise a man-in-
        # the-middle is possible.
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        # Connection parameters collected in one dictionary.
        kwargs = {
            "hostname": creds["address"],
            "port": creds["port"],
            "username": creds["username"],
            # 12 s connect timeout so an unreachable host fails fast.
            "timeout": 12,
            # Do not use any local ssh-agent: only the credential we were given.
            "allow_agent": False,
            # Do not scan ~/.ssh for keys: only the stored credential is used.
            "look_for_keys": False,
        }
        # Two authentication methods are supported: password or private key.
        if creds["auth_method"] == "password":
            # Password auth: pass the decrypted password straight to paramiko.
            kwargs["password"] = creds["secret"]
        # Private-key auth: the stored text is a PEM/OpenSSH key body.
        else:
            import io
            # Wrap the text in an in-memory file object so paramiko can read it without writing the
            # key to disk.
            key_body = io.StringIO(creds["secret"])
            # pkey stays None until one key type parses.
            pkey = None
            # Try each supported key type in turn: Ed25519, RSA, ECDSA.
            for loader in (paramiko.Ed25519Key, paramiko.RSAKey, paramiko.ECDSAKey):
                try:
                    # Rewind the in-memory file before every attempt.
                    key_body.seek(0)
                    # from_private_key parses the key text into a key object.
                    pkey = loader.from_private_key(key_body)
                    # First type that works wins.
                    break
                # Wrong type for this key: ignore and try the next one.
                except Exception:
                    continue
            # No loader could parse it: tell the operator what formats are expected.
            if pkey is None:
                raise TransportError("Stored private key could not be parsed "
                                     "(expected OpenSSH Ed25519, RSA or ECDSA).")
            # Hand the parsed key to the connection arguments.
            kwargs["pkey"] = pkey
        # Open the connection, converting any low-level failure into a friendly TransportError.
        try:
            client.connect(**kwargs)
        except Exception as exc:
            raise TransportError(f"SSH connection to {creds['address']} failed: {exc}")
        # Return the connected client; the caller closes it in a finally block.
        return client

    # Run a command on the remote machine.
    def run_command(self, argv: list[str], timeout: int = 20) -> str:
        # Fresh connection for this one operation.
        client = self._client()
        # try/finally guarantees the connection is closed even if the command fails.
        try:
            # SECURITY: shlex.join quotes every argument so a space or semicolon cannot become a
            # second command on the remote shell.
            # shlex.join, never a bare join — an argument containing a space or a semicolon
            # would otherwise become extra commands on the remote shell.
            # Build the safely quoted command string.
            cmd = shlex.join(argv)
            # exec_command returns three file-like streams (stdin, stdout, stderr).
            _, stdout, stderr = client.exec_command(cmd, timeout=timeout)
            # Read all of stdout; decode bytes to text, replacing bad bytes.
            out = stdout.read().decode("utf-8", "replace")
            err = stderr.read().decode("utf-8", "replace")
            # Combine and trim the two outputs.
            return (out + err).strip()
        finally:
            # Always close the SSH connection, so a decrypted credential lives for the shortest
            # possible time.
            client.close()

    # Read a remote text file over SFTP (the file-transfer part of SSH).
    def read_text_file(self, path: str, max_bytes: int = 200_000) -> str:
        client = self._client()
        try:
            # open_sftp starts the SFTP subsystem on this connection.
            sftp = client.open_sftp()
            try:
                # sftp.open streams the file; read(max_bytes) caps how much is read.
                with sftp.open(path, "r") as fh:
                    return fh.read(max_bytes).decode("utf-8", "replace")
            # Close SFTP first, then the SSH connection.
            finally:
                sftp.close()
        finally:
            client.close()

    # vitals() over SSH uses plain POSIX tools (top, free, df) so the target needs NO extra
    # software.
    def vitals(self) -> dict:
        """Parsed from standard POSIX output rather than psutil, which is not installed on
        the target and should not have to be — an agentless transport that requires software
        on the target is not agentless."""
        # One remote shell line that prints CPU, memory and root-disk lines.
        raw = self.run_command(["sh", "-c",
                                "top -bn1 | head -3; free -m | head -2; df -P / | tail -1"])
        # Start with zeros so a missing line cannot raise an error.
        cpu = mem = disk = 0.0
        # Walk the output line by line and pick out each metric.
        for line in raw.splitlines():
            low = line.lower()
            # The '%Cpu(s)' line from top.
            if "%cpu" in low or low.startswith("%cpu"):
                # Split the line into numbers and words.
                for part in line.replace(",", " ").split():
                    # Keep only number-looking tokens.
                    if part.replace(".", "").isdigit():
                        # The number is only the idle value if the next characters are 'id'.
                        idle_next = "id" in line.split(part)[-1][:4]
                        if idle_next:
                            # CPU usage = 100 - idle percentage.
                            cpu = round(100.0 - float(part), 1)
                            break
            # The 'Mem:' line from free -m.
            elif low.startswith("mem:"):
                nums = [p for p in line.split() if p.replace(".", "").isdigit()]
                # Guard against empty values and division by zero.
                if len(nums) >= 2 and float(nums[0]):
                    # Memory percent = used / total * 100.
                    mem = round(float(nums[1]) / float(nums[0]) * 100, 1)
            # The df line for the root filesystem ('/').
            elif line.strip().endswith("/"):
                for part in line.split():
                    if part.endswith("%"):
                        # Disk percent comes from the token that ends with %.
                        disk = float(part.rstrip("%"))
        # Same output shape as the other transports: {cpu, memory, disk}.
        return {"cpu": cpu, "memory": mem, "disk": disk}

    # Where the probe script is copied on the target (mode 0600, owner-only).
    _REMOTE_PROBE_PATH = "/tmp/.itops_probes.py"

    # _run_remote_probes: copy probes.py to the target and run it there. Why: ONE definition of
    # every metric across local, agent and SSH.
    def _run_remote_probes(self, arg: str) -> dict:
        """Copy probes.py to the target and execute it there.

        The alternative — reimplementing every probe as shell parsing — means two versions of
        "what is memory usage" that will eventually disagree, and the SSH one would be the
        worse of the two. Shipping the same file costs a few KB per call and keeps exactly one
        definition of every metric across local, agent and SSH.

        Requires python3 and psutil on the target. That is a real prerequisite and is reported
        plainly rather than silently degrading to worse numbers."""
        # json parses the script's output.
        import json
        # os is used to find probes.py next to this file.
        import os

        # Absolute path of the local probes.py.
        local_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probes.py")
        # Open the SSH connection.
        client = self._client()
        try:
            # SFTP is used to upload the script.
            sftp = client.open_sftp()
            try:
                # Upload probes.py to /tmp/.itops_probes.py on the target.
                sftp.put(local_path, self._REMOTE_PROBE_PATH)
                # chmod 0600: only the owner can read or write the uploaded script.
                sftp.chmod(self._REMOTE_PROBE_PATH, 0o600)
            finally:
                sftp.close()
            # shlex.quote protects both the path and the probe name from shell injection.
            cmd = f"python3 {shlex.quote(self._REMOTE_PROBE_PATH)} {shlex.quote(arg)}"
            # Run it with python3 on the target (60 s timeout).
            _, stdout, stderr = client.exec_command(cmd, timeout=60)
            # Collect the JSON the script printed on stdout.
            out = stdout.read().decode("utf-8", "replace").strip()
            # Collect errors printed on stderr.
            err = stderr.read().decode("utf-8", "replace").strip()
        finally:
            # Always close the connection.
            client.close()

        # No output at all means something is missing on the target.
        if not out:
            # psutil is not installed on the target.
            if "ModuleNotFoundError" in err and "psutil" in err:
                # Tell the operator exactly how to fix it, or to use the agent instead.
                raise TransportError(
                    "The target has python3 but not psutil. Install it there "
                    "(`pip3 install psutil`), or enrol this host with the agent instead."
                )
            # python3 itself is missing.
            if "not found" in err.lower():
                raise TransportError(
                    "python3 was not found on the target. Agentless health checks need "
                    "python3 and psutil; the installed agent has no such requirement."
                )
            # Any other failure: include the first 300 characters of stderr.
            raise TransportError(f"Remote probe produced no output. stderr: {err[:300]}")
        # Turn the script's JSON output into a dict.
        try:
            return json.loads(out)
        # Unreadable output becomes a TransportError.
        except json.JSONDecodeError:
            raise TransportError(f"Remote probe returned unparseable output: {out[:300]}")

    # probe() over SSH.
    def probe(self, name: str, **kwargs) -> dict:
        # Parameterised probes are not supported here: the uploaded runner takes a probe NAME only.
        if kwargs:
            # Saying so is better than returning a default the caller cannot tell from a real
            # answer.
            # The standalone runner takes a probe name only. Anything parameterised has to go
            # through the agent, and saying so beats returning a default the caller did not ask
            # for and cannot tell apart from the real answer.
            return {"error": "Parameterised probes are not supported over SSH; "
                             "enrol this host with the agent."}
        # Run the named probe remotely.
        return self._run_remote_probes(name)

    # snapshot() over SSH = one remote run of the snapshot probe (one round trip).
    def snapshot(self) -> dict:
        return self._run_remote_probes("snapshot")

    # check() over SSH: uname and hostname tell us the OS family, version and name.
    def check(self) -> dict:
        # Three short commands in one remote call.
        out = self.run_command(["sh", "-c", "uname -s; uname -r; hostname"])
        # Clean the lines.
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        # Build the facts dictionary.
        return {
            "ok": bool(lines),
            "os_family": lines[0] if len(lines) > 0 else None,
            "os_version": lines[1] if len(lines) > 1 else None,
            "hostname": lines[2] if len(lines) > 2 else None,
        }


# --- MODE 3: AGENT (outbound-polling daemon) ---
# --- agent ------------------------------------------------------------------------------------

# AgentTransport: NO connection from us to them. We leave work in a QUEUE (the jobs table) and the
# daemon collects it.
class AgentTransport(Transport):
    """Queues work for a daemon that polls us.

    Every method here is the same shape: write a job, block until the agent writes a result or
    the clock runs out. The blocking wait is what lets a request-response API sit on top of a
    fundamentally asynchronous channel — and the timeout is what stops a request hanging
    forever when the machine is simply switched off."""

    # Identifier shown in the hosts table.
    kind = "agent"

    # Only the host id is kept.
    def __init__(self, host_id: str):
        # Jobs are filtered by this host id.
        self.host_id = host_id

    # _dispatch: the heart of the agent mode. Write a job, then block until the agent writes the
    # result or time runs out.
    def _dispatch(self, kind: str, payload: dict, timeout: int) -> dict:
        # Unique job id.
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        # tx() is a transaction block: commit on success, rollback on any exception.
        with tx() as c:
            # INSERT the job with status 'queued'. Parameters (?) are used instead of string
            # formatting to avoid SQL injection.
            c.execute(
                "INSERT INTO jobs (id, host_id, kind, payload_json, status, created_at) "
                "VALUES (?,?,?,?,'queued',?)",
                (job_id, self.host_id, kind, json.dumps(payload), utcnow()),
            )
        # The deadline for the whole wait (45 s normally, 75 s for a snapshot).
        deadline = time.time() + timeout
        # Get this thread's SQLite connection once, for the polling loop.
        conn = get_conn()
        # WAIT LOOP: keep checking until the deadline.
        while time.time() < deadline:
            # Read the job's current status and result.
            row = conn.execute(
                "SELECT status, result_json FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            # 'done' or 'failed' means the agent has answered.
            if row and row["status"] in ("done", "failed"):
                # Parse the JSON result the agent stored.
                result = json.loads(row["result_json"] or "{}")
                # A failed job becomes a TransportError carrying the agent's message.
                if row["status"] == "failed":
                    raise TransportError(result.get("error", "The agent reported a failure."))
                # Success: return the result dictionary to the tool that asked.
                return result
            # Sleep 0.4 s between checks, so the wait does not hammer the database.
            time.sleep(JOB_POLL_INTERVAL_SECONDS)
        # Deadline passed: mark the job 'expired' (only if still queued) so a late agent never runs
        # stale work.
        with tx() as c:
            c.execute("UPDATE jobs SET status = 'expired' WHERE id = ? AND status = 'queued'",
                      (job_id,))
        # Raise a clear error: the agent may be stopped or the machine switched off.
        raise TransportError(
            f"The agent on this host did not respond within {timeout}s. "
            "It may be stopped, or the machine may be offline."
        )

    # run_command through the agent: same call as the other transports, different mechanism
    # underneath.
    def run_command(self, argv: list[str], timeout: int = 20) -> str:
        # The command goes into the job payload. The daemon will still check its OWN allow-list
        # before running anything.
        return self._dispatch("run_command", {"argv": argv, "timeout": timeout},
                              JOB_WAIT_TIMEOUT_SECONDS).get("output", "")

    # read_text_file through the agent (the daemon refuses files that look like credentials).
    def read_text_file(self, path: str, max_bytes: int = 200_000) -> str:
        return self._dispatch("read_file", {"path": path, "max_bytes": max_bytes},
                              JOB_WAIT_TIMEOUT_SECONDS).get("content", "")

    # vitals through the agent.
    def vitals(self) -> dict:
        return self._dispatch("vitals", {}, JOB_WAIT_TIMEOUT_SECONDS)

    # probe through the agent: the daemon only runs probes that exist in the probes registry.
    def probe(self, name: str, **kwargs) -> dict:
        return self._dispatch("probe", {"name": name, "kwargs": kwargs},
                              JOB_WAIT_TIMEOUT_SECONDS)

    # snapshot through the agent.
    def snapshot(self) -> dict:
        # Longer budget (+30 s): the agent runs about sixteen collectors in one job.
        # A longer budget than a single probe: the agent runs sixteen collectors, and
        # `cpu` alone blocks half a second by design to produce a meaningful average.
        return self._dispatch("snapshot", {}, JOB_WAIT_TIMEOUT_SECONDS + 30)

    # check through the agent: a short 15 s wait.
    def check(self) -> dict:
        return self._dispatch("check", {}, 15)


# --- FACTORY ---
# --- factory -------------------------------------------------------------------------------------

# transport_for: the FACTORY. Give it a host row and it returns the right Transport object.
def transport_for(host: dict) -> Transport:
    # The hosts table has a connection_type column with a CHECK constraint: local, agent or ssh.
    kind = host["connection_type"]
    # local -> in-process.
    if kind == "local":
        return LocalTransport()
    # ssh -> connect out per call.
    if kind == "ssh":
        return SSHTransport(host["id"])
    # agent -> queue + polling daemon.
    if kind == "agent":
        return AgentTransport(host["id"])
    # Anything else is a programming error, reported clearly.
    raise TransportError(f"Unknown connection type '{kind}'.")
