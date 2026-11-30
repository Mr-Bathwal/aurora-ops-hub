# =====================================================================================
# FILE: control_api.py  -  THE AUTHENTICATED CONTROL-PLANE ROUTES
# =====================================================================================
# WHAT IT IS: an APIRouter (mounted by api.py under /api) with every route that needs a logged-in
# user or an enrolled
# agent: signup/login/logout/me, hosts (agent and SSH), test connection, per-host health check (the
# LLM agent),
# snapshot / trends / series / thresholds (NO LLM), the AGENT'S OWN channel (enrol, poll jobs, post
# results),
# the runs history, the collector status and /health.
# KEYWORDS: APIRouter, Depends (dependency injection: current_user / current_agent), Pydantic
# schemas, org scoping
#           (multi-tenancy), HttpOnly SameSite cookie, enrolment, job claim (conditional UPDATE),
# audit trail (runs),
#           404 for another org's host, 502 when a host cannot be reached.
# TWO KINDS OF CALLER: a USER (browser cookie) and an AGENT (Bearer key). The dependencies keep them
# apart.
# CROSS-Q (brief): WHY a separate control-plane router?  A: the original demo endpoints (api.py)
# stay untouched while everything NEW (accounts, hosts, enrolment, runs, metrics) is authenticated
# from day one; ITOPS_REQUIRE_AUTH=1 later closes the legacy routes too. WHY org scoping on every
# query (get_host(org_id, host_id))?  A: a host id from another tenant must look like 'not found'
# (404), so there is no cross-tenant leak. WHY 502 for transport errors?  A: Bad Gateway = our API
# is fine but the upstream host (SSH/agent) failed. WHY jobs claimed with a conditional UPDATE?  A:
# atomic - two agents racing can't both win the same job. WHY lazy imports (health_agent, metrics,
# collector)?  A: they import api.py at start-up; importing them inside the function breaks the
# circular import.
# HONEST NOTES: the legacy routes are OPEN by default (secure mode is opt-in); the lists here have
# simple caps (e.g. runs limited to 1-500) but no pagination cursor; /api/health reports whether
# auth and the production encryption key are actually enabled so a weak deployment is visible.
"""Control-plane routes: accounts, hosts, agent enrolment, and the run history.

Mounted as a router on the existing app rather than replacing it. The legacy single-machine
endpoints keep working exactly as they did — the demo does not break the moment auth exists —
while everything new is authenticated from the first commit. `ITOPS_REQUIRE_AUTH=1` flips the
legacy routes closed too, which is the production posture; the default is open so that
switching it on is a deliberate act rather than something discovered in a meeting.
"""

# json: store traces and job payloads as JSON text.
import json
# os: read environment settings (ITOPS_REQUIRE_AUTH, ITOPS_PUBLIC_URL).
import os
# uuid: random ids for runs.
import uuid

# FastAPI: APIRouter (group of routes), Depends (inject a dependency), HTTPException (return an
# error status), Request and Response (access cookies/headers).
from fastapi import APIRouter, Depends, HTTPException, Request, Response
# Pydantic: BaseModel validates request bodies; Field adds rules such as min_length.
from pydantic import BaseModel, Field

# hosts.py: the data-access layer for hosts and enrolment (imported as hosts_repo).
import hosts as hosts_repo
# accounts.py: users, sessions and the authentication dependencies.
from accounts import (
    SESSION_COOKIE, Principal, authenticate, create_account, current_agent,
    current_user, end_session, start_session,
)
# db helpers: SQLite connection, transaction block, timestamp.
from db import get_conn, tx, utcnow
# is_production_key: reports whether a real encryption key is configured.
from security import is_production_key
# The transport factory and its error type.
from transport import TransportError, transport_for

# The router. Every path below starts with /api.
router = APIRouter(prefix="/api")


# ITOPS_REQUIRE_AUTH=1 turns authentication on for the legacy endpoints too.
def require_auth_enabled() -> bool:
    # True when the variable is '1', 'true' or 'yes'.
    return os.environ.get("ITOPS_REQUIRE_AUTH", "").lower() in ("1", "true", "yes")


# legacy_guard: a DEPENDENCY attached to the old single-machine endpoints in api.py.
def legacy_guard(request: Request) -> Principal | None:
    """Attached to the original single-machine endpoints.

    Open by default so the existing product keeps working the moment this ships, and closed
    the instant `ITOPS_REQUIRE_AUTH=1` is set. A flag that silently does nothing is worse than
    no flag, so this is a real dependency on every legacy route rather than a note in a
    README — flipping it is the one-line production cutover."""
    # Flag off (default): let everyone in so the existing demo keeps working.
    if not require_auth_enabled():
        # Return None: no principal.
        return None
    # Flag on: reuse the real authentication.
    from accounts import current_principal
    # current_principal raises 401 if the request has no valid cookie, token or agent key.
    return current_principal(request)


# --- request body schemas (Pydantic) ---
# --- schemas -------------------------------------------------------------------------------

# Signup body.
class SignupBody(BaseModel):
    email: str
    # Field(min_length=8): FastAPI rejects short passwords with a 422 before the code runs.
    password: str = Field(min_length=8)
    # Optional workspace/organisation name.
    org_name: str = ""


# Login body.
class LoginBody(BaseModel):
    email: str
    password: str


# Body for adding an AGENT host: just a name.
class AgentHostBody(BaseModel):
    name: str


# Body for adding an SSH host.
class SSHHostBody(BaseModel):
    name: str
    # Where to connect.
    address: str
    username: str
    # Default SSH port.
    port: int = 22
    # 'password' or 'private_key'.
    auth_method: str = "password"
    # The credential; it is encrypted (Fernet) before it touches the disk.
    secret: str


# Body the agent sends at enrolment.
class EnrolBody(BaseModel):
    # The one-time enrolment token.
    enrol_token: str
    # Facts about the machine.
    hostname: str | None = None
    os_family: str | None = None
    os_version: str | None = None
    agent_version: str | None = None


# Body the agent sends to report a finished job.
class JobResultBody(BaseModel):
    # Which job.
    job_id: str
    # 'done' or anything else (treated as failed).
    status: str
    # The job's result dictionary.
    result: dict = {}


# --- accounts ---
# --- accounts -------------------------------------------------------------------------------

# POST /api/auth/signup: create an organisation, an admin user and a session.
@router.post("/auth/signup")
# FastAPI injects the parsed body, the raw request, and a response object we can set cookies on.
def signup(body: SignupBody, request: Request, response: Response):
    # create_account hashes the password with scrypt and inserts the org and user in one
    # transaction.
    try:
        account = create_account(body.email, body.password, body.org_name)
    # A duplicate email or a bad address raises ValueError.
    except ValueError as exc:
        # Turn it into HTTP 400 with the message.
        raise HTTPException(status_code=400, detail=str(exc))
    # Every org gets a 'local' host (the machine the API runs on) so the dashboard is never empty.
    hosts_repo.ensure_local_host(account["org_id"], account["user_id"])
    # start_session creates a random token and stores only its SHA-256 digest.
    token, expires = start_session(account["user_id"], request.headers.get("user-agent"))
    # Put the token in an HttpOnly cookie.
    _set_session_cookie(response, token)
    # Return the account details (and the token, for non-browser clients).
    return {**account, "session_token": token, "expires_at": expires}


# POST /api/auth/login.
@router.post("/auth/login")
def login(body: LoginBody, request: Request, response: Response):
    # authenticate checks the email and verifies the scrypt hash.
    user = authenticate(body.email, body.password)
    # No match.
    if user is None:
        # SECURITY: the SAME message for 'no such account' and 'wrong password'. More detail would
        # tell an attacker which half was right.
        # One message for both "no such account" and "wrong password" — anything more
        # specific tells an attacker which half they got right.
        # HTTP 401 Unauthorized.
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    # Ensure the local host exists for this org.
    hosts_repo.ensure_local_host(user["org_id"], user["id"])
    # New session token (stored hashed).
    token, expires = start_session(user["id"], request.headers.get("user-agent"))
    # Set the cookie.
    _set_session_cookie(response, token)
    # Return who logged in.
    return {
        "user_id": user["id"], "org_id": user["org_id"], "email": user["email"],
        "session_token": token, "expires_at": expires,
    }


# POST /api/auth/logout: requires a logged-in USER (Depends(current_user)).
@router.post("/auth/logout")
def logout(request: Request, response: Response, principal: Principal = Depends(current_user)):
    # Read the session cookie.
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        # Mark the session as revoked in the database (instant logout).
        end_session(token)
    # Tell the browser to delete the cookie.
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"ok": True}


# GET /api/auth/me: the console calls this on page load to learn who is signed in (the three-state
# session hook).
@router.get("/auth/me")
def me(principal: Principal = Depends(current_user)):
    return {"user_id": principal.user_id, "org_id": principal.org_id,
            "email": principal.email, "role": principal.role}


# _set_session_cookie: all cookie security settings in ONE place.
def _set_session_cookie(response: Response, token: str) -> None:
    """HttpOnly so XSS cannot read it; SameSite=Lax so a cross-site form post cannot ride it.
    `secure` is on only when a TLS origin is configured — setting it unconditionally would
    make the cookie silently vanish over plain http://localhost during development."""
    # response.set_cookie(name, value, flags...).
    response.set_cookie(
        SESSION_COOKIE, token,
        # httponly=True: JavaScript cannot read the cookie (limits XSS damage). samesite='lax': a
        # cross-site form post cannot ride it (CSRF protection).
        httponly=True, samesite="lax",
        # secure only when the public URL is https. Setting it on plain http://localhost would make
        # the cookie vanish in development.
        secure=os.environ.get("ITOPS_PUBLIC_URL", "").startswith("https"),
        # Valid for 14 days; available on all paths.
        max_age=60 * 60 * 24 * 14, path="/",
    )


# --- hosts ---
# --- hosts -----------------------------------------------------------------------------------

# GET /api/hosts: list the caller's hosts.
@router.get("/hosts")
# current_user: only a logged-in HUMAN may call this (an agent key gets 403).
def get_hosts(principal: Principal = Depends(current_user)):
    # Make sure the 'local' host exists.
    hosts_repo.ensure_local_host(principal.org_id, principal.user_id)
    # ORG SCOPING: list_hosts filters by the caller's org_id, so one customer never sees another's
    # machines.
    return {"hosts": hosts_repo.list_hosts(principal.org_id)}


# GET /api/hosts/{host_id}: one host.
@router.get("/hosts/{host_id}")
def get_one_host(host_id: str, principal: Principal = Depends(current_user)):
    """No conflict with the POST /hosts/agent and /hosts/ssh routes below — those are POST,
    this is GET, so FastAPI never has to choose between them."""
    # get_host filters by BOTH org_id and host id.
    host = hosts_repo.get_host(principal.org_id, host_id)
    # A host from another org looks exactly like a missing one: 404 (it does not even confirm it
    # exists).
    if host is None:
        raise HTTPException(status_code=404, detail="Host not found.")
    return host


# POST /api/hosts/agent: create an AGENT host and issue its enrolment token.
@router.post("/hosts/agent")
def add_agent_host(body: AgentHostBody, principal: Principal = Depends(current_user)):
    """Returns the enrolment token and a ready-to-paste install command. The token is visible
    exactly once — it is stored hashed, so this response is the only chance to copy it."""
    # Creates a 'pending' host row and a one-time token (60 minutes). Only the token's SHA-256 is
    # stored.
    host = hosts_repo.create_agent_host(principal.org_id, body.name, principal.user_id)
    # The address the daemon must call back (ITOPS_PUBLIC_URL).
    base = os.environ.get("ITOPS_PUBLIC_URL", "http://localhost:8000")
    # A ready-to-paste install command for the customer.
    host["install_command"] = (
        f"python itops_agent.py --server {base} --token {host['enrol_token']}"
    )
    # The plaintext token is returned exactly ONCE; it cannot be recovered later (reissue instead).
    return host


# POST /api/hosts/{id}/reissue: new enrolment token if the first was lost or expired.
@router.post("/hosts/{host_id}/reissue")
def reissue(host_id: str, principal: Principal = Depends(current_user)):
    try:
        # Issue a fresh one-time enrolment token for this host (the plaintext is returned once; only
        # its hash is stored).
        return hosts_repo.reissue_enrolment(principal.org_id, host_id)
    except ValueError as exc:
        # Validation problems from the repository layer -> HTTP 400.
        raise HTTPException(status_code=400, detail=str(exc))


# POST /api/hosts/ssh: create an SSH host with stored credentials.
@router.post("/hosts/ssh")
def add_ssh_host(body: SSHHostBody, principal: Principal = Depends(current_user)):
    try:
        # create_ssh_host encrypts the secret with Fernet before storing it.
        host = hosts_repo.create_ssh_host(
            principal.org_id, body.name, principal.user_id,
            address=body.address, port=body.port, username=body.username,
            # The secret (password or private key) is encrypted with Fernet inside hosts_repo before
            # it is stored.
            auth_method=body.auth_method, secret=body.secret,
        )
    # Validation errors (missing fields, bad auth_method) become HTTP 400.
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return host


# POST /api/hosts/{id}/test: the 'Test connection' button.
@router.post("/hosts/{host_id}/test")
def test_host(host_id: str, principal: Principal = Depends(current_user)):
    """Reaches out and reports back. Also backfills the OS facts, so a successful test is
    what turns a 'pending' row into a real inventory entry."""
    # Load the host (org scoped).
    host = hosts_repo.get_host(principal.org_id, host_id)
    if host is None:
        raise HTTPException(status_code=404, detail="Host not found.")
    # Ask the transport (local, ssh or agent) to check the host.
    try:
        # transport_for picks the right class; .check() proves reachability and returns OS facts.
        facts = transport_for(host).check()
    # Cannot reach the host.
    except TransportError as exc:
        # Record the failure on the host row so the dashboard shows it.
        hosts_repo.set_host_status(host_id, "error", str(exc))
        # Return ok False with the reason.
        return {"ok": False, "error": str(exc)}
    # Success: update the host row in one transaction.
    with tx() as c:
        # COALESCE keeps the old value when the new fact is missing.
        c.execute(
            "UPDATE hosts SET status='online', last_error=NULL, last_seen_at=?, "
            "os_family=COALESCE(?,os_family), os_version=COALESCE(?,os_version), "
            "hostname=COALESCE(?,hostname) WHERE id=?",
            # Parameter tuple in placeholder order; COALESCE(?, column) keeps the old value when a
            # fact is missing (None).
            (utcnow(), facts.get("os_family"), facts.get("os_version"),
             facts.get("hostname"), host_id),
        )
    # Return ok True plus the facts.
    return {"ok": True, **facts}


# POST /api/hosts/{id}/health: run the LLM System Health agent on THIS host.
@router.post("/hosts/{host_id}/health")
def host_health(host_id: str, query: str = "Check this host's health and give me a full report.",
                principal: Principal = Depends(current_user)):
    """Run the System Health agent against a specific host.

    This is the endpoint the legacy `/api/system-health` should have been: that one has no
    host parameter and can therefore only ever inspect the machine running the API, however
    many servers the customer has enrolled."""
    # Lazy import to avoid a circular import with api.py.
    # Imported here (not at the top) to avoid a circular import with api.py.
    from health_agent import run_health_check

    # Load the host (org scoped).
    host = hosts_repo.get_host(principal.org_id, host_id)
    if host is None:
        raise HTTPException(status_code=404, detail="Host not found.")
    # Build the right transport for this host.
    try:
        transport = transport_for(host)
    except TransportError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # run_health_check binds the transport with use_host() (a ContextVar) and runs the ReAct agent.
    result = run_health_check(query, transport=transport, label=host["name"],
                              host_id=host_id, org_id=principal.org_id)
    # Severity comes from the arithmetic computed in code, not from the model's prose.
    # Severity comes from the arithmetic, not the prose. See run_health_check's docstring.
    # Map HEALTHY/WARNING/CRITICAL to short codes the console understands.
    severity = {"HEALTHY": "ok", "WARNING": "warn", "CRITICAL": "crit"}.get(
        result.get("status"), "unknown")
    # Save the run in the runs table: this is the AUDIT TRAIL, kept in the database so it survives a
    # cleared browser cache.
    run_id = record_run(
        org_id=principal.org_id, host_id=host_id, user_id=principal.user_id,
        agent_key="health", request_text=query, report=result["report"],
        # Save the run: the tool trace, and the severity computed in Python (not parsed from the
        # model's prose).
        trace=result["trace"], severity=severity,
    )
    # Return the result plus the run id, the host, and the severity.
    return {**result, "run_id": run_id, "host_id": host_id,
            "host_name": host["name"], "severity": severity}



# GET /api/hosts/{id}/snapshot: raw structured metrics with NO LLM. Deterministic, fast and free.
@router.get("/hosts/{host_id}/snapshot")
def host_snapshot(host_id: str, principal: Principal = Depends(current_user)):
    """Raw structured metrics for a host, with no LLM in the path. This is what a dashboard
    or a threshold alert should read — deterministic, fast, and free.

    Also records the reading, so polling this endpoint *is* the monitoring: history
    accumulates from ordinary dashboard use rather than needing a separate collector."""
    # Lazy imports of the metrics and probes modules.
    # Lazy import of the metrics repository.
    import metrics as metrics_repo
    import probes as probes_mod

    # Load the host (org scoped).
    host = hosts_repo.get_host(principal.org_id, host_id)
    if host is None:
        raise HTTPException(status_code=404, detail="Host not found.")
    # One round trip to the host via its transport.
    try:
        snap = transport_for(host).snapshot()
    # Host unreachable: 502 Bad Gateway (our server is fine, the upstream host is not).
    except TransportError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    # Also record the reading: polling this endpoint IS the monitoring, so history builds from
    # ordinary use.
    try:
        metrics_repo.record_snapshot(principal.org_id, host_id, snap)
    # Bookkeeping must never break the response.
    except Exception:
        pass
    # This host's own warn/crit thresholds.
    thresholds = metrics_repo.get_thresholds(host_id)
    # Return the snapshot plus an `evaluation`: findings and an overall status computed by plain
    # arithmetic (probes.evaluate).
    return {**snap, "evaluation": probes_mod.evaluate(
        snap, {"warn": thresholds["warn"], "crit": thresholds["crit"]})}


# GET /api/hosts/{id}/trends: baselines, direction of travel and anomalies. No LLM.
@router.get("/hosts/{host_id}/trends")
def host_trends(host_id: str, hours: int = 24, principal: Principal = Depends(current_user)):
    """Baselines, direction of travel, and anomalies for one host. No LLM."""
    import metrics as metrics_repo

    # Org check first.
    if hosts_repo.get_host(principal.org_id, host_id) is None:
        raise HTTPException(status_code=404, detail="Host not found.")
    # Clamp the window between 1 hour and 90 days.
    hours = max(1, min(hours, 24 * 90))
    # Return per-metric trends, anomalies and thresholds.
    return {"host_id": host_id, "window_hours": hours,
            # summary(): min, max, average, p95, change and direction (rising/falling/stable).
            "trends": metrics_repo.summary(host_id, hours),
            # anomalies(): findings a single reading cannot produce, e.g. a rising disk trend.
            "anomalies": metrics_repo.anomalies(host_id, hours),
            "thresholds": metrics_repo.get_thresholds(host_id)}


# GET /api/hosts/{id}/series/{metric}: the raw time series for charts.
@router.get("/hosts/{host_id}/series/{metric}")
def host_series(host_id: str, metric: str, hours: int = 24,
                principal: Principal = Depends(current_user)):
    """Raw time series for charting."""
    # Raw time series for charting (e.g. memory over the last N hours).
    import metrics as metrics_repo

    # Tenant check: a host that doesn't belong to the caller's org looks like 404.
    if hosts_repo.get_host(principal.org_id, host_id) is None:
        raise HTTPException(status_code=404, detail="Host not found.")
    try:
        # hours is clamped to 1..2160 (90 days) so a request can't ask for an unbounded range.
        return {"metric": metric, "hours": hours,
                "points": metrics_repo.series(host_id, metric, hours=max(1, min(hours, 2160)))}
    # Unknown metric name -> 400.
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# Body for updating thresholds: all fields optional.
class ThresholdBody(BaseModel):
    warn_pct: float | None = None
    crit_pct: float | None = None
    notes: str | None = None


# GET thresholds for a host.
@router.get("/hosts/{host_id}/thresholds")
def get_host_thresholds(host_id: str, principal: Principal = Depends(current_user)):
    import metrics as metrics_repo

    # Read the thresholds for this host (404 if not the caller's host).
    if hosts_repo.get_host(principal.org_id, host_id) is None:
        raise HTTPException(status_code=404, detail="Host not found.")
    return metrics_repo.get_thresholds(host_id)


# PUT thresholds: per-host warning and critical percentages.
@router.put("/hosts/{host_id}/thresholds")
def put_host_thresholds(host_id: str, body: ThresholdBody,
                        principal: Principal = Depends(current_user)):
    """Per-host warning and critical percentages. A database server idling at 90% memory is
    doing its job; a web server at 90% is about to fall over. One global number cannot be
    correct for both."""
    import metrics as metrics_repo

    # Same tenant check before changing anything.
    if hosts_repo.get_host(principal.org_id, host_id) is None:
        raise HTTPException(status_code=404, detail="Host not found.")
    try:
        # set_thresholds validates (e.g. warn must be below crit) and saves.
        return metrics_repo.set_thresholds(host_id, body.warn_pct, body.crit_pct, body.notes)
    # Invalid values become HTTP 400.
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# GET one named probe on a host (cpu, memory, ...).
@router.get("/hosts/{host_id}/probe/{probe_name}")
def host_probe(host_id: str, probe_name: str, principal: Principal = Depends(current_user)):
    host = hosts_repo.get_host(principal.org_id, host_id)
    # Look the host up (org-scoped); None -> 404.
    if host is None:
        raise HTTPException(status_code=404, detail="Host not found.")
    try:
        # transport_for(host) picks local / SSH / agent-polling transport; .probe(name) runs one
        # read-only probe.
        return transport_for(host).probe(probe_name)
    # TransportError (unreachable, auth failed, timeout) -> 502 with the message.
    except TransportError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


# GET quick vitals (cpu, memory, disk) from a host.
@router.get("/hosts/{host_id}/vitals")
def host_vitals(host_id: str, principal: Principal = Depends(current_user)):
    host = hosts_repo.get_host(principal.org_id, host_id)
    if host is None:
        raise HTTPException(status_code=404, detail="Host not found.")
    try:
        # Same pattern for the quick vitals bundle.
        return transport_for(host).vitals()
    except TransportError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


# DELETE a host (and, through ON DELETE CASCADE, its jobs, credentials, metrics and settings).
@router.delete("/hosts/{host_id}")
def remove_host(host_id: str, principal: Principal = Depends(current_user)):
    # delete_host returns False when no row matched this org.
    if not hosts_repo.delete_host(principal.org_id, host_id):
        raise HTTPException(status_code=404, detail="Host not found.")
    return {"ok": True}


# --- THE AGENT'S OWN CHANNEL: the routes the polling daemon calls ---
# --- the agent's own channel --------------------------------------------------------------------

# POST /api/agent/enrol: trade the one-time token for an agent key.
@router.post("/agent/enrol")
# NO Depends(...): unauthenticated by necessity, because the agent has no key yet. The token is the
# credential.
def agent_enrol(body: EnrolBody):
    """Unauthenticated by necessity — the agent has no key yet; the enrolment token *is* the
    credential, which is why it is single-use and short-lived."""
    try:
        # redeem_enrolment verifies the token hash and expiry, burns the token and issues the key in
        # ONE transaction.
        return hosts_repo.redeem_enrolment(body.enrol_token, body.model_dump())
    # Invalid, expired or already-used token: HTTP 400.
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# GET /api/agent/jobs: the daemon POLLS this every 3 seconds.
@router.get("/agent/jobs")
# current_agent: only a valid AGENT KEY may call this (a user session gets 403).
def agent_poll(principal: Principal = Depends(current_agent)):
    """Long-poll-lite: claim the oldest queued job for this host, or return nothing.

    The claim is a conditional UPDATE rather than a SELECT followed by an UPDATE, so two
    agents racing on the same host cannot both win the same job."""
    # Heartbeat: touch last_seen_at (throttled to once per 30 s so polling does not hammer SQLite).
    # Heartbeat: touch last_seen_at (throttled).
    hosts_repo.touch_host(principal.host_id)
    # This thread's database connection.
    conn = get_conn()
    # Find the OLDEST queued job for THIS host only.
    row = conn.execute(
        "SELECT id, kind, payload_json FROM jobs WHERE host_id = ? AND status = 'queued' "
        "ORDER BY created_at LIMIT 1",
        (principal.host_id,),
    ).fetchone()
    # Nothing queued.
    if row is None:
        # Reply {job: null}: the daemon sleeps and polls again.
        return {"job": None}
    # Try to CLAIM the job in a transaction.
    with tx() as c:
        # Conditional UPDATE: `... WHERE id=? AND status='queued'`. If two daemons race, only one
        # UPDATE still matches.
        cur = c.execute(
            "UPDATE jobs SET status='claimed', claimed_at=? WHERE id=? AND status='queued'",
            (utcnow(), row["id"]),
        )
    # rowcount 0 means someone else claimed it first.
    if cur.rowcount == 0:
        # So this daemon gets nothing this time.
        return {"job": None}
    # Hand the job (id, kind, payload) to the daemon.
    return {"job": {"id": row["id"], "kind": row["kind"],
                    "payload": json.loads(row["payload_json"] or "{}")}}


# POST /api/agent/jobs/result: the daemon reports the outcome.
@router.post("/agent/jobs/result")
def agent_result(body: JobResultBody, principal: Principal = Depends(current_agent)):
    # Anything other than 'done' is stored as 'failed'.
    status = "done" if body.status == "done" else "failed"
    # Update the job row.
    with tx() as c:
        c.execute(
            "UPDATE jobs SET status=?, result_json=?, finished_at=? "
            # `AND host_id=?` means an agent can only complete ITS OWN jobs.
            "WHERE id=? AND host_id=?",
            (status, json.dumps(body.result), utcnow(), body.job_id, principal.host_id),
        )
    # Another heartbeat.
    hosts_repo.touch_host(principal.host_id)
    return {"ok": True}


# --- run history ---
# --- run history ------------------------------------------------------------------------------

# record_run: write one row per agent run (keyword-only arguments, hence the leading *).
def record_run(*, org_id, host_id, user_id, agent_key, request_text,
               report, trace, severity, error=None) -> str:
    # Random run id such as run_ab12cd34ef56.
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    # Insert inside a transaction.
    with tx() as c:
        c.execute(
            "INSERT INTO runs (id, org_id, host_id, user_id, agent_key, request, report, "
            # Insert the run record: who, which host/agent, request, report, trace JSON, severity
            # and timestamps.
            "trace_json, severity, started_at, finished_at, error) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, org_id, host_id, user_id, agent_key, request_text, report,
             # trace as JSON text, plus timestamps and any error.
             json.dumps(trace or []), severity, utcnow(), utcnow(), error),
        )
    return run_id


# GET /api/runs: the audit trail for this org, newest first.
@router.get("/runs")
def list_runs(limit: int = 50, principal: Principal = Depends(current_user)):
    conn = get_conn()
    rows = conn.execute(
        # Newest runs first, joined to hosts to show the host name.
        "SELECT r.id, r.host_id, r.agent_key, r.request, r.report, r.severity, "
        "r.started_at, r.error, h.name AS host_name "
        "FROM runs r LEFT JOIN hosts h ON h.id = r.host_id "
        "WHERE r.org_id = ? ORDER BY r.started_at DESC LIMIT ?",
        # Limit clamped to 1-500.
        # (org, limit) parameters; limit clamped to 1..500.
        (principal.org_id, max(1, min(limit, 500))),
    ).fetchall()
    # Convert database rows to dictionaries.
    return {"runs": [dict(r) for r in rows]}


# GET /api/collector: is background collection actually running? A monitoring product whose own
# collector silently stopped is blind, so this is visible from outside.
@router.get("/collector")
def collector_status(principal: Principal = Depends(current_user)):
    """Whether background collection is actually running, and how the last cycle went.

    Worth an endpoint of its own: a monitoring product whose own collector has quietly stopped
    still renders perfectly, still answers every question, and is silently blind. That failure
    has to be visible from the outside."""
    # Collector status: is the background sampler alive and when did it last run?
    import collector

    return collector.status()


# POST /api/collector/run: collect metrics for every host right now.
@router.post("/collector/run")
def collector_run_now(principal: Principal = Depends(current_user)):
    import collector

    # Trigger one sampling pass right now.
    return collector.collect_now()


# GET /api/health: deployment posture. auth_enforced and production_encryption_key should both be
# true in production.
@router.get("/health")
def health():
    """Deployment posture at a glance. Both flags being false is fine locally and is a
    release blocker in production — which is exactly why they are reported rather than
    assumed."""
    # Health payload: ok flag, whether auth is enforced, whether a real encryption key is
    # configured.
    return {
        "ok": True,
        "auth_enforced": require_auth_enabled(),
        "production_encryption_key": is_production_key(),
    }
