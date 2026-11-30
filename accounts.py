# =====================================================================================
# FILE: accounts.py  -  USERS, ORGS, SESSIONS AND THE AUTHENTICATION DEPENDENCIES
# =====================================================================================
# KEYWORDS: org-scoped data (multi-tenancy), Principal (who is calling), OPAQUE SESSION TOKEN (only
# its SHA-256
#           is stored), session TTL 14 days, revocation (revoked flag), FastAPI dependency injection
#           (current_principal -> current_user / current_agent), dummy-verify timing defence, 401 vs
# 403.
# TWO KINDS OF CALLER: a human with a session cookie, and an enrolled agent with a Bearer agent key.
# CROSS-Q (brief): WHY everything scoped to an org, not a user?  A: the customer is a team; a
# user_id column would later have to become org_id everywhere (see the docstring). WHY a Principal
# class with user OR agent?  A: one auth dependency serves both human sessions and enrolled agents;
# routes then require user-only (current_user) or agent-only (current_agent). WHY a session cookie
# AND bearer support?  A: browsers want an HttpOnly cookie (not readable by JavaScript/XSS); scripts
# and agents need a header. WHY store only the digest of the token?  A: a stolen database can't be
# replayed as live sessions. WHY the dummy verify for unknown emails?  A: equalises timing so
# response time can't reveal which emails exist. WHY 401 vs 403?  A: 401 = not authenticated, 403 =
# authenticated but not allowed (e.g. an agent calling a user route).
# HONEST NOTES: no login rate-limiting or lockout is implemented here; expired sessions are rejected
# but this file has no cleanup job deleting old rows; registration is open (every signup creates its
# own new org and admin).
"""Users, orgs and sessions — registration, login, and the dependency every protected route
hangs off.

Every row is scoped to an org rather than a user, because the unit a customer buys is a team,
not a person. Making that the shape from the start is far cheaper than retrofitting it: a
`user_id` column on hosts would have to become `org_id` later, and every query written against
it rewritten.
"""

# uuid: random ids for orgs and users.
import uuid
# datetime helpers: session expiry timestamps.
from datetime import datetime, timedelta, timezone

# FastAPI: Depends (injection), HTTPException (error responses), Request (cookies/headers), status
# (HTTP code names).
from fastapi import Depends, HTTPException, Request, status
# Sessions are validated on every request by looking up the digest in the sessions table (a DB read
# per request, the price of instant revocation).

# Database helpers: connection, transaction block, UTC timestamp.
from db import get_conn, tx, utcnow
# Crypto helpers from security.py: scrypt password hash/verify, random tokens, SHA-256 digests.
from security import hash_password, new_token, token_digest, verify_password

# Sessions last 14 days.
SESSION_TTL_DAYS = 14
# Name of the cookie that carries the session token.
SESSION_COOKIE = "itops_session"


# Principal: WHO is making the request. A logged-in user OR an enrolled agent.
class Principal:
    """Who is making the request. Either a logged-in user, or an enrolled agent acting for its
    own host — both need to be authenticated, but they can do very different things."""

    # Keyword-only arguments (the *) so every field must be named at the call site.
    # Keyword-only arguments make call sites self-describing, e.g. Principal(org_id=...,
    # host_id=...).
    def __init__(self, *, user_id=None, org_id=None, email=None, role=None, host_id=None):
        # user_id is set for humans.
        self.user_id = user_id
        # org_id is set for both: every query is scoped to it (multi-tenancy).
        self.org_id = org_id
        # email and role are only for humans.
        self.email = email
        self.role = role
        # host_id is set only for agents: the host they act for.
        self.host_id = host_id

    # A property: computed when read.
    @property
    def is_agent(self) -> bool:
        # An agent is a Principal that has a host_id.
        return self.host_id is not None


# --- registration / login ---
# --- registration / login ----------------------------------------------------------------

# create_account: create an organisation and its first user (the admin).
def create_account(email: str, password: str, org_name: str) -> dict:
    """First user of an org becomes its admin. Raises on duplicate email."""
    # Normalise the email: trim spaces and lower-case.
    email = email.strip().lower()
    # Very basic validity check.
    if "@" not in email:
        raise ValueError("A valid email address is required.")
    # This thread's database connection.
    conn = get_conn()
    # Does a user with this email already exist? (SELECT 1 returns a row if so.) Parameters (?)
    # prevent SQL injection.
    existing = conn.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone()
    # Duplicate.
    if existing:
        raise ValueError("An account with that email already exists.")

    # Random readable ids such as org_ab12cd34ef56.
    org_id = f"org_{uuid.uuid4().hex[:12]}"
    user_id = f"usr_{uuid.uuid4().hex[:12]}"
    # One timestamp for both inserts.
    now = utcnow()
    # tx(): a TRANSACTION. Both inserts commit together or neither does.
    # Both inserts are one transaction: the org never exists without its admin.
    with tx() as c:
        # Insert the org (default name is '<email prefix>'s team').
        c.execute("INSERT INTO orgs (id, name, created_at) VALUES (?,?,?)",
                  (org_id, org_name or f"{email.split('@')[0]}'s team", now))
        # Insert the user.
        c.execute(
            "INSERT INTO users (id, org_id, email, password_hash, role, created_at) "
            "VALUES (?,?,?,?,?,?)",
            # hash_password -> scrypt hash (2x the OWASP floor). The first user of an org is
            # 'admin'.
            (user_id, org_id, email, hash_password(password), "admin", now),
        )
    # Return the new ids.
    return {"user_id": user_id, "org_id": org_id, "email": email}


# authenticate: check an email and password.
def authenticate(email: str, password: str) -> dict | None:
    """Returns the user row on success, None on any failure.

    The dummy verify on the unknown-email path is not defensive clutter: without it, a missing
    account returns in microseconds while a wrong password takes ~100 ms, and that gap is a
    reliable oracle for enumerating which addresses are registered."""
    # Normalise the email the same way as at signup.
    email = (email or "").strip().lower()
    conn = get_conn()
    # Look the user up by email.
    row = conn.execute(
        "SELECT id, org_id, email, password_hash, role FROM users WHERE email = ?", (email,)
    ).fetchone()
    # No such account.
    if row is None:
        # SECURITY: run a DUMMY scrypt verify anyway, so a missing account takes about as long
        # (about 100 ms) as a wrong password. Otherwise the timing gap lets an attacker list which
        # emails are registered.
        verify_password(password or "", "scrypt$65536$8$1$AAAA$AAAA")
        # Return None: authentication failed.
        return None
    # Wrong password: verify_password uses a constant-time comparison.
    if not verify_password(password or "", row["password_hash"]):
        return None
    # Success: remember the last login time.
    with tx() as c:
        c.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (utcnow(), row["id"]))
    # Return the user row as a dictionary.
    return dict(row)


# start_session: create a login session.
def start_session(user_id: str, user_agent: str | None = None) -> tuple[str, str]:
    """Returns (plaintext_token, expires_at). Only the digest is persisted."""
    # A random 256-bit token with the prefix itops_sess_ (the prefix makes leaks easy to spot).
    token = new_token("itops_sess_")
    # Expiry: now + 14 days (timezone-aware UTC).
    expires = (datetime.now(timezone.utc) + timedelta(days=SESSION_TTL_DAYS)).isoformat()
    # Store the session.
    with tx() as c:
        c.execute(
            # The table holds token_hash, NOT the token. A stolen database therefore does not hand
            # over live sessions.
            "INSERT INTO sessions (token_hash, user_id, created_at, expires_at, user_agent) "
            "VALUES (?,?,?,?,?)",
            # token_digest = SHA-256 of the token. The user agent is stored (first 200 characters)
            # for audit.
            (token_digest(token), user_id, utcnow(), expires, (user_agent or "")[:200]),
        )
    # Return the plaintext token ONCE (it goes into the HttpOnly cookie) and the expiry.
    return token, expires


# end_session: log out.
def end_session(token: str) -> None:
    with tx() as c:
        # Mark the session revoked (not deleted), so it stops working instantly.
        c.execute("UPDATE sessions SET revoked = 1 WHERE token_hash = ?", (token_digest(token),))


# resolve_session: turn a presented token into a Principal, or None.
def resolve_session(token: str) -> Principal | None:
    conn = get_conn()
    # Look up by the token's DIGEST and join the user.
    row = conn.execute(
        "SELECT s.expires_at, s.revoked, u.id AS user_id, u.org_id, u.email, u.role "
        "FROM sessions s JOIN users u ON u.id = s.user_id "
        "WHERE s.token_hash = ?",
        (token_digest(token),),
    ).fetchone()
    # Unknown or revoked.
    if row is None or row["revoked"]:
        return None
    # Expired (ISO timestamps compare correctly as text).
    # ISO-8601 UTC strings of the same format sort chronologically, so a plain string comparison
    # works.
    if row["expires_at"] <= utcnow():
        return None
    # Valid: build a Principal for a human (user_id, org_id, email, role).
    return Principal(user_id=row["user_id"], org_id=row["org_id"],
                     email=row["email"], role=row["role"])


# resolve_agent_key: authenticate an enrolled AGENT by its key.
def resolve_agent_key(key: str) -> Principal | None:
    """An enrolled agent authenticating as its own host."""
    conn = get_conn()
    # Find the host whose stored agent_key_hash matches the digest of the presented key.
    row = conn.execute(
        "SELECT h.id AS host_id, h.org_id FROM host_enrolment e "
        "JOIN hosts h ON h.id = e.host_id WHERE e.agent_key_hash = ?",
        (token_digest(key),),
    ).fetchone()
    # Unknown key.
    if row is None:
        return None
    # A Principal with org_id and host_id (no user).
    return Principal(org_id=row["org_id"], host_id=row["host_id"])


# --- FastAPI dependencies ---
# --- FastAPI dependencies -----------------------------------------------------------------

# _bearer: read an `Authorization: Bearer <token>` header.
def _bearer(request: Request) -> str | None:
    header = request.headers.get("authorization") or ""
    # Header names are case-insensitive; the scheme is 'Bearer'.
    if header.lower().startswith("bearer "):
        # Strip the 7-character 'Bearer ' prefix.
        return header[7:].strip()
    return None


# current_principal: the base dependency. It accepts a session cookie, a session bearer token OR an
# agent key.
def current_principal(request: Request) -> Principal:
    """Accepts a session cookie, a session bearer token, or an agent key.

    Cookie *and* bearer because the two callers differ: the browser wants an HttpOnly cookie it
    cannot leak to XSS, while scripts and the agent want a header they can set explicitly."""
    # Cookie first (browsers), otherwise the Authorization header (scripts and agents).
    # Order matters: the cookie wins; the bearer header is the fallback for non-browser clients.
    token = request.cookies.get(SESSION_COOKIE) or _bearer(request)
    if token:
        # Agent keys are recognisable by their itops_agent_ prefix.
        if token.startswith("itops_agent_"):
            # Try to resolve it as an agent key.
            agent = resolve_agent_key(token)
            if agent:
                return agent
        # Otherwise try it as a session token.
        principal = resolve_session(token)
        if principal:
            return principal
    # Nothing valid: HTTP 401 with a WWW-Authenticate header (the standard way to say
    # 'authenticate'). Not authenticated = 401.
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated.",
        headers={"WWW-Authenticate": "Bearer"},
    )


# current_user: a dependency for routes only a HUMAN may call. Depends(current_principal) chains the
# dependencies.
def current_user(principal: Principal = Depends(current_principal)) -> Principal:
    """Routes a human must call. An agent key is authenticated but is not a user — it may post
    its own results and nothing else."""
    # An agent key is authenticated but is NOT a user: 403 Forbidden (authenticated, not allowed).
    if principal.is_agent:
        raise HTTPException(status_code=403, detail="This endpoint requires a user session.")
    return principal


# current_agent: the mirror image for routes only an AGENT may call.
def current_agent(principal: Principal = Depends(current_principal)) -> Principal:
    # A human session cannot call the agent routes.
    if not principal.is_agent:
        raise HTTPException(status_code=403, detail="This endpoint requires an agent key.")
    return principal
