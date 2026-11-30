# =====================================================================================
# FILE: hosts.py  -  THE HOST REGISTRY: local, agent and SSH hosts, enrolment and the heartbeat
# =====================================================================================
# KEYWORDS: connection_type (local / agent / ssh = WHO OPENS THE CONNECTION), enrolment token ->
# agent key
#           (single use, 60 minutes, only SHA-256 hashes stored), Fernet-encrypted SSH credentials,
# org scoping,
#           heartbeat throttling (write amplification story), transactions.
# CROSS-Q (brief): WHY a 'local' host row?  A: 'no hosts configured' is never a special case in the
# UI - the box the API runs on is host #1. WHY hash the enrolment token and agent key?  A: plaintext
# is shown once; a stolen database can't be replayed. WHY burn the enrolment token in the same
# transaction that issues the agent key?  A: an intercepted token is useless once used. WHY throttle
# touch_host to about once per 30 s?  A: agents poll every 3 s; writing every poll would serialise
# the whole SQLite database behind heartbeat updates (the docstring records the measured login
# slowdown). WHY org_id in every query?  A: tenants must never see each other's hosts.
# HONEST NOTES: SQLite serialises writes, so very large fleets would need another database;
# credentials are encrypted at rest (security.py) but decrypted in memory during an SSH connection.
"""The host registry — every machine the platform can inspect, and how it reaches each one.

Three connection types, and the difference between them is entirely a question of who opens
the socket:

  local  the box the API itself runs on. What the product does today, kept as a first-class
         row so 'no hosts configured' is never a special case in the UI.

  agent  a daemon on the customer's server enrols once with a short-lived token, receives a
         long-lived key, then *polls outbound* for work. Nothing inbound is ever opened, so it
         crosses NAT and corporate firewalls without a conversation with their network team,
         and we never hold a credential that grants shell access.

  ssh    we connect out to them with stored credentials. No install on their side, which is
         genuinely easier to trial — but it means holding a secret that opens a shell, and it
         needs a route into their estate. Encrypted at rest (see security.py); the plaintext
         exists only in memory during a connection.

Both of the last two are supported because they suit different customers, not because either
is a fallback for the other: agent for anything long-lived and firewalled, SSH for a quick
proof-of-value or a box nobody will install software on.
"""

# uuid: random ids such as hst_ab12cd34ef56.
import uuid
# datetime helpers for token expiry and heartbeat age.
from datetime import datetime, timedelta, timezone

# Database helpers.
from db import get_conn, tx, utcnow
# Crypto helpers: Fernet encrypt/decrypt for SSH credentials, random tokens and SHA-256 digests.
from security import decrypt_secret, encrypt_secret, new_token, token_digest

# An enrolment token is valid for 60 minutes and can be used once.
ENROL_TOKEN_TTL_MINUTES = 60


# _row_to_host: convert a database row to a dict.
def _row_to_host(row) -> dict:
    # sqlite3.Row to a normal dictionary.
    host = dict(row)
    # Drop org_id from the response; the caller already knows its own org.
    host.pop("org_id", None)
    return host


# list_hosts: every host of ONE org (org scoping).
def list_hosts(org_id: str) -> list[dict]:
    conn = get_conn()
    # One query with two sub-selects: the SSH address (if any) and the time the agent enrolled.
    rows = conn.execute(
        "SELECT h.*, "
        "  (SELECT address FROM host_credentials WHERE host_id = h.id) AS address, "
        "  (SELECT enrolled_at FROM host_enrolment WHERE host_id = h.id) AS enrolled_at "
        # `WHERE h.org_id = ?`: only the caller's org. Newest first.
        "FROM hosts h WHERE h.org_id = ? ORDER BY h.created_at DESC",
        (org_id,),
    ).fetchall()
    # Return a list of dictionaries.
    return [_row_to_host(r) for r in rows]


# get_host: ONE host, but only if it belongs to this org.
def get_host(org_id: str, host_id: str) -> dict | None:
    conn = get_conn()
    row = conn.execute(
        # Filtering on BOTH id and org_id means another customer's host id simply returns nothing.
        "SELECT * FROM hosts WHERE id = ? AND org_id = ?", (host_id, org_id)
    ).fetchone()
    # None becomes a 404 in control_api.py.
    return _row_to_host(row) if row else None


# ensure_local_host: every org gets a 'local' host so the dashboard is never empty.
def ensure_local_host(org_id: str, user_id: str | None = None) -> dict:
    """Every org gets a 'local' host representing the machine the API runs on. Idempotent."""
    conn = get_conn()
    # Does this org already have one?
    row = conn.execute(
        "SELECT * FROM hosts WHERE org_id = ? AND connection_type = 'local'", (org_id,)
    ).fetchone()
    # Yes: return it (the function is idempotent).
    if row:
        return _row_to_host(row)
    # Imported here because it is only needed on first creation.
    import platform
    # Generate a host id.
    host_id = f"hst_{uuid.uuid4().hex[:12]}"
    # Insert in a transaction.
    with tx() as c:
        c.execute(
            "INSERT INTO hosts (id, org_id, name, connection_type, status, os_family, "
            "os_version, hostname, last_seen_at, created_at, created_by) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            # Name it 'This server (local)'; status online; OS facts come from the platform module.
            (host_id, org_id, "This server (local)", "local", "online",
             platform.system(), platform.release(), platform.node(),
             utcnow(), utcnow(), user_id),
        )
    # Return the stored row.
    return get_host(org_id, host_id)


# --- agent-based hosts ---
# --- agent-based hosts ---------------------------------------------------------------------

# create_agent_host: a pending host plus a one-time enrolment token.
def create_agent_host(org_id: str, name: str, user_id: str) -> dict:
    """Creates a pending host and issues a one-time enrolment token.

    The token is returned in plaintext here and nowhere else — it is hashed before storage, so
    if the operator loses it the only remedy is to reissue. That is the intended trade: a
    retrievable enrolment token is a permanent credential sitting in a database."""
    # New host id.
    host_id = f"hst_{uuid.uuid4().hex[:12]}"
    # New enrolment token with the prefix itops_enrol_.
    token = new_token("itops_enrol_")
    # Expiry: now + 60 minutes.
    expires = (datetime.now(timezone.utc)
               + timedelta(minutes=ENROL_TOKEN_TTL_MINUTES)).isoformat()
    # Two inserts in ONE transaction.
    with tx() as c:
        # The hosts row: connection_type 'agent', status 'pending'.
        c.execute(
            "INSERT INTO hosts (id, org_id, name, connection_type, status, created_at, created_by) "
            "VALUES (?,?,?,?,?,?,?)",
            (host_id, org_id, name, "agent", "pending", utcnow(), user_id),
        )
        # The enrolment row: ONLY THE HASH of the token is stored.
        c.execute(
            "INSERT INTO host_enrolment (host_id, enrol_token_hash, enrol_expires_at) "
            "VALUES (?,?,?)",
            (host_id, token_digest(token), expires),
        )
    # Reload the row.
    host = get_host(org_id, host_id)
    # Add the PLAINTEXT token to the response: this is the only time it ever leaves the server.
    host["enrol_token"] = token
    host["enrol_expires_at"] = expires
    # Return it to the route, which adds the install command.
    return host


# reissue_enrolment: replace the token if it was lost or has expired.
def reissue_enrolment(org_id: str, host_id: str) -> dict:
    host = get_host(org_id, host_id)
    # Only agent hosts use enrolment.
    if not host or host["connection_type"] != "agent":
        raise ValueError("Not an agent host.")
    # A brand-new token.
    token = new_token("itops_enrol_")
    expires = (datetime.now(timezone.utc)
               + timedelta(minutes=ENROL_TOKEN_TTL_MINUTES)).isoformat()
    # Overwrite the stored hash and expiry.
    with tx() as c:
        c.execute(
            "UPDATE host_enrolment SET enrol_token_hash = ?, enrol_expires_at = ? "
            "WHERE host_id = ?",
            (token_digest(token), expires, host_id),
        )
    # Return the new plaintext token once.
    return {"enrol_token": token, "enrol_expires_at": expires}


# redeem_enrolment: called by the DAEMON. Trade the token for a long-lived agent key.
def redeem_enrolment(token: str, facts: dict) -> dict:
    """Called by the agent itself, unauthenticated, with the token from its install command.

    Exchanges it for a long-lived agent key and burns the enrolment token in the same
    transaction, so a token intercepted in transit is useless the moment it has been used
    once — and a replay is visibly a second machine trying to enrol."""
    # Look up the enrolment row by the token's digest.
    conn = get_conn()
    row = conn.execute(
        "SELECT e.host_id, e.enrol_expires_at, e.agent_key_hash, h.org_id "
        "FROM host_enrolment e JOIN hosts h ON h.id = e.host_id "
        "WHERE e.enrol_token_hash = ?",
        (token_digest(token),),
    ).fetchone()
    # No match: wrong or already used (a used token's hash is erased below).
    if row is None:
        raise ValueError("Invalid or already-used enrolment token.")
    # Expired (older than 60 minutes).
    if row["enrol_expires_at"] and row["enrol_expires_at"] <= utcnow():
        raise ValueError("This enrolment token has expired. Reissue one from the dashboard.")

    # Create the long-lived AGENT KEY (prefix itops_agent_).
    agent_key = new_token("itops_agent_")
    # One transaction does all of this atomically.
    with tx() as c:
        # Store the key's HASH and ERASE the enrolment token and its expiry: the token is single
        # use.
        c.execute(
            "UPDATE host_enrolment SET agent_key_hash = ?, enrol_token_hash = NULL, "
            "enrol_expires_at = NULL, enrolled_at = ? WHERE host_id = ?",
            (token_digest(agent_key), utcnow(), row["host_id"]),
        )
        # Mark the host online and save the machine's facts (OS, hostname, agent version).
        c.execute(
            "UPDATE hosts SET status = 'online', os_family = ?, os_version = ?, hostname = ?, "
            "agent_version = ?, last_seen_at = ? WHERE id = ?",
            (facts.get("os_family"), facts.get("os_version"), facts.get("hostname"),
             facts.get("agent_version"), utcnow(), row["host_id"]),
        )
    # Return the key; the daemon saves it with 0600 permissions.
    return {"host_id": row["host_id"], "agent_key": agent_key}


# A host's last_seen_at is written at most every 30 seconds.
HEARTBEAT_WRITE_INTERVAL_SECONDS = 30


# touch_host: the HEARTBEAT, called on every agent poll (every 3 s).
def touch_host(host_id: str) -> None:
    """Heartbeat, throttled.

    This is called on every agent poll, and agents poll every three seconds. Writing on each
    one is write amplification with a multiplier of the fleet size: a hundred hosts is thirty
    -odd `UPDATE`s per second, forever, purely to record that nothing has changed. SQLite
    serialises writes, so that queue is what every *other* write in the system — a login, a
    metric sample, a job result — ends up waiting behind.

    Measured here: eight stray agents polling was enough to push a browser login from about a
    second to sixty-eight. The fix is not a faster database, it is not doing the write.

    Skipping it costs nothing real. `last_seen_at` is used to answer "is this host alive",
    where thirty seconds of granularity is far finer than the question needs — a host is not
    declared dead until it has been silent for minutes."""
    # Read the current status and last-seen time.
    conn = get_conn()
    row = conn.execute("SELECT last_seen_at, status FROM hosts WHERE id = ?",
                       (host_id,)).fetchone()
    # Already online and has a timestamp.
    if row is not None and row["status"] == "online" and row["last_seen_at"]:
        # Parse the timestamp.
        try:
            # How long ago was it written?
            last = datetime.fromisoformat(row["last_seen_at"])
            # Less than 30 s ago: DO NOTHING. Fewer writes means no write amplification on SQLite,
            # which serialises writes (eight stray agents once pushed a login from 1 s to 68 s).
            if (datetime.now(timezone.utc) - last).total_seconds() < HEARTBEAT_WRITE_INTERVAL_SECONDS:
                return
        # An unreadable timestamp falls through and is rewritten.
        except ValueError:
            pass  # unparseable timestamp: fall through and rewrite it properly
    # Otherwise write the new heartbeat.
    with tx() as c:
        c.execute("UPDATE hosts SET last_seen_at = ?, status = 'online' WHERE id = ?",
                  (utcnow(), host_id))


# --- SSH-based hosts ---
# --- SSH-based hosts -------------------------------------------------------------------------

# create_ssh_host: store an SSH target with an ENCRYPTED credential.
def create_ssh_host(org_id: str, name: str, user_id: str, *, address: str, port: int,
                    username: str, auth_method: str, secret: str) -> dict:
    """Stores an SSH target. `secret` is a password or a private key body; either way it is
    encrypted before it touches the disk and is never returned by any read path."""
    # auth_method must be one of the two supported kinds.
    if auth_method not in ("password", "private_key"):
        raise ValueError("auth_method must be 'password' or 'private_key'.")
    # Address, username and a credential are all required.
    if not address or not username or not secret:
        raise ValueError("address, username and a credential are all required.")
    # New host id.
    host_id = f"hst_{uuid.uuid4().hex[:12]}"
    # Insert the host and its credential in one transaction.
    with tx() as c:
        # The hosts row: connection_type 'ssh', status 'pending'.
        c.execute(
            "INSERT INTO hosts (id, org_id, name, connection_type, status, created_at, created_by) "
            "VALUES (?,?,?,?,?,?,?)",
            (host_id, org_id, name, "ssh", "pending", utcnow(), user_id),
        )
        # The credentials row (separate table).
        c.execute(
            "INSERT INTO host_credentials (host_id, address, port, username, auth_method, "
            "secret_enc, created_at) VALUES (?,?,?,?,?,?,?)",
            # port defaults to 22.
            (host_id, address, port or 22, username, auth_method,
             # encrypt_secret = FERNET encryption. The plaintext password or key never touches the
             # disk.
             encrypt_secret(secret), utcnow()),
        )
    # Return the host WITHOUT any secret.
    return get_host(org_id, host_id)


# get_ssh_credentials: decrypt for the SSH transport only (never returned by an API response).
def get_ssh_credentials(host_id: str) -> dict:
    """Decrypts on the way out. Called only by the SSH transport, never by an API response."""
    conn = get_conn()
    # Read the credential row.
    row = conn.execute("SELECT * FROM host_credentials WHERE host_id = ?", (host_id,)).fetchone()
    if row is None:
        # No credential saved.
        raise ValueError("No credentials stored for this host.")
    creds = dict(row)
    # Decrypt just-in-time.
    creds["secret"] = decrypt_secret(row["secret_enc"])
    # Remove the ciphertext from the returned dictionary.
    creds.pop("secret_enc", None)
    return creds


# set_host_status: record 'online', 'offline' or 'error' and the last error.
def set_host_status(host_id: str, status: str, error: str | None = None) -> None:
    with tx() as c:
        c.execute("UPDATE hosts SET status = ?, last_error = ?, last_seen_at = ? WHERE id = ?",
                  (status, error, utcnow(), host_id))


# delete_host: remove a host owned by this org.
def delete_host(org_id: str, host_id: str) -> bool:
    with tx() as c:
        # ON DELETE CASCADE in the schema also removes its jobs, credentials, enrolment, metrics and
        # settings.
        cur = c.execute("DELETE FROM hosts WHERE id = ? AND org_id = ?", (host_id, org_id))
    # True if a row was deleted, False if nothing matched.
    return cur.rowcount > 0
