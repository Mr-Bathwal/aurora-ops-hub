# =====================================================================================
# FILE: security.py  -  PASSWORDS, OPAQUE TOKENS AND ENCRYPTED CREDENTIALS (the CV security
# keywords)
# =====================================================================================
# KEYWORDS you can explain from this file:
#   scrypt at 2x the OWASP floor  (n = 2^16 instead of 2^15, ~64 MB memory, ~100 ms per check)  ->
# hash_password
#   SHA-256 OPAQUE TOKENS         session tokens, enrolment tokens and agent keys: random 256-bit
# string, only
#                                 its SHA-256 hash is stored                                     ->
# new_token, token_digest
#   FERNET at rest                SSH credentials encrypted (AES + HMAC) with a key from the
# ENVIRONMENT -> encrypt_secret
#   constant-time comparison      hmac.compare_digest, so timing cannot leak how many characters
# matched
#   fail closed                   a corrupt hash returns False, it never crashes or lets someone in
# RULE: only the HASH of every secret is stored, so a stolen database does not hand over live
# sessions.
# CROSS-Q (brief): WHY scrypt (stdlib) and not bcrypt/argon2?  A: memory-hard, no extra dependency,
# parameters stored with the hash (see the docstring above). WHY opaque tokens and not JWT?  A:
# instantly revocable with one table row; nothing to decode or leak. WHY SHA-256 for tokens but
# scrypt for passwords?  A: tokens are 256-bit random (nothing to guess), passwords are human-chosen
# (need a slow KDF). WHY hmac.compare_digest?  A: constant-time comparison so response time can't
# leak how many leading bytes matched. WHY Fernet?  A: authenticated symmetric encryption
# (AES-128-CBC + HMAC-SHA256) - a tampered or wrong-key ciphertext fails to decrypt. WHY a token
# prefix (itops_sess_, itops_agent_...)?  A: leaked keys are recognisable and greppable by secret
# scanners.
# HONEST NOTES: (1) if ITOPS_SECRET_KEY is unset the app uses a DEVELOPMENT key derived from a
# constant in this source file - anyone with the code could decrypt stored credentials, which is why
# /api/health reports is_production_key(); (2) there is no key rotation: a new key makes existing
# credentials undecryptable until re-entered; (3) maxmem is raised because Python's default scrypt
# memory limit would reject n=2**16.
"""Password hashing, opaque tokens, and encryption of stored credentials.

Three deliberate choices worth stating, because each has an obvious alternative that is worse
here:

1. **scrypt from the standard library, not bcrypt/argon2.** scrypt is memory-hard, is in
   `hashlib`, and at the parameters below costs ~64 MB and ~100 ms per verification — which is
   the point: it prices out offline cracking. bcrypt would mean a compiled dependency to do
   the same job slightly worse (bcrypt is only CPU-hard, and silently truncates at 72 bytes).

2. **Opaque random session tokens, not JWTs.** A JWT cannot be revoked without keeping a
   denylist, at which point you have the database lookup you were trying to avoid *plus* a
   token you cannot invalidate. A 256-bit random string checked against a table is simpler,
   revocable instantly, and leaks nothing if decoded.

3. **Only the hash of every secret is stored.** Session tokens, enrolment tokens and agent
   keys are all shown once and stored as SHA-256. Plain SHA-256 is correct here and would be
   wrong for passwords: these are 256-bit random values, so there is no dictionary to attack
   and no need for a slow KDF.
"""

# base64: turns raw bytes (salt, hash) into text so they can be stored in one database column.
import base64
# hashlib: scrypt (slow password hashing) and SHA-256 (fast hashing of random tokens).
import hashlib
# hmac: provides compare_digest, a CONSTANT-TIME equality check that prevents timing attacks.
import hmac
# os: os.urandom gives cryptographically secure random bytes (used for the salt).
import os
# secrets: the standard-library module for generating secure random tokens.
import secrets

# cryptography.fernet: symmetric authenticated encryption (AES-128-CBC + HMAC-SHA256). InvalidToken
# = wrong key or tampered data.
from cryptography.fernet import Fernet, InvalidToken

# --- password hashing ---
# --- password hashing -------------------------------------------------------------------

# The scrypt cost parameters. n is the CPU/memory cost: OWASP's minimum is 2^15, this project uses
# 2^16 (DOUBLE the floor).
# OWASP's floor for scrypt is n=2^15, r=8, p=1 (~32 MB). Doubled here: this is an
# infrastructure control plane, and logins are rare enough that 100 ms is invisible.
# n = 2**16 = 65,536 iterations of memory-hard work (about 64 MB per hash, about 100 ms).
_SCRYPT_N = 2 ** 16
# r = block size (8 is the standard value).
_SCRYPT_R = 8
# p = parallelism (1).
_SCRYPT_P = 1
# Length of the derived hash in bytes (32 = 256 bits).
_SCRYPT_DKLEN = 32
# Length of the random SALT (16 bytes). A salt makes two identical passwords hash differently.
_SALT_BYTES = 16


# hash_password: turn a password into a storable string.
def hash_password(password: str) -> str:
    """Returns 'scrypt$n$r$p$salt_b64$hash_b64'. Parameters travel with the hash so they can
    be raised later without invalidating every existing password."""
    # Basic rule: at least 8 characters.
    # Minimum length is the only password rule (no complexity or breach checks).
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    # A fresh random salt for EVERY password.
    salt = os.urandom(_SALT_BYTES)
    # scrypt is MEMORY-HARD: attackers cannot cheaply use GPUs/ASICs to crack stolen hashes (unlike
    # a plain SHA-256).
    dk = hashlib.scrypt(
        # The password is encoded to bytes first.
        password.encode("utf-8"), salt=salt,
        # Cost parameters and output length.
        n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_SCRYPT_DKLEN,
        # maxmem raises Python's memory limit so the 64 MB scrypt run is allowed.
        # scrypt needs about 128 * n * r bytes of memory; maxmem must be at least that or hashlib
        # raises.
        maxmem=_SCRYPT_N * _SCRYPT_R * 256,
    )
    # Store everything needed to verify later: 'scrypt$n$r$p$salt$hash'.
    return "scrypt${}${}${}${}${}".format(
        # The parameters TRAVEL WITH THE HASH, so the cost can be raised later without breaking old
        # passwords.
        _SCRYPT_N, _SCRYPT_R, _SCRYPT_P,
        # Salt and hash are base64-encoded text.
        base64.b64encode(salt).decode(), base64.b64encode(dk).decode(),
    )


# verify_password: check a login attempt against a stored string.
def verify_password(password: str, stored: str) -> bool:
    """Constant-time verify. Returns False on any malformed hash rather than raising — a
    corrupt row must fail closed, not 500."""
    # Everything is wrapped in try/except so any malformed row FAILS CLOSED (returns False) instead
    # of raising a 500.
    try:
        # Split the stored string into its six parts.
        scheme, n, r, p, salt_b64, hash_b64 = stored.split("$")
        # Only scrypt-format hashes are accepted.
        if scheme != "scrypt":
            # Unknown scheme: reject.
            return False
        # Convert the parameter strings back to numbers.
        n, r, p = int(n), int(r), int(p)
        # Decode the stored salt.
        salt = base64.b64decode(salt_b64)
        # Decode the stored hash (its length tells scrypt how long the output must be).
        expected = base64.b64decode(hash_b64)
        # Recompute the hash of the attempted password with the SAME salt and parameters.
        dk = hashlib.scrypt(
            password.encode("utf-8"), salt=salt,
            n=n, r=r, p=p, dklen=len(expected), maxmem=n * r * 256,
        )
        # hmac.compare_digest: CONSTANT-TIME compare, so response time never reveals how many
        # leading bytes were correct.
        # Constant-time comparison of the recomputed hash and the stored one.
        return hmac.compare_digest(dk, expected)
    # Any problem at all means 'not verified'.
    except Exception:
        return False


# --- opaque tokens ---
# --- opaque tokens ----------------------------------------------------------------------

# new_token: make a random token such as itops_sess_xxxxx (session), itops_enrol_xxxxx or
# itops_agent_xxxxx.
def new_token(prefix: str = "") -> str:
    """A 256-bit URL-safe random token. The prefix is cosmetic but load-bearing in practice:
    it makes a leaked key identifiable on sight (and greppable by secret scanners)."""
    # secrets.token_urlsafe(32): 32 random bytes = 256 bits, URL-safe text. The PREFIX makes a
    # leaked token recognisable and greppable by secret scanners.
    return f"{prefix}{secrets.token_urlsafe(32)}"


# token_digest: the SHA-256 hash of a token. THIS is what is stored in the database, never the token
# itself.
def token_digest(token: str) -> str:
    """What actually goes in the database."""
    # Plain SHA-256 is right here: the tokens are 256-bit random values, so there is nothing to
    # dictionary-attack and no need for a slow function (a slow KDF is only for human-chosen
    # passwords).
    # Hex digest of SHA-256: what the sessions / host_enrolment tables store.
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# tokens_match: compare a presented token with a stored digest.
def tokens_match(presented: str, stored_digest: str) -> bool:
    # Hash the presented token, then compare the two digests in constant time.
    return hmac.compare_digest(token_digest(presented), stored_digest)


# --- credential encryption (Fernet) ---
# --- credential encryption --------------------------------------------------------------

# Name of the environment variable that holds the Fernet key.
_ENV_KEY = "ITOPS_SECRET_KEY"


# _load_fernet: build the Fernet object from the key.
def _load_fernet() -> Fernet:
    """The key comes from the environment, never the database — storing both together means a
    single stolen file contains the lock and the key. In development a key is derived from a
    fixed local string so the app still boots, and that path is loudly not for production."""
    # The key comes from the ENVIRONMENT, never the database, so one stolen database file does not
    # contain both the lock and the key.
    raw = os.environ.get(_ENV_KEY)
    # A real key was provided.
    if raw:
        # Try to use it.
        try:
            # Fernet needs bytes; encode if it is a string.
            return Fernet(raw.encode() if isinstance(raw, str) else raw)
        # The value is not a valid Fernet key.
        except Exception as exc:
            # Fail loudly with instructions to generate a proper key.
            raise RuntimeError(
                f"{_ENV_KEY} is set but is not a valid Fernet key. "
                f"Generate one with: python -c \"from cryptography.fernet import Fernet; "
                f"print(Fernet.generate_key().decode())\""
            # `from exc` keeps the original error attached for debugging.
            ) from exc
    # No key configured (KNOWN GAP): derive a FIXED development key so the app still boots.
    dev_key = base64.urlsafe_b64encode(
        # SHA-256 of a fixed string, then base64, gives a valid Fernet key. Anyone who reads this
        # file can derive it, so it is NOT for production.
        hashlib.sha256(b"itops-hub-development-key-not-for-production").digest()
    )
    # Return a Fernet object using the development key.
    return Fernet(dev_key)


# is_production_key: True only if a real key is configured. The /api/health endpoint reports it, so
# 'we shipped with the dev key' is visible.
def is_production_key() -> bool:
    """Surfaced on the health endpoint so 'we shipped with the dev key' is visible rather
    than discovered."""
    # bool(...) of the environment value: True when it is set and non-empty.
    return bool(os.environ.get(_ENV_KEY))


# encrypt_secret: used when an SSH password or private key is saved.
def encrypt_secret(plaintext: str) -> bytes:
    # Encrypt the text and return bytes for the BLOB column in host_credentials.
    return _load_fernet().encrypt(plaintext.encode("utf-8"))


# decrypt_secret: used only inside the SSH transport, for the length of one connection.
def decrypt_secret(ciphertext: bytes) -> str:
    try:
        # Decrypt and decode back to text.
        return _load_fernet().decrypt(ciphertext).decode("utf-8")
    # InvalidToken: the key changed or the data was tampered with.
    except InvalidToken as exc:
        # Raise a clear error: the credential must be entered again.
        raise RuntimeError(
            "Could not decrypt a stored credential — the encryption key has changed "
            "since it was saved. The credential must be re-entered."
        ) from exc
