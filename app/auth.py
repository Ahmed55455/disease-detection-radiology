"""User accounts for the public demo (sign up, log in, phone tokens).

Accounts are OFF by default, so the app on the laptop works exactly as before.
They are turned on with the environment variable XRAY_AUTH=1 (the online demo does this).
With accounts on, every case belongs to one user and each user sees only their own cases.

Passwords are never stored: only a salted PBKDF2-SHA256 hash.
Uses the same SQLite file as db.py (tables: users, tokens).
"""
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta

import db

AUTH_ENABLED = os.environ.get("XRAY_AUTH", "0") == "1"

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,30}$")
MIN_PASSWORD = 8
HASH_ROUNDS = 200_000
TOKEN_HOURS = 12           # phone link stays valid this long
MAX_CASES_PER_USER = 100   # protects the free server disk


class AuthError(ValueError):
    """Message can be shown to the user as is."""


def _conn():
    c = sqlite3.connect(db.DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init_auth():
    db.init_db()
    with closing(_conn()) as c, c:
        c.execute("""CREATE TABLE IF NOT EXISTS users (
                       username TEXT PRIMARY KEY COLLATE NOCASE,
                       salt TEXT, pw_hash TEXT, created_at TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS tokens (
                       token TEXT PRIMARY KEY, username TEXT, expires_at TEXT)""")


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt),
                               HASH_ROUNDS).hex()


def create_user(username, password):
    """Sign up. Returns the username. Raises AuthError with a readable message."""
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        raise AuthError("Username: 3-30 characters, only letters, numbers, _ . -")
    if len(password or "") < MIN_PASSWORD:
        raise AuthError(f"Password must be at least {MIN_PASSWORD} characters.")
    salt = secrets.token_hex(16)
    try:
        with closing(_conn()) as c, c:
            c.execute("INSERT INTO users VALUES (?,?,?,?)",
                      (username, salt, _hash(password, salt), db.now_iso()))
    except sqlite3.IntegrityError:
        raise AuthError("This username is taken. Please choose another one.")
    return username


def check_login(username, password):
    """Returns the stored username if the password is right, otherwise None."""
    with closing(_conn()) as c:
        r = c.execute("SELECT * FROM users WHERE username=?",
                      ((username or "").strip(),)).fetchone()
    if r is None:
        _hash(password or "", secrets.token_hex(16))   # same time as a wrong password
        return None
    ok = hmac.compare_digest(_hash(password or "", r["salt"]), r["pw_hash"])
    return r["username"] if ok else None


def new_token(username, hours=TOKEN_HOURS):
    """Random token for the phone page / API (valid for some hours)."""
    token = secrets.token_urlsafe(24)
    expires = datetime.now().astimezone() + timedelta(hours=hours)
    with closing(_conn()) as c, c:
        c.execute("DELETE FROM tokens WHERE expires_at < ?", (db.now_iso(),))
        c.execute("INSERT INTO tokens VALUES (?,?,?)",
                  (token, username, expires.isoformat(timespec="seconds")))
    return token


def user_for_token(token):
    """Username of a valid token, otherwise None."""
    if not token:
        return None
    with closing(_conn()) as c:
        r = c.execute("SELECT username, expires_at FROM tokens WHERE token=?",
                      (token,)).fetchone()
    if r is None or datetime.fromisoformat(r["expires_at"]) < datetime.now().astimezone():
        return None
    return r["username"]


def check_quota(owner):
    """Raise AuthError if this user already has too many cases (online demo only)."""
    if owner is not None and db.count_cases(owner) >= MAX_CASES_PER_USER:
        raise AuthError(f"Demo limit: {MAX_CASES_PER_USER} cases per account. "
                        "Please remove some cases first.")
