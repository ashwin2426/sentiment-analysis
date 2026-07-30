"""
FR9: User Authentication (local accounts)
Signup / login with Full Name, Email, Password, backed by a local SQLite
database (users.db, auto-created). Passwords are never stored in plain
text — each one is salted and hashed with PBKDF2-HMAC-SHA256.

Google sign-in (OAuth via Streamlit's built-in st.login/st.user) is handled
separately in app.py — see the README's "Google Sign-In setup" section.
"""
import hashlib
import hmac
import os
import re
import sqlite3

DB_PATH = "users.db"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    return conn


def is_valid_email(email: str) -> bool:
    return bool(EMAIL_RE.match(email.strip()))


def _hash_password(password: str, salt_hex: str | None = None):
    if salt_hex is None:
        salt_hex = os.urandom(16).hex()
    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 200_000
    ).hex()
    return pwd_hash, salt_hex


def signup(full_name: str, email: str, password: str):
    """Create a new local account. Returns (success: bool, message: str)."""
    full_name = (full_name or "").strip()
    email = (email or "").strip().lower()

    if not full_name:
        return False, "Full name is required."
    if not is_valid_email(email):
        return False, "Please enter a valid email address."
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT id FROM users WHERE email = ?", (email,))
        if cur.fetchone():
            return False, "An account with this email already exists — please log in instead."

        pwd_hash, salt_hex = _hash_password(password)
        cur.execute(
            "INSERT INTO users (full_name, email, password_hash, salt) VALUES (?, ?, ?, ?)",
            (full_name, email, pwd_hash, salt_hex),
        )
        conn.commit()
        return True, "Account created successfully! Please log in."
    finally:
        conn.close()


def login(email: str, password: str):
    """Verify credentials. Returns (success: bool, full_name: str|None, message: str)."""
    email = (email or "").strip().lower()
    if not email or not password:
        return False, None, "Please enter both email and password."

    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT full_name, password_hash, salt FROM users WHERE email = ?", (email,)
        )
        row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        return False, None, "No account found with this email — sign up first."

    full_name, stored_hash, salt_hex = row
    candidate_hash, _ = _hash_password(password, salt_hex)
    if hmac.compare_digest(candidate_hash, stored_hash):
        return True, full_name, "Login successful."
    return False, None, "Incorrect password."
