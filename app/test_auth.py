"""Tests for accounts (online demo mode): sign up, log in, tokens, and that each user
sees only their own cases (database and API).

Run from the repository root:  python app/test_auth.py
Uses a temporary database and a fake model. No PyTorch needed.
"""
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import db

tmp = Path(tempfile.mkdtemp())
db.configure(tmp / "test.db", tmp / "storage")   # real cases.db untouched

import api
import auth
from fastapi.testclient import TestClient

PROBS = {"COVID": 0.9, "Lung_Opacity": 0.05, "Normal": 0.03, "Viral Pneumonia": 0.02}
FAKE = {"class": "COVID", "confidence": 0.9, "probabilities": PROBS,
        "heatmap": np.zeros((224, 224, 3), dtype=np.uint8), "model_name": "fake", "warnings": []}
api.analyze = lambda image: dict(FAKE)
client = TestClient(api.app)


def png():
    buf = io.BytesIO()
    Image.new("L", (256, 256), 100).save(buf, format="PNG")
    return buf.getvalue()


def expect_auth_error(func, *args):
    try:
        func(*args)
    except auth.AuthError:
        return
    raise AssertionError(f"{func.__name__}{args} should have raised AuthError")


def main():
    auth.AUTH_ENABLED = True            # same as XRAY_AUTH=1 on the server

    # 1) Sign up rules
    assert auth.create_user("manar", "password123") == "manar"
    auth.create_user("ahmed_1", "another-pass")
    expect_auth_error(auth.create_user, "Manar", "password123")     # taken (any case)
    expect_auth_error(auth.create_user, "ab", "password123")        # too short
    expect_auth_error(auth.create_user, "bad name", "password123")  # space
    expect_auth_error(auth.create_user, "rawan", "short")           # short password
    print("OK  sign up rules")

    # 2) Log in: password is hashed, not stored
    assert auth.check_login("manar", "password123") == "manar"
    assert auth.check_login("MANAR", "password123") == "manar"
    assert auth.check_login("manar", "wrong-pass") is None
    assert auth.check_login("nobody", "password123") is None
    import sqlite3
    raw = sqlite3.connect(db.DB_PATH).execute("SELECT pw_hash FROM users").fetchall()
    assert all("password123" not in r[0] for r in raw)
    print("OK  log in, password stored as hash only")

    # 3) Tokens
    t = auth.new_token("manar")
    assert auth.user_for_token(t) == "manar"
    assert auth.user_for_token("made-up") is None and auth.user_for_token(None) is None
    old = auth.new_token("manar", hours=-1)
    assert auth.user_for_token(old) is None                         # expired
    print("OK  tokens (valid, unknown, expired)")

    # 4) Database: each owner sees only their cases
    img = Image.new("RGB", (256, 256))
    a = db.save_case(img, dict(FAKE), owner="manar")
    b = db.save_case(img, dict(FAKE), owner="ahmed_1")
    assert [r["case_id"] for r in db.get_worklist(owner="manar")] == [a]
    assert [r["case_id"] for r in db.compare_orders(owner="ahmed_1")] == [b]
    assert len(db.get_worklist()) == 2                              # laptop mode: all
    assert db.count_cases("manar") == 1
    assert len(db.export_csv(owner="manar").strip().splitlines()) == 2
    print("OK  database: cases separated by owner")

    # 5) API: token required, other users' cases are hidden
    assert client.get("/cases").status_code == 401
    assert client.post("/login", json={"username": "manar", "password": "x"}).status_code == 401
    tok = client.post("/login", json={"username": "manar",
                                      "password": "password123"}).json()["token"]
    tok_b = auth.new_token("ahmed_1")
    r = client.post("/analyze", params={"source": "phone", "token": tok},
                    files={"file": ("x.png", png(), "image/png")})
    assert r.status_code == 200
    new = r.json()["case_id"]
    assert db.get_case(new)["owner"] == "manar"
    mine = [c["case_id"] for c in client.get("/cases", params={"token": tok}).json()]
    assert sorted(mine) == sorted([a, new])
    head = {"Authorization": f"Bearer {tok}"}
    assert client.get(f"/cases/{new}", headers=head).status_code == 200
    assert client.get(f"/cases/{b}", params={"token": tok}).status_code == 404       # not yours
    assert client.get(f"/cases/{b}/image", params={"token": tok}).status_code == 404
    assert client.delete(f"/cases/{b}", params={"token": tok}).status_code == 404
    assert client.get(f"/cases/{b}", params={"token": tok_b}).status_code == 200
    print("OK  API: token required, users cannot see each other's cases")

    # 6) Demo limit per account
    limit = auth.MAX_CASES_PER_USER
    auth.MAX_CASES_PER_USER = db.count_cases("manar")
    expect_auth_error(auth.check_quota, "manar")
    r = client.post("/analyze", params={"token": tok}, files={"file": ("x.png", png(), "image/png")})
    assert r.status_code == 429
    auth.check_quota(None)                                          # laptop: no limit
    auth.MAX_CASES_PER_USER = limit
    print("OK  demo limit per account")

    # 7) Accounts off (laptop): everything works without a token
    auth.AUTH_ENABLED = False
    assert client.get("/cases").status_code == 200
    assert len(client.get("/cases").json()) == 3
    print("OK  accounts off: no login needed (laptop mode)")

    print("\nAll account tests passed.")


if __name__ == "__main__":
    main()
