import importlib
import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGKNO_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.sqlite3'}")
    monkeypatch.setenv("RAGKNO_SESSION_SECRET", "test-secret")
    monkeypatch.setenv("FRONTEND_URL", "http://localhost:5173")

    import src.database as database_module
    database_module.Database._instance = None
    import backend.main as main
    main = importlib.reload(main)

    for uid in ("alice", "bob"):
        main._db.upsert_user({"sub": uid, "email": f"{uid}@example.com", "name": uid.title()})

    def auth(uid):
        csrf = f"csrf-{uid}"
        token = main._sign_payload({
            "sub": uid,
            "email": f"{uid}@example.com",
            "name": uid.title(),
            "csrf": csrf,
            "exp": int(time.time()) + 3600,
        })
        return {"cookies": {main.SESSION_COOKIE_NAME: token}, "headers": {"X-CSRF-Token": csrf, "Origin": "http://localhost:5173"}}

    return main, TestClient(main.app), auth
