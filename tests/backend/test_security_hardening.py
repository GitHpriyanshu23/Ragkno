import importlib
import io
import os
import time
import urllib.request

import pytest
from sqlalchemy import text


# ---------------------------------------------------------------------------
# Drive token encryption
# ---------------------------------------------------------------------------


def _raw_token_row(db, user_id):
    with db.engine.begin() as conn:
        return dict(conn.execute(text("SELECT * FROM user_drive_tokens WHERE user_id = :uid"), {"uid": user_id}).mappings().first())


def test_drive_tokens_are_encrypted_at_rest_without_client_secret(api):
    main, _, _ = api
    main._db.save_user_drive_token("alice", {
        "token": "access-token-value",
        "refresh_token": "refresh-token-value",
        "client_id": "client-id",
        "client_secret": "client-secret-value",
        "scopes": ["scope"],
    })

    row = _raw_token_row(main._db, "alice")
    assert row["token"].startswith("fernet:v1:") and "access-token-value" not in row["token"]
    assert row["refresh_token"].startswith("fernet:v1:") and "refresh-token-value" not in row["refresh_token"]
    assert row["client_secret"] == ""

    loaded = main._db.get_user_drive_token("alice")
    assert loaded["token"] == "access-token-value"
    assert loaded["refresh_token"] == "refresh-token-value"
    assert "client_secret" not in loaded


def test_refresh_without_new_refresh_token_keeps_the_encrypted_one(api):
    main, _, _ = api
    main._db.save_user_drive_token("alice", {"token": "first", "refresh_token": "keep-me"})
    main._db.save_user_drive_token("alice", {"token": "second", "refresh_token": None})
    loaded = main._db.get_user_drive_token("alice")
    assert loaded["token"] == "second"
    assert loaded["refresh_token"] == "keep-me"


def test_legacy_plaintext_rows_are_read_and_re_encrypted(api):
    main, _, _ = api
    with main._db.engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO user_drive_tokens (user_id, token, refresh_token, token_uri, client_id, client_secret, scopes_json) "
            "VALUES ('alice', 'legacy-access', 'legacy-refresh', 'https://oauth2.googleapis.com/token', 'cid', 'legacy-secret', '[]')"
        ))

    loaded = main._db.get_user_drive_token("alice")
    assert loaded["token"] == "legacy-access"
    assert loaded["refresh_token"] == "legacy-refresh"

    row = _raw_token_row(main._db, "alice")
    assert row["token"].startswith("fernet:v1:")
    assert row["refresh_token"].startswith("fernet:v1:")
    assert row["client_secret"] == ""


def test_tokens_from_another_key_are_treated_as_disconnected(api, monkeypatch):
    main, _, _ = api
    main._db.save_user_drive_token("alice", {"token": "secret", "refresh_token": "refresh"})
    monkeypatch.setenv("RAGKNO_ENCRYPTION_KEY", "a" * 43 + "=")
    assert main._db.get_user_drive_token("alice") is None


def test_drive_credentials_use_configured_client_secret(api, monkeypatch):
    main, _, _ = api
    import src.drive_loader as drive_loader

    monkeypatch.setenv("GOOGLE_CLIENT_ID", "env-client-id")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "env-client-secret")
    main._db.save_user_drive_token("alice", {"token": "access", "refresh_token": "refresh", "client_id": "old-id"})
    creds = drive_loader.load_credentials("alice")
    assert creds.token == "access"
    assert creds.client_id == "env-client-id"
    assert creds.client_secret == "env-client-secret"


# ---------------------------------------------------------------------------
# OAuth transport
# ---------------------------------------------------------------------------


def test_insecure_oauth_transport_is_disabled_in_production(monkeypatch):
    import src.drive_loader as drive_loader

    monkeypatch.setenv("OAUTHLIB_INSECURE_TRANSPORT", "1")
    monkeypatch.setenv("ENV", "production")
    importlib.reload(drive_loader)
    assert "OAUTHLIB_INSECURE_TRANSPORT" not in os.environ

    monkeypatch.setenv("ENV", "development")
    importlib.reload(drive_loader)
    assert os.environ.get("OAUTHLIB_INSECURE_TRANSPORT") == "1"


# ---------------------------------------------------------------------------
# Provider requests and shared model
# ---------------------------------------------------------------------------


def test_agentrouter_requests_identify_as_ragkno(monkeypatch):
    from src.search import RAGSearch, AGENTROUTER_HEADERS

    sent = {}

    class FakeResponse:
        ok = True
        status_code = 200
        headers = {"Content-Type": "text/event-stream"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def iter_lines(self, decode_unicode=True):
            return iter(['data: {"choices":[{"delta":{"content":"ok"}}]}', "data: [DONE]"])

    def fake_post(_url, headers, **_kwargs):
        sent.update(headers)
        return FakeResponse()

    monkeypatch.setattr("src.search.requests.post", fake_post)
    rag = RAGSearch.__new__(RAGSearch)
    rag.agentrouter_base_url = "https://agentrouter.test/v1"
    rag.agentrouter_api_key = "test-key"
    rag.agentrouter_headers = dict(AGENTROUTER_HEADERS)
    rag.connect_timeout_seconds = 10
    rag.request_timeout_seconds = 15

    assert "".join(rag._stream_agentrouter_response("question", "model")) == "ok"
    assert sent["User-Agent"].startswith("RagKno/")
    assert "codex" not in " ".join(sent.values()).lower()
    assert "x-app" not in {key.lower() for key in sent}


def test_rag_search_reuses_the_supplied_vector_store(monkeypatch):
    from src.search import RAGSearch

    monkeypatch.setenv("LLM_PROVIDER", "google")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setattr("src.search.ChatGoogleGenerativeAI", lambda **_kwargs: object())

    def must_not_build(**_kwargs):
        raise AssertionError("a second vector store (and embedding model) was created")

    monkeypatch.setattr("src.search.ChromaVectorStore", must_not_build)
    store = object()
    assert RAGSearch(vectorstore=store).vectorstore is store


def test_api_rag_instance_shares_the_api_store(api, monkeypatch):
    main, _, _ = api
    store = object()
    captured = {}

    class FakeRAGSearch:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(main, "_get_store", lambda: store)
    monkeypatch.setattr("src.search.RAGSearch", FakeRAGSearch)
    main._rag_search_instance = None
    main._get_rag()
    assert captured["vectorstore"] is store


# ---------------------------------------------------------------------------
# Error responses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("endpoint", ["/query", "/query/stream"])
def test_internal_errors_are_not_returned_to_clients(api, monkeypatch, endpoint):
    main, client, auth = api
    thread = main._db.create_thread("alice")

    class Rag:
        def answer_with_sources(self, **_kwargs):
            raise RuntimeError("psycopg2 error at /srv/secret/path password=hunter2")

        def stream_answer_with_sources(self, **_kwargs):
            raise RuntimeError("psycopg2 error at /srv/secret/path password=hunter2")

    monkeypatch.setattr(main, "_get_rag", lambda: Rag())
    response = client.post(endpoint, json={"query": "Question?", "thread_id": thread["id"], "request_id": "leak-check-1"}, **auth("alice"))
    assert "hunter2" not in response.text and "/srv/secret" not in response.text
    assert "The response failed before it completed" in response.text


@pytest.mark.parametrize("endpoint", ["/query", "/query/stream"])
def test_user_facing_provider_errors_are_still_shown(api, monkeypatch, endpoint):
    from src.errors import UserFacingError

    main, client, auth = api
    thread = main._db.create_thread("alice")
    message = "The configured Gemini models are unavailable. Please try again later."

    class Rag:
        def answer_with_sources(self, **_kwargs):
            raise UserFacingError(message)

        def stream_answer_with_sources(self, **_kwargs):
            raise UserFacingError(message)

    monkeypatch.setattr(main, "_get_rag", lambda: Rag())
    response = client.post(endpoint, json={"query": "Question?", "thread_id": thread["id"], "request_id": "provider-error-1"}, **auth("alice"))
    assert message in response.text


def test_unexpected_parser_errors_are_generic_per_file(api, monkeypatch):
    main, client, auth = api

    def explode(_name, _content):
        raise RuntimeError("internal parser trace /usr/lib/secret")

    monkeypatch.setattr(main, "load_uploaded_file", explode)
    response = client.post("/ingest/files", files={"files": ("a.txt", b"hello", "text/plain")}, **auth("alice"))
    assert response.status_code == 200
    assert "/usr/lib/secret" not in response.text
    assert response.json()["sources"][0]["error"] == "Could not read text from this file"


def test_drive_listing_errors_are_generic(api, monkeypatch):
    main, client, auth = api
    monkeypatch.setattr(main, "load_credentials", lambda _uid: object())

    def explode(_creds):
        raise RuntimeError("googleapiclient token=ya29.secret")

    monkeypatch.setattr(main, "list_drive_files", explode)
    response = client.get("/drive/files", cookies=auth("alice")["cookies"])
    assert response.status_code == 500
    assert "ya29" not in response.text


# ---------------------------------------------------------------------------
# Avatar proxy
# ---------------------------------------------------------------------------


def _image(request, **_kwargs):
    response = io.BytesIO(request.full_url.encode())
    response.headers = {"content-type": "image/jpeg"}
    return response


def test_avatar_proxy_requires_sign_in(api, monkeypatch):
    _, client, _ = api
    monkeypatch.setattr(urllib.request, "urlopen", _image)
    response = client.get("/auth/avatar", params={"url": "https://lh3.googleusercontent.com/alice"}, follow_redirects=False)
    assert response.status_code == 401


def test_avatar_proxy_has_no_wildcard_cors(api, monkeypatch):
    _, client, auth = api
    monkeypatch.setattr(urllib.request, "urlopen", _image)
    response = client.get("/auth/avatar", params={"url": "https://lh3.googleusercontent.com/alice"}, cookies=auth("alice")["cookies"])
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") != "*"


@pytest.mark.parametrize("url", [
    "https://evil.example/avatar",
    "http://lh3.googleusercontent.com/alice",
    "https://lh3.googleusercontent.com.evil.example/alice",
    "https://user@lh3.googleusercontent.com/alice",
    "https://lh3.googleusercontent.com:8443/alice",
])
def test_avatar_proxy_only_fetches_google_profile_images(api, monkeypatch, url):
    _, client, auth = api
    fetched = []

    def record(request, **kwargs):
        fetched.append(request.full_url)
        return _image(request, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", record)
    response = client.get("/auth/avatar", params={"url": url}, cookies=auth("alice")["cookies"], follow_redirects=False)
    # Alice's test session has no picture, so a rejected URL leaves nothing to fetch.
    assert response.status_code == 404
    assert fetched == []


def test_avatar_proxy_rejects_non_image_responses(api, monkeypatch):
    main, client, _ = api

    def html(request, **_kwargs):
        response = io.BytesIO(b"<html>not an image</html>")
        response.headers = {"content-type": "text/html"}
        return response

    monkeypatch.setattr(urllib.request, "urlopen", html)
    token = main._sign_payload({"sub": "alice", "picture": "https://lh3.googleusercontent.com/alice", "exp": int(time.time()) + 3600})
    response = client.get("/auth/avatar", cookies={main.SESSION_COOKIE_NAME: token}, follow_redirects=False)
    assert response.status_code == 307
    assert b"<html>" not in response.content
