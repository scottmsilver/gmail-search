"""Network-free tests for the OAuth 2.1 layer (mcp_oauth.py).

We verify the security-relevant slice we own:
  - flag-off path is byte-for-byte unchanged (no auth routes mounted)
  - RFC 8414 / RFC 9728 metadata endpoints return correct JSON
  - DCR (/register) round-trips a client
  - /authorize without a broker handoff does NOT issue a code (it 302s to the
    broker instead)
  - /oauth/callback rejects a forged handoff, a stale (expired) handoff, and a
    non-allowlisted email — issuing no code in any case
  - state tampering / replay is rejected
  - the owner gate is taken from the verified handoff, not request params

No uvicorn, no real broker, no network. The broker handoff JWT is minted with
the same secret the broker uses via `issue_handoff_jwt_for_test`.
"""

from __future__ import annotations

import secrets
import time
import urllib.parse

import jwt
import pytest
from starlette.testclient import TestClient

from gmail_search.agents import mcp_oauth
from gmail_search.agents import mcp_tools_server as mts

_SECRET = "x" * 40  # >= 32 bytes
_BASE = "https://gmail-mcp.oursilverfamily.com"
_OWNER = "scottmsilver@gmail.com"


@pytest.fixture(autouse=True)
def _clear_session_registry():
    mts._SESSIONS.clear()
    mcp_oauth._pending_flows.clear()
    mcp_oauth._handoff_replays.clear()
    yield
    mts._SESSIONS.clear()
    mcp_oauth._pending_flows.clear()
    mcp_oauth._handoff_replays.clear()


@pytest.fixture
def oauth_env(monkeypatch):
    """Configure the env so the OAuth layer builds against a fake public URL
    and broker, with strong secrets."""
    monkeypatch.setenv("GMAIL_MCP_OAUTH_ENABLED", "1")
    monkeypatch.setenv("GMAIL_MCP_PUBLIC_URL", _BASE)
    monkeypatch.setenv("GMAIL_MCP_TRANSPORT_SECRET", _SECRET)
    monkeypatch.setenv("BROKER_HANDOFF_SECRET", _SECRET)
    monkeypatch.setenv("SILVER_OAUTH_BROKER_URL", "https://auth.oursilverfamily.com")
    monkeypatch.setenv("GMAIL_MCP_OAUTH_OWNER_EMAIL", _OWNER)
    yield


def _client(monkeypatch):
    app = mts.build_app(host="127.0.0.1", port=0)
    return TestClient(app.streamable_http_app(), base_url=_BASE), app


# ── flag OFF: unchanged ────────────────────────────────────────────


def test_flag_off_mounts_no_auth_routes(monkeypatch):
    monkeypatch.delenv("GMAIL_MCP_OAUTH_ENABLED", raising=False)
    client, _ = _client(monkeypatch)
    # No AS metadata, no PR metadata, no /authorize, no /register.
    assert client.get("/.well-known/oauth-authorization-server").status_code == 404
    assert client.get("/.well-known/oauth-protected-resource/mcp").status_code == 404
    assert client.get("/authorize").status_code == 404
    assert client.post("/register", json={}).status_code == 404


def test_is_oauth_enabled_truthiness(monkeypatch):
    for v in ("1", "true", "YES", "on"):
        monkeypatch.setenv("GMAIL_MCP_OAUTH_ENABLED", v)
        assert mcp_oauth.is_oauth_enabled()
    for v in ("0", "false", "", "no"):
        monkeypatch.setenv("GMAIL_MCP_OAUTH_ENABLED", v)
        assert not mcp_oauth.is_oauth_enabled()


# ── RFC 8414 AS metadata ───────────────────────────────────────────


def test_authorization_server_metadata(oauth_env, monkeypatch):
    client, _ = _client(monkeypatch)
    r = client.get("/.well-known/oauth-authorization-server")
    assert r.status_code == 200
    meta = r.json()
    assert meta["issuer"].rstrip("/") == _BASE
    assert meta["authorization_endpoint"] == f"{_BASE}/authorize"
    assert meta["token_endpoint"] == f"{_BASE}/token"
    assert meta["registration_endpoint"] == f"{_BASE}/register"
    assert meta["revocation_endpoint"] == f"{_BASE}/revoke"
    assert meta["response_types_supported"] == ["code"]
    assert "S256" in meta["code_challenge_methods_supported"]
    assert "authorization_code" in meta["grant_types_supported"]
    assert "refresh_token" in meta["grant_types_supported"]


# ── RFC 9728 protected-resource metadata ───────────────────────────


def test_protected_resource_metadata(oauth_env, monkeypatch):
    client, _ = _client(monkeypatch)
    r = client.get("/.well-known/oauth-protected-resource/mcp")
    assert r.status_code == 200
    meta = r.json()
    assert meta["resource"].rstrip("/") == f"{_BASE}/mcp"
    assert meta["authorization_servers"]
    assert meta["authorization_servers"][0].rstrip("/") == _BASE
    # No secret material leaks into discovery metadata.
    body = r.text.lower()
    assert _SECRET not in body
    assert "secret" not in body


def test_metadata_endpoints_no_secret_material(oauth_env, monkeypatch):
    client, _ = _client(monkeypatch)
    for path in (
        "/.well-known/oauth-authorization-server",
        "/.well-known/oauth-protected-resource/mcp",
    ):
        assert _SECRET not in client.get(path).text


# ── DCR (RFC 7591) ─────────────────────────────────────────────────


def _register_client(client, redirect_uri="https://claude.ai/api/mcp/auth_callback"):
    r = client.post(
        "/register",
        json={
            "redirect_uris": [redirect_uri],
            "token_endpoint_auth_method": "none",
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "scope": "mcp",
        },
    )
    return r


def test_dynamic_client_registration(oauth_env, monkeypatch):
    client, _ = _client(monkeypatch)
    r = _register_client(client)
    assert r.status_code in (200, 201)
    body = r.json()
    assert body["client_id"]
    assert "https://claude.ai/api/mcp/auth_callback" in body["redirect_uris"]


def _registration_rejections(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "registration rejected" in r.getMessage()]


def test_rejected_registration_logs_reason_and_refused_redirect(oauth_env, monkeypatch, caplog):
    client, _ = _client(monkeypatch)
    with caplog.at_level("WARNING", logger=mcp_oauth.logger.name):
        r = _register_client(client, redirect_uri="https://unlisted.example/cb")
    assert r.status_code == 400
    assert r.json()["error"] == "invalid_redirect_uri"
    (message,) = _registration_rejections(caplog)
    assert "invalid_redirect_uri" in message
    assert "https://unlisted.example/cb" in message


def test_accepted_registration_logs_no_rejection(oauth_env, monkeypatch, caplog):
    client, _ = _client(monkeypatch)
    with caplog.at_level("WARNING", logger=mcp_oauth.logger.name):
        assert _register_client(client).status_code in (200, 201)
    assert _registration_rejections(caplog) == []


# ── /authorize gates to the broker, issues no code ─────────────────


def test_authorize_redirects_to_broker_without_issuing_code(oauth_env, monkeypatch):
    client, app = _client(monkeypatch)
    reg = _register_client(client).json()
    provider = app._auth_server_provider
    assert len(provider.auth_codes) == 0

    params = {
        "response_type": "code",
        "client_id": reg["client_id"],
        "redirect_uri": "https://claude.ai/api/mcp/auth_callback",
        "code_challenge": "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
        "code_challenge_method": "S256",
        "state": "client-csrf-123",
        "scope": "mcp",
    }
    r = client.get("/authorize", params=params, follow_redirects=False)
    assert r.status_code in (302, 307)
    location = r.headers["location"]
    assert location.startswith("https://auth.oursilverfamily.com/identity/start?")
    parsed = urllib.parse.urlparse(location)
    q = urllib.parse.parse_qs(parsed.query)
    assert q["app"] == ["gmail-mcp"]
    assert q["return_url"] == [f"{_BASE}/oauth/callback"]
    assert "?" not in q["return_url"][0]
    assert "scope" not in q
    assert len(q["nonce"][0]) >= 32
    set_cookie = r.headers.get("set-cookie", "")
    assert "__Host-gms_mcp_oauth=" in set_cookie
    assert "HttpOnly" in set_cookie and "Secure" in set_cookie and "SameSite=lax" in set_cookie and "Path=/" in set_cookie
    assert len(provider.auth_codes) == 0


# ── helpers to drive a full authorize -> callback round-trip ───────


def _nonce_from_authorize(client, reg, challenge="E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"):
    params = {
        "response_type": "code",
        "client_id": reg["client_id"],
        "redirect_uri": "https://claude.ai/api/mcp/auth_callback",
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": "client-csrf-123",
        "scope": "mcp",
    }
    r = client.get("/authorize", params=params, follow_redirects=False)
    assert r.status_code in (302, 307)
    location = r.headers["location"]
    return urllib.parse.parse_qs(urllib.parse.urlparse(location).query)["nonce"][0]


def _handoff(
    email,
    *,
    nonce,
    ttl=60,
    iat=None,
    iss="https://auth.oursilverfamily.com",
    aud="gmail-mcp",
    sub="google-owner",
    email_verified=True,
    jti=None,
    secret=_SECRET,
):
    now = int(time.time())
    issued_at = now if iat is None else iat
    return jwt.encode(
        {
            "iss": iss,
            "aud": aud,
            "sub": sub,
            "email": email,
            "email_verified": email_verified,
            "iat": issued_at,
            "exp": issued_at + ttl,
            "nonce": nonce,
            "jti": jti if jti is not None else secrets.token_urlsafe(24),
        },
        secret,
        algorithm="HS256",
    )


# ── /oauth/callback rejections ─────────────────────────────────────


def test_callback_rejects_non_allowlisted_email_no_code(oauth_env, monkeypatch):
    client, app = _client(monkeypatch)
    reg = _register_client(client).json()
    provider = app._auth_server_provider
    nonce = _nonce_from_authorize(client, reg)

    r = client.get(
        "/oauth/callback",
        params={"silver_oauth": _handoff("attacker@evil.com", nonce=nonce)},
        follow_redirects=False,
    )
    assert r.status_code == 403
    assert len(provider.auth_codes) == 0


def test_callback_email_comes_from_handoff_not_query_param(oauth_env, monkeypatch):
    """A query ?email=owner can't override the handoff's attacker email."""
    client, app = _client(monkeypatch)
    reg = _register_client(client).json()
    provider = app._auth_server_provider
    nonce = _nonce_from_authorize(client, reg)

    r = client.get(
        "/oauth/callback",
        params={
            "silver_oauth": _handoff("attacker@evil.com", nonce=nonce),
            "email": _OWNER,
        },
        follow_redirects=False,
    )
    assert r.status_code == 403
    assert len(provider.auth_codes) == 0


def test_callback_rejects_forged_handoff(oauth_env, monkeypatch):
    client, app = _client(monkeypatch)
    reg = _register_client(client).json()
    provider = app._auth_server_provider
    nonce = _nonce_from_authorize(client, reg)

    forged = _handoff(_OWNER, nonce=nonce, secret="wrong-secret-but-long-enough-aaaaaaaaaaaa")
    r = client.get(
        "/oauth/callback",
        params={"silver_oauth": forged},
        follow_redirects=False,
    )
    assert r.status_code == 403
    assert len(provider.auth_codes) == 0


def test_callback_rejects_stale_handoff(oauth_env, monkeypatch):
    client, app = _client(monkeypatch)
    reg = _register_client(client).json()
    provider = app._auth_server_provider
    nonce = _nonce_from_authorize(client, reg)

    stale = _handoff(_OWNER, nonce=nonce, ttl=-10)  # already expired
    r = client.get(
        "/oauth/callback",
        params={"silver_oauth": stale},
        follow_redirects=False,
    )
    assert r.status_code == 403
    assert len(provider.auth_codes) == 0


def test_callback_rejects_handoff_without_exp(oauth_env, monkeypatch):
    client, app = _client(monkeypatch)
    reg = _register_client(client).json()
    provider = app._auth_server_provider
    nonce = _nonce_from_authorize(client, reg)

    no_exp = jwt.encode(
        {
            "iss": "https://auth.oursilverfamily.com",
            "aud": "gmail-mcp",
            "sub": "google-owner",
            "email": _OWNER,
            "email_verified": True,
            "iat": int(time.time()),
            "nonce": nonce,
            "jti": "j-no-exp",
        },
        _SECRET,
        algorithm="HS256",
    )
    r = client.get(
        "/oauth/callback",
        params={"silver_oauth": no_exp},
        follow_redirects=False,
    )
    assert r.status_code == 403
    assert len(provider.auth_codes) == 0


def test_callback_rejects_tampered_state(oauth_env, monkeypatch):
    client, app = _client(monkeypatch)
    reg = _register_client(client).json()
    provider = app._auth_server_provider
    nonce = _nonce_from_authorize(client, reg)
    tampered = nonce[:-3] + ("AAA" if not nonce.endswith("AAA") else "BBB")

    r = client.get(
        "/oauth/callback",
        params={"silver_oauth": _handoff(_OWNER, nonce=tampered)},
        follow_redirects=False,
    )
    assert r.status_code == 400
    assert len(provider.auth_codes) == 0


def test_callback_missing_params(oauth_env, monkeypatch):
    client, _ = _client(monkeypatch)
    assert client.get("/oauth/callback").status_code == 400
    assert client.get("/oauth/callback", params={"silver_oauth": "x"}).status_code == 400


# ── happy path: owner completes the gate, code is minted ───────────


def test_callback_owner_mints_code_and_redirects_to_client(oauth_env, monkeypatch):
    client, app = _client(monkeypatch)
    reg = _register_client(client).json()
    provider = app._auth_server_provider
    nonce = _nonce_from_authorize(client, reg)

    r = client.get(
        "/oauth/callback",
        params={"silver_oauth": _handoff(_OWNER, nonce=nonce)},
        follow_redirects=False,
    )
    assert r.status_code == 302
    location = r.headers["location"]
    assert location.startswith("https://claude.ai/api/mcp/auth_callback?")
    q = urllib.parse.parse_qs(urllib.parse.urlparse(location).query)
    assert q["state"] == ["client-csrf-123"]
    assert q["code"]
    assert len(provider.auth_codes) == 1
    code = q["code"][0]
    assert provider.auth_codes[code].code_challenge == "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    set_cookie = r.headers.get("set-cookie", "")
    assert "__Host-gms_mcp_oauth=" in set_cookie and ("Max-Age=0" in set_cookie or "expires" in set_cookie.lower())


def test_callback_state_is_single_use(oauth_env, monkeypatch):
    client, app = _client(monkeypatch)
    reg = _register_client(client).json()
    provider = app._auth_server_provider
    nonce = _nonce_from_authorize(client, reg)
    handoff = _handoff(_OWNER, nonce=nonce)

    first = client.get(
        "/oauth/callback",
        params={"silver_oauth": handoff},
        follow_redirects=False,
    )
    assert first.status_code == 302
    # Replaying the same handoff (or same nonce with fresh jti) must not mint a second code.
    client.cookies.set("__Host-gms_mcp_oauth", "still-present")
    second = client.get(
        "/oauth/callback",
        params={"silver_oauth": handoff},
        follow_redirects=False,
    )
    assert second.status_code == 403
    third = client.get(
        "/oauth/callback",
        params={"silver_oauth": _handoff(_OWNER, nonce=nonce)},
        follow_redirects=False,
    )
    assert third.status_code == 400
    assert len(provider.auth_codes) == 1


# ── provider unit: code single-use + PKCE persistence ──────────────


def test_provider_authorization_code_single_use(oauth_env):
    import asyncio

    from mcp.shared.auth import OAuthClientInformationFull

    provider = mcp_oauth.GatedBrokerOAuthProvider(
        broker_start_url="https://auth.oursilverfamily.com/identity/start",
        callback_url=f"{_BASE}/oauth/callback",
        owner=_OWNER,
    )
    client_info = OAuthClientInformationFull(
        client_id="c1",
        redirect_uris=["https://claude.ai/api/mcp/auth_callback"],
        scope="mcp",
    )

    async def drive():
        await provider.register_client(client_info)
        # Manually build a signed state for c1.
        state = mcp_oauth._encode_state(
            {
                "client_id": "c1",
                "redirect_uri": "https://claude.ai/api/mcp/auth_callback",
                "redirect_uri_provided_explicitly": True,
                "code_challenge": "abc",
                "scopes": ["mcp"],
                "client_state": "s",
                "resource": f"{_BASE}/mcp",
                "nonce": "n1",
            }
        )
        redirect = provider.resume_after_broker(state_token=state, email=_OWNER)
        assert redirect
        code_val = next(iter(provider.auth_codes))
        loaded = await provider.load_authorization_code(client_info, code_val)
        assert loaded is not None
        token = await provider.exchange_authorization_code(client_info, loaded)
        assert token.access_token
        assert token.refresh_token
        # Second exchange of the same (now consumed) code fails.
        with pytest.raises(mcp_oauth.TokenError):
            await provider.exchange_authorization_code(client_info, loaded)

    asyncio.run(drive())


def test_provider_refresh_token_rotates(oauth_env):
    import asyncio

    from mcp.shared.auth import OAuthClientInformationFull

    provider = mcp_oauth.GatedBrokerOAuthProvider(
        broker_start_url="https://auth.oursilverfamily.com/identity/start",
        callback_url=f"{_BASE}/oauth/callback",
        owner=_OWNER,
    )
    client_info = OAuthClientInformationFull(
        client_id="c1", redirect_uris=["https://claude.ai/api/mcp/auth_callback"], scope="mcp"
    )

    async def drive():
        await provider.register_client(client_info)
        first = provider._issue_token_pair("c1", ["mcp"], f"{_BASE}/mcp")
        old_refresh = provider.refresh_tokens[first.refresh_token]
        rotated = await provider.exchange_refresh_token(client_info, old_refresh, ["mcp"])
        # Old refresh token is gone (rotation), new one is present.
        assert first.refresh_token not in provider.refresh_tokens
        assert rotated.refresh_token in provider.refresh_tokens
        assert rotated.access_token in provider.access_tokens
        # RFC 8707 resource audience is preserved across rotation (not dropped).
        assert provider.access_tokens[rotated.access_token].resource == f"{_BASE}/mcp"

    asyncio.run(drive())


# ── session token acceptance (new path for per-turn tokens) ─────


def test_load_access_token_accepts_session_token(oauth_env, monkeypatch):
    """Session tokens (aud=mcp-session) are accepted as access tokens."""
    import asyncio

    monkeypatch.setenv("GMAIL_MCP_TRANSPORT_SECRET", _SECRET)

    provider = mcp_oauth.GatedBrokerOAuthProvider(
        broker_start_url="https://auth.oursilverfamily.com/identity/start",
        callback_url=f"{_BASE}/oauth/callback",
        owner=_OWNER,
    )

    async def drive():
        # Mint a valid session token.
        from gmail_search.agents.mcp_tools_server import mint_session_token

        tok, exp = mint_session_token(session_id="s1", user_id="u_1", ttl_seconds=60)

        # Load it as an access token.
        at = await provider.load_access_token(tok)
        assert at is not None
        assert at.client_id == "u_1"
        assert "mcp" in at.scopes
        assert at.expires_at == exp
        assert at.token == tok

    asyncio.run(drive())


def test_load_access_token_rejects_tampered_session_token(oauth_env, monkeypatch):
    """Tampered session tokens are rejected."""
    import asyncio

    monkeypatch.setenv("GMAIL_MCP_TRANSPORT_SECRET", _SECRET)

    provider = mcp_oauth.GatedBrokerOAuthProvider(
        broker_start_url="https://auth.oursilverfamily.com/identity/start",
        callback_url=f"{_BASE}/oauth/callback",
        owner=_OWNER,
    )

    async def drive():
        # Mint a valid session token, then tamper with it.
        from gmail_search.agents.mcp_tools_server import mint_session_token

        tok, _ = mint_session_token(session_id="s1", user_id="u_1", ttl_seconds=60)
        tampered = tok[:-3] + ("AAA" if not tok.endswith("AAA") else "BBB")

        # Tampered token should be rejected.
        at = await provider.load_access_token(tampered)
        assert at is None

    asyncio.run(drive())


def test_load_access_token_still_accepts_transport_tokens(oauth_env, monkeypatch):
    """Transport tokens (aud=mcp-transport) still work after session token fallback."""
    import asyncio

    from gmail_search.agents import mcp_tools_server as mts

    monkeypatch.setenv("GMAIL_MCP_TRANSPORT_SECRET", _SECRET)

    provider = mcp_oauth.GatedBrokerOAuthProvider(
        broker_start_url="https://auth.oursilverfamily.com/identity/start",
        callback_url=f"{_BASE}/oauth/callback",
        owner=_OWNER,
    )

    async def drive():
        # Mint a transport token.
        transport_tok, _ = mts.mint_transport_token(user_id="u_transport", email="user@example.com", ttl_seconds=60)

        # Load it as an access token.
        at = await provider.load_access_token(transport_tok)
        assert at is not None
        assert at.client_id == "u_transport"
        assert "mcp" in at.scopes

    asyncio.run(drive())


# ── Step 6.3 hardening tests ───────────────────────────────────────


def test_callback_requires_matching_browser_binding_cookie(oauth_env, monkeypatch):
    client, app = _client(monkeypatch)
    other_browser = TestClient(app.streamable_http_app(), base_url=_BASE)
    reg = _register_client(client).json()
    provider = app._auth_server_provider
    nonce = _nonce_from_authorize(client, reg)
    handoff = _handoff(_OWNER, nonce=nonce)

    # No cookie at all -> 400
    assert other_browser.get("/oauth/callback", params={"silver_oauth": handoff}).status_code == 400
    # Wrong cookie -> 403
    other_browser.cookies.set("__Host-gms_mcp_oauth", "attacker-cookie")
    assert other_browser.get("/oauth/callback", params={"silver_oauth": handoff}).status_code == 403
    assert len(provider.auth_codes) == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"iss": "https://other.example"},
        {"aud": "gmail-search"},
        {"email_verified": "true"},
        {"sub": ""},
        {"jti": ""},
        {"ttl": 120},
        {"iat_offset": 20, "ttl": 60},
    ],
)
def test_callback_rejects_invalid_handoff_claims(oauth_env, monkeypatch, overrides):
    client, app = _client(monkeypatch)
    reg = _register_client(client).json()
    provider = app._auth_server_provider
    nonce = _nonce_from_authorize(client, reg)
    opts = dict(overrides)
    if "iat_offset" in opts:
        opts["iat"] = int(time.time()) + opts.pop("iat_offset")

    r = client.get(
        "/oauth/callback",
        params={"silver_oauth": _handoff(_OWNER, nonce=nonce, **opts)},
        follow_redirects=False,
    )
    assert r.status_code == 403
    assert len(provider.auth_codes) == 0


def test_callback_allows_bounded_forward_skew_and_rejects_jti_replay(oauth_env, monkeypatch):
    client, app = _client(monkeypatch)
    reg = _register_client(client).json()
    provider = app._auth_server_provider
    nonce1 = _nonce_from_authorize(client, reg)
    now = int(time.time())
    r1 = client.get(
        "/oauth/callback",
        params={"silver_oauth": _handoff(_OWNER, nonce=nonce1, iat=now + 5, ttl=60, jti="reused-jti")},
        follow_redirects=False,
    )
    assert r1.status_code == 302

    # Even with a brand-new /authorize flow + cookie, replaying jti is rejected.
    nonce2 = _nonce_from_authorize(client, reg)
    r2 = client.get(
        "/oauth/callback",
        params={"silver_oauth": _handoff(_OWNER, nonce=nonce2, jti="reused-jti")},
        follow_redirects=False,
    )
    assert r2.status_code == 403
    assert len(provider.auth_codes) == 1


def test_identity_env_precedence(oauth_env, monkeypatch):
    monkeypatch.setenv("GMAIL_MCP_IDENTITY_BROKER_URL", "https://mcp-id.example")
    monkeypatch.setenv("GMAIL_MCP_IDENTITY_APP", "custom-mcp")
    monkeypatch.setenv("GMAIL_MCP_IDENTITY_HANDOFF_SECRET", "y" * 40)
    client, app = _client(monkeypatch)
    reg = _register_client(client).json()
    params = {
        "response_type": "code",
        "client_id": reg["client_id"],
        "redirect_uri": "https://claude.ai/api/mcp/auth_callback",
        "code_challenge": "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
        "code_challenge_method": "S256",
        "state": "s1",
        "scope": "mcp",
    }
    auth_resp = client.get("/authorize", params=params, follow_redirects=False)
    loc = auth_resp.headers["location"]
    assert loc.startswith("https://mcp-id.example/identity/start?")
    q = urllib.parse.parse_qs(urllib.parse.urlparse(loc).query)
    assert q["app"] == ["custom-mcp"]
    token = _handoff(
        _OWNER,
        nonce=q["nonce"][0],
        iss="https://mcp-id.example",
        aud="custom-mcp",
        secret="y" * 40,
    )
    cb = client.get("/oauth/callback", params={"silver_oauth": token}, follow_redirects=False)
    assert cb.status_code == 302
    assert len(app._auth_server_provider.auth_codes) == 1


def test_dcr_restricts_redirect_uris(oauth_env, monkeypatch):
    client, _ = _client(monkeypatch)
    assert _register_client(client, "https://claude.ai/api/mcp/auth_callback").status_code == 201
    assert _register_client(client, "https://claude.com/oauth/callback").status_code == 201
    assert _register_client(client, "https://evil.example/cb").status_code == 400
    assert _register_client(client, "http://claude.ai/api/mcp/auth_callback").status_code == 400
    assert _register_client(client, "http://127.0.0.1:8080/cb").status_code == 400

    monkeypatch.setenv("GMAIL_MCP_ALLOW_LOOPBACK_REDIRECT", "1")
    assert _register_client(client, "http://127.0.0.1:8080/cb").status_code == 201
    assert _register_client(client, "http://localhost:3000/cb").status_code == 201
    assert _register_client(client, "http://evil.example/cb").status_code == 400

    monkeypatch.setenv("GMAIL_MCP_ALLOWED_REDIRECT_HOSTS", "custom.example")
    assert _register_client(client, "https://custom.example/cb").status_code == 201
    assert _register_client(client, "https://claude.ai/api/mcp/auth_callback").status_code == 400
