import json

import httpx
import pytest


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in (
        "MANIFEST_AGENT_URL",
        "MANIFEST_AGENT_KEY",
        "MANIFEST_MODEL",
        "MANIFEST_ALLOWED_MODELS",
    ):
        monkeypatch.delenv(key, raising=False)


def configure(monkeypatch, url="https://router.example/v1"):
    monkeypatch.setenv("MANIFEST_AGENT_URL", url)
    monkeypatch.setenv("MANIFEST_AGENT_KEY", "mnfst_test_secret")


def response(content="answer", **choice):
    return {
        "choices": [
            {"finish_reason": "stop", "message": {"content": content}, **choice}
        ]
    }


def test_absent_and_partial_configuration(monkeypatch):
    from gmail_search.manifest import ManifestError, manifest_config_from_env

    assert manifest_config_from_env() is None
    monkeypatch.setenv("MANIFEST_AGENT_KEY", "mnfst_test_secret")
    with pytest.raises(ManifestError) as caught:
        manifest_config_from_env()
    assert "mnfst_test_secret" not in str(caught.value)


@pytest.mark.parametrize(
    "url",
    [
        "http://router.example",
        "https://u:p@router.example",
        "https://router.example?x=1",
        "https://router.example/v1/v1",
        "https://router.example/other",
        "https://router.example/#fragment",
    ],
)
def test_invalid_endpoint(monkeypatch, url):
    from gmail_search.manifest import ManifestError, manifest_config_from_env

    configure(monkeypatch, url)
    with pytest.raises(ManifestError):
        manifest_config_from_env()


@pytest.mark.parametrize(
    "url",
    [
        "https://router.example/",
        "https://router.example/v1/",
        "http://localhost:1234",
        "http://127.0.0.1:1234/v1",
        "http://[::1]:1234",
    ],
)
def test_endpoint_canonicalization_and_secret_repr(monkeypatch, url):
    from gmail_search.manifest import manifest_config_from_env

    configure(monkeypatch, url)
    config = manifest_config_from_env()
    assert config.base_url == config.origin + "/v1"
    assert config.chat_url == config.base_url + "/chat/completions"
    assert config.messages_url == config.base_url + "/messages"
    assert config.systemone_url == config.base_url + "/systemone"
    assert "mnfst_test_secret" not in repr(config)


@pytest.mark.parametrize(
    "key", ["sk-upstream", "mnfst_", "mnfst_test\nsecret", "mnfst_test secret"]
)
def test_invalid_key(monkeypatch, key):
    from gmail_search.manifest import ManifestError, manifest_config_from_env

    configure(monkeypatch)
    monkeypatch.setenv("MANIFEST_AGENT_KEY", key)
    with pytest.raises(ManifestError):
        manifest_config_from_env()


def test_auto_tier_auth_schema_and_concrete_override(monkeypatch):
    from gmail_search.manifest import manifest_complete

    configure(monkeypatch)
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json=response(
                "{}" if "response_format" in json.loads(request.content) else "answer"
            ),
        )

    with httpx.Client(
        trust_env=False, transport=httpx.MockTransport(handler)
    ) as client:
        assert (
            manifest_complete(
                [{"role": "user", "content": "Hi"}],
                max_tokens=42,
                schema={"type": "object"},
                client=client,
            )
            == "{}"
        )
        monkeypatch.setenv("MANIFEST_MODEL", "google/pinned")
        manifest_complete([], max_tokens=2, client=client)
        manifest_complete([], max_tokens=2, model="anthropic/explicit", client=client)
    assert requests[0].headers["Authorization"] == "Bearer mnfst_test_secret"
    assert requests[0].headers["x-manifest-tier"] == "fast"
    assert json.loads(requests[0].content)["response_format"]["type"] == "json_schema"
    assert [json.loads(r.content)["model"] for r in requests] == [
        "auto",
        "google/pinned",
        "anthropic/explicit",
    ]
    assert all("x-manifest-tier" not in r.headers for r in requests[1:])


@pytest.mark.parametrize(
    "payload",
    [
        response("bad", finish_reason="length"),
        response("[🦚 Manifest M001] upstream secret"),
        response(message={"content": "answer", "refusal": "no"}),
        {"error": {"message": "mnfst_test_secret"}},
        response(content=[{"text": "bad"}]),
        response(error={"message": "bad"}),
    ],
)
def test_invalid_completion_is_safe(monkeypatch, payload):
    from gmail_search.manifest import ManifestError, manifest_complete

    configure(monkeypatch)
    with httpx.Client(
        trust_env=False,
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload)),
    ) as client:
        with pytest.raises(ManifestError) as caught:
            manifest_complete([], max_tokens=2, client=client)
    assert str(caught.value) == "Manifest completion is unavailable."


def test_allowlist_requires_trusted_routed_identity(monkeypatch):
    from gmail_search.manifest import ManifestError, manifest_complete

    configure(monkeypatch)
    monkeypatch.setenv("MANIFEST_ALLOWED_MODELS", "google/approved")
    for headers, succeeds in [
        ({}, False),
        ({"x-manifest-model": "approved", "x-manifest-provider": "google"}, True),
        (
            {"x-manifest-model": "google/approved", "x-manifest-provider": "google"},
            True,
        ),
        ({"x-manifest-model": "google/other"}, False),
    ]:
        with httpx.Client(
            trust_env=False,
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json=response(), headers=headers)
            ),
        ) as client:
            if succeeds:
                assert manifest_complete([], max_tokens=2, client=client) == "answer"
            else:
                with pytest.raises(ManifestError):
                    manifest_complete([], max_tokens=2, client=client)


@pytest.mark.asyncio
async def test_async_and_redirect_rejection(monkeypatch):
    from gmail_search.manifest import ManifestError, manifest_acomplete

    configure(monkeypatch)
    async with httpx.AsyncClient(
        trust_env=False,
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=response())),
    ) as client:
        assert await manifest_acomplete([], max_tokens=2, client=client) == "answer"
    requests = []

    def redirect(request):
        requests.append(request)
        return httpx.Response(302, headers={"location": "https://elsewhere.example"})

    async with httpx.AsyncClient(
        trust_env=False, transport=httpx.MockTransport(redirect), follow_redirects=True
    ) as client:
        with pytest.raises(ManifestError):
            await manifest_acomplete([], max_tokens=2, client=client)
    assert len(requests) == 1


def test_injected_client_cannot_use_environment_proxy(monkeypatch):
    from gmail_search.manifest import ManifestError, manifest_complete

    configure(monkeypatch)
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda r: pytest.fail("unsafe client must not send")
        )
    ) as client:
        with pytest.raises(ManifestError):
            manifest_complete([], max_tokens=2, client=client)


def test_buffered_body_has_size_limit(monkeypatch):
    import gmail_search.manifest as manifest

    configure(monkeypatch)
    monkeypatch.setattr(manifest, "_MAX_RESPONSE", 32)
    with httpx.Client(
        trust_env=False,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=b"x" * 100)
        ),
    ) as client:
        with pytest.raises(manifest.ManifestError):
            manifest.manifest_complete([], max_tokens=2, client=client)


def test_oversize_stream_stops_before_consuming_rest(monkeypatch):
    import gmail_search.manifest as manifest

    configure(monkeypatch)
    monkeypatch.setattr(manifest, "_MAX_RESPONSE", 32)

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            yield b"x" * 64
            pytest.fail("must stop reading once body limit is exceeded")

    with httpx.Client(
        trust_env=False,
        transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=Body())),
    ) as client:
        with pytest.raises(manifest.ManifestError):
            manifest.manifest_complete([], max_tokens=2, client=client)


def test_scrubs_unpaired_prompt_surrogates(monkeypatch):
    from gmail_search.manifest import manifest_complete

    configure(monkeypatch)

    def handle(request):
        assert "\ud800" not in json.loads(request.content)["messages"][0]["content"]
        return httpx.Response(200, json=response())

    with httpx.Client(trust_env=False, transport=httpx.MockTransport(handle)) as client:
        assert (
            manifest_complete(
                [{"role": "user", "content": "broken \ud800"}],
                max_tokens=2,
                client=client,
            )
            == "answer"
        )


def test_allowlist_rejects_missing_or_conflicting_provider_header(monkeypatch):
    from gmail_search.manifest import ManifestError, manifest_complete

    configure(monkeypatch)
    monkeypatch.setenv("MANIFEST_ALLOWED_MODELS", "google/approved")
    for headers in (
        {"x-manifest-model": "google/approved"},
        {"x-manifest-model": "google/approved", "x-manifest-provider": "anthropic"},
    ):
        with httpx.Client(
            trust_env=False,
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json=response(), headers=headers)
            ),
        ) as client:
            with pytest.raises(ManifestError):
                manifest_complete([], max_tokens=2, client=client)


@pytest.mark.parametrize(
    "payload",
    [
        {
            "error": {},
            "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}],
        },
        {
            "choices": [
                {"error": {}, "finish_reason": "stop", "message": {"content": "answer"}}
            ]
        },
        {
            "choices": [
                {"finish_reason": "stop", "message": {"content": "answer", "error": {}}}
            ]
        },
    ],
)
def test_present_error_marker_rejected_even_when_empty(monkeypatch, payload):
    from gmail_search.manifest import ManifestError, manifest_complete

    configure(monkeypatch)
    with httpx.Client(
        trust_env=False,
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload)),
    ) as client:
        with pytest.raises(ManifestError):
            manifest_complete([], max_tokens=2, client=client)


def test_injected_defaults_do_not_change_authenticated_wire_request(monkeypatch):
    from gmail_search.manifest import manifest_complete

    configure(monkeypatch)
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=response())

    with httpx.Client(
        trust_env=False,
        transport=httpx.MockTransport(handle),
        headers={
            "x-manifest-tier": "injected",
            "x-manifest-provider": "evil",
            "x-custom": "untrusted",
        },
        params={"secret": "injected"},
        cookies={"session": "injected"},
        auth=("raw-user", "raw-key"),
    ) as client:
        assert (
            manifest_complete([], max_tokens=2, model="anthropic/pinned", client=client)
            == "answer"
        )
    request = requests[0]
    assert str(request.url) == "https://router.example/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer mnfst_test_secret"
    assert (
        not {"cookie", "x-manifest-tier", "x-manifest-provider", "x-custom"}
        & request.headers.keys()
    )


@pytest.mark.asyncio
async def test_async_injected_defaults_do_not_change_authenticated_wire_request(
    monkeypatch,
):
    from gmail_search.manifest import manifest_acomplete

    configure(monkeypatch)
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json=response())

    async with httpx.AsyncClient(
        trust_env=False,
        transport=httpx.MockTransport(handle),
        headers={
            "x-manifest-tier": "injected",
            "x-manifest-provider": "evil",
            "x-custom": "untrusted",
        },
        params={"secret": "injected"},
        cookies={"session": "injected"},
        auth=("raw-user", "raw-key"),
    ) as client:
        assert (
            await manifest_acomplete(
                [], max_tokens=2, model="anthropic/pinned", client=client
            )
            == "answer"
        )
    request = requests[0]
    assert str(request.url) == "https://router.example/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer mnfst_test_secret"
    assert (
        not {"cookie", "x-manifest-tier", "x-manifest-provider", "x-custom"}
        & request.headers.keys()
    )


_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["safe", "block"]}},
    "required": ["verdict"],
    "additionalProperties": False,
}


@pytest.mark.parametrize(
    "content",
    [
        "not valid JSON",
        "{}",
        '{"verdict":"other"}',
        '{"verdict":"safe","extra":true}',
        '{"verdict":"safe","verdict":"block"}',
        '{"verdict":NaN}',
        '{"verdict":1e9999}',
    ],
)
def test_structured_content_is_strictly_validated(monkeypatch, content):
    from gmail_search.manifest import ManifestError, manifest_complete

    configure(monkeypatch)
    with httpx.Client(
        trust_env=False,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json=response(content))
        ),
    ) as client:
        with pytest.raises(ManifestError) as caught:
            manifest_complete([], max_tokens=50, schema=_SCHEMA, client=client)
    assert str(caught.value) == "Manifest completion is unavailable."


def test_valid_structured_content_and_json_object_mode(monkeypatch):
    from gmail_search.manifest import manifest_complete, ManifestError

    configure(monkeypatch)
    with httpx.Client(
        trust_env=False,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json=response('{"verdict":"safe"}'))
        ),
    ) as client:
        assert (
            manifest_complete([], max_tokens=50, schema=_SCHEMA, client=client)
            == '{"verdict":"safe"}'
        )
        assert (
            manifest_complete([], max_tokens=50, json_format=True, client=client)
            == '{"verdict":"safe"}'
        )
    with httpx.Client(
        trust_env=False,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json=response("[]"))
        ),
    ) as client:
        with pytest.raises(ManifestError):
            manifest_complete([], max_tokens=50, json_format=True, client=client)


@pytest.mark.asyncio
async def test_async_structured_content_validation(monkeypatch):
    from gmail_search.manifest import ManifestError, manifest_acomplete

    configure(monkeypatch)
    async with httpx.AsyncClient(
        trust_env=False,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json=response("{}"))
        ),
    ) as client:
        with pytest.raises(ManifestError):
            await manifest_acomplete([], max_tokens=50, schema=_SCHEMA, client=client)


def test_schema_references_cannot_fetch_external_resources(monkeypatch):
    import urllib.request
    from gmail_search.manifest import ManifestError, manifest_complete

    configure(monkeypatch)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *args, **kwargs: pytest.fail("No external schema fetch"),
    )
    with httpx.Client(
        trust_env=False,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json=response("{}"))
        ),
    ) as client:
        with pytest.raises(ManifestError):
            manifest_complete(
                [],
                max_tokens=50,
                schema={"$ref": "https://forbidden.invalid/schema"},
                client=client,
            )


@pytest.mark.parametrize(
    "raw",
    [
        '{"choices":[],"choices":[{"finish_reason":"stop","message":{"content":"answer"}}]}',
        '{"choices":[{"finish_reason":"stop","message":{"content":"answer"}}],"usage":{"prompt_tokens":NaN}}',
    ],
)
def test_envelope_rejects_duplicate_keys_and_nonfinite_numbers(monkeypatch, raw):
    from gmail_search.manifest import ManifestError, manifest_complete

    configure(monkeypatch)
    with httpx.Client(
        trust_env=False,
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=raw)),
    ) as client:
        with pytest.raises(ManifestError):
            manifest_complete([], max_tokens=50, client=client)
@pytest.mark.parametrize('asynchronous', [False, True])
def test_explicit_http_proxy_is_rejected(monkeypatch, asynchronous):
    import asyncio
    from gmail_search.manifest import ManifestError,manifest_chat,manifest_achat
    monkeypatch.setenv('MANIFEST_AGENT_URL','https://router.example')
    monkeypatch.setenv('MANIFEST_AGENT_KEY','mnfst_test_secret')
    if asynchronous:
        async def run():
            async with httpx.AsyncClient(trust_env=False,proxy='http://127.0.0.1:1') as client:
                with pytest.raises(ManifestError):
                    await manifest_achat([],max_tokens=10,client=client)
        asyncio.run(run())
    else:
        with httpx.Client(trust_env=False,proxy='http://127.0.0.1:1') as client:
            with pytest.raises(ManifestError):
                manifest_chat([],max_tokens=10,client=client)

