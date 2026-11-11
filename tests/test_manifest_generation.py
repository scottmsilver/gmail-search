import json

import httpx
import pytest

from test_manifest import configure, clean_env  # noqa: F401


def test_manifest_backend_preserves_storage_label_without_raw_key(monkeypatch):
    configure(monkeypatch)
    from gmail_search.llm import get_backend
    from gmail_search.llm.vllm import DEFAULT_MODEL

    backend = get_backend()
    assert backend.model_id == DEFAULT_MODEL
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "summary"}}
                ]
            },
        )

    with (
        httpx.Client(trust_env=False, transport=httpx.MockTransport(handle)) as client,
        backend,
    ):
        assert (
            backend.chat(client, [{"role": "user", "content": "mail"}], max_tokens=42)
            == "summary"
        )
    assert json.loads(requests[0].content)["model"] == "auto"
    assert "temperature" not in json.loads(requests[0].content)


def test_explicit_openrouter_backend_uses_manifest_without_raw_key(monkeypatch):
    configure(monkeypatch)
    monkeypatch.delenv("OPENROUTER_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    from gmail_search.llm.openrouter import OpenRouterBackend
    import gmail_search.manifest as manifest

    monkeypatch.setattr(manifest, "manifest_complete", lambda *a, **kw: "facts")
    backend = OpenRouterBackend()
    assert backend.model_id == "amazon/nova-lite-v1"
    assert backend.chat(None, [], max_tokens=99) == "facts"


def test_invitation_classifier_prefers_manifest(monkeypatch):
    configure(monkeypatch)
    import gmail_search.manifest as manifest
    from gmail_search.gmail import invite_guard

    requests = []

    def complete(messages, **kwargs):
        requests.append((messages, kwargs))
        return '{"is_actionable_invitation":true,"confidence":1,"reason":"RSVP"}'

    monkeypatch.setattr(manifest, "manifest_complete", complete)
    assert (
        invite_guard.classify_actionable_invitation("Invite", "RSVP")[
            "is_actionable_invitation"
        ]
        is True
    )
    assert requests[0][1]["schema"]["properties"]["confidence"]["type"] == "number"
    assert requests[0][1].get("model") is None


def test_jev_uses_same_manifest_key_and_endpoint(monkeypatch):
    configure(monkeypatch)
    from gmail_search.gateway.jev import jev_config_from_env

    config = jev_config_from_env()
    assert config.url == "https://router.example/v1/systemone"
    assert config.headers == {"Authorization": "Bearer mnfst_test_secret"}


def test_partial_manifest_never_uses_legacy_backend(monkeypatch):
    monkeypatch.setenv("MANIFEST_AGENT_URL", "https://router.example")
    from gmail_search.manifest import ManifestError
    from gmail_search.llm import get_backend
    from gmail_search.gateway.jev import jev_config_from_env

    with pytest.raises(ManifestError):
        get_backend()
    with pytest.raises(ManifestError):
        jev_config_from_env()


def test_ocr_routes_manifest_without_openrouter_key(monkeypatch, tmp_path):
    configure(monkeypatch)
    import gmail_search.manifest as manifest
    from gmail_search.extract import ocr

    monkeypatch.delenv("OPENROUTER_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(
        ocr, "_image_data_url", lambda path: "data:image/png;base64,AAAA"
    )
    requests = []

    def complete(messages, **kwargs):
        requests.append((messages, kwargs))
        return '{"text":"Invoice $12", "description":"Printed invoice"}'

    monkeypatch.setattr(manifest, "manifest_complete", complete)
    result = ocr.ocr_images([tmp_path / "image.png"], {}, describe=True)
    assert result.text == "Invoice $12"
    assert result.description == "Printed invoice"
    assert requests[0][1]["tier"] == "vision"
    assert requests[0][1].get("model") is None


def test_background_text_uses_manifest_and_preserves_direct_model(monkeypatch):
    configure(monkeypatch)
    import gmail_search.manifest as manifest
    from gmail_search.llm import generate_background_text

    calls = []

    def complete(messages, **kwargs):
        calls.append((messages, kwargs))
        return '{"topic":"Mail"}'

    monkeypatch.setattr(manifest, "manifest_complete", complete)
    assert (
        generate_background_text("classify mail", json_format=True)
        == '{"topic":"Mail"}'
    )
    assert calls[0][1] == {"max_tokens": 8192, "json_format": True}


def test_low_level_tool_completion_explicit_opt_in_and_no_sampling(monkeypatch):
    configure(monkeypatch)
    from gmail_search.manifest import ManifestError, manifest_chat

    payload = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call1",
                            "type": "function",
                            "function": {"name": "search", "arguments": "{}"},
                        }
                    ],
                },
            }
        ]
    }
    seen = []

    def handle(request):
        seen.append(request)
        return httpx.Response(200, json=payload)

    with httpx.Client(trust_env=False, transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(ManifestError):
            manifest_chat([], max_tokens=10, client=client)
        result = manifest_chat(
            [],
            max_tokens=10,
            client=client,
            tools=[{"type": "function", "function": {"name": "search"}}],
            allow_tool_calls=True,
            tool_choice="auto",
            session_key="session_1",
        )
    assert result == payload
    assert seen[-1].headers["x-session-key"] == "session_1"
    assert "temperature" not in json.loads(seen[-1].content)
