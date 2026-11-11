"""Fail-closed buffered Manifest transport shared by generation callers.

Only per-project Harness credentials are accepted. Provider bodies and transport
exceptions never become user-visible errors or persisted model output.
"""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass, field
import ipaddress
import json
import math
import os
import re
from urllib.parse import urlsplit

import httpx
from jsonschema import Draft202012Validator
from referencing import Registry

_MAX_RESPONSE = 8 * 1024 * 1024
_IDENTITY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_./:-]+\Z")


class ManifestError(RuntimeError):
    def __init__(self):
        super().__init__("Manifest completion is unavailable.")


def _canonical_url(value):
    try:
        parts = urlsplit(value)
        host = parts.hostname
        port = parts.port
        loopback = host == "localhost"
        if host and not loopback:
            try:
                loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                pass
        if (
            not host
            or parts.scheme not in ("https", "http")
            or (parts.scheme == "http" and not loopback)
            or parts.username is not None
            or parts.password is not None
            or parts.query
            or parts.fragment
            or "?" in value
            or "#" in value
            or parts.path.rstrip("/") not in ("", "/v1")
            or any(ord(c) < 33 or ord(c) > 126 for c in value)
            or "\\" in value
        ):
            raise ManifestError()
        hostname = f"[{host}]" if ":" in host else host
        authority = hostname + (f":{port}" if port is not None else "")
        return f"{parts.scheme}://{authority}/v1"
    except (ValueError, TypeError):
        raise ManifestError() from None


@dataclass(frozen=True)
class ManifestConfig:
    base_url: str
    api_key: str = field(repr=False)
    allowed_models: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "base_url", _canonical_url(self.base_url))
        if (
            not isinstance(self.api_key, str)
            or not self.api_key.startswith("mnfst_")
            or len(self.api_key) <= 6
            or len(self.api_key) > 4096
            or any(ord(c) < 33 or ord(c) > 126 for c in self.api_key)
            or type(self.allowed_models) is not tuple
            or any(
                not isinstance(m, str) or not _IDENTITY.fullmatch(m)
                for m in self.allowed_models
            )
        ):
            raise ManifestError()

    @property
    def origin(self):
        return self.base_url[:-3]

    @property
    def chat_url(self):
        return self.base_url + "/chat/completions"

    @property
    def messages_url(self):
        return self.base_url + "/messages"

    @property
    def systemone_url(self):
        return self.base_url + "/systemone"


def manifest_config_from_env():
    url, key = (
        os.environ.get("MANIFEST_AGENT_URL"),
        os.environ.get("MANIFEST_AGENT_KEY"),
    )
    if url is None and key is None:
        return None
    if not url or not key:
        raise ManifestError()
    allowed = os.environ.get("MANIFEST_ALLOWED_MODELS")
    models = tuple(m.strip() for m in allowed.split(",")) if allowed is not None else ()
    return ManifestConfig(url, key, models)


def canonical_manifest_model(model):
    """Resolve historic picker spellings to the router's provider identities."""
    if model.startswith(('openrouter/anthropic/', 'openrouter/google/')):
        model=model.removeprefix('openrouter/')
    if model.startswith('google/'):
        model='gemini/'+model.removeprefix('google/')
    return {'anthropic/claude-sonnet-5.5':'anthropic/claude-sonnet-5-5',
            'anthropic/claude-sonnet-4.6':'anthropic/claude-sonnet-4-6'}.get(model,model)


def _scrub_strings(value):
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, list):
        return [_scrub_strings(item) for item in value]
    if isinstance(value, dict):
        return {key: _scrub_strings(item) for key, item in value.items()}
    return value


def manifest_request(
    messages,
    *,
    max_tokens,
    json_format=False,
    schema=None,
    tier="fast",
    model=None,
    tools=None,
    allow_tool_calls=False,
    tool_choice=None,
    session_key=None,
):
    """Build one validated request. Exposed for bounded streaming adapters."""
    config = manifest_config_from_env()
    if config is None:
        raise ManifestError()
    selected = model or os.environ.get("MANIFEST_MODEL") or "auto"
    if (
        not isinstance(selected, str)
        or not selected
        or len(selected) > 256
        or any(ord(c) < 33 or ord(c) > 126 for c in selected)
        or type(max_tokens) is not int
        or not 1 <= max_tokens <= 1048576
    ):
        raise ManifestError()
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Accept-Encoding": "identity",
    }
    if selected == "auto" and tier:
        if not isinstance(tier, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tier):
            raise ManifestError()
        headers["x-manifest-tier"] = tier
    body = {
        "model": selected,
        "messages": _scrub_strings(messages),
        "max_tokens": max_tokens,
        "stream": False,
    }
    if schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "strict": True, "schema": schema},
        }
    elif json_format:
        body["response_format"] = {"type": "json_object"}
    if tools is not None:
        if not allow_tool_calls or not isinstance(tools, list) or not tools:
            raise ManifestError()
        body["tools"] = tools
    if tool_choice is not None:
        if tool_choice not in ("auto", "none") or not tools:
            raise ManifestError()
        body["tool_choice"] = tool_choice
    if session_key is not None:
        if not isinstance(session_key, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,128}", session_key
        ):
            raise ManifestError()
        headers["x-session-key"] = session_key
    return config, body, headers


def _tool_calls(calls):
    if not isinstance(calls, list) or not calls:
        raise ManifestError()
    ids = set()
    for call in calls:
        if not isinstance(call, dict):
            raise ManifestError()
        function = call.get("function")
        call_id = call.get("id")
        if (
            call.get("type") != "function"
            or not isinstance(call_id, str)
            or not call_id
            or call_id in ids
            or not isinstance(function, dict)
            or not isinstance(function.get("name"), str)
            or not function["name"]
            or not isinstance(function.get("arguments"), str)
        ):
            raise ManifestError()
        ids.add(call_id)


def _strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ManifestError()
            result[key] = value
        return result

    def invalid(_):
        raise ManifestError()

    def number(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ManifestError()
        return parsed

    try:
        return json.loads(
            raw, object_pairs_hook=pairs, parse_constant=invalid, parse_float=number
        )
    except Exception:
        raise ManifestError() from None


def _validate_structured_content(content, schema, json_format):
    if schema is None and not json_format:
        return
    try:
        value = _strict_json(content)
        if schema is not None:
            Draft202012Validator.check_schema(schema)
            # An empty registry has no retrieval hook: external references fail
            # without opening files or making network requests.
            Draft202012Validator(schema, registry=Registry()).validate(value)
        elif type(value) is not dict:
            raise ManifestError()
    except Exception:
        raise ManifestError() from None


def validate_manifest_response(
    payload, headers, config, *, allow_tool_calls=False, schema=None, json_format=False
):
    """Validate completion status, content, and trusted routed identity."""
    if config.allowed_models:
        model, provider = (
            headers.get("x-manifest-model"),
            headers.get("x-manifest-provider"),
        )
        identity = (
            model if isinstance(model, str) and "/" in model else f"{provider}/{model}"
        )
        if (
            not isinstance(provider, str)
            or not isinstance(model, str)
            or not identity.startswith(provider + "/")
            or identity not in config.allowed_models
        ):
            raise ManifestError()
    if not isinstance(payload, dict) or "error" in payload:
        raise ManifestError()
    choices = payload.get("choices")
    if (
        not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
    ):
        raise ManifestError()
    choice = choices[0]
    message = choice.get("message")
    if (
        not isinstance(message, dict)
        or "error" in choice
        or "error" in message
        or message.get("refusal")
    ):
        raise ManifestError()
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise ManifestError()
    if isinstance(content, str):
        try:
            content.encode("utf-8")
        except UnicodeError:
            raise ManifestError() from None
        if re.search(r"\[🦚\s*Manifest\s+M\d+\]", content):
            raise ManifestError()
    if allow_tool_calls and choice.get("finish_reason") == "tool_calls":
        _tool_calls(message.get("tool_calls"))
    elif (
        choice.get("finish_reason") != "stop"
        or not isinstance(content, str)
        or message.get("tool_calls")
    ):
        raise ManifestError()
    if choice.get("finish_reason") == "stop":
        _validate_structured_content(content, schema, json_format)
    return payload


def _bounded_chunks(chunks):
    parts = []
    size = 0
    for chunk in chunks:
        size += len(chunk)
        if size > _MAX_RESPONSE:
            raise ManifestError()
        parts.append(chunk)
    return b"".join(parts)


def _decode_response(
    raw, response, config, allow_tool_calls, *, schema=None, json_format=False
):
    return validate_manifest_response(
        _strict_json(raw),
        response.headers,
        config,
        allow_tool_calls=allow_tool_calls,
        schema=schema,
        json_format=json_format,
    )


def _http_request(config, body, headers):
    return httpx.Request(
        "POST",
        config.chat_url,
        json=body,
        headers=headers,
        extensions={"timeout": httpx.Timeout(120).as_dict()},
    )


def _check_client(client):
    if client is not None and (
        not isinstance(client, (httpx.Client, httpx.AsyncClient))
        or client.trust_env
        or any(transport is not None for transport in client._mounts.values())
    ):
        raise ManifestError()


@contextmanager
def _send(client, request):
    response = client.send(request, auth=None, stream=True, follow_redirects=False)
    try:
        yield response
    finally:
        response.close()


@asynccontextmanager
async def _asend(client, request):
    response = await client.send(
        request, auth=None, stream=True, follow_redirects=False
    )
    try:
        yield response
    finally:
        await response.aclose()


def manifest_chat(
    messages,
    *,
    max_tokens,
    json_format=False,
    schema=None,
    tier="fast",
    model=None,
    client=None,
    tools=None,
    allow_tool_calls=False,
    tool_choice=None,
    session_key=None,
):
    config, body, headers = manifest_request(
        messages,
        max_tokens=max_tokens,
        json_format=json_format,
        schema=schema,
        tier=tier,
        model=model,
        tools=tools,
        allow_tool_calls=allow_tool_calls,
        tool_choice=tool_choice,
        session_key=session_key,
    )
    try:
        _check_client(client)
        context = (
            nullcontext(client)
            if client is not None
            else httpx.Client(trust_env=False, follow_redirects=False, timeout=120)
        )
        with context as active:
            with _send(active, _http_request(config, body, headers)) as response:
                if response.status_code != 200:
                    raise ManifestError()
                raw = _bounded_chunks(
                    response.iter_bytes(chunk_size=min(_MAX_RESPONSE + 1, 65536))
                )
                return _decode_response(
                    raw,
                    response,
                    config,
                    allow_tool_calls,
                    schema=schema,
                    json_format=json_format,
                )
    except Exception:
        raise ManifestError() from None


async def manifest_achat(
    messages,
    *,
    max_tokens,
    json_format=False,
    schema=None,
    tier="fast",
    model=None,
    client=None,
    tools=None,
    allow_tool_calls=False,
    tool_choice=None,
    session_key=None,
):
    config, body, headers = manifest_request(
        messages,
        max_tokens=max_tokens,
        json_format=json_format,
        schema=schema,
        tier=tier,
        model=model,
        tools=tools,
        allow_tool_calls=allow_tool_calls,
        tool_choice=tool_choice,
        session_key=session_key,
    )
    try:
        _check_client(client)
        context = (
            nullcontext(client)
            if client is not None
            else httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=120)
        )
        async with context as active:
            async with _asend(active, _http_request(config, body, headers)) as response:
                if response.status_code != 200:
                    raise ManifestError()
                parts = []
                size = 0
                async for chunk in response.aiter_bytes(
                    chunk_size=min(_MAX_RESPONSE + 1, 65536)
                ):
                    size += len(chunk)
                    if size > _MAX_RESPONSE:
                        raise ManifestError()
                    parts.append(chunk)
                return _decode_response(
                    b"".join(parts),
                    response,
                    config,
                    allow_tool_calls,
                    schema=schema,
                    json_format=json_format,
                )
    except Exception:
        raise ManifestError() from None


def manifest_complete(
    messages,
    *,
    max_tokens,
    json_format=False,
    schema=None,
    tier="fast",
    model=None,
    client=None,
):
    payload = manifest_chat(
        messages,
        max_tokens=max_tokens,
        json_format=json_format,
        schema=schema,
        tier=tier,
        model=model,
        client=client,
    )
    return payload["choices"][0]["message"]["content"]


async def manifest_acomplete(
    messages,
    *,
    max_tokens,
    json_format=False,
    schema=None,
    tier="fast",
    model=None,
    client=None,
):
    payload = await manifest_achat(
        messages,
        max_tokens=max_tokens,
        json_format=json_format,
        schema=schema,
        tier=tier,
        model=model,
        client=client,
    )
    return payload["choices"][0]["message"]["content"]
