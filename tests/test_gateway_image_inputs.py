"""Inline image envelopes emitted by PI's native read tool."""
import base64
from copy import deepcopy
import json
from pathlib import Path

import pytest

from gmail_search.gateway import inference
from gmail_search.gateway.cli_compat import compile_anthropic_cli_request
from gmail_search.gateway.gemini import compile_gemini_request
from gmail_search.gateway.openrouter import compile_openrouter_request
from gmail_search.pi_version import PI_CLIENT_PROFILE

PNG = base64.b64encode(b'\x89PNG\r\n\x1a\n' + b'example').decode()


def compile_images(provider, images, *, role='user', nested=False):
    if provider == 'gemini':
        parts = [{'inlineData': {'mimeType': mime, 'data': data}} for mime, data in images]
        if nested:
            parts = [{'functionResponse': {'name': 'read', 'response': {'output': 'image'}, 'parts': parts}}]
        body = {'contents': [{'role': role, 'parts': parts}],
                'tools': [{'functionDeclarations': [{'name': 'read', 'parametersJsonSchema': {'type': 'object'}}]}],
                'generationConfig': {'maxOutputTokens': 10}}
        original = deepcopy(body)
        result = compile_gemini_request(body, max_output_tokens=20, thinking_level='HIGH')
    else:
        parts = [{'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{data}'}}
                 for mime, data in images]
        body = {'model': 'anthropic/claude-opus-5', 'stream': True, 'max_tokens': 10,
                'messages': [{'role': role, 'content': parts}]}
        original = deepcopy(body)
        result = compile_openrouter_request(body, model='anthropic/claude-opus-5',
                                            max_output_tokens=20, reasoning_effort='medium')
    assert body == original
    return result


@pytest.mark.parametrize('provider,nested', [('gemini', False), ('gemini', True), ('openrouter', False)])
def test_native_read_images_reach_provider_without_mutating_input(provider, nested):
    result = compile_images(provider, [('image/png', PNG)], nested=nested)
    assert PNG in str(result)


@pytest.mark.parametrize('provider', ['gemini', 'openrouter'])
@pytest.mark.parametrize('mime,data', [('image/jpeg', PNG), ('image/svg+xml', PNG),
                                       ('image/png', 'bad-base64!'), ('image/png', '')])
def test_inline_images_require_supported_mime_and_matching_bytes(provider, mime, data):
    with pytest.raises(ValueError):
        compile_images(provider, [(mime, data)])


@pytest.mark.parametrize('provider', ['gemini', 'openrouter'])
def test_image_count_and_decoded_bytes_are_bounded_across_request(provider, monkeypatch):
    with pytest.raises(ValueError):
        compile_images(provider, [('image/png', PNG)] * (inference.MAX_IMAGES + 1))
    monkeypatch.setattr(inference, 'MAX_TOTAL_IMAGE_BYTES', 20)
    with pytest.raises(ValueError):
        compile_images(provider, [('image/png', PNG)] * 2)
    monkeypatch.setattr(inference, 'MAX_IMAGE_BYTES', 8)
    with pytest.raises(ValueError):
        compile_images(provider, [('image/png', PNG)])


@pytest.mark.parametrize('provider,role', [('gemini', 'model'), ('openrouter', 'assistant'),
                                           ('openrouter', 'system'), ('openrouter', 'developer')])
def test_images_are_only_accepted_as_user_input(provider, role):
    with pytest.raises(ValueError):
        compile_images(provider, [('image/png', PNG)], role=role)


def test_gemini_nested_tool_images_share_budget_with_user_images():
    parts = [{'inlineData': {'mimeType': 'image/png', 'data': PNG}}]
    body = {'contents': [{'role': 'user', 'parts': parts + [{'functionResponse': {
        'name': 'read', 'response': {'output': 'image'}, 'parts': parts * inference.MAX_IMAGES}}]}],
        'tools': [{'functionDeclarations': [{'name': 'read', 'parametersJsonSchema': {'type': 'object'}}]}],
        'generationConfig': {'maxOutputTokens': 10}}
    with pytest.raises(ValueError):
        compile_gemini_request(body, max_output_tokens=20, thinking_level='HIGH')


def test_pinned_sdk_native_read_payloads_are_accepted():
    fixture = Path(__file__).parent / 'fixtures/cli_compat/pi_image_read.json'
    payloads = json.loads(fixture.read_text())
    assert payloads['pi_version'] == '1.5.0'
    for name in ('anthropic', 'gemini', 'openrouter'):
        body = payloads[name]
        if name == 'anthropic':
            result = compile_anthropic_cli_request(body, server_model=body['model'], max_output_tokens=256,
                                                  client_profile=PI_CLIENT_PROFILE)
        elif name == 'gemini':
            result = compile_gemini_request(body, max_output_tokens=256, thinking_level='HIGH')
        else:
            result = compile_openrouter_request(body, model=body['model'], max_output_tokens=256,
                                                reasoning_effort='medium')
        # The real read-tool image survives conversion and boundary validation.
        assert 'iVBORw0KGgo' in json.dumps(result)
