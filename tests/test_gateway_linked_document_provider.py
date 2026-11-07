"""Workspace calls use fixed hosts, verified principals and bounded read-only payloads."""
import asyncio
import importlib

import httpx
import pytest

DRIVE_ID = 'abcdefghijklmnopqrstuv123456'
DOC = 'application/vnd.google-apps.document'
SHEET = 'application/vnd.google-apps.spreadsheet'
SLIDES = 'application/vnd.google-apps.presentation'


def module():
    return importlib.import_module('gmail_search.gateway.linked_document_provider')


def paragraph(text):
    return {'paragraph': {'elements': [{'textRun': {'content': text}}]}}


def documents():
    return {'tabs': [
        {'tabProperties': {'title': 'First'}, 'documentTab': {'body': {'content': [paragraph('alpha\n'),
            {'table': {'tableRows': [{'tableCells': [{'content': [paragraph('cell\n')]}]}]}}]}},
         'childTabs': [{'tabProperties': {'title': 'Nested'}, 'documentTab': {'body': {'content': [paragraph('nested\n')]}}}]},
        {'tabProperties': {'title': 'Second'}, 'documentTab': {'body': {'content': [paragraph('omega\n')]}}},
    ]}


def transport(*, principal='owner@example.test', mime=DOC, broker_status=200, document=None, redirect=False):
    calls = []
    def handler(request):
        calls.append(request)
        if request.url.host == 'broker.example':
            assert request.url.path == '/token'
            assert request.url.params['scope'] == 'drive.readonly'
            assert request.url.params['email'] == 'owner@example.test'
            assert request.headers['authorization'] == 'Bearer host-secret'
            return httpx.Response(broker_status, json={'access_token': 'google-secret', 'private': 'must not leak'})
        assert request.headers['authorization'] == 'Bearer google-secret'
        if request.url.path.endswith('/about'):
            return httpx.Response(200, json={'user': {'emailAddress': principal}})
        if request.url.path == f'/drive/v3/files/{DRIVE_ID}':
            return httpx.Response(200, json={'name': 'Test document', 'mimeType': mime, 'modifiedTime': '2026-11-07T00:00:00Z'})
        if redirect:
            return httpx.Response(302, headers={'Location': 'https://attacker.example/private'})
        if request.url.host == 'docs.googleapis.com':
            assert request.url.params['includeTabsContent'] == 'true'
            return httpx.Response(200, json=document if document is not None else documents())
        if request.url.host == 'slides.googleapis.com':
            return httpx.Response(200, json={'slides': [{'pageElements': [
                {'shape': {'text': {'textElements': [{'textRun': {'content': 'slide one'}}]}}}]}]})
        if request.url.path.endswith('/export'):
            assert request.url.params['mimeType'] == 'text/csv'
            return httpx.Response(200, text='column\nvalue\n')
        raise AssertionError('unexpected request')
    return httpx.MockTransport(handler), calls


async def read(provider, *, mime=DOC):
    async def active():
        return True
    return await provider.read('owner@example.test', DRIVE_ID, expected_mime=mime,
                               deadline=asyncio.get_running_loop().time()+5, check_active=active)


@pytest.mark.asyncio
async def test_docs_all_tabs_nested_tables_and_fixed_read_endpoints():
    mod = module()
    mock, calls = transport()
    async with httpx.AsyncClient(transport=mock, trust_env=False) as client:
        result = await read(mod.GoogleLinkedDocumentProvider('https://broker.example', bearer='host-secret', client=client))
    assert all(word in result.text for word in ('First', 'Second', 'Nested', 'alpha', 'omega', 'cell', 'nested'))
    assert result.source_scope == 'document_tabs_body_text'
    assert result.source_complete and not result.truncated
    assert 'footnotes' in result.coverage_reason and 'comments' in result.coverage_reason
    assert result.source_url == f'https://docs.google.com/document/d/{DRIVE_ID}/edit'
    assert {r.method for r in calls} == {'GET'}
    assert [r.url.host for r in calls] == ['broker.example', 'www.googleapis.com', 'www.googleapis.com', 'docs.googleapis.com']


@pytest.mark.asyncio
async def test_principal_mismatch_stops_before_document_metadata_or_content():
    mod = module()
    mock, calls = transport(principal='another@example.test')
    async with httpx.AsyncClient(transport=mock, trust_env=False) as client:
        with pytest.raises(mod.LinkedDocumentUnavailable) as error:
            await read(mod.GoogleLinkedDocumentProvider('https://broker.example', bearer='host-secret', client=client))
    assert error.value.reason == 'account_mismatch'
    assert len(calls) == 2
    assert 'secret' not in str(error.value) and 'another' not in str(error.value)


@pytest.mark.asyncio
async def test_missing_drive_grant_is_distinct_and_sanitized():
    mod = module()
    mock, calls = transport(broker_status=403)
    async with httpx.AsyncClient(transport=mock, trust_env=False) as client:
        with pytest.raises(mod.LinkedDocumentUnavailable) as error:
            await read(mod.GoogleLinkedDocumentProvider('https://broker.example', bearer='host-secret', client=client))
    assert error.value.reason == 'drive_permission_missing'
    assert len(calls) == 1 and 'private' not in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize('mime,scope,complete', [(SHEET, 'spreadsheet_first_sheet', False), (SLIDES, 'slide_shape_and_table_text', True)])
async def test_sheets_coverage_and_slide_text_are_explicit(mime, scope, complete):
    mod = module()
    mock, _ = transport(mime=mime)
    async with httpx.AsyncClient(transport=mock, trust_env=False) as client:
        result = await read(mod.GoogleLinkedDocumentProvider('https://broker.example', bearer='host-secret', client=client), mime=mime)
    assert result.text and result.source_scope == scope and result.source_complete is complete


@pytest.mark.asyncio
async def test_redirect_is_not_followed():
    mod = module()
    mock, calls = transport(redirect=True)
    async with httpx.AsyncClient(transport=mock, trust_env=False) as client:
        with pytest.raises(mod.LinkedDocumentUnavailable):
            await read(mod.GoogleLinkedDocumentProvider('https://broker.example', bearer='host-secret', client=client))
    assert all(r.url.host != 'attacker.example' for r in calls)


@pytest.mark.asyncio
async def test_bounded_text_reports_truncation(monkeypatch):
    mod = module()
    monkeypatch.setattr(mod, 'MAX_TEXT_CHARS', 50)
    mock, _ = transport(document={'tabs': [{'documentTab': {'body': {'content': [paragraph('X'*100)]}}}]})
    async with httpx.AsyncClient(transport=mock, trust_env=False) as client:
        result = await read(mod.GoogleLinkedDocumentProvider('https://broker.example', bearer='host-secret', client=client))
    assert len(result.text) == 50 and result.truncated and not result.source_complete


@pytest.mark.asyncio
async def test_oversized_or_compressed_provider_payload_rejected(monkeypatch):
    mod = module()
    mock, _ = transport()
    monkeypatch.setattr(mod, 'MAX_PROVIDER_BYTES', 20)
    async with httpx.AsyncClient(transport=mock, trust_env=False) as client:
        with pytest.raises(mod.LinkedDocumentUnavailable) as error:
            await read(mod.GoogleLinkedDocumentProvider('https://broker.example', bearer='host-secret', client=client))
    assert error.value.reason == 'response_too_large'


@pytest.mark.asyncio
async def test_invalid_ids_and_client_environment_are_rejected_without_network():
    mod = module()
    mock, calls = transport()
    async with httpx.AsyncClient(transport=mock) as unsafe:
        with pytest.raises(ValueError):
            mod.GoogleLinkedDocumentProvider('https://broker.example', bearer='host-secret', client=unsafe)
    async with httpx.AsyncClient(transport=mock, trust_env=False) as client:
        provider = mod.GoogleLinkedDocumentProvider('https://broker.example', bearer='host-secret', client=client)
        async def active():return True
        with pytest.raises(ValueError):
            await provider.read('owner@example.test', '../bad', expected_mime=DOC, deadline=10, check_active=active)
    assert calls == []


@pytest.mark.asyncio
async def test_malformed_docs_are_not_reported_as_complete_empty_documents():
    mod = module()
    mock, _ = transport(document={})
    async with httpx.AsyncClient(transport=mock, trust_env=False) as client:
        with pytest.raises(mod.LinkedDocumentUnavailable):
            await read(mod.GoogleLinkedDocumentProvider('https://broker.example', bearer='host-secret', client=client))


@pytest.mark.asyncio
async def test_cancellation_closes_an_active_stream_before_returning():
    mod = module()
    entered, closed = asyncio.Event(), asyncio.Event()
    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            entered.set()
            await asyncio.Event().wait()
            yield b'{}'
        async def aclose(self):
            await asyncio.sleep(.01)
            closed.set()
    async def handler(request):
        return httpx.Response(200, stream=Stream())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False) as client:
        task = asyncio.create_task(read(mod.GoogleLinkedDocumentProvider('https://broker.example', bearer='host-secret', client=client)))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert closed.is_set()


@pytest.mark.asyncio
async def test_provider_rejects_compressed_response_before_reading_content():
    mod = module()
    async def handler(request):
        return httpx.Response(200, headers={'Content-Encoding': 'gzip'}, content=b'')
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False) as client:
        with pytest.raises(mod.LinkedDocumentUnavailable) as error:
            await read(mod.GoogleLinkedDocumentProvider('https://broker.example', bearer='host-secret', client=client))
    assert error.value.reason == 'provider_error'


@pytest.mark.asyncio
async def test_google_access_denial_is_not_mislabeled_as_a_missing_broker_grant():
    mod = module()
    mock, _ = transport()
    handler = mock.handler
    def denied(request):
        if request.url.host == 'docs.googleapis.com':
            return httpx.Response(403, json={'error': {'message': 'private provider detail'}})
        return handler(request)
    async with httpx.AsyncClient(transport=httpx.MockTransport(denied), trust_env=False) as client:
        with pytest.raises(mod.LinkedDocumentUnavailable) as error:
            await read(mod.GoogleLinkedDocumentProvider('https://broker.example', bearer='host-secret', client=client))
    assert error.value.reason == 'source_access_denied'
