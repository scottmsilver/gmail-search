"""Owner/run authority and cleanup hold while remote document reads are active."""
import asyncio
import importlib
from dataclasses import replace

import pytest

from gmail_search.gateway.capabilities import Capabilities
from gmail_search.gateway.registry import AccessDenied, Registry
from gmail_search.gateway.attachment_reader import OwnerAttachmentReader
from gmail_search.gateway.linked_document_provider import LinkedDocument, LinkedDocumentUnavailable, DOC
from test_gateway_attachment_reader import Gateway, row

DRIVE_ID = 'abcdefghijklmnopqrstuv123456'

def linked_row(owner='alice'):
    values = list(row(owner=owner, filename=f'Drive: [{DRIVE_ID}]'))
    values[5] = DOC
    return tuple(values)


class Provider:
    def __init__(self):
        self.calls = []
        self.started = asyncio.Event()
        self.closed = asyncio.Event()
        self.block = False

    async def read(self, email, drive_id, *, expected_mime, deadline, check_active):
        self.calls.append((email, drive_id, expected_mime))
        self.started.set()
        try:
            if self.block:
                await asyncio.Event().wait()
            return LinkedDocument('Title', 'abcdefghij', DOC, '2026-11-07T00:00:00Z',
                f'https://docs.google.com/document/d/{drive_id}/edit', 'google_docs_json',
                'document_tabs_body_text', 'Body text only', True, False)
        finally:
            self.closed.set()


def compose(tmp_path, *, owner='alice', operations=('document.read',), metadata=None, provider=True):
    mod = importlib.import_module('gmail_search.gateway.linked_document_service')
    registry = Registry(tmp_path/'linked.sqlite', is_active=lambda _: True)
    caps = Capabilities(registry)
    run = registry.start_run(owner, 'conversation', request_key='document', writer=False)
    token = caps.issue(run.run_id, audience='retrieval', operations=operations)
    api = Gateway([metadata if metadata is not None else linked_row()])
    implementation = Provider() if provider else None
    service = mod.RunLinkedDocumentService(caps, OwnerAttachmentReader(api), implementation,
        owners={'alice': 'alice@example.test', 'bob': 'bob@example.test'})
    return service, caps, token, implementation, api


@pytest.mark.asyncio
async def test_paging_reads_only_lease_owner_and_keeps_citations(tmp_path):
    service, _, token, provider, api = compose(tmp_path)
    result = await service.read(token.secret, 1, offset=2, limit=3)
    assert result['text'] == 'cde' and result['next_offset'] == 5
    assert result['attachment_id'] == 1 and result['thread_id'] == result['cite_ref'] == 'thread'
    assert result['source_complete'] and result['coverage'] == {
        'complete': False, 'page_complete': True, 'source_complete': True,
        'reasons': ['Body text only', 'pagination'], 'consistency': 'live_best_effort'}
    assert 'owner_id' not in result
    assert provider.calls == [('alice@example.test', DRIVE_ID, DOC)]
    assert api.calls[0][0] == 'alice'
    assert service.admission.active == {}


@pytest.mark.asyncio
async def test_wrong_operation_never_reads_metadata_or_provider(tmp_path):
    service, _, token, provider, api = compose(tmp_path, operations=('thread',))
    with pytest.raises(AccessDenied):
        await service.read(token.secret, 1)
    assert not api.calls and not provider.calls


@pytest.mark.asyncio
async def test_nonlinked_attachment_never_contacts_google(tmp_path):
    service, _, token, provider, _ = compose(tmp_path, metadata=row(filename='file.pdf'))
    with pytest.raises(LinkedDocumentUnavailable) as error:
        await service.read(token.secret, 1)
    assert error.value.reason == 'not_linked_document' and not provider.calls


@pytest.mark.asyncio
async def test_cross_owner_metadata_is_refused(tmp_path):
    service, _, token, provider, _ = compose(tmp_path, metadata=linked_row('bob'))
    with pytest.raises(LinkedDocumentUnavailable):
        await service.read(token.secret, 1)
    assert not provider.calls


@pytest.mark.asyncio
@pytest.mark.parametrize('cause', ['revoke', 'cancel'])
async def test_revocation_or_disconnect_awaits_remote_cleanup_and_releases_capacity(tmp_path, cause):
    service, caps, token, provider, _ = compose(tmp_path)
    provider.block = True
    task = asyncio.create_task(service.read(token.secret, 1))
    await provider.started.wait()
    if cause == 'revoke':
        caps.revoke(token.secret)
    else:
        task.cancel()
    with pytest.raises(AccessDenied if cause == 'revoke' else asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert provider.closed.is_set() and service.admission.active == {}


@pytest.mark.asyncio
async def test_provider_result_rechecked_before_publication(tmp_path):
    service, caps, token, provider, _ = compose(tmp_path)
    original = provider.read
    async def revoked(*args, **kwargs):
        result = await original(*args, **kwargs)
        caps.revoke(token.secret)
        return result
    provider.read = revoked
    with pytest.raises(AccessDenied):
        await service.read(token.secret, 1)


@pytest.mark.asyncio
async def test_missing_configuration_has_clear_fixed_reason(tmp_path):
    service, _, token, _, _ = compose(tmp_path, provider=False)
    with pytest.raises(LinkedDocumentUnavailable) as error:
        await service.read(token.secret, 1)
    assert error.value.reason == 'not_configured'


@pytest.mark.asyncio
async def test_owner_capacity_is_bounded_and_released(tmp_path):
    service, _, token, provider, _ = compose(tmp_path)
    provider.block = True
    tasks = [asyncio.create_task(service.read(token.secret, 1)) for _ in range(2)]
    while len(provider.calls) < 2:
        await asyncio.sleep(.001)
    with pytest.raises(LinkedDocumentUnavailable) as error:
        await service.read(token.secret, 1)
    assert error.value.reason == 'busy'
    for task in tasks:task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    assert service.admission.active == {}


@pytest.mark.asyncio
async def test_deadline_cancels_provider_and_releases_capacity(tmp_path, monkeypatch):
    mod = importlib.import_module('gmail_search.gateway.linked_document_service')
    monkeypatch.setattr(mod, 'tool_deadline', lambda: asyncio.get_running_loop().time()+.04)
    service, _, token, provider, _ = compose(tmp_path)
    provider.block = True
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(service.read(token.secret, 1), 2)
    assert provider.closed.is_set() and service.admission.active == {}


@pytest.mark.asyncio
async def test_repeated_cancellation_does_not_abandon_provider_cleanup(tmp_path):
    service, _, token, provider, _ = compose(tmp_path)
    closing, released = asyncio.Event(), asyncio.Event()
    async def slow(*args, **kwargs):
        provider.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            closing.set()
            await released.wait()
            provider.closed.set()
    provider.read = slow
    task = asyncio.create_task(service.read(token.secret, 1))
    await provider.started.wait()
    task.cancel()
    await closing.wait()
    task.cancel()
    await asyncio.sleep(.01)
    assert not task.done() and not provider.closed.is_set()
    released.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider.closed.is_set() and service.admission.active == {}


@pytest.mark.asyncio
@pytest.mark.parametrize('offset,limit,truncated,source_complete,complete,pagination', [
    (0, 20, False, True, True, False),
    (0, 3, False, True, False, True),
    (3, 20, False, True, False, True),
    (20, 20, False, True, False, True),
    (0, 20, True, False, False, False),
    (0, 20, False, False, False, False),
])
async def test_document_coverage_distinguishes_source_scope_and_page_coverage(
    tmp_path, offset, limit, truncated, source_complete, complete, pagination
):
    service, _, token, provider, _ = compose(tmp_path)
    original = provider.read
    async def document(*args, **kwargs):
        return replace(await original(*args, **kwargs), truncated=truncated, source_complete=source_complete)
    provider.read = document
    result = await service.read(token.secret, 1, offset=offset, limit=limit)
    coverage = result['coverage']
    assert coverage['complete'] is complete
    assert coverage['page_complete'] is True and result['page_complete'] is True
    assert coverage['source_complete'] is source_complete and result['source_complete'] is source_complete
    assert coverage['consistency'] == 'live_best_effort'
    assert ('pagination' in coverage['reasons']) is pagination
    assert result['coverage_reason'] in coverage['reasons']
    assert result['source_scope'] == 'document_tabs_body_text'


@pytest.mark.asyncio
async def test_first_sheet_scope_is_incomplete_even_when_its_text_fits_one_page(tmp_path):
    from gmail_search.gateway.linked_document_provider import SHEET
    service, _, token, provider, _ = compose(tmp_path)
    original = provider.read
    async def sheet(*args, **kwargs):
        return replace(await original(*args, **kwargs), mime_type=SHEET,
            source_url=f'https://docs.google.com/spreadsheets/d/{DRIVE_ID}/edit',
            source_scope='spreadsheet_first_sheet', source_format='text/csv', source_complete=False,
            coverage_reason='Only the first sheet is exported; other sheets and formatting are not represented.')
    provider.read = sheet
    result = await service.read(token.secret, 1)
    assert not result['coverage']['complete'] and not result['coverage']['source_complete']
    assert 'other sheets' in result['coverage']['reasons'][0]
    assert result['source_scope'] == 'spreadsheet_first_sheet' and result['next_offset'] is None


@pytest.mark.asyncio
@pytest.mark.parametrize('change', [{'text': '\ud800'}, {'title': '\ud800'}, {'source_scope': None}, {'source_url': 'https://attacker.example'}])
async def test_malformed_provider_output_never_reaches_a_success_response(tmp_path, change):
    service, _, token, provider, _ = compose(tmp_path)
    original = provider.read
    async def malformed(*args, **kwargs):
        return replace(await original(*args, **kwargs), **change)
    provider.read = malformed
    with pytest.raises(LinkedDocumentUnavailable) as error:
        await service.read(token.secret, 1)
    assert str(error.value) == 'Linked document is unavailable.'
    assert service.admission.active == {}
