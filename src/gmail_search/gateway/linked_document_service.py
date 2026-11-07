"""Run-authorized live reads of owner-linked Workspace attachment stubs."""
import asyncio
import json
from types import MappingProxyType

from gmail_search.gmail.drive import drive_id_from_stub_filename

from .attachment_reader import AttachmentMetadata, _id
from .data_admission import DataAdmission
from .linked_document_provider import (
    LINKED_MIMES, MAX_TEXT_CHARS, LinkedDocument, LinkedDocumentUnavailable, source_url,
)
from .registry import AccessDenied, RunLease
from .service import _drain
from .tool_deadline import tool_deadline


class RunLinkedDocumentService:
    def __init__(self, capabilities, attachment_reader, provider, *, owners, admission=None):
        self.capabilities, self.reader, self.provider = capabilities, attachment_reader, provider
        if (not isinstance(owners, dict) or any(not isinstance(owner, str) or not owner
                or not isinstance(email, str) or not email or len(email) > 320
                or any(ord(c) < 33 for c in email) for owner, email in owners.items())):
            raise ValueError('Invalid linked document owners')
        self.owners = MappingProxyType(dict(owners))
        self.admission = admission if admission is not None else DataAdmission(global_concurrency=4, owner_concurrency=2)
        if (type(self.admission) is not DataAdmission or self.admission.global_concurrency > 4
                or self.admission.owner_concurrency > 2):
            raise ValueError('Invalid linked document capacity')

    async def authorize(self, token):
        lease = await _drain(asyncio.to_thread(self.capabilities.authorize, token,
            audience='retrieval', operation='document.read'))
        if type(lease) is not RunLease:
            raise AccessDenied()
        return lease

    async def read(self, token, attachment_id, *, offset=0, limit=20000):
        _id(attachment_id)
        if type(offset) is not int or not 0 <= offset <= MAX_TEXT_CHARS or type(limit) is not int or not 1 <= limit <= 100000:
            raise ValueError('Invalid document page')
        deadline = tool_deadline()
        task = watch = capacity = None
        lease = None

        async def check():
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError()
            current = await self.authorize(token)
            if any(getattr(current, key) != getattr(lease, key) for key in RunLease.__dataclass_fields__ if key != 'lease_expires'):
                raise AccessDenied()
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError()
            return True

        async def produce():
            metadata = await self.reader.describe(lease.owner_id, attachment_id, deadline=deadline, check_active=check)
            if (type(metadata) is not AttachmentMetadata or metadata.owner_id != lease.owner_id
                    or metadata.attachment_id != attachment_id or metadata.mime_type not in LINKED_MIMES):
                raise LinkedDocumentUnavailable('not_linked_document')
            drive_id = drive_id_from_stub_filename(metadata.filename)
            if drive_id is None:
                raise LinkedDocumentUnavailable('not_linked_document')
            await check()
            document = await self.provider.read(self.owners[lease.owner_id], drive_id,
                expected_mime=metadata.mime_type, deadline=deadline, check_active=check)
            if (type(document) is not LinkedDocument or type(document.text) is not str or len(document.text) > MAX_TEXT_CHARS
                    or type(document.source_complete) is not bool or type(document.truncated) is not bool
                    or document.mime_type not in LINKED_MIMES or document.source_url != source_url(drive_id, document.mime_type)
                    or any(type(value) is not str or len(value) > bound for value, bound in (
                        (document.title, 1024), (document.source_format, 64), (document.source_scope, 64), (document.coverage_reason, 1024)))
                    or (document.modified_time is not None and (type(document.modified_time) is not str or len(document.modified_time) > 128))):
                raise LinkedDocumentUnavailable()
            end = min(offset+limit, len(document.text))
            next_offset = end if end < len(document.text) else None
            reasons = [document.coverage_reason] if document.coverage_reason else []
            if offset != 0 or next_offset is not None:
                reasons.append('pagination')
            if document.truncated:
                reasons.append('truncation')
            coverage = dict(complete=document.source_complete and offset == 0
                and next_offset is None and not document.truncated,
                page_complete=True, source_complete=document.source_complete,
                reasons=reasons, consistency='live_best_effort')
            result = dict(attachment_id=attachment_id, thread_id=metadata.thread_id, cite_ref=metadata.thread_id,
                title=document.title, mime_type=document.mime_type, modified_time=document.modified_time,
                source_url=document.source_url, source_format=document.source_format, source_scope=document.source_scope,
                coverage=coverage, coverage_reason=document.coverage_reason,
                source_complete=document.source_complete, truncated=document.truncated,
                text=document.text[offset:end], offset=offset, limit=limit, total_chars=len(document.text),
                next_offset=next_offset, page_complete=True)
            if len(json.dumps(result, ensure_ascii=False, allow_nan=False).encode('utf-8')) > 1024*1024:
                raise LinkedDocumentUnavailable('response_too_large')
            return result

        async def watching():
            while True:
                await asyncio.sleep(.05)
                await check()

        try:
            async with asyncio.timeout_at(deadline):
                lease = await self.authorize(token)
                if lease.owner_id not in self.owners:
                    raise AccessDenied()
                if self.provider is None:
                    raise LinkedDocumentUnavailable('not_configured')
                try:
                    capacity = self.admission.acquire(lease.owner_id)
                except RuntimeError:
                    raise LinkedDocumentUnavailable('busy') from None
                task, watch = asyncio.create_task(produce()), asyncio.create_task(watching())
                done, _ = await asyncio.wait((task, watch), return_when=asyncio.FIRST_COMPLETED)
                if watch in done:
                    await watch
                response = await task
        except (AccessDenied, LinkedDocumentUnavailable, TimeoutError, asyncio.CancelledError):
            raise
        except Exception:
            raise LinkedDocumentUnavailable() from None
        finally:
            tasks = [item for item in (task, watch) if item is not None]
            for item in tasks:
                if not item.done() and not item.cancelling():
                    item.cancel()
            try:
                if tasks:
                    await _drain(asyncio.gather(*tasks, return_exceptions=True))
            finally:
                if capacity is not None:
                    capacity.release()
        await check()
        return response
