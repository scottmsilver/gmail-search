"""Bounded, read-only Google Workspace transport; credentials remain host-side."""
import asyncio
from dataclasses import dataclass, field
import json
import re
from urllib.parse import urlsplit

import httpx

DRIVE = 'https://www.googleapis.com/drive/v3'
DOCS = 'https://docs.googleapis.com/v1/documents'
SLIDES = 'https://slides.googleapis.com/v1/presentations'
DOC = 'application/vnd.google-apps.document'
SHEET = 'application/vnd.google-apps.spreadsheet'
PRESENTATION = 'application/vnd.google-apps.presentation'
NATIVE_MIMES = frozenset((DOC, SHEET, PRESENTATION))
LINKED_MIMES = NATIVE_MIMES | {'application/vnd.google-apps.file'}
MAX_PROVIDER_BYTES = 4 * 1024 * 1024
MAX_TEXT_CHARS = 200000
_ID = re.compile(r'[A-Za-z0-9_-]{20,64}\Z', re.ASCII)
_REASONS = frozenset(('not_configured', 'drive_permission_missing', 'account_mismatch',
    'not_connected', 'not_found', 'unsupported_document', 'not_linked_document',
    'provider_error', 'source_access_denied', 'response_too_large', 'busy'))


class LinkedDocumentUnavailable(RuntimeError):
    def __init__(self, reason='provider_error'):
        self.reason = reason if reason in _REASONS else 'provider_error'
        super().__init__('Linked document is unavailable.')


@dataclass(frozen=True)
class LinkedDocument:
    title: str
    text: str = field(repr=False)
    mime_type: str
    modified_time: str | None
    source_url: str
    source_format: str
    source_scope: str
    coverage_reason: str
    source_complete: bool
    truncated: bool


def source_url(drive_id, mime):
    kind = {DOC: 'document', SHEET: 'spreadsheets', PRESENTATION: 'presentation'}[mime]
    return f'https://docs.google.com/{kind}/d/{drive_id}/edit'


class _Text:
    def __init__(self):
        self.parts, self.size, self.nodes, self.truncated = [], 0, 0, False

    def add(self, value):
        if not isinstance(value, str):
            raise LinkedDocumentUnavailable()
        remaining = MAX_TEXT_CHARS - self.size
        self.parts.append(value[:remaining])
        self.size += min(len(value), remaining)
        self.truncated |= len(value) > remaining

    def visit(self, depth):
        self.nodes += 1
        if depth > 32 or self.nodes > 50000:
            raise LinkedDocumentUnavailable('response_too_large')
        return not self.truncated

    def body(self, contents, depth=0):
        if not isinstance(contents, list):
            raise LinkedDocumentUnavailable()
        for item in contents:
            if not self.visit(depth):
                break
            if 'paragraph' in item:
                for element in item['paragraph'].get('elements', []):
                    self.add(element.get('textRun', {}).get('content', ''))
            elif 'table' in item:
                for row in item['table'].get('tableRows', []):
                    for index, cell in enumerate(row.get('tableCells', [])):
                        if index:
                            self.add('\t')
                        self.body(cell.get('content', []), depth+1)
                    self.add('\n')
            elif 'tableOfContents' in item:
                self.body(item['tableOfContents'].get('content', []), depth+1)

    def tabs(self, tabs, depth=0):
        if not isinstance(tabs, list):
            raise LinkedDocumentUnavailable()
        for tab in tabs:
            if not self.visit(depth):
                break
            self.add('\n[Tab: ' + tab.get('tabProperties', {}).get('title', 'Untitled') + ']\n')
            body = tab.get('documentTab', {}).get('body')
            if not isinstance(body, dict) or 'content' not in body:
                raise LinkedDocumentUnavailable()
            self.body(body['content'], depth+1)
            self.tabs(tab.get('childTabs', []), depth+1)

    def slides(self, slides):
        if not isinstance(slides, list):
            raise LinkedDocumentUnavailable()
        for index, slide in enumerate(slides, 1):
            if not self.visit(0):
                break
            self.add(f'\n[Slide {index}]\n')
            self.shapes(slide.get('pageElements', []))

    def shapes(self, shapes, depth=0):
        for shape in shapes:
            if not self.visit(depth):
                break
            for element in shape.get('shape', {}).get('text', {}).get('textElements', []):
                self.add(element.get('textRun', {}).get('content', ''))
            for row in shape.get('table', {}).get('tableRows', []):
                for cell in row.get('tableCells', []):
                    for element in cell.get('text', {}).get('textElements', []):
                        self.add(element.get('textRun', {}).get('content', ''))
                    self.add('\t')
                self.add('\n')
            self.shapes(shape.get('elementGroup', {}).get('children', []), depth+1)


class GoogleLinkedDocumentProvider:
    def __init__(self, broker_origin, *, bearer, client):
        try:
            parsed = urlsplit(broker_origin)
            valid = (parsed.scheme == 'https' and parsed.hostname and not parsed.username
                and not parsed.password and not parsed.query and not parsed.fragment
                and parsed.port in (None, 443) and '..' not in parsed.path.split('/')
                and not any(c.isspace() or ord(c) < 32 for c in broker_origin)
                and '\\' not in broker_origin)
        except (TypeError, ValueError):
            valid = False
        if (not valid or not isinstance(bearer, str) or not bearer
                or any(ord(c) < 33 or ord(c) > 126 for c in bearer)
                or not isinstance(client, httpx.AsyncClient) or client.trust_env is not False):
            raise ValueError('Invalid linked document provider configuration')
        self.broker_origin, self._bearer, self.client = broker_origin.rstrip('/'), bearer, client

    async def _request(self, url, *, token, params, deadline, check_active, json_body=True, broker=False):
        await check_active()
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError()
        response = None
        try:
            request = httpx.Request('GET', url, params=params,
                headers={'Authorization': 'Bearer ' + token, 'Accept-Encoding': 'identity'},
                extensions={'timeout': dict(connect=min(2, remaining), read=remaining, write=remaining, pool=remaining)})
            response = await self.client.send(request, auth=None, follow_redirects=False, stream=True)
            if response.status_code != 200:
                reason = (('drive_permission_missing' if broker else 'source_access_denied') if response.status_code == 403 else
                    'not_connected' if broker and response.status_code == 404 else
                    'not_found' if response.status_code == 404 else 'provider_error')
                raise LinkedDocumentUnavailable(reason)
            if response.headers.get('content-encoding', 'identity').lower() != 'identity':
                raise LinkedDocumentUnavailable()
            data = bytearray()
            maximum = min(MAX_PROVIDER_BYTES, 16384) if broker or url == DRIVE+'/about' else MAX_PROVIDER_BYTES
            async for chunk in response.aiter_bytes():
                await check_active()
                if len(data) + len(chunk) > maximum:
                    raise LinkedDocumentUnavailable('response_too_large')
                data.extend(chunk)
            await check_active()
            return json.loads(data) if json_body else bytes(data).decode('utf-8', errors='replace')
        except (LinkedDocumentUnavailable, TimeoutError, asyncio.CancelledError):
            raise
        except Exception:
            raise LinkedDocumentUnavailable() from None
        finally:
            if response is not None:
                await response.aclose()

    async def read(self, email, drive_id, *, expected_mime, deadline, check_active):
        if (not isinstance(drive_id, str) or not _ID.fullmatch(drive_id)
                or not isinstance(email, str) or not email or len(email) > 320
                or any(ord(c) < 33 for c in email) or expected_mime not in LINKED_MIMES):
            raise ValueError('Invalid linked document request')
        token = None
        try:
            grant = await self._request(self.broker_origin+'/token', token=self._bearer,
                params={'email': email, 'scope': 'drive.readonly'}, deadline=deadline, check_active=check_active, broker=True)
            token = grant.get('access_token')
            if not isinstance(token, str) or not token or len(token) > 8192 or any(ord(c) < 33 or ord(c) > 126 for c in token):
                raise LinkedDocumentUnavailable()
            principal = await self._request(DRIVE+'/about', token=token, params={'fields': 'user(emailAddress)'},
                deadline=deadline, check_active=check_active)
            if str(principal.get('user', {}).get('emailAddress', '')).casefold() != email.casefold():
                raise LinkedDocumentUnavailable('account_mismatch')
            meta = await self._request(DRIVE+'/files/'+drive_id, token=token,
                params={'fields': 'name,mimeType,modifiedTime', 'supportsAllDrives': 'true'}, deadline=deadline, check_active=check_active)
            mime = meta.get('mimeType')
            if mime not in NATIVE_MIMES or expected_mime not in (mime, 'application/vnd.google-apps.file'):
                raise LinkedDocumentUnavailable('unsupported_document')
            text = _Text()
            if mime == DOC:
                document = await self._request(DOCS+'/'+drive_id, token=token, params={'includeTabsContent': 'true'}, deadline=deadline, check_active=check_active)
                if not isinstance(document, dict) or not (document.get('tabs') or isinstance(document.get('body'), dict) and 'content' in document['body']):
                    raise LinkedDocumentUnavailable()
                if document.get('tabs'):
                    text.tabs(document['tabs'])
                else:
                    text.body(document.get('body', {}).get('content', []))
                scope, source_format = 'document_tabs_body_text', 'google_docs_json'
                reason = 'Body text across tabs; excludes comments, headers, footers, footnotes and embedded image text.'
            elif mime == PRESENTATION:
                document = await self._request(SLIDES+'/'+drive_id, token=token, params={}, deadline=deadline, check_active=check_active)
                if not isinstance(document, dict) or 'slides' not in document:
                    raise LinkedDocumentUnavailable()
                text.slides(document['slides'])
                scope, source_format = 'slide_shape_and_table_text', 'google_slides_json'
                reason = 'Slide shape and table text; excludes speaker notes and embedded image/chart text.'
            else:
                data = await self._request(DRIVE+'/files/'+drive_id+'/export', token=token, params={'mimeType': 'text/csv'},
                    deadline=deadline, check_active=check_active, json_body=False)
                text.add(data)
                scope, source_format = 'spreadsheet_first_sheet', 'text/csv'
                reason = 'Only the first sheet is exported; other sheets and formatting are not represented.'
            title, modified = meta.get('name'), meta.get('modifiedTime')
            if not isinstance(title, str) or len(title) > 1024 or (modified is not None and (not isinstance(modified, str) or len(modified) > 128)):
                raise LinkedDocumentUnavailable()
            return LinkedDocument(title, ''.join(text.parts), mime, modified, source_url(drive_id, mime),
                source_format, scope, reason, mime != SHEET and not text.truncated, text.truncated)
        except (LinkedDocumentUnavailable, TimeoutError, asyncio.CancelledError, ValueError):
            raise
        except Exception:
            raise LinkedDocumentUnavailable() from None
        finally:
            token = None
