"""Private run-bound live Workspace document read endpoint."""
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from .linked_document_provider import LinkedDocumentUnavailable
from .retrieval_http import run_while_connected
from .tool_deadline import publication_deadline


def add_linked_document_routes(app, service, token_from_request, read_json):
    @app.post('/v1/documents/read')
    async def read(request: Request):
        token = token_from_request(request)
        await service.authorize(token)
        value = await read_json(request)
        if type(value) is not dict or set(value) - {'attachment_id', 'offset', 'limit'} or 'attachment_id' not in value:
            raise HTTPException(400, 'Invalid linked document request')
        try:
            return await run_while_connected(request, service.read(token, **value),
                before_publish=lambda: service.authorize(token), publication_deadline=publication_deadline())
        except (ValueError, TypeError):
            raise HTTPException(400, 'Invalid linked document request') from None
        except LinkedDocumentUnavailable as error:
            await service.authorize(token)
            status = {'drive_permission_missing': 403, 'source_access_denied': 403, 'account_mismatch': 403, 'not_connected': 403,
                'not_configured': 503, 'busy': 503, 'not_found': 404,
                'not_linked_document': 400, 'unsupported_document': 422}.get(error.reason, 502)
            return JSONResponse({'error': 'Linked document is unavailable.', 'reason': error.reason}, status_code=status)
