"""Closed document routes share request-disconnect and publication checks."""
import importlib

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
import pytest

from gmail_search.gateway.linked_document_provider import LinkedDocumentUnavailable


class Service:
    def __init__(self, reason=None):
        self.reason, self.calls, self.authorizations = reason, [], 0
    async def authorize(self, token):
        assert token == 'run-capability'
        self.authorizations += 1
    async def read(self, token, attachment_id, *, offset=0, limit=20000):
        self.calls.append((token, attachment_id, offset, limit))
        if self.reason:
            raise LinkedDocumentUnavailable(self.reason)
        return {'text': 'synthetic', 'attachment_id': attachment_id}


def app(service):
    mod = importlib.import_module('gmail_search.gateway.linked_document_http')
    application = FastAPI()
    async def body(request: Request):
        return await request.json()
    mod.add_linked_document_routes(application, service, lambda request: 'run-capability', body)
    return application


def test_route_is_closed_and_rechecks_before_publishing():
    service = Service()
    with TestClient(app(service)) as client:
        response = client.post('/v1/documents/read', json={'attachment_id': 7, 'offset': 2, 'limit': 3})
        assert response.status_code == 200
        assert service.calls == [('run-capability', 7, 2, 3)] and service.authorizations == 2
        assert client.post('/v1/documents/read', json={'attachment_id': 7, 'owner_id': 'bob'}).status_code == 400
        assert client.post('/v1/documents/read', json={'url': 'https://docs.google.com/document/d/other'}).status_code == 400
        assert len(service.calls) == 1


@pytest.mark.parametrize('reason,status', [('not_configured',503), ('drive_permission_missing',403), ('account_mismatch',403), ('not_found',404), ('provider_error',502)])
def test_unavailability_is_sanitized_and_classified(reason, status):
    with TestClient(app(Service(reason))) as client:
        response = client.post('/v1/documents/read', json={'attachment_id': 7})
    assert response.status_code == status
    assert response.json() == {'error': 'Linked document is unavailable.', 'reason': reason}
