"""Trusted host-only composition of linked-document access."""
import os

import httpx

from .linked_document_provider import GoogleLinkedDocumentProvider
from .linked_document_service import RunLinkedDocumentService


def linked_document_service(capabilities, reader, owners, stack, *, env=None):
    env = os.environ if env is None else env
    origin = env.get('SILVER_OAUTH_BROKER_URL')
    bearer = env.get('SILVER_OAUTH_BEARER')
    if bool(origin) != bool(bearer):
        raise ValueError('Linked-document broker configuration is incomplete')
    provider = None
    if origin:
        client = httpx.AsyncClient(trust_env=False, follow_redirects=False,
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=4))
        stack.push_async_callback(client.aclose)
        provider = GoogleLinkedDocumentProvider(origin, bearer=bearer, client=client)
    return RunLinkedDocumentService(capabilities, reader, provider, owners=owners)
