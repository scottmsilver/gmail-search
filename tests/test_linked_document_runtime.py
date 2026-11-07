from contextlib import AsyncExitStack

import pytest


@pytest.mark.asyncio
async def test_linked_document_service_is_explicitly_unconfigured_without_host_broker():
    from gmail_search.gateway.linked_document_runtime import linked_document_service

    async with AsyncExitStack() as stack:
        service=linked_document_service(object(),object(),{'alice':'alice@example.test'},stack,env={})
        assert service.provider is None
        assert dict(service.owners)=={'alice':'alice@example.test'}


@pytest.mark.asyncio
@pytest.mark.parametrize('env',[{'SILVER_OAUTH_BROKER_URL':'https://broker.example.test'},
                                 {'SILVER_OAUTH_BEARER':'synthetic'}])
async def test_partial_host_broker_configuration_fails_closed(env):
    from gmail_search.gateway.linked_document_runtime import linked_document_service

    async with AsyncExitStack() as stack:
        with pytest.raises(ValueError):
            linked_document_service(object(),object(),{},stack,env=env)


@pytest.mark.asyncio
async def test_host_broker_transport_is_owned_closed_and_ignores_ambient_credentials():
    from gmail_search.gateway.linked_document_runtime import linked_document_service

    async with AsyncExitStack() as stack:
        service=linked_document_service(object(),object(),{'alice':'alice@example.test'},stack,
            env={'SILVER_OAUTH_BROKER_URL':'https://broker.example.test','SILVER_OAUTH_BEARER':'synthetic'})
        client=service.provider.client
        assert client._trust_env is False and client.follow_redirects is False
        assert not client.is_closed
    assert client.is_closed
