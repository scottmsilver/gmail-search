"""Read-only background-job status; there is no route here that starts or stops a job."""
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from gmail_search.gateway.event_http import _settled_call

from .identity_store import IdentityDenied
from .public import SESSION_COOKIE
from .result_routes import _ResultRoute


def create_job_router(identities, jobs):
    router = APIRouter(route_class=_ResultRoute)

    async def session(request):
        if request.headers.get('authorization') or request.headers.get('x-user-id'):
            raise IdentityDenied()
        account = await _settled_call(identities.read_session, request.cookies.get(SESSION_COOKIE, ''))
        if account is None:
            raise IdentityDenied()
        return account

    @router.get('/api/jobs/running')
    async def running(request: Request):
        account = await session(request)
        if request.query_params:
            raise HTTPException(400, 'Invalid job status parameters')
        result = await jobs.status(account.owner_id)
        # The session may have been revoked while the read was in flight.
        current = await session(request)
        if (current.owner_id, current.generation) != (account.owner_id, account.generation):
            raise IdentityDenied()
        return JSONResponse(result)

    return router
