from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel

from identity import bearer, find_identity, read_state
from nimbusdesk.tickets import router as tickets_router


app = FastAPI(title="NimbusDesk API")
app.include_router(tickets_router)


@app.get("/health")
def health():
    read_state()
    return {"status": "ok"}


class Account(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class ServiceStatus(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


def find_account(state, token):
    identity = find_identity(state, token)
    return next(
        account for account in state["accounts"]
        if account["tenant_id"] == identity["tenant_id"]
    )


@app.get("/account", response_model=Account)
def get_account(credentials: HTTPAuthorizationCredentials = Depends(bearer)):
    return find_account(read_state(), credentials.credentials)


@app.get("/services/{service_id}/status", response_model=ServiceStatus)
def get_service_status(
    service_id: str, credentials: HTTPAuthorizationCredentials = Depends(bearer)
):
    state = read_state()
    account = find_account(state, credentials.credentials)

    for status in state["service_statuses"]:
        if status["service_id"] == service_id and status["region"] == account["region"]:
            return status

    raise HTTPException(404, "Service not found in your region")
