import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.security import HTTPAuthorizationCredentials

from identity import bearer, find_identity, read_state
from ticket_types import TicketDraft
from pydantic import BaseModel


DB_PATH = Path(os.getenv("NIMBUSDESK_TICKETS_DB", Path(__file__).resolve().parents[1] / ".tickets.sqlite3"))
router = APIRouter()

SCHEMA = """
CREATE TABLE IF NOT EXISTS ticket_drafts (
    proposal_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    service_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    superseded INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    proposal_id TEXT NOT NULL UNIQUE REFERENCES ticket_drafts(proposal_id)
);
CREATE TABLE IF NOT EXISTS ticket_confirmations (
    request_id TEXT PRIMARY KEY,
    proposal_id TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    replayed INTEGER NOT NULL
);
"""


class DraftRequest(TicketDraft):
    replaces: str | None = None
    service_id: Literal["upload", "auth", "search"] | None


class DraftResult(TicketDraft):
    proposal_id: str
    status: Literal["draft"]


class TicketResult(BaseModel):
    ticket_id: str
    status: str
    subject: str
    description: str
    service_id: str


class ConfirmationResult(BaseModel):
    proposal_id: str
    ticket_id: str
    status: str


@contextmanager
def ticket_database():
    with closing(sqlite3.connect(DB_PATH)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.executescript(SCHEMA)
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db


def owned_draft(db, proposal_id, identity):
    draft = db.execute(
        """
        SELECT ticket_drafts.*, tickets.ticket_id
        FROM ticket_drafts LEFT JOIN tickets USING (proposal_id)
        WHERE proposal_id = ? AND user_id = ? AND tenant_id = ?
        """,
        (proposal_id, identity["user_id"], identity["tenant_id"]),
    ).fetchone()
    if draft is None:
        raise HTTPException(404, "Ticket draft not found")
    return draft


@router.post("/ticket-drafts", status_code=201, response_model=DraftResult)
def create_draft(draft: DraftRequest, credentials: HTTPAuthorizationCredentials = Depends(bearer)):
    identity = find_identity(read_state(), credentials.credentials)
    proposal_id = uuid4().hex
    with ticket_database() as db:
        if draft.replaces is not None:
            old = owned_draft(db, draft.replaces, identity)
            if old["superseded"] or old["ticket_id"] is not None:
                raise HTTPException(409, "Only a pending draft can be replaced")
            draft.service_id = draft.service_id or old["service_id"]
            db.execute("UPDATE ticket_drafts SET superseded = 1 WHERE proposal_id = ?", (draft.replaces,))
        elif draft.service_id is None:
            raise HTTPException(422, "Specify a service for a new draft")

        db.execute(
            """
            INSERT INTO ticket_drafts (proposal_id, user_id, tenant_id, service_id, subject, description)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (proposal_id, identity["user_id"], identity["tenant_id"],
             draft.service_id, draft.subject, draft.description),
        )

    return {"proposal_id": proposal_id, "status": "draft", **draft.model_dump(exclude={"replaces"})}


@router.post("/ticket-drafts/{proposal_id}/confirm", response_model=ConfirmationResult)
def confirm_draft(proposal_id: str, response: Response,
                  credentials: HTTPAuthorizationCredentials = Depends(bearer)):
    identity = find_identity(read_state(), credentials.credentials)
    request_id = uuid4().hex
    with ticket_database() as db:
        draft = owned_draft(db, proposal_id, identity)
        if draft["superseded"]:
            raise HTTPException(409, "Ticket draft has been replaced")

        ticket_id = draft["ticket_id"]
        replayed = ticket_id is not None
        if ticket_id is None:
            ticket_id = f"T-{uuid4().hex}"
            db.execute("INSERT INTO tickets (ticket_id, proposal_id) VALUES (?, ?)", (ticket_id, proposal_id))
        db.execute("INSERT INTO ticket_confirmations VALUES (?, ?, ?, ?)",
                   (request_id, proposal_id, ticket_id, int(replayed)))

    response.headers["X-Request-ID"] = request_id
    return {"proposal_id": proposal_id, "ticket_id": ticket_id, "status": "open"}


@router.get("/tickets/{ticket_id}", response_model=TicketResult)
def get_ticket(ticket_id: str, credentials: HTTPAuthorizationCredentials = Depends(bearer)):
    state = read_state()
    identity = find_identity(state, credentials.credentials)
    ticket = next((entry for entry in state["tickets"] if entry["ticket_id"] == ticket_id), None)
    if ticket is None and DB_PATH.exists():
        with ticket_database() as db:
            row = db.execute(
                "SELECT ticket_drafts.*,tickets.ticket_id FROM tickets JOIN ticket_drafts USING (proposal_id) WHERE ticket_id=?",
                (ticket_id,),
            ).fetchone()
            ticket = dict(row) | {"status": "open"} if row is not None else None
    if ticket is None or ticket["tenant_id"] != identity["tenant_id"] or ticket["user_id"] != identity["user_id"]:
        raise HTTPException(404, "Ticket not found")
    return {key: ticket[key] for key in ("ticket_id", "status", "subject", "description", "service_id")}
