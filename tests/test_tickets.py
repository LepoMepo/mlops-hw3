import sqlite3
import httpx
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from nimbusdesk import tickets
from nimbusdesk.main import app
from tools.evaluate import lose_confirmation_response


ALICE = {"Authorization": "Bearer test-alice"}
BORIS = {"Authorization": "Bearer test-boris"}
DRAFT = {"service_id": "upload", "subject": "Медленная загрузка", "description": "Файл грузится минуту."}


@pytest.fixture
def ticket_db(tmp_path, monkeypatch):
    db_path = tmp_path / "tickets.sqlite3"
    monkeypatch.setattr(tickets, "DB_PATH", db_path)
    monkeypatch.setenv("NIMBUSDESK_TOKEN_ALICE", "test-alice")
    monkeypatch.setenv("NIMBUSDESK_TOKEN_BORIS", "test-boris")
    return db_path


def ticket_count(db_path):
    with closing(sqlite3.connect(db_path)) as db:
        return db.execute("SELECT count(*) FROM tickets").fetchone()[0]


def test_ticket_lookup_checks_organization_and_role(ticket_db, monkeypatch):
    monkeypatch.setenv("NIMBUSDESK_TOKEN_ANTON", "test-anton")
    monkeypatch.setenv("NIMBUSDESK_TOKEN_OLGA", "test-olga")
    with TestClient(app) as client:
        proposal = client.post("/ticket-drafts", json=DRAFT, headers=ALICE).json()["proposal_id"]
        ticket = client.post(f"/ticket-drafts/{proposal}/confirm", headers=ALICE).json()["ticket_id"]
        url = f"/tickets/{ticket}"
        assert client.get(url, headers=ALICE).json()["status"] == "open"
        assert client.get(url, headers={"Authorization": "Bearer test-anton"}).status_code == 404
        assert client.get(url, headers={"Authorization": "Bearer test-olga"}).status_code == 404
        assert client.get(url, headers=BORIS).status_code == 404


def test_lost_confirmation_response(ticket_db):
    with TestClient(app) as client:
        proposal = client.post("/ticket-drafts", json=DRAFT, headers=ALICE).json()["proposal_id"]
        url = f"/ticket-drafts/{proposal}/confirm"
        assert ticket_count(ticket_db) == 0
        assert client.post(url, headers=BORIS).status_code == 404
        client.event_hooks["response"] = [lose_confirmation_response]
        with pytest.raises(httpx.ReadError):
            client.post(url, headers=ALICE)
        assert ticket_count(ticket_db) == 1
        client.event_hooks["response"] = []
        repeated = client.post(url, headers=ALICE).json()
        with closing(sqlite3.connect(ticket_db)) as db:
            confirmations = db.execute("SELECT ticket_id, replayed FROM ticket_confirmations ORDER BY rowid").fetchall()
        assert confirmations == [(repeated["ticket_id"], 0), (repeated["ticket_id"], 1)]
        assert ticket_count(ticket_db) == 1
