import json
import os
import sqlite3
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from threading import BoundedSemaphore
from time import time

from fastapi import HTTPException

from app.knowledge import ROOT


DATABASE_URL = os.getenv("NIMBUSDESK_DATABASE_URL")
DB_PATH = Path(os.getenv("NIMBUSDESK_DIALOG_DB", str(ROOT / ".dialogs.sqlite3")))
REQUEST_TIMEOUT = float(os.getenv("NIMBUSDESK_REQUEST_TIMEOUT", "275"))
MAX_ACTIVE = int(os.getenv("NIMBUSDESK_MAX_ACTIVE", "8"))
SLOTS = BoundedSemaphore(MAX_ACTIVE)

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS chat_requests (
        request_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, user_id TEXT NOT NULL,
        session_id TEXT NOT NULL, once_key TEXT, digest TEXT NOT NULL, state TEXT NOT NULL,
        started DOUBLE PRECISION NOT NULL, config TEXT NOT NULL, result TEXT,
        UNIQUE (tenant_id, user_id, once_key)
    )""",
    """CREATE UNIQUE INDEX IF NOT EXISTS one_active_request
       ON chat_requests (tenant_id, user_id, session_id) WHERE state = 'running'""",
    """CREATE TABLE IF NOT EXISTS chat_turns (
        request_id TEXT PRIMARY KEY REFERENCES chat_requests(request_id),
        tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
        question TEXT NOT NULL, answer TEXT NOT NULL, proposal_id TEXT, private_answer INTEGER NOT NULL,
        started DOUBLE PRECISION NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS conversation_order ON chat_turns(tenant_id,user_id,session_id,started)",
)


@contextmanager
def db():
    if DATABASE_URL:
        from psycopg import connect
        from psycopg.rows import dict_row

        with connect(DATABASE_URL, row_factory=dict_row, connect_timeout=3) as connection:
            yield lambda sql, values=(): connection.execute(sql.replace("?", "%s"), values)
    else:
        connection = sqlite3.connect(DB_PATH, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection.execute
        finally:
            connection.close()


def init_db():
    with db() as execute:
        for sql in SCHEMA:
            execute(sql)


def owner(identity):
    return identity["tenant_id"], identity["user_id"]


def begin(trace, identity, message):
    trace.tenant_id, trace.user_id = owner(identity)
    if not SLOTS.acquire(blocking=False):
        raise HTTPException(429, "Chat is busy")
    try:
        session = message.session_id or trace.request_id
        key = message.idempotency_key
        digest = sha256(message.model_dump_json().encode()).hexdigest()
        started = time()
        with db() as execute:
            execute("UPDATE chat_requests SET state='cancelled' WHERE state='running' AND started < ?",
                    (started - REQUEST_TIMEOUT - 30,))
            inserted = execute(
                """INSERT INTO chat_requests(request_id,tenant_id,user_id,session_id,once_key,digest,state,started,config)
                VALUES(?,?,?,?,?,?,'running',?,?) ON CONFLICT DO NOTHING""",
                (trace.request_id, *owner(identity), session, key, digest, started, trace.config),
            ).rowcount
            if not inserted:
                previous = execute(
                    "SELECT digest,state,result FROM chat_requests WHERE tenant_id=? AND user_id=? AND once_key=?",
                    (*owner(identity), key),
                ).fetchone()
                if previous is not None and previous["digest"] != digest:
                    raise HTTPException(409, "Idempotency key already has a different request")
                if previous is not None and previous["state"] == "completed":
                    result = json.loads(previous["result"])
                    trace.replayed = True
                    return None, result
                raise HTTPException(409, "Request already running or finished without a reusable answer")
        trace.session_id = session
        return session, None
    except BaseException:
        SLOTS.release()
        raise
    finally:
        if trace.replayed:
            SLOTS.release()


def history(identity, session, limit=3):
    with db() as execute:
        records = execute(
            """SELECT question,answer,proposal_id,private_answer FROM chat_turns
               WHERE tenant_id=? AND user_id=? AND session_id=? ORDER BY started DESC LIMIT ?""",
            (*owner(identity), session, limit),
        ).fetchall()
    return list(reversed([dict(row) for row in records]))


def latest_proposal(identity, session):
    with db() as execute:
        row = execute(
            """SELECT proposal_id FROM chat_turns
               WHERE tenant_id=? AND user_id=? AND session_id=? AND proposal_id IS NOT NULL
               ORDER BY started DESC LIMIT 1""",
            (*owner(identity), session),
        ).fetchone()
    return row["proposal_id"] if row else None


def finish(trace, identity, message, result=None):
    if trace.session_id is None or trace.slot_released:
        return
    try:
        with db() as execute:
            changed = execute("UPDATE chat_requests SET state=?,result=? WHERE request_id=? AND state='running'",
                    (trace.state, json.dumps(result, ensure_ascii=False) if result is not None else None, trace.request_id)).rowcount
            if changed and result is not None and trace.state == "completed" and not message.question.startswith("/"):
                execute(
                    """INSERT INTO chat_turns(request_id,tenant_id,user_id,session_id,question,answer,proposal_id,private_answer,started)
                       VALUES(?,?,?,?,?,?,?,?,?)""",
                    (trace.request_id, *owner(identity), trace.session_id, message.question, result["answer"],
                     result.get("proposal", {}).get("proposal_id"), int("recall_memory" in result["tools"]), time()),
                )
    finally:
        SLOTS.release()
        trace.slot_released = True
