import os
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import HTTPException
from qdrant_client import models

from app.knowledge import ROOT, embedding_model


DB_PATH = Path(os.getenv("NIMBUSDESK_MEMORY_DB", str(ROOT / ".memory.sqlite3")))
COLLECTION = "user_memory"
INDEX_LOCK = Lock()
COMMANDS = {
    "/remember": "remember",
    "/update-memory": "update_memory",
    "/forget": "delete_memory",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory (
    memory_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT,
    version INTEGER NOT NULL,
    deleted INTEGER NOT NULL,
    UNIQUE (tenant_id, user_id, key)
);
"""


@contextmanager
def memory_database():
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute(SCHEMA)
        yield db


def store_fact(identity, key, value, command):
    owner = (identity["tenant_id"], identity["user_id"])
    with memory_database() as db:
        db.execute("BEGIN IMMEDIATE")
        old = db.execute(
            "SELECT * FROM memory WHERE tenant_id = ? AND user_id = ? AND key = ?", (*owner, key)
        ).fetchone()
        if command != "remember" and (old is None or old["deleted"]):
            raise HTTPException(404, "Memory fact not found")

        memory_id = old["memory_id"] if old else str(uuid4())
        version = old["version"] + 1 if old else 1
        deleted = command == "delete_memory"
        db.execute(
            """
            INSERT INTO memory (memory_id, tenant_id, user_id, key, value, version, deleted)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (tenant_id, user_id, key) DO UPDATE SET
                value = excluded.value, version = excluded.version, deleted = excluded.deleted
            """,
            (memory_id, *owner, key, value, version, deleted),
        )

    return {"memory_id": memory_id, "key": key, "value": value, "version": version, "deleted": deleted}


def memory_command(identity, question, trace):
    parts = question.split(maxsplit=2)
    if not parts or parts[0] not in COMMANDS:
        return None

    command = COMMANDS[parts[0]]
    expected_parts = 2 if command == "delete_memory" else 3
    if len(parts) != expected_parts or not re.fullmatch(r"[\w-]{1,60}", parts[1]):
        raise HTTPException(422, "Use /remember key fact, /update-memory key fact or /forget key")

    value = parts[2].strip() if expected_parts == 3 else None
    trace.tools.append(command)
    fact = store_fact(identity, parts[1], value, command)
    message = f"Факт «{fact['key']}» удалён." if fact["deleted"] else f"Запомнил: {value}"
    return {"answer": message, "sources": [], "tools": [command], "memory": fact}


def active_facts(identity):
    if not DB_PATH.exists():
        return {}

    with memory_database() as db:
        rows = db.execute(
            "SELECT * FROM memory WHERE tenant_id = ? AND user_id = ? AND deleted = 0",
            (identity["tenant_id"], identity["user_id"]),
        ).fetchall()
    return {row["memory_id"]: row for row in rows}


def refresh_vectors(index, facts, model, vector_size):
    if not index.collection_exists(COLLECTION):
        index.create_collection(
            COLLECTION, vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE)
        )

    cached = index.retrieve(COLLECTION, ids=list(facts))
    versions = {point.id: point.payload["version"] for point in cached}
    changed = [fact for memory_id, fact in facts.items() if versions.get(memory_id) != fact["version"]]
    if not changed:
        return

    texts = [f"{fact['key'].replace('_', ' ')}: {fact['value']}" for fact in changed]
    vectors = model.embed(texts)
    points = [
        models.PointStruct(
            id=fact["memory_id"], vector=vector.tolist(), payload={"version": fact["version"]},
        )
        for fact, vector in zip(changed, vectors, strict=True)
    ]
    index.upsert(COLLECTION, points=points)


def recall_memory(index, identity, question):
    with INDEX_LOCK:
        facts = active_facts(identity)
        if not facts:
            return []

        model = embedding_model()
        vector = next(model.embed(question)).tolist()
        refresh_vectors(index, facts, model, len(vector))
        points = index.query_points(
            COLLECTION, query=vector, query_filter=models.Filter(must=[models.HasIdCondition(has_id=list(facts))]),
            limit=3,
        ).points

        current = active_facts(identity)
        result = []
        for point in points:
            fact = current.get(point.id)
            if fact is not None and fact["version"] == point.payload["version"]:
                result.append({"key": fact["key"], "value": fact["value"]})
        return result
