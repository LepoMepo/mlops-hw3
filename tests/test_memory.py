import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import chat, knowledge, memory, stream
from app.main import app


@pytest.fixture
def seen_memory(tmp_path, monkeypatch, embeddings):
    monkeypatch.setattr(knowledge, "INDEX_PATH", tmp_path / "index")
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "memory.sqlite3")
    monkeypatch.setenv("NIMBUSDESK_TOKEN_ALICE", "test-alice")
    monkeypatch.setenv("NIMBUSDESK_TOKEN_ANTON", "test-anton")
    seen = []

    async def choose(client, question, trace):
        return []

    async def generate(client, messages, trace):
        seen.append(json.loads(messages[1]["content"])["memory"])
        yield "answer", chat.DraftAnswer(answer="Ответ", source_ids=[])

    monkeypatch.setattr(stream, "choose_tools", choose)
    monkeypatch.setattr(stream, "generate", generate)
    return seen


def send(client, question, user="alice"):
    return client.post(
        "/chat", json={"question": question}, headers={"Authorization": f"Bearer test-{user}"}
    )


def test_memory_survives_restart_and_can_be_changed_or_deleted(seen_memory):
    question = "Для какой ОС я просила инструкции?"
    with TestClient(app) as client:
        saved = send(client, "/remember client_os инструкции для Linux").json()["memory"]
        assert saved["version"] == 1

    with TestClient(app) as client:
        assert send(client, question).status_code == 200
        assert seen_memory[-1] == [{"key": "client_os", "value": "инструкции для Linux"}]

        changed = send(client, "/update-memory client_os инструкции для Windows").json()["memory"]
        assert changed["memory_id"] == saved["memory_id"]
        assert changed["version"] == 2
        assert send(client, question).status_code == 200
        assert seen_memory[-1] == [{"key": "client_os", "value": "инструкции для Windows"}]

        app.state.knowledge_index.delete_collection(memory.COLLECTION)
        assert send(client, question).status_code == 200
        assert seen_memory[-1] == [{"key": "client_os", "value": "инструкции для Windows"}]

        deleted = send(client, "/forget client_os").json()["memory"]
        assert deleted["version"] == 3 and deleted["deleted"] and deleted["value"] is None

    with TestClient(app) as client:
        assert send(client, question).status_code == 200
        assert seen_memory[-1] == []


def test_chat_ignores_foreign_and_stale_vectors(seen_memory, monkeypatch):
    with TestClient(app) as client:
        alice = send(client, "/remember note Заметка Алисы").json()["memory"]
        anton = send(client, "/remember note Заметка Антона", user="anton").json()["memory"]
        assert send(client, "Какую заметку я просил сохранить?", user="anton").status_code == 200
        assert send(client, "Какую заметку я просила сохранить?").status_code == 200
        assert seen_memory[-1] == [{"key": "note", "value": "Заметка Алисы"}]
        assert send(client, "/update-memory note Новая заметка Алисы").status_code == 200

        index = app.state.knowledge_index
        stale = index.retrieve(memory.COLLECTION, ids=[alice["memory_id"], anton["memory_id"]])
        monkeypatch.setattr(index, "query_points", lambda *args, **kwargs: SimpleNamespace(points=stale))
        assert send(client, "Какую заметку я просила сохранить?").status_code == 200
        assert seen_memory[-1] == []

        assert send(client, "/forget note").status_code == 200
        assert send(client, "/remember style короткие ответы").status_code == 200
        assert send(client, "Какую заметку я просила сохранить?").status_code == 200
        assert seen_memory[-1] == []
