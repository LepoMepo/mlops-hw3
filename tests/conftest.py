from array import array

import pytest

from app import dialogs, knowledge, memory, tracing


@pytest.fixture(autouse=True)
def trace_file(tmp_path, monkeypatch):
    monkeypatch.delenv("NIMBUSDESK_QDRANT_URL", raising=False)
    path = tmp_path / "chat-traces.jsonl"
    monkeypatch.setattr(tracing, "TRACE_FILE", path)
    monkeypatch.setattr(dialogs, "DATABASE_URL", None)
    monkeypatch.setattr(dialogs, "DB_PATH", tmp_path / "dialogs.sqlite3")
    return path


class StubEmbeddings:
    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        for _ in texts:
            yield array("f", [1, 0])


@pytest.fixture
def embeddings(monkeypatch):
    monkeypatch.setattr(knowledge, "embedding_model", lambda **kwargs: StubEmbeddings())
    monkeypatch.setattr(memory, "embedding_model", StubEmbeddings)
