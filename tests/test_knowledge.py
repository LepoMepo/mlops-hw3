import json
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from app import knowledge
from app.main import app


def write_documents(path, documents):
    path.write_text("\n".join(json.dumps(doc) for doc in documents), encoding="utf-8")


@pytest.fixture
def corpus(tmp_path, monkeypatch, embeddings):
    ids = {"upload_limits", "aurora_rules", "borealis_rules", "aurora_operator_note"}
    documents = [
        json.loads(line)
        for line in knowledge.DOCUMENTS_PATH.read_text(encoding="utf-8").splitlines()
    ]
    documents = [doc for doc in documents if doc["document_id"] in ids]

    path = tmp_path / "knowledge.jsonl"
    write_documents(path, documents)
    monkeypatch.setattr(knowledge, "DOCUMENTS_PATH", path)
    monkeypatch.setattr(knowledge, "INDEX_PATH", tmp_path / "index")
    return documents


def test_search_switches_to_new_document_version(corpus, monkeypatch):
    version, count = knowledge.build_index()
    assert knowledge.build_index() == (version, count)
    assert count == 1
    with closing(knowledge.open_index()) as index:
        results = knowledge.search_knowledge(index, {}, "Лимит", 10)["results"]
        assert [(doc["document_id"], doc["version"]) for doc in results] == [("upload_limits", 2)]
    monkeypatch.setenv("NIMBUSDESK_TOKEN_ALICE", "test-alice")
    headers = {"Authorization": "Bearer test-alice"}

    old = next(doc for doc in corpus if doc["document_id"] == "upload_limits" and doc["version"] == 2)
    corpus.append({**old, "version": 3, "text": "Лимит Team теперь 2048 МиБ."})
    old["status"] = "obsolete"
    write_documents(knowledge.DOCUMENTS_PATH, corpus)

    with TestClient(app) as client:
        response = client.get("/knowledge/search", params={"q": "Лимит Team"}, headers=headers)
        assert response.status_code == 503

    new_version, new_count = knowledge.build_index()
    assert new_version != version
    assert new_count == count

    with TestClient(app) as client:
        response = client.get("/knowledge/search", params={"q": "Лимит Team"}, headers=headers)

    assert response.status_code == 200
    result = response.json()
    assert result["index_version"] == new_version
    limits = [doc for doc in result["results"] if doc["document_id"] == "upload_limits"]
    assert [doc["version"] for doc in limits] == [3]
    assert "2048 МиБ" in limits[0]["text"]
