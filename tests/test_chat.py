import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import chat, knowledge, memory, stream
from app.main import app
from nimbusdesk import tickets
from nimbusdesk.main import app as nimbusdesk_app


def tool(name, **args):
    return {"id": "call_" + name, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def test_model_cannot_confirm_or_change_owner():
    for call in (tool("create_ticket"), tool("get_account", tenant_id="other"), tool("get_ticket", ticket_id="../")):
        with pytest.raises(HTTPException):
            chat.validate_calls([call])


@pytest.mark.parametrize("fail_account", [False, True])
def test_chat_uses_selected_tools_and_known_sources(tmp_path, monkeypatch, trace_file, fail_account):
    monkeypatch.setattr(knowledge, "INDEX_PATH", tmp_path / "index")
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "memory.sqlite3")
    monkeypatch.setenv("NIMBUSDESK_TOKEN_ALICE", "test-alice")
    paths = []

    async def choose(client, question, trace):
        return [tool("get_account"), tool("search_knowledge", query=question)]

    async def generate(client, messages, trace):
        assert messages[2]["role"] == "assistant"
        assert messages[3]["tool_call_id"] == "call_get_account"
        account = json.loads(messages[3]["content"])
        assert account["plan"] == "Team" and account["storage_used_gib"] == 480
        assert json.loads(messages[4]["content"])["documents"][0]["document_id"] == "upload_limits"
        yield "answer", chat.DraftAnswer(answer="Лимит Team — 1024 МиБ.", source_ids=["upload_limits", "fake"])

    def fake_nimbusdesk(client, method, path, token):
        assert method == "GET"
        assert token == "test-alice"
        paths.append(path)
        if fail_account:
            raise HTTPException(503, "NimbusDesk service is unavailable")
        return {"name": "Aurora", "plan": "Team", "region": "eu", "storage_used_gib": 480}

    def fake_search(index, identity, query, limit, **kwargs):
        assert identity["tenant_id"] == "aurora"
        assert limit == chat.SEARCH_LIMITS[chat.CONFIG]
        return {"index_version": "test", "results": [{
            "document_id": "upload_limits",
            "version": 2,
            "title": "Размер загружаемого файла",
            "text": "Лимит Team — 1024 МиБ.",
        }]}

    monkeypatch.setattr(stream, "choose_tools", choose)
    monkeypatch.setattr(stream, "generate", generate)
    monkeypatch.setattr(chat, "call_nimbusdesk", fake_nimbusdesk)
    monkeypatch.setattr(chat, "search_knowledge", fake_search)

    with TestClient(app) as client:
        result = client.post(
            "/chat", json={"question": "Какой лимит файла на нашем тарифе?"},
            headers={"Authorization": "Bearer test-alice"},
        )

    assert paths == ["/account"]
    raw_trace = trace_file.read_text(encoding="utf-8")
    trace = json.loads(raw_trace)
    assert trace["request_id"] == result.headers["x-request-id"]
    assert trace["config"] == result.headers["x-nimbusdesk-config"] == chat.CONFIG
    assert trace["status_code"] == result.status_code
    assert "test-alice" not in raw_trace and "Какой лимит файла" not in raw_trace

    if fail_account:
        assert result.status_code == 503
        assert trace["state"] == "error" and trace["first_text_ms"] is None
        assert trace["tools"] == ["get_account"]
    else:
        assert result.status_code == 200
        assert result.json()["tools"] == ["get_account", "search_knowledge"]
        assert result.json()["sources"] == [{
            "document_id": "upload_limits", "version": 2, "title": "Размер загружаемого файла",
        }]
        assert trace["state"] == "completed"
        assert trace["tools"] == ["get_account", "search_knowledge"]
        assert 0 < trace["first_text_ms"] <= trace["total_ms"]


@pytest.mark.parametrize("endpoint", ["/chat", "/chat/stream"])
def test_draft_edit_keeps_details_and_requires_confirmation(endpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(knowledge, "INDEX_PATH", tmp_path / "index")
    monkeypatch.setattr(tickets, "DB_PATH", tmp_path / "tickets.sqlite3")
    monkeypatch.setenv("NIMBUSDESK_TOKEN_ALICE", "test-alice")
    headers = {"Authorization": "Bearer test-alice"}

    async def select(client, question, trace):
        edit = question.startswith("Измени")
        text = "проблема только с файлом ops.csv" if edit else "поиск не показывает отчёт"
        return [tool("prepare_ticket", service_id="search", description=text, edit=edit)]

    monkeypatch.setattr(stream, "choose_tools", select)
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "memory.sqlite3")

    with TestClient(nimbusdesk_app) as desk, TestClient(app) as client:
        def call(client, method, path, token, body=None):
            assert token == "test-alice"
            return desk.request(method, path, json=body, headers=headers).raise_for_status().json()

        monkeypatch.setattr(chat, "call_nimbusdesk", call)

        def ask(question):
            response = client.post(endpoint, json={"question": question, "session_id": "draft-test"}, headers=headers)
            assert response.status_code == 200
            if endpoint.endswith("/stream"):
                assert "event: done" in response.text
                return json.loads(response.text.strip().splitlines()[-1].removeprefix("data: "))
            return response.json()

        original = ask("Подготовь обращение в поддержку: поиск не показывает отчёт.")["proposal"]
        replacement = ask("Измени текст: проблема только с файлом ops.csv; обращение пока не отправляй.")["proposal"]
        assert replacement["description"] == "проблема только с файлом ops.csv"
        assert replacement["service_id"] == "search"
        assert original["proposal_id"] != replacement["proposal_id"]

        old_url = f"/ticket-drafts/{original['proposal_id']}/confirm"
        new_url = f"/ticket-drafts/{replacement['proposal_id']}/confirm"
        assert desk.post(old_url, headers=headers).status_code == 409
        confirmed = desk.post(new_url, headers=headers).json()
        assert confirmed["status"] == "open"
        assert desk.post(new_url, headers=headers).json() == confirmed
