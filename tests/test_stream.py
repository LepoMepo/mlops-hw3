import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app import chat, dialogs, knowledge, memory, stream
from app.main import app


def model_frame(content="", *, done=False, thinking=""):
    delta = {"content": content, "reasoning_content": thinking}
    chunk = {"choices": [{"delta": delta, "finish_reason": "stop" if done else None}]}
    return ("data: " + json.dumps(chunk) + "\n\n").encode()


class ModelBody(httpx.AsyncByteStream):
    def __init__(self):
        self.finish = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        yield model_frame(thinking="private reasoning")
        await asyncio.sleep(0.03)
        yield model_frame('{"answer":"Лимит ')
        await self.finish.wait()
        yield model_frame('1024 МиБ", "source_ids":["upload_limits"]}', done=True)

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("mode", ["complete", "timeout", "disconnect"])
def test_sse_response_lifecycle(mode, tmp_path, monkeypatch, trace_file):
    monkeypatch.setattr(knowledge, "INDEX_PATH", tmp_path / "index")
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "memory.sqlite3")
    monkeypatch.setattr(chat, "OLLAMA_TIMEOUT", 0.25 if mode == "timeout" else 5)
    monkeypatch.setenv("NIMBUSDESK_TOKEN_ALICE", "test-alice")

    def search(index, identity, query, limit, **kwargs):
        return {"index_version": "test", "results": [{"document_id": "upload_limits", "version": 2,
                            "title": "Размер файла", "text": "Лимит 1024 МиБ."}]}

    monkeypatch.setattr(chat, "search_knowledge", search)

    async def run_request():
        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "http.request", "body": b'{"question":"File size?"}'})
        model = ModelBody()
        events = []
        headers = {}

        async def ollama(request):
            payload = json.loads(request.content)
            if payload["stream"]:
                return httpx.Response(200, stream=model)
            assert "tools" in payload and "response_format" not in payload
            call = {"id": "one", "type": "function", "function": {"name": "search_knowledge", "arguments": '{"query":"file size"}' }}
            return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [call]}}]})

        async_client = httpx.AsyncClient
        monkeypatch.setattr(stream.httpx, "AsyncClient", lambda **kw: async_client(
            transport=httpx.MockTransport(ollama), **kw,
        ))

        async def send(message):
            if message["type"] == "http.response.start":
                headers.update(message["headers"])
            if message["type"] != "http.response.body" or not message.get("body"):
                return
            lines = message["body"].decode().splitlines()
            event = lines[0].removeprefix("event: ")
            if event == "text":
                assert "\\u" not in lines[1]
            events.append((event, json.loads(lines[1].removeprefix("data: "))))
            if event == "text" and mode == "complete":
                model.finish.set()
            if event == "text" and mode == "disconnect":
                incoming.put_nowait({"type": "http.disconnect"})

        scope = {
            "type": "http", "asgi": {"spec_version": "2.3"}, "http_version": "1.1",
            "method": "POST", "path": "/chat/stream", "query_string": b"", "scheme": "http",
            "headers": [(b"content-type", b"application/json"), (b"authorization", b"Bearer test-alice")],
        }
        await asyncio.wait_for(app(scope, incoming.get, send), timeout=3)
        return events, model.closed, headers

    with TestClient(app):
        events, closed, headers = asyncio.run(run_request())

    request_id = events[0][1]["request_id"]
    trace = json.loads(trace_file.read_text(encoding="utf-8"))
    assert trace["request_id"] == request_id == headers[b"x-request-id"].decode()
    assert trace["config"] == headers[b"x-nimbusdesk-config"].decode() == chat.CONFIG
    names = [name for name, _ in events]
    if mode == "complete":
        assert trace["state"] == "completed"
        assert names == ["start", "text", "text", "done"]
        assert "".join(data["text"] for name, data in events if name == "text") == "Лимит 1024 МиБ"
        assert events[-1][1]["sources"][0]["document_id"] == "upload_limits"
    elif mode == "timeout":
        assert trace["state"] == "error"
        assert names == ["start", "text", "error"]
        assert events[-1][1]["code"] == "model_timeout"
    else:
        assert trace["state"] == "cancelled"
        assert names == ["start", "text"]

    assert closed
    assert 0 < trace["first_text_ms"] <= trace["total_ms"]
    with dialogs.db() as execute:
        turns = execute("SELECT count(*) FROM chat_turns").fetchone()[0]
    assert turns == (1 if mode == "complete" else 0)
