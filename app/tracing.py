import json
import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

from app import chat


TRACE_FILE = Path(os.getenv("NIMBUSDESK_TRACE_FILE", ".chat-traces.jsonl"))
WRITE_LOCK = Lock()
logger = logging.getLogger("uvicorn.error")


@dataclass
class ChatTrace:
    path: str
    config: str
    top_k: int
    request_id: str = field(default_factory=lambda: uuid4().hex)
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    start: float = field(default_factory=perf_counter)
    tools: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    session_id: str | None = None
    tenant_id: str | None = None
    user_id: str | None = None
    replayed: bool = False
    slot_released: bool = False
    history: list[dict] = field(default_factory=list)
    spans: list[dict] = field(default_factory=list)
    state: str = "running"
    status_code: int | None = None
    first_text: float | None = None
    end: float | None = None

    @contextmanager
    def step(self, name, **details):
        start = perf_counter()
        span = {"name": name, "offset_ms": round((start - self.start) * 1000, 3), **details}
        self.spans.append(span)
        try:
            yield span
            span["state"] = "completed"
        except BaseException as error:
            span["state"] = type(error).__name__
            raise
        finally:
            span["duration_ms"] = round((perf_counter() - start) * 1000, 3)

    def save(self):
        end = self.end if self.end is not None else perf_counter()
        first_text_ms = None
        if self.first_text is not None:
            first_text_ms = round((self.first_text - self.start) * 1000, 3)
        row = {
            "request_id": self.request_id,
            "started_at": self.started_at,
            "path": self.path,
            "config": self.config,
            "top_k": self.top_k,
            "state": self.state,
            "status_code": self.status_code,
            "tools": self.tools,
            "sources": self.sources,
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "replayed": self.replayed,
            "spans": self.spans,
            "first_text_ms": first_text_ms,
            "total_ms": round((end - self.start) * 1000, 3),
        }
        try:
            with WRITE_LOCK, TRACE_FILE.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            logger.warning("Could not save chat trace request_id=%s", self.request_id)


def visible_text(path, body):
    try:
        if path == "/chat/stream":
            prefix = b"event: text\ndata: "
            if not body.startswith(prefix):
                return ""
            return json.loads(body[len(prefix):].split(b"\n\n", 1)[0])["text"]
        return json.loads(body)["answer"]
    except (ValueError, KeyError, TypeError):
        return ""


class ChatTracingMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path")
        if scope["type"] != "http" or scope["method"] != "POST" or path not in {"/chat", "/chat/stream"}:
            await self.app(scope, receive, send)
            return

        trace = ChatTrace(path, config=chat.CONFIG, top_k=chat.SEARCH_LIMITS[chat.CONFIG])
        scope.setdefault("state", {})["chat_trace"] = trace

        async def traced_receive():
            message = await receive()
            if message["type"] == "http.disconnect" and trace.state == "running":
                trace.state = "cancelled"
            return message

        async def traced_send(message):
            if message["type"] == "http.response.start":
                trace.status_code = message["status"]
                message = {**message, "headers": [
                    *message.get("headers", []), (b"x-request-id", trace.request_id.encode()),
                    (b"x-nimbusdesk-config", trace.config.encode()),
                ]}

            await send(message)
            if message["type"] == "http.response.body":
                now = perf_counter()
                body = message.get("body", b"")
                if body and trace.first_text is None and trace.status_code == 200 and trace.state != "cancelled":
                    if visible_text(path, body).strip():
                        trace.first_text = now
                if not message.get("more_body"):
                    trace.end = now
                    if trace.state == "running":
                        trace.state = "completed" if trace.status_code < 400 else "error"

        try:
            await self.app(scope, traced_receive, traced_send)
        finally:
            if trace.state == "running":
                trace.state = "error"
            trace.save()
