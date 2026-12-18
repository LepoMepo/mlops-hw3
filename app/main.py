import json
from collections import deque
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Query, Request
from fastapi.security import HTTPAuthorizationCredentials

from app import dialogs
from app import chat as chat_service
from app.knowledge import open_index, search_knowledge
from app.stream import router as stream_router
from app.tracing import ChatTracingMiddleware
from app import tracing
from identity import bearer, find_identity, read_state


@asynccontextmanager
async def lifespan(app: FastAPI):
    dialogs.init_db()
    app.state.knowledge_index = open_index()
    try:
        yield
    finally:
        app.state.knowledge_index.close()


app = FastAPI(title="NimbusDesk Support", lifespan=lifespan)
app.add_middleware(ChatTracingMiddleware)
app.include_router(stream_router)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/knowledge/search")
def search(
    request: Request,
    q: str = Query(min_length=1, max_length=500),
    limit: int = Query(default=5, ge=1, le=20),
    credentials: HTTPAuthorizationCredentials = Depends(bearer),
):
    identity = find_identity(read_state(), credentials.credentials)
    return search_knowledge(request.app.state.knowledge_index, identity, q, limit,
                            use_rerank=chat_service.CONFIG == "candidate")


@app.get("/dialogs/{session_id}")
def get_dialog(session_id: str, credentials: HTTPAuthorizationCredentials = Depends(bearer)):
    identity = find_identity(read_state(), credentials.credentials)
    turns = dialogs.history(identity, session_id, limit=100)
    return {"session_id": session_id, "turns": [{k: row[k] for k in ("question", "answer", "proposal_id")} for row in turns]}


@app.get("/traces")
def traces(credentials: HTTPAuthorizationCredentials = Depends(bearer)):
    identity = find_identity(read_state(), credentials.credentials)
    if not tracing.TRACE_FILE.exists():
        return []
    entries = deque(maxlen=50)
    with tracing.TRACE_FILE.open(encoding="utf-8") as file:
        for line in file:
            if not line.endswith("\n"):
                continue
            row = json.loads(line)
            if (row.get("tenant_id"), row.get("user_id")) == dialogs.owner(identity):
                entries.append(row)
    return list(reversed(entries))
