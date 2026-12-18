from threading import BoundedSemaphore

import pytest
from fastapi import HTTPException

from app import dialogs
from app.chat import ChatQuestion
from app.tracing import ChatTrace


ALICE = {"tenant_id": "same", "user_id": "alice"}
ANTON = {"tenant_id": "same", "user_id": "anton"}


def begin(identity, question, key, session):
    trace = ChatTrace("/chat", "baseline", 4)
    message = ChatQuestion(question=question, idempotency_key=key, session_id=session)
    return trace, message, dialogs.begin(trace, identity, message)


def test_dialog_scope_and_replay():
    dialogs.init_db()
    trace, message, _ = begin(ALICE, "original", "one", "test")
    trace.state = "completed"
    answer = {"answer": "saved text", "tools": []}
    dialogs.finish(trace, ALICE, message, answer)
    replay, _, (_, result) = begin(ALICE, "original", "one", "test")
    assert replay.replayed and result == answer
    assert len(dialogs.history(ALICE, "test")) == 1
    assert dialogs.history(ANTON, "test") == []
    with pytest.raises(HTTPException) as conflict:
        begin(ALICE, "changed", "one", "test")
    assert conflict.value.status_code == 409


def test_busy_session_and_global_limit(monkeypatch):
    dialogs.init_db()
    monkeypatch.setattr(dialogs, "SLOTS", BoundedSemaphore(2))
    first, first_message, _ = begin(ALICE, "first", "one", "test")
    try:
        with pytest.raises(HTTPException) as conflict:
            begin(ALICE, "second", "two", "test")
        assert conflict.value.status_code == 409
        other, other_message, _ = begin(ANTON, "other", "one", "test")
        try:
            with pytest.raises(HTTPException) as overload:
                begin(ALICE, "other session", "three", "test2")
            assert overload.value.status_code == 429
        finally:
            other.state = "cancelled"
            dialogs.finish(other, ANTON, other_message)
    finally:
        first.state = "cancelled"
        dialogs.finish(first, ALICE, first_message)
    assert dialogs.history(ALICE, "test") == []
