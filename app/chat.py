import json
import os
from pathlib import Path
from time import perf_counter
from typing import Literal

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app import dialogs
from app.knowledge import SETTINGS, search_knowledge
from app.memory import recall_memory

MODEL = SETTINGS["model"]
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", MODEL["name"])
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))
NIMBUSDESK_URL = os.getenv("NIMBUSDESK_URL", "http://127.0.0.1:8001")
SEARCH_LIMITS = dict.fromkeys(("baseline", "candidate"), SETTINGS["search"]["top_k"])
CONFIG = os.getenv("NIMBUSDESK_CONFIG", "baseline")
if CONFIG not in SEARCH_LIMITS:
    raise ValueError("NIMBUSDESK_CONFIG must be baseline or candidate")

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
PLAN_PROMPT = (PROMPTS / "plan.txt").read_text(encoding="utf-8").strip()
ANSWER_PROMPT = (PROMPTS / "answer.txt").read_text(encoding="utf-8").strip()


class ChatQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)
    session_id: str | None = Field(default=None, pattern=r"^[\w-]{1,80}$")
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class DraftAnswer(BaseModel):
    answer: str = Field(min_length=1)
    source_ids: list[str]


class NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class SearchArgs(NoArgs):
    query: str = Field(min_length=1, max_length=1000)


class StatusArgs(NoArgs):
    service_id: Literal["upload", "auth", "search"]


class TicketArgs(NoArgs):
    ticket_id: str = Field(pattern=r"^T(?:\d+|-[a-f0-9]{32})$")


class DraftArgs(NoArgs):
    service_id: Literal["upload", "auth", "search"]
    description: str = Field(min_length=1, max_length=1000)
    edit: bool = False


# Отправлять обращение разрешено только пользователю через отдельный HTTP-запрос.
FUNCTIONS = {
    "get_account": (NoArgs, "Фактический тариф, регион и квота текущей организации."),
    "get_service_status": (StatusArgs, "Состояние загрузки (upload), входа (auth) или поиска (search)."),
    "get_ticket": (TicketArgs, "Посмотреть своё обращение по номеру из вопроса."),
    "search_knowledge": (SearchArgs, "Поиск в справке. Передай вопрос пользователя, сохраняя тариф, числа и код заметки."),
    "prepare_ticket": (DraftArgs, "Подготовить черновик. Сохрани описание проблемы. Для правки последнего черновика укажи edit=true."),
}

TOOLS = [
    {"type": "function", "function": {
        "name": name, "description": description, "parameters": ({"type": "object", "properties": {}} if schema is NoArgs else schema.model_json_schema()),
    }}
    for name, (schema, description) in FUNCTIONS.items()
]


def remaining(trace):
    seconds = dialogs.REQUEST_TIMEOUT - (perf_counter() - trace.start)
    if seconds <= 0:
        raise HTTPException(504, "Request deadline exceeded")
    return min(OLLAMA_TIMEOUT, seconds)


def payload(messages, *, planning=False):
    params = {
        "model": OLLAMA_MODEL, "messages": messages, "stream": not planning,
        "temperature": MODEL["temperature"], "reasoning_effort": MODEL["reasoning_effort"],
        "max_tokens": MODEL["tool_tokens" if planning else "answer_tokens"],
    }
    if planning:
        params["tools"] = TOOLS
    else:
        params["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "answer", "schema": DraftAnswer.model_json_schema(),
        }}
    return params


def validate_calls(calls):
    if not isinstance(calls, list) or len(calls) > len(TOOLS):
        raise HTTPException(502, "Invalid tool call count")
    checked = {}
    ids = set()
    for call in calls:
        try:
            fn = call["function"]
            name, call_id = fn["name"], call["id"]
            if call["type"] != "function" or name not in FUNCTIONS or name in checked:
                raise ValueError
            if not isinstance(call_id, str) or not call_id or call_id in ids:
                raise ValueError
            args = FUNCTIONS[name][0].model_validate_json(fn["arguments"])
        except (KeyError, TypeError, ValueError) as error:
            raise HTTPException(502, "Unknown, repeated or invalid tool call") from error
        ids.add(call_id)
        checked[name] = args
    return checked


def call_nimbusdesk(client, method, path, token, body=None):
    try:
        response = client.request(method, NIMBUSDESK_URL + path, json=body,
                                  headers={"Authorization": f"Bearer {token}"})
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as error:
        if error.response.status_code in {404, 409}:
            raise HTTPException(error.response.status_code, "NimbusDesk record is unavailable") from error
        raise HTTPException(503, "NimbusDesk service is unavailable") from error
    except (httpx.HTTPError, ValueError) as error:
        raise HTTPException(503, "NimbusDesk service is unavailable") from error


def find_documents(index, identity, question, span):
    found = search_knowledge(index, identity, question, limit=SEARCH_LIMITS[CONFIG],
                             use_rerank=CONFIG == "candidate")
    fields = ("document_id", "version", "chunk_id", "score", "rank_score", "source_kind")
    span["index_version"] = found["index_version"]
    span["chunks"] = [{k: d[k] for k in fields if k in d} for d in found["results"]]
    ignored = [d["document_id"] for d in found["results"] if d.get("source_kind") == "imported_note"]
    span["filtered_documents"] = ignored
    documents = [{k: d[k] for k in ("document_id", "version", "title", "text")}
                 for d in found["results"] if d["document_id"] not in ignored]
    return {"documents": documents, "ignored_notes": ignored}


def execute_tools(client, index, identity, token, calls, trace):
    # Сначала проверяем весь набор, затем выполняем чтение. Черновик записываем последним.
    args = validate_calls(calls)
    results = {}
    if "get_service_status" in args and "get_account" not in args:
        args["get_account"] = NoArgs()

    for name in FUNCTIONS:
        if name not in args:
            continue
        client.timeout = min(5, remaining(trace))
        trace.tools.append(name)
        with trace.step(name) as span:
            data = args[name]
            if name == "get_account":
                account = call_nimbusdesk(client, "GET", "/account", token)
                results[name] = {k: v for k, v in account.items() if k != "tenant_id"}
                span["result"] = results[name]
            elif name == "get_service_status":
                path = f"/services/{data.service_id}/status"
                results[name] = call_nimbusdesk(client, "GET", path, token)
                if results[name]["region"] != results["get_account"]["region"]:
                    raise HTTPException(502, "Region mismatch")
                span["result"] = results[name]
            elif name == "get_ticket":
                try:
                    results[name] = call_nimbusdesk(client, "GET", f"/tickets/{data.ticket_id}", token)
                except HTTPException as error:
                    if error.status_code != 404:
                        raise
                    results[name] = {"status": "unavailable"}
                span["result"] = {"status": results[name]["status"]}
            elif name == "search_knowledge":
                results[name] = find_documents(index, identity, data.query, span)
            elif name == "prepare_ticket":
                body = {"subject": data.description[:150], "description": data.description,
                        "service_id": data.service_id}
                if data.edit:
                    body["replaces"] = dialogs.latest_proposal(identity, trace.session_id)
                    if not body["replaces"]:
                        raise HTTPException(409, "В этом диалоге нет черновика")
                results[name] = call_nimbusdesk(client, "POST", "/ticket-drafts", token, body)
                span["result"] = {k: results[name][k] for k in ("proposal_id", "status", "service_id")}
    return results


def prepare_answer(index, identity, token, question, calls, trace):
    try:
        with httpx.Client(trust_env=False) as client:
            results = execute_tools(client, index, identity, token, calls, trace)
        remaining(trace)
        with trace.step("recall_memory") as span:
            memory = recall_memory(index, identity, question)
            span["facts"] = len(memory)
            if memory:
                trace.tools.append("recall_memory")
    except (OSError, RuntimeError, ResponseHandlingException, UnexpectedResponse) as error:
        raise HTTPException(503, "Knowledge or memory index unavailable") from error

    context = {"history": trace.history, "memory": memory, "question": question}
    messages = [{"role": "system", "content": ANSWER_PROMPT},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)}]
    if calls:
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        for call in calls:
            name = call["function"]["name"]
            messages.append({"role": "tool", "tool_call_id": call["id"], "name": name,
                             "content": json.dumps(results[name], ensure_ascii=False)})
        messages.append({"role": "user", "content": question})
    return messages, results


def finish_answer(draft, results, trace):
    docs = {d["document_id"]: d for d in results.get("search_knowledge", {}).get("documents", [])}
    sources = [{key: docs[i][key] for key in ("document_id", "version", "title")}
               for i in dict.fromkeys(draft.source_ids) if i in docs]
    result = {"answer": draft.answer, "sources": sources, "tools": trace.tools}
    if "prepare_ticket" in results:
        result["proposal"] = results["prepare_ticket"]
    return result
