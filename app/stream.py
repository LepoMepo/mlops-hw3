import asyncio
import json
from contextlib import aclosing

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import TypeAdapter, ValidationError

from app import chat, dialogs
from app.memory import memory_command
from identity import bearer, find_identity, read_state

router = APIRouter()
partial_object = TypeAdapter(dict)


def chat_identity(credentials: HTTPAuthorizationCredentials = Depends(bearer)):
    token = credentials.credentials
    return find_identity(read_state(), token), token


async def choose_tools(client, question, trace):
    messages = [{"role": "system", "content": chat.PLAN_PROMPT}]
    for turn in trace.history:
        messages.append({"role": "user", "content": turn["question"]})
        if turn["answer"]:
            messages.append({"role": "assistant", "content": turn["answer"]})
    messages.append({"role": "user", "content": question})
    with trace.step("model", stage="tools", model=chat.OLLAMA_MODEL) as span:
        async with asyncio.timeout(chat.remaining(trace)):
            response = await client.post("/v1/chat/completions", json=chat.payload(messages, planning=True))
        response.raise_for_status()
        choice = response.json()["choices"][0]
        if choice["finish_reason"] not in ("stop", "tool_calls"):
            raise HTTPException(502, "Не удалось получить полный вызов инструментов")
        calls = choice["message"].get("tool_calls") or []
        span["call_count"] = len(calls)
        return calls


async def generate(client, messages, trace):
    buffer = sent = ""
    with trace.step("model", stage="answer", model=chat.OLLAMA_MODEL) as span:
        async with asyncio.timeout(chat.remaining(trace)):
            async with client.stream("POST", "/v1/chat/completions", json=chat.payload(messages)) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    if line == "data: [DONE]":
                        break
                    chunk = json.loads(line[6:])["choices"][0]
                    span["finish_reason"] = chunk.get("finish_reason")
                    part = chunk["delta"].get("content")
                    if not part:
                        continue
                    buffer += part
                    try:
                        obj = partial_object.validate_json(buffer, experimental_allow_partial="trailing-strings")
                    except ValidationError:
                        continue
                    prefix = obj.get("answer", "")
                    if isinstance(prefix, str) and prefix.startswith(sent) and prefix != sent:
                        yield "text", prefix[len(sent):]
                        sent = prefix

        if span.get("finish_reason") != "stop":
            raise HTTPException(502, "Модель не закончила ответ")
        draft = chat.DraftAnswer.model_validate_json(buffer)
        if not draft.answer.startswith(sent):
            raise HTTPException(502, "Текст ответа изменился во время передачи")
        if sent != draft.answer:
            yield "text", draft.answer[len(sent):]
        yield "answer", draft


async def run_chat(request, message, user):
    identity, token = user
    trace = request.state.chat_trace
    index = request.app.state.knowledge_index
    result = None
    try:
        _, result = await run_in_threadpool(dialogs.begin, trace, identity, message)
        if result is None:
            result = await run_in_threadpool(memory_command, identity, message.question, trace)
        if result is not None:
            yield "text", result["answer"]
        else:
            if message.session_id:
                turns = await run_in_threadpool(dialogs.history, identity, message.session_id)
                trace.history = [{"question": t["question"][:240], "answer": t["answer"][:240]}
                                 for t in turns if not t["private_answer"]]

            async with httpx.AsyncClient(base_url=chat.OLLAMA_URL, timeout=chat.OLLAMA_TIMEOUT, trust_env=False) as client:
                calls = await choose_tools(client, message.question, trace)
                messages, results = await run_in_threadpool(
                    chat.prepare_answer, index, identity, token, message.question, calls, trace,
                )
                if list(results) == ["prepare_ticket"]:
                    draft = chat.DraftAnswer(answer="Черновик готов. Проверьте текст и подтвердите отправку отдельно.",
                                             source_ids=[])
                    yield "text", draft.answer
                else:
                    async with aclosing(generate(client, messages, trace)) as parts:
                        async for kind, value in parts:
                            if kind == "text":
                                yield "text", value
                            else:
                                draft = value
                result = chat.finish_answer(draft, results, trace)

        trace.sources = result["sources"]
        trace.state = "completed"
    except (TimeoutError, httpx.TimeoutException) as error:
        raise HTTPException(504, "Модель не ответила вовремя") from error
    except httpx.HTTPError as error:
        raise HTTPException(503, "Ошибка при обращении к модели") from error
    except (ValueError, KeyError, TypeError, IndexError) as error:
        raise HTTPException(502, "Некорректный ответ модели") from error
    except (asyncio.CancelledError, GeneratorExit):
        trace.state = "cancelled"
        raise
    finally:
        if trace.state == "running":
            trace.state = "error"
        dialogs.finish(trace, identity, message, result)
    yield "done", result


@router.post("/chat")
async def chat_json(request: Request, message: chat.ChatQuestion, user=Depends(chat_identity)):
    async for event, data in run_chat(request, message, user):
        if event == "done":
            return data


def event(name, **data):
    return ServerSentEvent(event=name, raw_data=json.dumps(data, ensure_ascii=False))


@router.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(request: Request, message: chat.ChatQuestion, user=Depends(chat_identity)):
    request_id = request.state.chat_trace.request_id
    yield event("start", request_id=request_id)
    try:
        async with aclosing(run_chat(request, message, user)) as events:
            async for kind, data in events:
                if kind == "text":
                    yield event("text", text=data)
                else:
                    yield event("done", request_id=request_id, **{k: v for k, v in data.items() if k != "answer"})
    except HTTPException as error:
        yield event("error", request_id=request_id, status=error.status_code, detail=error.detail,
                    code="model_timeout" if error.status_code == 504 else "request_failed")
