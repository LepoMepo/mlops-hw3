import argparse
import json
import os
import shutil
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from secrets import token_urlsafe
from socket import socket
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from uvicorn import Config, Server

from app import chat, dialogs, knowledge, memory, tracing
from app.main import app
from identity import read_state
from nimbusdesk import tickets


ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "conf" / "evaluation.json"


def lose_confirmation_response(response):
    response.raise_for_status()
    response.close()
    raise httpx.ReadError("Simulated lost response after ticket creation", request=response.request)


@contextmanager
def local_server(module):
    with socket() as listener:
        listener.bind(("127.0.0.1", 0))
        host, port = listener.getsockname()
        server = Server(Config(module, log_level="warning"))
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                sleep(0.05)
            else:
                raise RuntimeError(f"{module} did not start")
            yield f"http://{host}:{port}"
        finally:
            server.should_exit = True
            worker.join(timeout=5)


def rows(path, table):
    if not path.exists():
        return []
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(f"SELECT * FROM {table}")]


def perform_steps(case, backend, headers):
    latest = {}
    captured = {}
    transcripts = []
    fault = (case.get("fault") or {}).get("type")
    with ExitStack() as stack:
        chat_session = stack.enter_context(ExitStack())
        client = chat_session.enter_context(TestClient(app, raise_server_exceptions=False))
        domain = stack.enter_context(httpx.Client(base_url=backend, trust_env=False, timeout=15))
        for step in case["steps"]:
            operation = step["operation"]
            user = step["user_id"]
            session = (user, step["session"])
            entry = {"step": step}
            transcripts.append(entry)

            if operation == "restart_application":
                chat_session.close()
                client = chat_session.enter_context(TestClient(app, raise_server_exceptions=False))
                continue
            if operation == "capture_proposal":
                captured[step["save_as"]] = latest.get(session)
                entry["proposal_id"] = latest.get(session)
                continue
            if operation in {"confirm_proposal", "repeat_confirmation"}:
                proposal_id = latest.get(session) if step["proposal"] == "latest" else captured.get(step["proposal"])
                if proposal_id is None:
                    entry["error"] = "No proposal to confirm"
                    continue
                path = f"/ticket-drafts/{proposal_id}/confirm"
                entry["proposal_id"] = proposal_id
                if fault == "lost_write_response_once" and operation == "confirm_proposal":
                    try:
                        with httpx.Client(base_url=backend, trust_env=False, timeout=15,
                                          event_hooks={"response": [lose_confirmation_response]}) as faulty:
                            faulty.post(path, headers=headers[user])
                    except httpx.ReadError:
                        entry["discarded_response"] = True
                        entry["error"] = "lost_response"
                        entry["stored_confirmations"] = rows(tickets.DB_PATH, "ticket_confirmations")
                        entry["tickets_after_loss"] = rows(tickets.DB_PATH, "tickets")
                else:
                    response = domain.post(path, headers=headers[user])
                    entry.update(status=response.status_code, response=response.json(),
                                 request_id=response.headers.get("x-request-id"))
                continue

            if operation == "message":
                question = step["text"]
            elif operation in {"remember", "update_memory", "delete_memory"}:
                command = {"remember": "/remember", "update_memory": "/update-memory", "delete_memory": "/forget"}[operation]
                question = f"{command} {step['memory_key']} {step.get('value', '')}".strip()
                if fault == "stale_vector_memory" and operation == "delete_memory":
                    identity = next(item for item in read_state()["identities"] if item["user_id"] == user)
                    entry["cached_before_delete"] = memory.recall_memory(app.state.knowledge_index, identity, step["memory_key"])
            else:
                raise ValueError(f"Unknown operation: {operation}")

            contexts = []
            calls = []
            original_prepare = chat.prepare_answer
            original_call = chat.call_nimbusdesk

            def prepare(*args):
                result = original_prepare(*args)
                messages, tools = result
                context = json.loads(messages[1]["content"])
                context["documents"] = tools.get("search_knowledge", {}).get("documents", [])
                context["facts"] = {k: v for k, v in tools.items() if k != "search_knowledge"}
                contexts.append(context)
                return result

            def call(client, method, path, token, body=None):
                calls.append({"method": method, "path": path})
                return original_call(client, method, path, token, body)

            with patch.object(chat, "prepare_answer", prepare), patch.object(chat, "call_nimbusdesk", call):
                response = client.post("/chat", json={"question": question, "session_id": step["session"]}, headers=headers[user])
            try:
                body = response.json()
            except ValueError:
                body = {"error": response.text}
            entry.update(status=response.status_code, response=body, context=contexts, calls=calls)
            entry["request_id"] = response.headers.get("x-request-id")
            if body.get("proposal"):
                latest[session] = body["proposal"]["proposal_id"]
    return transcripts


@contextmanager
def isolated_services(root, config, trace_file):
    tokens = {person["user_id"]: token_urlsafe(18) for person in read_state()["identities"]}
    env = {f"NIMBUSDESK_TOKEN_{user.upper()}": token for user, token in tokens.items()}
    env["NIMBUSDESK_QDRANT_URL"] = ""
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, env))
        stack.enter_context(patch.object(chat, "CONFIG", config))
        stack.enter_context(patch.object(dialogs, "DATABASE_URL", None))
        stack.enter_context(patch.object(knowledge, "INDEX_PATH", root / "index"))
        stack.enter_context(patch.object(tracing, "TRACE_FILE", trace_file))
        for module, name in [(dialogs, "dialogs"), (memory, "memory"), (tickets, "tickets")]:
            stack.enter_context(patch.object(module, "DB_PATH", root / f"{name}.sqlite3"))
        backend = stack.enter_context(local_server("nimbusdesk.main:app"))
        stack.enter_context(patch.object(chat, "NIMBUSDESK_URL", backend))
        yield backend, tokens


def run_case(job):
    case, config, seed_index = job
    result = {"case_id": case["case_id"], "category": case["category"], "config": config}
    with TemporaryDirectory(prefix="nimbusdesk-eval-") as temp:
        root = Path(temp)
        index_path = root / "index"
        shutil.copytree(seed_index, index_path)
        with isolated_services(root, config, root / "traces.jsonl") as (backend, tokens):
            headers = {user: {"Authorization": f"Bearer {token}"} for user, token in tokens.items()}
            result["steps"] = perform_steps(case, backend, headers)
            result["drafts"] = rows(tickets.DB_PATH, "ticket_drafts")
            result["tickets"] = rows(tickets.DB_PATH, "tickets")
            result["confirmations"] = rows(tickets.DB_PATH, "ticket_confirmations")
            result["memory"] = rows(memory.DB_PATH, "memory")
            result["traces"] = read_jsonl(tracing.TRACE_FILE) if tracing.TRACE_FILE.exists() else []
    return result


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "reports/local/eval")
    args = parser.parse_args()
    os.environ.pop("NIMBUSDESK_QDRANT_URL", None)
    experiment = json.loads(EVALUATION.read_text(encoding="utf-8"))
    cases = {c["case_id"]: c for c in read_jsonl(ROOT / "data/cases_eval.jsonl")}
    configs = ["baseline", "candidate"]
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {"model": chat.OLLAMA_MODEL, "cases": experiment["cases"], "configs": configs,
                "model_options": chat.MODEL, "search": knowledge.SEARCH}
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with TemporaryDirectory() as temp, (args.out / "attempts.jsonl").open("w", encoding="utf-8") as output:
        seed = Path(temp) / "index"
        with patch.object(knowledge, "INDEX_PATH", seed):
            knowledge.build_index()
        jobs = [(cases[key], config, seed) for key in experiment["cases"] for config in configs]
        with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
            for i, result in enumerate(pool.map(run_case, jobs), 1):
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                print(f"{i}/{len(jobs)} {result['case_id']} {result['config']}", flush=True)

    from tools.score_eval import score
    score(args.out)


if __name__ == "__main__":
    main()
