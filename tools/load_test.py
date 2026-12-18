import argparse
import asyncio
import json
from contextlib import ExitStack
from datetime import UTC, datetime
from itertools import cycle, islice
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx

from app import chat, knowledge
from tools.client import sse_events
from tools.evaluate import ROOT, isolated_services, local_server


LEVELS = (1, 4)
REQUESTS = 10
QUESTIONS = (
    ("account", "Какой у нас тариф?"),
    ("status", "Есть ли у нас сейчас сбой загрузки?"),
    ("knowledge", "Какой максимальный размер файла на тарифе Team?"),
)


async def request_chat(client, question, timeout):
    start = perf_counter()
    first_text = None
    status = request_id = error = None
    done = False
    try:
        async with asyncio.timeout(timeout):
            async with client.stream("POST", "/chat/stream", json={"question": question}) as response:
                status = response.status_code
                request_id = response.headers.get("X-Request-ID")
                response.raise_for_status()
                async for event, data in sse_events(response):
                    if event == "text" and first_text is None and data["text"].strip():
                        first_text = perf_counter() - start
                    if event == "done":
                        done = True
                    if event == "error":
                        error = data["code"]
    except (TimeoutError, httpx.TimeoutException):
        error = "client_timeout"
    except httpx.HTTPStatusError as failure:
        error = f"http_{failure.response.status_code}"
    except httpx.HTTPError:
        error = "connection_error"
    except (KeyError, ValueError):
        error = "invalid_sse"

    if error is None:
        if not done:
            error = "incomplete_stream"
        elif first_text is None:
            error = "empty_answer"

    return {
        "request_id": request_id,
        "http_status": status,
        "error": error,
        "first_text_ms": round(first_text * 1000, 3) if first_text is not None else None,
        "total_ms": round((perf_counter() - start) * 1000, 3),
    }


async def run_phase(client, concurrency, count, phase, output, timeout):
    queue = enumerate(islice(cycle(QUESTIONS), count), 1)
    results = []

    async def worker():
        for number, (kind, question) in queue:
            row = await request_chat(client, question, timeout)
            row.update(phase=phase, concurrency=concurrency, number=number, kind=kind)
            results.append(row)
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(f"{phase} {concurrency}: {len(results)}/{count} {kind} {row['error'] or 'ok'}", flush=True)

    start = perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return results, perf_counter() - start


def summarize(concurrency, results, elapsed, warmup):
    successful = [row for row in results if row["error"] is None]
    errors = len(results) - len(successful)
    return {
        "concurrency": concurrency,
        "warmup_requests": len(warmup),
        "warmup_errors": sum(row["error"] is not None for row in warmup),
        "requests": len(results),
        "successes": len(successful),
        "errors": errors,
        "error_rate": round(errors / len(results), 5),
        "elapsed_s": round(elapsed, 3),
        "requests_per_second": round(len(results) / elapsed, 5),
        "first_text_ms": round(median(row["first_text_ms"] for row in successful), 2) if successful else None,
        "total_ms": round(median(row["total_ms"] for row in successful), 2) if successful else None,
    }


async def benchmark(url, token, levels, output, summary_path):
    summary = []
    timeout = 2 * chat.OLLAMA_TIMEOUT + 20
    async with httpx.AsyncClient(base_url=url, headers={"Authorization": f"Bearer {token}"},
                                 timeout=timeout, trust_env=False) as client:
        for level in levels:
            warmup, _ = await run_phase(client, level, max(3, level), "warmup", output, timeout)
            results, elapsed = await run_phase(client, level, REQUESTS, "measured", output, timeout)
            summary.append(summarize(level, results, elapsed, warmup))
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            row = summary[-1]
            print(f"Параллелизм {level}. Первый текст {row['first_text_ms']} мс, "
                  f"весь ответ {row['total_ms']} мс, ошибок {row['errors']}/{row['requests']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Load-test NimbusDesk over SSE")
    parser.add_argument("--config", default="baseline", choices=chat.SEARCH_LIMITS)
    parser.add_argument("--concurrency", type=int, choices=LEVELS, help="Run only the given level")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/local/load")
    args = parser.parse_args()
    levels = (args.concurrency,) if args.concurrency else LEVELS

    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        output = stack.enter_context((args.out / "requests.jsonl").open("w", encoding="utf-8"))
        root = Path(stack.enter_context(TemporaryDirectory(prefix="nimbusdesk-load-")))
        _, tokens = stack.enter_context(isolated_services(root, args.config, root / "traces.jsonl"))
        token = tokens["alice"]
        knowledge.build_index()
        url = stack.enter_context(local_server("app.main:app"))
        settings = {
            "started_at": datetime.now(UTC).isoformat(),
            "config": args.config,
            "top_k": chat.SEARCH_LIMITS[chat.CONFIG],
            "rerank_pool": knowledge.RERANK_POOL,
            "candidate_rerank_weight": knowledge.RERANK_WEIGHT,
            "model": chat.OLLAMA_MODEL,
            "model_options": chat.MODEL,
            "levels": levels,
            "requests_per_level": REQUESTS,
            "questions": dict(QUESTIONS),
        }
        (args.out / "run.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        asyncio.run(benchmark(url, token, levels, output, args.out / "summary.json"))


if __name__ == "__main__":
    main()
