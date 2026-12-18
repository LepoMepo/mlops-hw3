import argparse
import asyncio
import json
import os

import httpx


async def sse_events(response):
    event = None
    data = []
    async for line in response.aiter_lines():
        if not line:
            if data:
                yield event, json.loads("\n".join(data))
            event, data = None, []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))


async def send(args):
    token = os.getenv("NIMBUSDESK_TOKEN", os.getenv("NIMBUSDESK_TOKEN_ALICE", "local-alice-demo"))
    body = {"question": args.question, "session_id": args.session, "idempotency_key": args.key}
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(base_url=args.url, headers=headers, timeout=300, trust_env=False) as client:
        if not args.stream:
            response = await client.post("/chat", json=body)
            print(json.dumps(response.json(), ensure_ascii=False, indent=2))
            return int(response.is_error)
        async with client.stream("POST", "/chat/stream", json=body) as response:
            if response.is_error:
                print((await response.aread()).decode())
                return 1
            async for event, data in sse_events(response):
                if event == "text":
                    print(data["text"], end="", flush=True)
                elif event == "done":
                    print("\n" + json.dumps({k: v for k, v in data.items() if k != "answer"}, ensure_ascii=False))
                    return 0
                elif event == "error":
                    print("\n" + json.dumps(data, ensure_ascii=False))
                    return 1
            return 1


def main():
    parser = argparse.ArgumentParser(description="Send a message to NimbusDesk")
    parser.add_argument("question")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--session")
    parser.add_argument("--key")
    parser.add_argument("--stream", action="store_true")
    return asyncio.run(send(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
