import os
import sys

import httpx

from app import chat, dialogs, knowledge


def main():
    healthy = True
    with httpx.Client(timeout=2, trust_env=False) as client:
        for name, url in {"chat": os.getenv("CHAT_URL", "http://127.0.0.1:8000"),
                          "nimbusdesk": chat.NIMBUSDESK_URL}.items():
            try:
                client.get(f"{url}/health").raise_for_status()
                print(f"{name}: ready")
            except httpx.HTTPError:
                print(f"{name}: unavailable")
                healthy = False
        try:
            with dialogs.db() as execute:
                execute("SELECT 1").fetchone()
            index = knowledge.open_index()
            try:
                version, _ = knowledge.read_chunks()
                if not index.collection_exists(f"knowledge_{version}"):
                    raise RuntimeError("Corpus is not indexed")
            finally:
                index.close()
            print("postgres and qdrant index: ready")
        except Exception as error:
            print(f"storage: unavailable ({type(error).__name__})")
            healthy = False
        if "--skip-model" not in sys.argv:
            try:
                response = client.get(f"{chat.OLLAMA_URL}/v1/models")
                response.raise_for_status()
                names = {chat.OLLAMA_MODEL, f"{chat.OLLAMA_MODEL}:latest"}
                installed = any(item["id"] in names for item in response.json()["data"])
                print(f"Ollama: {'ready' if installed else 'model missing'}")
                healthy = healthy and installed
            except httpx.HTTPError:
                print("Ollama: unavailable")
                healthy = False
    return 0 if healthy else 1


if __name__ == "__main__":
    sys.exit(main())
