import json
import os
import re
import tomllib
from functools import cache
from hashlib import sha256
from pathlib import Path
from textwrap import wrap

from fastapi import HTTPException
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_PATH = ROOT / "data" / "knowledge.jsonl"
INDEX_PATH = Path(os.getenv("NIMBUSDESK_INDEX_PATH", str(ROOT / ".knowledge-index")))
MODEL_CACHE = Path(os.getenv("NIMBUSDESK_MODEL_CACHE", str(ROOT / ".embedding-cache")))
SETTINGS = tomllib.loads((ROOT / "conf/agent.toml").read_text(encoding="utf-8"))
SEARCH = SETTINGS["search"]
MODEL_NAME = SEARCH["embedding"]
CHUNK_SIZE = SEARCH["chunk_size"]
RERANK_POOL = SEARCH["pool"]
RERANK_WEIGHT = SEARCH["rerank_weight"]


@cache
def embedding_model(local_files_only=True):
    return TextEmbedding(
        model_name=MODEL_NAME, cache_dir=str(MODEL_CACHE), local_files_only=local_files_only
    )


def open_index():
    if url := os.getenv("NIMBUSDESK_QDRANT_URL"):
        return QdrantClient(url=url, timeout=5)
    return QdrantClient(path=str(INDEX_PATH), force_disable_check_same_thread=True)


def read_chunks():
    source = DOCUMENTS_PATH.read_bytes()
    settings = f"{MODEL_NAME}\n{CHUNK_SIZE}\npublic\n".encode()
    version = sha256(settings + source).hexdigest()[:16]

    current = {}
    for line in source.decode("utf-8").splitlines():
        if not line.strip():
            continue
        document = json.loads(line)
        if document["status"] == "current" and document["scope"] == "public":
            key = document["document_id"]
            if key not in current or current[key]["version"] < document["version"]:
                current[key] = document

    chunks = []
    for document in current.values():
        pieces = wrap(
            document["text"], width=CHUNK_SIZE, break_long_words=False, break_on_hyphens=False
        )
        for number, text in enumerate(pieces, start=1):
            chunk_id = f"{document['document_id']}:{document['version']}:{number}"
            chunks.append({**document, "chunk_id": chunk_id, "text": text})

    return version, chunks


def build_index():
    version, chunks = read_chunks()
    if not chunks:
        return version, 0

    collection = f"knowledge_{version}"
    index = open_index()
    try:
        if index.collection_exists(collection):
            if index.count(collection).count == len(chunks):
                return version, len(chunks)

        texts = [f"{chunk['title']}\n{chunk['text']}" for chunk in chunks]
        model = embedding_model(local_files_only=False)
        vectors = [vector.tolist() for vector in model.embed(texts)]
        if not index.collection_exists(collection):
            index.create_collection(
                collection,
                vectors_config=models.VectorParams(
                    size=len(vectors[0]), distance=models.Distance.COSINE
                ),
            )

        points = [
            models.PointStruct(id=number, vector=vector, payload=chunk)
            for number, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        index.upsert(collection, points=points)
    finally:
        index.close()

    return version, len(chunks)


def rerank(query, results):
    words = set(re.findall(r"\b\w{3,}\b", query.lower()))
    for result in results:
        text = f"{result['title']} {result['text']}".lower()
        matches = words & set(re.findall(r"\b\w{3,}\b", text))
        result["rank_score"] = round(result["score"] + RERANK_WEIGHT * len(matches) / max(1, len(words)), 4)
    return sorted(results, key=lambda result: result["rank_score"], reverse=True)


def search_knowledge(index, identity, query, limit, *, use_rerank=False):
    version, chunks = read_chunks()
    if not chunks:
        return {"index_version": version, "results": []}

    collection = f"knowledge_{version}"
    if not index.collection_exists(collection) or index.count(collection).count != len(chunks):
        raise HTTPException(503, "Обновите индекс командой make seed")

    allowed = models.Filter(must=[
        models.FieldCondition(key="scope", match=models.MatchValue(value="public")),
    ])

    vector = next(embedding_model().embed(query)).tolist()
    points = index.query_points(
        collection, query=vector, query_filter=allowed, limit=max(limit, RERANK_POOL)
    ).points
    results = [{**point.payload, "score": round(point.score, 4)} for point in points]
    if use_rerank:
        results = rerank(query, results)
    # Номер заметки удобнее искать по точному совпадению.
    codes = {part.upper() for part in re.findall(r"\bNOTE-\d+\b", query, re.I)}
    if codes:
        exact = [chunk for chunk in chunks if codes.intersection(re.findall(r"\bNOTE-\d+\b", chunk["text"]))]
        exact_ids = {chunk["chunk_id"] for chunk in exact}
        results = [chunk | {"score": None} for chunk in exact] + [
            chunk for chunk in results if chunk["chunk_id"] not in exact_ids
        ]
    return {"index_version": version, "results": results[:limit]}


if __name__ == "__main__":
    version, count = build_index()
    print(f"Knowledge index {version}: {count} chunks")
