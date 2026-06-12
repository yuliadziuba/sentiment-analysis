import os
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
import json
import chromadb
from chromadb.config import Settings
from config import CHROMA_DIR

_client = None
_collection = None
COLLECTION_NAME = "product_reviews"


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def upsert(df):
    """Store reviews with embeddings into ChromaDB."""
    collection = _get_collection()

    ids = [str(row["clothing_id"]) + "_" + str(i) for i, row in df.iterrows()]
    embeddings = df["embedding"].tolist()
    documents = df["text_for_embedding"].tolist()
    metadatas = [
        {
            "clothing_id": int(row["clothing_id"]),
            "rating": int(row["rating"]) if row.get("rating") else 0,
            "sentiment_label": row.get("sentiment_label", "").lower(),
            "sentiment_score": float(row.get("sentiment_score", 0.0)),
            "aspects": json.dumps(row.get("aspects", [])),
            "review_text": str(row.get("review_text", ""))[:500],
            "department_name": str(row.get("department_name", "") or ""),
            "class_name": str(row.get("class_name", "") or ""),
        }
        for _, row in df.iterrows()
    ]

    collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
    return len(ids)


def search(query_embedding: list[float], n_results: int = 5, where: dict = None) -> list[dict]:
    """Return top-N similar reviews. Optionally filter by metadata (e.g. sentiment)."""
    collection = _get_collection()
    kwargs = {"query_embeddings": [query_embedding], "n_results": n_results, "include": ["documents", "metadatas", "distances"]}
    if where:
        kwargs["where"] = where

    results = collection.query(**kwargs)

    hits = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        hits.append({
            "similarity": round(1 - dist, 4),
            "clothing_id": meta.get("clothing_id"),
            "department": meta.get("department_name", ""),
            "category": meta.get("class_name", ""),
            "review_text": meta.get("review_text", doc),
            "rating": meta.get("rating"),
            "sentiment_label": meta.get("sentiment_label"),
            "aspects": json.loads(meta.get("aspects", "[]")),
        })
    return hits


def aggregate_by_sentiment(sentiment: str, top_n: int = 5) -> list[dict]:
    """Return top_n products with the most reviews of the given sentiment."""
    collection = _get_collection()
    results = collection.get(
        where={"sentiment_label": {"$eq": sentiment.lower()}},
        include=["metadatas"],
    )
    item_info: dict[int, dict] = {}
    for meta in results["metadatas"]:
        cid = meta.get("clothing_id")
        if cid is None:
            continue
        if cid not in item_info:
            item_info[cid] = {
                "count": 0,
                "department": meta.get("department_name", ""),
                "category": meta.get("class_name", ""),
            }
        item_info[cid]["count"] += 1
    top = sorted(item_info.items(), key=lambda x: x[1]["count"], reverse=True)[:top_n]
    return [
        {
            "clothing_id": cid,
            "department": info["department"],
            "category": info["category"],
            f"{sentiment.lower()}_review_count": info["count"],
        }
        for cid, info in top
    ]


def count() -> int:
    return _get_collection().count()
