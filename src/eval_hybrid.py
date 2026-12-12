import json
import os
import re
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = os.path.join("data", "chunks.jsonl")
EVAL_SET_PATH = os.path.join("tests", "eval-set.jsonl")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "arxiv_cs_se"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def rrf_fuse(dense_ids: list[str], bm25_ids: list[str], k: int = 60) -> list[str]:
    scores = {}
    for rank, cid in enumerate(dense_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    for rank, cid in enumerate(bm25_ids, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return [cid for cid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def compute_recall(eval_pairs: list[dict], rankings: list[list[str]]) -> tuple[float, float]:
    hits_5 = 0
    hits_10 = 0
    for pair, ranked_ids in zip(eval_pairs, rankings):
        target = pair["relevant_chunk_id"]
        if target in ranked_ids[:5]:
            hits_5 += 1
        if target in ranked_ids[:10]:
            hits_10 += 1
    total = len(eval_pairs)
    return (hits_5 / total) * 100.0, (hits_10 / total) * 100.0


def main():
    if not os.path.exists(CHUNKS_PATH) or not os.path.exists(EVAL_SET_PATH):
        raise FileNotFoundError("Переконайтеся, що існують data/chunks.jsonl та tests/eval-set.jsonl")

    chunks = load_jsonl(CHUNKS_PATH)
    eval_pairs = load_jsonl(EVAL_SET_PATH)
    chunk_ids = [c["chunk_id"] for c in chunks]

    print(f"Завантажено чанків: {len(chunks)} | Оцінювальних запитів: {len(eval_pairs)}")
    print("Побудова індексу BM25...")
    tokenized_corpus = [tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    print(f"Підключення до ChromaDB ({CHROMA_DIR}) та кодування запитів...")
    model = SentenceTransformer(MODEL_NAME)
    query_vecs = model.encode([p["query"] for p in eval_pairs], normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)
    dense_res = collection.query(query_embeddings=query_vecs, n_results=30)

    bm25_rankings = []
    dense_rankings = []
    hybrid_rankings = []

    for idx, pair in enumerate(eval_pairs):
        q_tokens = tokenize(pair["query"])
        bm25_scores = bm25.get_scores(q_tokens)
        top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:30]
        bm25_top_ids = [chunk_ids[i] for i in top_bm25_indices]

        dense_top_ids = dense_res["ids"][idx]
        fused_ids = rrf_fuse(dense_top_ids, bm25_top_ids, k=60)

        bm25_rankings.append(bm25_top_ids)
        dense_rankings.append(dense_top_ids)
        hybrid_rankings.append(fused_ids)

    r5_bm25, r10_bm25 = compute_recall(eval_pairs, bm25_rankings)
    r5_dense, r10_dense = compute_recall(eval_pairs, dense_rankings)
    r5_hybrid, r10_hybrid = compute_recall(eval_pairs, hybrid_rankings)

    print("\n" + "=" * 72)
    print("ПОРІВНЯННЯ ЯКОСТІ ПОШУКУ (BM25 vs DENSE vs HYBRID RRF):")
    print("=" * 72)
    print(f"{'Метод пошуку (Retriever)':<38} | {'Recall@5':>12} | {'Recall@10':>12}")
    print("-" * 72)
    print(f"{'BM25 (лексичний пошук)':<38} | {r5_bm25:>11.1f}% | {r10_bm25:>11.1f}%")
    print(f"{'Dense (ChromaDB all-MiniLM-L6-v2)':<38} | {r5_dense:>11.1f}% | {r10_dense:>11.1f}%")
    print(f"{'Hybrid (Dense + BM25, RRF k=60)':<38} | {r5_hybrid:>11.1f}% | {r10_hybrid:>11.1f}%")
    print("=" * 72)


if __name__ == "__main__":
    main()
