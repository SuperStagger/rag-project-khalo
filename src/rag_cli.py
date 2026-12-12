import argparse
import json
import os
import re
import urllib.error
import urllib.request
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = os.path.join("data", "chunks.jsonl")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "arxiv_cs_se"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def load_chunks(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def hybrid_search(query: str, chunks: list[dict], bm25: BM25Okapi, collection, model: SentenceTransformer, top_k: int = 5) -> list[dict]:
    chunk_map = {c["chunk_id"]: c for c in chunks}
    chunk_ids = [c["chunk_id"] for c in chunks]

    # 1. Dense пошук
    q_vec = model.encode([query], normalize_embeddings=True).tolist()
    dense_res = collection.query(query_embeddings=q_vec, n_results=25)
    dense_ids = dense_res["ids"][0]

    # 2. BM25 пошук
    q_tokens = tokenize(query)
    bm25_scores = bm25.get_scores(q_tokens)
    top_bm25_idx = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:25]
    bm25_ids = [chunk_ids[i] for i in top_bm25_idx]

    # 3. Reciprocal Rank Fusion (RRF, k=60)
    rrf_scores = {}
    for rank, cid in enumerate(dense_ids, start=1):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank)
    for rank, cid in enumerate(bm25_ids, start=1):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank)

    sorted_cids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    results = []
    for cid, score in sorted_cids:
        item = dict(chunk_map[cid])
        item["rrf_score"] = score
        results.append(item)
    return results


def build_prompt(query: str, contexts: list[dict]) -> str:
    context_blocks = []
    for c in contexts:
        context_blocks.append(f"SOURCE [{c['chunk_id']}] (Title: {c['title']}):\n{c['text']}")
    joined_context = "\n\n".join(context_blocks)

    return (
        "You are SE-Scholar Assistant, a scientific research assistant in Software Engineering.\n"
        "STRICT RULES:\n"
        "1. Answer the user question using ONLY the facts provided in the SOURCES below.\n"
        "2. Every factual claim MUST include an inline citation using the exact source ID in square brackets, e.g. [2609.14784v1_chunk_0].\n"
        "3. Do NOT invent facts, numbers, or source IDs outside the provided SOURCES.\n"
        "4. If the provided SOURCES do not contain enough information to answer the question, explicitly state: "
        "\"Insufficient information in the provided corpus to answer this question.\"\n\n"
        f"SOURCES:\n{joined_context}\n\n"
        f"QUESTION: {query}\n\n"
        "ANSWER (with [chunk_id] citations):"
    )


def call_ollama(prompt: str, model_name: str = OLLAMA_MODEL) -> str:
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_ctx": 4096,
        },
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "").strip()
    except urllib.error.URLError as e:
        raise RuntimeError(f"Не вдалося підключитися до Ollama ({OLLAMA_URL}). Переконайтеся, що Ollama запущено: {e}")


def validate_citations(answer: str, valid_ids: set[str]) -> tuple[list[str], list[str]]:
    found = re.findall(r"\[([0-9]{4}\.[0-9]+v[0-9]+_chunk_[0-9]+)\]", answer)
    valid_cited = sorted(set(cid for cid in found if cid in valid_ids))
    invalid_cited = sorted(set(cid for cid in found if cid not in valid_ids))
    return valid_cited, invalid_cited


def main():
    parser = argparse.ArgumentParser(description="SE-Scholar Assistant: наскрізний Hybrid RAG CLI")
    parser.add_argument("query", type=str, help="Запит дослідника")
    parser.add_argument("--top_k", type=int, default=5, help="Кількість чанків контексту (за замовчуванням 5)")
    args = parser.parse_args()

    chunks = load_chunks(CHUNKS_PATH)
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    embed_model = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)

    retrieved = hybrid_search(args.query, chunks, bm25, collection, embed_model, top_k=args.top_k)
    prompt = build_prompt(args.query, retrieved)

    print(f"\nЗапит: \"{args.query}\"")
    print("=" * 80)
    print(f"Генерація відповіді моделлю {OLLAMA_MODEL} (Ollama)...")
    answer = call_ollama(prompt, OLLAMA_MODEL)

    print("\nВІДПОВІДЬ СИСТЕМИ:")
    print("-" * 80)
    print(answer)
    print("-" * 80)

    valid_ids = {c["chunk_id"] for c in retrieved}
    valid_cited, invalid_cited = validate_citations(answer, valid_ids)

    print("\nПЕРЕВІРКА КОНТРАКТУ ЦИТУВАННЯ:")
    print(f"  Валідні цитати у відповіді:   {valid_cited if valid_cited else 'не виявлено'}")
    print(f"  Невалідні / галюциновані ID:  {invalid_cited if invalid_cited else 'відсутні (ОК)'}")

    print("\nЗНАЙДЕНІ ДЖЕРЕЛА (TOP-5 HYBRID RRF):")
    for rank, c in enumerate(retrieved, start=1):
        print(f"  {rank}. [{c['chunk_id']}] (RRF: {c['rrf_score']:.4f}) — {c['title']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
