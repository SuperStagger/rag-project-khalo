import json
import os
import random
import re
import chromadb
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = os.path.join("data", "chunks.jsonl")
EVAL_SET_PATH = os.path.join("tests", "eval-set.jsonl")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_eval_set_from_corpus(chunks: list[dict], size: int = 20) -> list[dict]:
    first_chunks = [c for c in chunks if c["chunk_index"] == 0 and len(c["title"].split()) >= 5]
    random.seed(123)
    selected = random.sample(first_chunks, min(size, len(first_chunks)))

    templates = [
        "What research approaches are proposed for {}?",
        "How can software engineers address {}?",
        "Explain recent methods and findings regarding {}.",
        "What techniques are evaluated in studies about {}?",
        "Summarize approaches related to {} in software engineering.",
    ]

    eval_pairs = []
    for idx, ch in enumerate(selected):
        clean_title = re.sub(r"\s+", " ", ch["title"]).strip().rstrip(".")
        topic_part = clean_title.split(":", 1)[-1].strip() if ":" in clean_title else clean_title
        query = templates[idx % len(templates)].format(topic_part.lower())

        eval_pairs.append({
            "query_id": f"q_{idx + 1:02d}",
            "query": query,
            "relevant_chunk_id": ch["chunk_id"],
            "relevant_doc_id": ch["doc_id"],
            "source_title": clean_title,
        })

    os.makedirs(os.path.dirname(EVAL_SET_PATH), exist_ok=True)
    with open(EVAL_SET_PATH, "w", encoding="utf-8") as f:
        for item in eval_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + chr(10))

    print(f"Збережено оцінювальний набір ({len(eval_pairs)} пар) у {EVAL_SET_PATH}")
    return eval_pairs


def evaluate_config(
    client: chromadb.ClientAPI,
    col_name: str,
    chunks: list[dict],
    embeddings,
    eval_pairs: list[dict],
    query_embeddings,
    space: str,
    hnsw_m: int,
    search_ef: int,
) -> tuple[float, float]:
    collection = client.create_collection(
        name=col_name,
        metadata={
            "hnsw:space": space,
            "hnsw:M": hnsw_m,
            "hnsw:search_ef": search_ef,
        },
    )

    batch_size = 500
    for start in range(0, len(chunks), batch_size):
        end = min(start + batch_size, len(chunks))
        batch = chunks[start:end]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            embeddings=embeddings[start:end].tolist(),
            documents=[c["text"] for c in batch],
        )

    results = collection.query(
        query_embeddings=query_embeddings.tolist(),
        n_results=10,
    )

    hits_at_5 = 0
    hits_at_10 = 0
    for pair, retrieved_ids in zip(eval_pairs, results["ids"]):
        target = pair["relevant_chunk_id"]
        if target in retrieved_ids[:5]:
            hits_at_5 += 1
        if target in retrieved_ids[:10]:
            hits_at_10 += 1

    total = len(eval_pairs)
    recall_5 = (hits_at_5 / total) * 100.0
    recall_10 = (hits_at_10 / total) * 100.0

    client.delete_collection(name=col_name)
    return recall_5, recall_10


def main():
    chunks = load_chunks(CHUNKS_PATH)
    model = SentenceTransformer(MODEL_NAME)

    if os.path.exists(EVAL_SET_PATH):
        with open(EVAL_SET_PATH, "r", encoding="utf-8") as f:
            eval_pairs = [json.loads(line) for line in f if line.strip()]
        print(f"Завантажено існуючий оцінювальний набір із {EVAL_SET_PATH} ({len(eval_pairs)} пар)")
    else:
        eval_pairs = build_eval_set_from_corpus(chunks, size=20)

    print("Кодування чанків корпусу та оцінювальних запитів...")
    chunk_embeddings = model.encode([c["text"] for c in chunks], batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    query_embeddings = model.encode([p["query"] for p in eval_pairs], batch_size=32, show_progress_bar=False, normalize_embeddings=True)

    # Використовуємо EphemeralClient (у пам'яті), щоб уникнути блокування файлів SQLite/HNSW у Windows
    client = chromadb.EphemeralClient()

    configs = [
        ("eval_l2", "L2 (Euclidean), M=8, ef=20", "l2", 8, 20),
        ("eval_cos_base", "Cosine, M=8, ef=20", "cosine", 8, 20),
        ("eval_cos_opt", "Cosine, M=16, ef=100 (оптимізовано)", "cosine", 16, 100),
    ]

    print("\n" + "=" * 76)
    print("РЕЗУЛЬТАТИ ЕКСПЕРИМЕНТІВ З ПАРАМЕТРАМИ ВЕКТОРНОГО ІНДЕКСУ:")
    print("=" * 76)
    print(f"{'Конфігурація індексу':<42} | {'Recall@5':>12} | {'Recall@10':>12}")
    print("-" * 76)
    for col_name, label, space, m_val, ef_val in configs:
        r5, r10 = evaluate_config(client, col_name, chunks, chunk_embeddings, eval_pairs, query_embeddings, space, m_val, ef_val)
        print(f"{label:<42} | {r5:>11.1f}% | {r10:>11.1f}%")
    print("=" * 76)


if __name__ == "__main__":
    main()
