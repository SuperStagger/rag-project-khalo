import json
import os
import shutil
import chromadb
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = os.path.join("data", "chunks.jsonl")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "arxiv_cs_se"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_dir_size_mb(path: str) -> float:
    total_bytes = 0
    for dirpath, _, filenames in os.walk(path):
        for fname in filenames:
            fp = os.path.join(dirpath, fname)
            if os.path.isfile(fp):
                total_bytes += os.path.getsize(fp)
    return total_bytes / (1024 * 1024)


def load_chunks(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_collection(
    chunks: list[dict],
    model: SentenceTransformer,
    embeddings,
    client: chromadb.PersistentClient,
    collection_name: str,
    space: str = "cosine",
    hnsw_m: int = 16,
    search_ef: int = 100,
):
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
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
            metadatas=[
                {
                    "doc_id": c["doc_id"],
                    "chunk_index": int(c["chunk_index"]),
                    "title": c["title"],
                    "published": c["published"],
                    "category": c["category"],
                }
                for c in batch
            ],
        )
    return collection


def main():
    if not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError(f"Файл {CHUNKS_PATH} не знайдено. Спочатку виконайте src/ingest.py.")

    chunks = load_chunks(CHUNKS_PATH)
    print(f"Завантажено чанків із JSONL: {len(chunks)}")

    print(f"Завантаження моделі ембедингів: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    texts = [c["text"] for c in chunks]
    print("Кодування чанків у векторні представлення...")
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = build_collection(
        chunks=chunks,
        model=model,
        embeddings=embeddings,
        client=client,
        collection_name=COLLECTION_NAME,
        space="cosine",
        hnsw_m=16,
        search_ef=100,
    )

    disk_size_mb = get_dir_size_mb(CHROMA_DIR)
    print("\n" + "=" * 70)
    print("СТАТИСТИКА ПОБУДОВАНОГО ВЕКТОРНОГО ІНДЕКСУ (ДЛЯ ЗВІТУ ЛР № 3):")
    print("=" * 70)
    print(f"Модель ембедингів:       {MODEL_NAME}")
    print(f"Векторне сховище:        ChromaDB (PersistentClient, {CHROMA_DIR}/)")
    print(f"Назва колекції:          {COLLECTION_NAME}")
    print(f"Кількість векторів:      {collection.count()}")
    print(f"Розмірність векторів:    {embeddings.shape[1]}")
    print(f"Метрика / HNSW:          cosine, M=16, search_ef=100")
    print(f"Розмір індексу на диску: {disk_size_mb:.2f} МБ")
    print("=" * 70)


if __name__ == "__main__":
    main()
