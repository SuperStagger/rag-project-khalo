import argparse
import os
import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "arxiv_cs_se"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def search(query: str, top_k: int = 5):
    if not os.path.exists(CHROMA_DIR):
        raise FileNotFoundError(f"Індекс {CHROMA_DIR} не знайдено. Спочатку запустіть python src/build_index.py")

    model = SentenceTransformer(MODEL_NAME)
    query_vec = model.encode([query], normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)

    results = collection.query(
        query_embeddings=query_vec,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    print(f"\nЗапит: \"{query}\" (Top-{top_k})")
    print("-" * 80)
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    for rank, (cid, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
        # Для косинусної відстані у Chroma: similarity = 1 - distance
        similarity = 1.0 - float(dist)
        preview = doc[:180] + ("..." if len(doc) > 180 else "")
        print(f"{rank}. [{cid}] | Similarity: {similarity:.4f} | Distance: {dist:.4f}")
        print(f"   Назва: {meta.get('title', 'N/A')}")
        print(f"   Текст: {preview}\n")


def main():
    parser = argparse.ArgumentParser(description="CLI для векторного пошуку у корпусі arXiv cs.SE")
    parser.add_argument("query", type=str, help="Пошуковий запит природною мовою")
    parser.add_argument("--top_k", type=int, default=5, help="Кількість результатів (за замовчуванням 5)")
    args = parser.parse_args()
    search(args.query, args.top_k)


if __name__ == "__main__":
    main()
