import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from bs4 import BeautifulSoup

# Конфігурація пайплайну збору та підготовки даних (Лабораторна робота № 2)
CATEGORY = "cs.SE"
TARGET_DOCS = 2500
BATCH_SIZE = 500
MIN_CHAR_LEN = 100
CHUNK_SIZE_WORDS = 200
CHUNK_OVERLAP_WORDS = 30

DATA_DIR = "data"
REPORTS_DIR = os.path.join("reports", "lab-2")
OUTPUT_JSONL = os.path.join(DATA_DIR, "chunks.jsonl")
DATA_CARD_PATH = os.path.join(REPORTS_DIR, "data-card.md")

STOPWORDS = {
    "the", "and", "of", "to", "in", "a", "for", "is", "on", "that", "with",
    "as", "are", "this", "by", "be", "we", "an", "from", "or", "at", "can",
    "which", "have", "it", "not", "their", "our", "these", "such", "also",
    "into", "more", "used", "using", "based", "however", "between", "both",
    "has", "its", "they", "them", "been", "was", "were", "will", "would",
    "could", "may", "might", "should", "about", "over", "than", "other",
    "each", "all", "any", "most", "some", "many", "new", "different", "through",
    "while", "where", "when", "how", "what", "who", "whom", "whose", "why"
}


def fetch_arxiv_documents(category: str, target_count: int, batch_size: int = 500) -> list[dict]:
    """Завантажує метадані та анотації з офіційного arXiv API."""
    base_url = "http://export.arxiv.org/api/query"
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    documents = []
    start = 0

    print(f"Початок завантаження до {target_count} документів з arXiv (категорія: {category})...")

    while len(documents) < target_count:
        current_batch = min(batch_size, target_count - len(documents))
        params = {
            "search_query": f"cat:{category}",
            "start": start,
            "max_results": current_batch,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        url = f"{base_url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "SE-Scholar-RAG-StudentProject/1.0"})

        with urllib.request.urlopen(req, timeout=30) as response:
            xml_data = response.read().decode("utf-8", errors="replace")

        root = ET.fromstring(xml_data)
        entries = root.findall("atom:entry", ns)
        if not entries:
            print("Більше записів не знайдено.")
            break

        for entry in entries:
            raw_id = entry.findtext("atom:id", default="", namespaces=ns).strip()
            arxiv_id = raw_id.split("/abs/")[-1] if "/abs/" in raw_id else raw_id
            title = entry.findtext("atom:title", default="", namespaces=ns)
            summary = entry.findtext("atom:summary", default="", namespaces=ns)
            published = entry.findtext("atom:published", default="", namespaces=ns)
            authors = [
                a.findtext("atom:name", default="", namespaces=ns).strip()
                for a in entry.findall("atom:author", ns)
            ]

            documents.append({
                "doc_id": arxiv_id,
                "title": title,
                "abstract": summary,
                "published": published,
                "authors": authors,
                "category": category,
            })

        start += len(entries)
        print(f"Завантажено: {len(documents)} / {target_count}")
        if len(documents) < target_count:
            time.sleep(3)

    return documents


def clean_text(raw_text: str) -> str:
    """Нормалізація UTF-8, видалення HTML-тегів та зайвих пробілів."""
    text = raw_text.encode("utf-8", errors="ignore").decode("utf-8")
    soup = BeautifulSoup(text, "html.parser")
    text = soup.get_text(separator=" ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def chunk_words(text: str, chunk_size: int = 200, overlap: int = 30) -> list[str]:
    """Розбиття тексту на чанки фіксованого розміру (за словами) з перекриттям."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks = []
    step = chunk_size - overlap
    for start_idx in range(0, len(words), step):
        end_idx = start_idx + chunk_size
        chunk_slice = words[start_idx:end_idx]
        chunks.append(" ".join(chunk_slice))
        if end_idx >= len(words):
            break
    return chunks


def generate_data_card(
    raw_count: int,
    cleaned_docs: list[dict],
    chunks: list[dict],
    top_words: list[tuple[str, int]],
    output_path: str,
) -> None:
    """Генерує картку даних reports/lab-2/data-card.md згідно із завданням ЛР № 2."""
    total_chunks = len(chunks)
    avg_words = sum(c["word_count"] for c in chunks) / total_chunks if total_chunks else 0
    avg_chars = sum(c["char_count"] for c in chunks) / total_chunks if total_chunks else 0

    nl = chr(10)
    top_words_table = nl.join(
        f"| {idx} | `{word}` | {freq} |"
        for idx, (word, freq) in enumerate(top_words, start=1)
    )

    content = f"""# Data Card: arXiv Software Engineering (`cs.SE`) Subset

## 1. Загальні відомості та ліцензія
- **Назва набору даних:** arXiv Metadata & Abstracts Subset (`cs.SE`)
- **Джерело отримання:** Офіційний API репозиторію наукових препринтів arXiv.org (`http://export.arxiv.org/api/query`, пошуковий запит `cat:cs.SE`)
- **Ліцензія:** CC0 1.0 Universal (Public Domain Dedication) — метадані та анотації публікацій arXiv відкриті для вільного завантаження, обробки та повторного використання.
- **Призначення у проєкті:** База знань для локальної RAG-системи *SE-Scholar Assistant* (пошук та узагальнення методів і результатів досліджень з інженерії програмного забезпечення).

## 2. Статистика корпусу до та після очищення
- **Кількість завантажених документів (до очищення):** {raw_count}
- **Кількість документів після очищення та фільтрації (`>= {MIN_CHAR_LEN}` символів):** {len(cleaned_docs)}
- **Відфільтровано документів:** {raw_count - len(cleaned_docs)}
- **Загальна кількість сформованих чанків:** {total_chunks}
- **Параметри чанкінгу:** фіксований розмір {CHUNK_SIZE_WORDS} слів, перекриття {CHUNK_OVERLAP_WORDS} слів (15%)
- **Середній розмір чанка:** {avg_words:.1f} слів ({avg_chars:.1f} символів)

## 3. Топ-20 найчастотніших слів корпусу (без стоп-слів)

| № | Слово | Частота |
|---|---|---|
{top_words_table}

## 4. Відомі обмеження та особливості корпусу
1. **Неповнота тексту статей:** корпус містить лише заголовки та анотації (abstracts) публікацій без повного тексту розділів (методології, таблиць експериментів, висновків), що обмежує глибину відповіді на вузькі технічні деталі.
2. **Мовне обмеження:** усі документи в корпусі викладені англійською мовою, тому запити українською потребують мультимовної моделі ембедингів або попереднього перекладу/англомовних термінів.
3. **Математична та LaTeX-нотація:** у текстах анотацій трапляються формули та спецсимволи у форматі LaTeX (наприклад, `$O(n^2)$`, `\\alpha`), які не інтерпретуються як графічні формули.
4. **Часовий зріз:** вибірка охоплює останні {raw_count} препринтів категорії `cs.SE` на момент завантаження та не включає старіших фундаментальних праць або публікацій, що не розміщувалися на arXiv.
"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Data card збережено у {output_path}")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # 1. Завантаження сирих даних
    raw_docs = fetch_arxiv_documents(CATEGORY, TARGET_DOCS, BATCH_SIZE)
    raw_count = len(raw_docs)

    # 2. Очищення та фільтрація
    cleaned_docs = []
    for doc in raw_docs:
        clean_title = clean_text(doc["title"])
        clean_abstract = clean_text(doc["abstract"])
        full_text = f"{clean_title}. {clean_abstract}".strip()

        if len(full_text) < MIN_CHAR_LEN:
            continue

        cleaned_docs.append({
            "doc_id": doc["doc_id"],
            "title": clean_title,
            "text": full_text,
            "published": doc["published"],
            "authors": doc["authors"],
            "category": doc["category"],
        })

    print(f"Документів до очищення: {raw_count}, після очищення: {len(cleaned_docs)}")

    # 3. Ручна перевірка 10 випадкових документів (вивід у консоль для звіту)
    random.seed(42)
    sample_docs = random.sample(cleaned_docs, min(10, len(cleaned_docs)))
    print()
    print("=" * 80)
    print("ВИБІРКА 10 ВИПАДКОВИХ ДОКУМЕНТІВ ПІСЛЯ ОЧИЩЕННЯ (ДЛЯ ЗВІТУ):")
    print("=" * 80)
    for idx, d in enumerate(sample_docs, start=1):
        preview = d["text"][:220] + ("..." if len(d["text"]) > 220 else "")
        print(f"{idx}. [{d['doc_id']}] (довжина: {len(d['text'])} симв.) -> {preview}")
    print("=" * 80)
    print()

    # 4. Чанкінг та формування JSONL
    all_chunks = []
    word_counter = Counter()

    for doc in cleaned_docs:
        tokens_for_stats = re.findall(r"[a-z]{3,}", doc["text"].lower())
        word_counter.update(w for w in tokens_for_stats if w not in STOPWORDS)

        doc_chunks = chunk_words(doc["text"], CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS)
        for chunk_idx, chunk_text in enumerate(doc_chunks):
            chunk_id = f"{doc['doc_id']}_chunk_{chunk_idx}"
            all_chunks.append({
                "chunk_id": chunk_id,
                "doc_id": doc["doc_id"],
                "chunk_index": chunk_idx,
                "title": doc["title"],
                "published": doc["published"],
                "category": doc["category"],
                "text": chunk_text,
                "word_count": len(chunk_text.split()),
                "char_count": len(chunk_text),
            })

    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for record in all_chunks:
            f.write(json.dumps(record, ensure_ascii=False) + chr(10))

    print(f"Збережено {len(all_chunks)} чанків у {OUTPUT_JSONL}")

    # 5. Генерація Data Card
    top_20_words = word_counter.most_common(20)
    generate_data_card(raw_count, cleaned_docs, all_chunks, top_20_words, DATA_CARD_PATH)


if __name__ == "__main__":
    main()
