
import json
import re
import hashlib
from pathlib import Path

INPUT_FILE = Path("data/processed/psychology_corpus.jsonl")
OUTPUT_FILE = Path("data/processed/psychology_chunks.jsonl")

# Character-based chunking is a preprocessing approximation.
# Token-aware limits will be applied before model training.
CHUNK_CHARS = 3000
OVERLAP_CHARS = 300
MIN_PAGE_CHARS = 100


def normalize(text):
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_text(text):
    """Split text near sentence or word boundaries."""
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_CHARS, len(text))

        if end < len(text):
            # Prefer a nearby sentence boundary.
            boundary = text.rfind(". ", start + CHUNK_CHARS // 2, end)
            if boundary != -1:
                end = boundary + 1
            else:
                boundary = text.rfind(" ", start + CHUNK_CHARS // 2, end)
                if boundary != -1:
                    end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - OVERLAP_CHARS, start + 1)

    return chunks


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    total_pages = 0
    skipped_pages = 0
    total_chunks = 0
    seen_hashes = set()

    with INPUT_FILE.open(encoding="utf-8") as source, \
         OUTPUT_FILE.open("w", encoding="utf-8") as target:

        for line in source:
            if not line.strip():
                continue

            row = json.loads(line)
            total_pages += 1
            text = normalize(row.get("text", ""))

            if len(text) < MIN_PAGE_CHARS:
                skipped_pages += 1
                continue

            for index, chunk in enumerate(split_text(text), start=1):
                digest = hashlib.sha256(
                    chunk.casefold().encode("utf-8")
                ).hexdigest()

                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)

                record = {
                    "chunk_id": (
                        f"{Path(row['source_file']).stem}"
                        f"_p{row['page_number']}_c{index}"
                    ),
                    "source_file": row["source_file"],
                    "source_category": row["source_category"],
                    "page_number": row["page_number"],
                    "chunk_index": index,
                    "text": chunk,
                    "text_sha256": digest,
                }

                target.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                total_chunks += 1

    print("=== CHUNKING SUMMARY ===")
    print("Pages read:", total_pages)
    print("Short/empty pages skipped:", skipped_pages)
    print("Unique chunks written:", total_chunks)
    print("Output:", OUTPUT_FILE.resolve())


if __name__ == "__main__":
    main()
