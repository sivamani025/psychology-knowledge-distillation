
import json
from collections import Counter, defaultdict
from pathlib import Path

CORPUS = Path("data/processed/psychology_chunks.jsonl")

def main():
    books = defaultdict(Counter)

    with CORPUS.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            row = json.loads(line)
            book = row["source_file"]
            books[book]["chunks"] += 1
            books[book]["characters"] += len(row["text"])
            books[book]["category"] = row["source_category"]

    print("=== SOURCE BOOK REPORT ===")
    print("Books:", len(books))
    print("Total chunks:", sum(b["chunks"] for b in books.values()))

    for name, stats in sorted(
        books.items(),
        key=lambda item: item[1]["chunks"],
        reverse=True,
    ):
        print(
            f"{name} | category={stats['category']} "
            f"| chunks={stats['chunks']} "
            f"| characters={stats['characters']}"
        )

if __name__ == "__main__":
    main()
