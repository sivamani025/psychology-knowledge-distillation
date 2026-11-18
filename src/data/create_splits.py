
import json
from collections import Counter
from pathlib import Path

INPUT_FILE = Path("data/processed/psychology_chunks.jsonl")
OUTPUT_DIR = Path("data/splits")

# Assign complete books to exactly one split.
SPLIT_BOOKS = {
    "train": {
        "The science of mind and behaviour.pdf",
        "Interpretation-of-Dreams.pdf",
        "psychology.pdf",
        "emotional-intelligence.pdf",
        "the-art-of-reading-minds.pdf",
    },
    "validation": {
        "A-General-Introduction-to-Psychoanalysis.pdf",
        "Surrounded by Psychopaths.pdf",
    },
    "test": {
        "Cognitive-Psychology.pdf",
        "HOW TO ANALYZE PEOPLE.pdf",
        "Mastering Mind Games.pdf",
    },
}


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    # Fail if a book is assigned to more than one split.
    split_names = list(SPLIT_BOOKS)
    for i, name in enumerate(split_names):
        for other in split_names[i + 1:]:
            overlap = SPLIT_BOOKS[name] & SPLIT_BOOKS[other]
            if overlap:
                raise ValueError(
                    f"Books overlap between {name} and {other}: {overlap}"
                )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    categories = {name: Counter() for name in SPLIT_BOOKS}
    assigned_books = set()
    seen_chunk_ids = set()

    # Write to temporary files so partial output isn't mistaken
    # for a completed split.
    temp_paths = {
        name: OUTPUT_DIR / f"{name}.jsonl.tmp"
        for name in SPLIT_BOOKS
    }

    try:
        with INPUT_FILE.open(encoding="utf-8") as source:
            with (
                temp_paths["train"].open("w", encoding="utf-8") as train,
                temp_paths["validation"].open("w", encoding="utf-8") as val,
                temp_paths["test"].open("w", encoding="utf-8") as test,
            ):
                writers = {
                    "train": train,
                    "validation": val,
                    "test": test,
                }

                for line_number, line in enumerate(source, start=1):
                    if not line.strip():
                        continue

                    row = json.loads(line)
                    book = row["source_file"]
                    chunk_id = row["chunk_id"]

                    if chunk_id in seen_chunk_ids:
                        raise ValueError(
                            f"Duplicate chunk ID: {chunk_id}"
                        )
                    seen_chunk_ids.add(chunk_id)

                    matches = [
                        name for name, books in SPLIT_BOOKS.items()
                        if book in books
                    ]

                    if len(matches) != 1:
                        raise ValueError(
                            f"Line {line_number}: book {book!r} "
                            "is not assigned to exactly one split."
                        )

                    split = matches[0]
                    writers[split].write(
                        json.dumps(row, ensure_ascii=False) + "\n"
                    )

                    counts[split] += 1
                    categories[split][row["source_category"]] += 1
                    assigned_books.add(book)

        expected_books = set().union(*SPLIT_BOOKS.values())
        if assigned_books != expected_books:
            raise ValueError(
                f"Missing books: {expected_books - assigned_books}"
            )

        # Publish final files only after the complete pass succeeds.
        for split, temp_path in temp_paths.items():
            temp_path.replace(OUTPUT_DIR / f"{split}.jsonl")

    except Exception:
        for temp_path in temp_paths.values():
            temp_path.unlink(missing_ok=True)
        raise

    print("=== SOURCE-LEVEL SPLIT SUMMARY ===")
    total = sum(counts.values())

    for split in SPLIT_BOOKS:
        share = 100 * counts[split] / max(total, 1)
        print(
            f"\n{split}: {counts[split]} chunks "
            f"({share:.1f}%)"
        )
        print("Category counts:", dict(categories[split]))
        print("Books:")
        for book in sorted(SPLIT_BOOKS[split]):
            print("  -", book)

    print("\nTotal chunks:", total)
    print("Unique chunk IDs:", len(seen_chunk_ids))
    print("Books assigned:", len(assigned_books))
    print("Output directory:", OUTPUT_DIR.resolve())
    print("SPLIT GENERATION PASSED")


if __name__ == "__main__":
    main()
