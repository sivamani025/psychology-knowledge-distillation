
import json
from collections import Counter
from pathlib import Path

CORPUS = Path("data/processed/psychology_corpus.jsonl")

def main():
    if not CORPUS.exists():
        raise FileNotFoundError(f"Missing corpus: {CORPUS}")

    total = 0
    empty = 0
    short = 0
    characters = 0
    categories = Counter()
    sources = Counter()
    samples = []

    with CORPUS.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            required = {
                "source_file",
                "source_category",
                "page_number",
                "text",
            }
            missing = required - row.keys()
            if missing:
                raise ValueError(
                    f"Line {line_number} missing fields: {missing}"
                )

            text = row["text"]
            total += 1
            empty += not bool(text.strip())
            short += len(text) < 100
            characters += len(text)
            categories[row["source_category"]] += 1
            sources[row["source_file"]] += 1

            if text.strip() and len(samples) < 3:
                samples.append({
                    "source": row["source_file"],
                    "page": row["page_number"],
                    "preview": text[:350],
                })

    print("=== CORPUS VALIDATION ===")
    print("Records:", total)
    print("Empty pages:", empty)
    print("Pages under 100 characters:", short)
    print("Total extracted characters:", characters)
    print("Average characters per page:",
          round(characters / max(total, 1)))
    print("\nRecords by category:")
    for category, count in sorted(categories.items()):
        print(f"  {category}: {count}")

    print("\nPages per source:")
    for source, count in sorted(sources.items()):
        print(f"  {source}: {count}")

    print("\nSample text previews:")
    for sample in samples:
        print(f"\n{sample['source']} | page {sample['page']}")
        print(sample["preview"])

if __name__ == "__main__":
    main()
