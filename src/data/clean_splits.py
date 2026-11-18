import json
from pathlib import Path

SPLIT_DIR = Path("data/splits")
OUT_DIR = Path("data/cleaned_splits")
LOG_DIR = Path("results")

# Exact chunks confirmed as contents/front-matter pages.
# The mixed-content page 28 is deliberately retained.
EXCLUDE_IDS = {
    "Cognitive-Psychology_p1_c1",
    "Interpretation-of-Dreams_p1_c1",
    "emotional-intelligence_p2_c1",
    "HOW TO ANALYZE PEOPLE_p2_c1",
}

OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

removed = []
total_before = 0
total_after = 0

for split_name in ("train", "validation", "test"):
    src = SPLIT_DIR / f"{split_name}.jsonl"
    dst = OUT_DIR / f"{split_name}.jsonl"

    kept = []
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            total_before += 1

            if row["chunk_id"] in EXCLUDE_IDS:
                removed.append({
                    "split": split_name,
                    "chunk_id": row["chunk_id"],
                    "source_file": row["source_file"],
                    "page_number": row["page_number"],
                    "reason": "confirmed_contents_front_matter",
                    "text_preview": row["text"][:200],
                })
            else:
                kept.append(row)

    with dst.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_after += len(kept)
    print(f"{split_name}: {len(kept)} chunks -> {dst}")

log_path = LOG_DIR / "cleaning_log.json"
log_path.write_text(
    json.dumps(removed, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\n=== CLEANING SUMMARY ===")
print("Chunks before:", total_before)
print("Chunks removed:", len(removed))
print("Chunks after:", total_after)
print("Removal log:", log_path.resolve())

# Verify that cleaned split IDs remain unique and source books do not overlap.
split_books = {}
all_ids = set()

for split_name in ("train", "validation", "test"):
    rows = [
        json.loads(line)
        for line in (OUT_DIR / f"{split_name}.jsonl").open("r", encoding="utf-8")
    ]
    ids = [row["chunk_id"] for row in rows]
    assert len(ids) == len(set(ids)), f"Duplicate IDs in {split_name}"
    assert not (all_ids & set(ids)), "Chunk ID overlaps between splits"
    all_ids.update(ids)
    split_books[split_name] = {row["source_file"] for row in rows}

assert not (split_books["train"] & split_books["validation"])
assert not (split_books["train"] & split_books["test"])
assert not (split_books["validation"] & split_books["test"])

print("Split integrity checks: PASSED")
