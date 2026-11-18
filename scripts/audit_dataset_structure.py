import json
import hashlib
import re
from pathlib import Path
from collections import Counter
from statistics import mean, median

FILES = {
    "train": Path("data/cleaned_splits/train.jsonl"),
    "validation": Path("data/cleaned_splits/validation.jsonl"),
    "test": Path("data/cleaned_splits/test.jsonl"),
}

REQUIRED_FIELDS = {
    "chunk_id", "source_file", "source_category",
    "page_number", "chunk_index", "text", "text_sha256"
}

NAV_PATTERNS = [
    r"\btable of contents\b",
    r"\bcontents\b",
    r"\bindex\b",
    r"\bchapter\s+\d+\b",
    r"\blecture\s+[ivxlcdm]+\b",
]

def percentile(values, p):
    if not values:
        return 0
    values = sorted(values)
    index = round((len(values) - 1) * p / 100)
    return values[index]

report = {
    "split_summary": {},
    "errors": [],
    "duplicate_chunk_ids": [],
    "duplicate_hashes": [],
    "hash_mismatches": [],
    "missing_fields": [],
    "navigation_candidates": [],
}

all_ids = {}
all_hashes = {}
all_records = []
global_counter = Counter()

for split, path in FILES.items():
    if not path.exists():
        report["errors"].append(f"{split}: file not found: {path}")
        continue

    records = []
    lengths = []
    split_counter = Counter()

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            try:
                record = json.loads(line)
            except Exception as exc:
                report["errors"].append({
                    "split": split,
                    "line": line_number,
                    "error": f"Invalid JSON: {exc}"
                })
                continue

            if not isinstance(record, dict):
                report["errors"].append({
                    "split": split,
                    "line": line_number,
                    "error": "Record is not a JSON object"
                })
                continue

            missing = sorted(REQUIRED_FIELDS - record.keys())
            if missing:
                report["missing_fields"].append({
                    "split": split,
                    "line": line_number,
                    "missing": missing
                })

            text = record.get("text", "")
            if not isinstance(text, str):
                report["errors"].append({
                    "split": split,
                    "line": line_number,
                    "error": "text is not a string"
                })
                continue

            text_len = len(text)
            lengths.append(text_len)

            if not text.strip():
                split_counter["empty_text"] += 1

            chunk_id = record.get("chunk_id")
            if chunk_id:
                if chunk_id in all_ids:
                    report["duplicate_chunk_ids"].append({
                        "chunk_id": chunk_id,
                        "first": all_ids[chunk_id],
                        "duplicate": {"split": split, "line": line_number}
                    })
                else:
                    all_ids[chunk_id] = {"split": split, "line": line_number}

            actual_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            stored_hash = record.get("text_sha256")

            if stored_hash and stored_hash != actual_hash:
                report["hash_mismatches"].append({
                    "split": split,
                    "line": line_number,
                    "chunk_id": chunk_id
                })

            if actual_hash in all_hashes:
                report["duplicate_hashes"].append({
                    "hash": actual_hash,
                    "first": all_hashes[actual_hash],
                    "duplicate": {"split": split, "line": line_number},
                    "chunk_id": chunk_id
                })
            else:
                all_hashes[actual_hash] = {
                    "split": split, "line": line_number
                }

            lower = text.lower()
            if any(re.search(pattern, lower) for pattern in NAV_PATTERNS):
                split_counter["navigation_candidates"] += 1
                if len(report["navigation_candidates"]) < 100:
                    report["navigation_candidates"].append({
                        "split": split,
                        "line": line_number,
                        "chunk_id": chunk_id,
                        "source_file": record.get("source_file"),
                        "text_preview": text[:250]
                    })

            split_counter["records"] += 1
            split_counter["characters"] += text_len
            records.append(record)
            all_records.append((split, record))

    report["split_summary"][split] = {
        "file": str(path),
        "records": len(records),
        "characters": sum(lengths),
        "empty_text": split_counter["empty_text"],
        "navigation_candidates": split_counter["navigation_candidates"],
        "min_chars": min(lengths, default=0),
        "max_chars": max(lengths, default=0),
        "mean_chars": round(mean(lengths), 2) if lengths else 0,
        "median_chars": median(lengths) if lengths else 0,
        "p10_chars": percentile(lengths, 10),
        "p90_chars": percentile(lengths, 90),
    }

report["total_valid_records"] = len(all_records)
report["unique_chunk_ids"] = len(all_ids)
report["unique_text_hashes"] = len(all_hashes)

output = Path("results/dataset_audit")
output.mkdir(parents=True, exist_ok=True)
output_file = output / "structural_audit.json"
output_file.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print(json.dumps(report["split_summary"], indent=2))
print("\nTOTAL VALID RECORDS:", report["total_valid_records"])
print("DUPLICATE CHUNK IDs:", len(report["duplicate_chunk_ids"]))
print("DUPLICATE TEXT HASHES:", len(report["duplicate_hashes"]))
print("HASH MISMATCHES:", len(report["hash_mismatches"]))
print("MISSING-FIELD RECORDS:", len(report["missing_fields"]))
print("JSON / TYPE ERRORS:", len(report["errors"]))
print("\nReport saved to:", output_file)