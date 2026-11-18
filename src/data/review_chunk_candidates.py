import json
import re
from collections import defaultdict
from pathlib import Path

path = Path("data/processed/psychology_chunks.jsonl")

# Conservative signals: these are candidates for review, not automatic deletions.
patterns = {
    "explicit_toc": re.compile(r"^\s*(table\s+of\s+)?contents\b", re.I),
    "copyright": re.compile(r"\b(?:copyright\s+©?|all rights reserved)\b", re.I),
    "references_heading": re.compile(r"^\s*(references|bibliography|works cited)\s*$", re.I),
    "index_heading": re.compile(r"^\s*index\s*$", re.I),
    "dotted_leaders": re.compile(r"\.{5,}\s*\d"),
}

by_source = defaultdict(list)

with path.open("r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        text = row["text"].strip()
        reasons = [name for name, pattern in patterns.items()
                   if pattern.search(text)]
        if reasons:
            by_source[row["source_file"]].append({
                "page": row["page_number"],
                "chunk_id": row["chunk_id"],
                "reasons": reasons,
                "preview": text[:180].replace("\n", " "),
            })

print("=== REVIEW CANDIDATES BY BOOK ===")
for source, items in sorted(by_source.items()):
    print(f"\n{source}: {len(items)} candidates")
    for item in items[:12]:
        print(f"  page {item['page']} | {','.join(item['reasons'])}")
        print(f"    {item['preview']}")

out = Path("results") / "chunk_quality_review.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(
    json.dumps(by_source, indent=2, ensure_ascii=False, default=list),
    encoding="utf-8"
)
print(f"\nFull review saved to: {out.resolve()}")
