import json
import re
from collections import Counter
from pathlib import Path

path = Path("data/processed/psychology_chunks.jsonl")

toc_patterns = [
    r"\bCONTENTS\b",
    r"\bTABLE OF CONTENTS\b",
    r"\bINDEX\b",
    r"\bBIBLIOGRAPHY\b",
    r"\bREFERENCES\b",
    r"\bALL RIGHTS RESERVED\b",
    r"\bCOPYRIGHT\b",
]

counts = Counter()
flagged = []

with path.open("r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        text = row["text"]
        upper = text.upper()

        reasons = [
            pattern for pattern in toc_patterns
            if re.search(pattern, upper)
        ]

        if len(text) < 300:
            reasons.append("SHORT_CHUNK")

        if reasons:
            for reason in reasons:
                counts[reason] += 1
            flagged.append((row, reasons))

print("=== CHUNK QUALITY AUDIT ===")
print("Total flagged chunks:", len(flagged))
print("\nFlag reasons (overlap is possible):")
for reason, count in counts.most_common():
    print(f"{reason}: {count}")

print("\n=== FIRST 15 FLAGGED EXAMPLES ===")
for row, reasons in flagged[:15]:
    print("\n" + "-" * 70)
    print("ID:", row["chunk_id"])
    print("Source:", row["source_file"])
    print("Page:", row["page_number"])
    print("Reasons:", ", ".join(reasons))
    print("Text:", row["text"][:500].replace("\n", " "))

