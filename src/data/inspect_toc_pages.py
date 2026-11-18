import json
from pathlib import Path

path = Path("data/processed/psychology_chunks.jsonl")

for line in path.open("r", encoding="utf-8"):
    row = json.loads(line)
    text = row["text"].strip()
    upper = text.upper()

    obvious_toc = (
        upper.startswith("TABLE OF CONTENTS")
        or upper.startswith("CONTENTS CHAP. PAGE")
        or (
            upper.startswith("CONTENTS ")
            and sum(text.count(c) for c in ".…") >= 10
        )
    )

    if obvious_toc:
        print(
            row["source_file"],
            "| page", row["page_number"],
            "|", row["chunk_id"]
        )
        print(text[:160].replace("\n", " "))
        print()
