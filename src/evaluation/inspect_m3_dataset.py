import json

path = "data/cleaned_splits/train.jsonl"

with open(path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        item = json.loads(line)
        print(f"Record {i + 1} keys:", list(item.keys()))
        print("Record fields:")
        for key, value in item.items():
            if isinstance(value, str):
                print(f"  {key}: {len(value)} characters")
                print("  Preview:", repr(value[:200]))
            else:
                print(f"  {key}: {type(value).__name__}")
        if i == 1:
            break
