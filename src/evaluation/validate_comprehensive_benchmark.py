
import json
import sys
from pathlib import Path
from collections import Counter

SPEC = Path("data/evaluation_benchmark/benchmark_spec.json")
FILE = Path(sys.argv[1] if len(sys.argv) > 1 else "data/evaluation_benchmark/benchmark.jsonl")

OPTIONS = {"A", "B", "C", "D"}
DIFFICULTIES = {"easy", "medium", "hard"}
TYPES = {"conceptual_knowledge", "scenario_reasoning", "counterfactual_reasoning"}
FIELDS = {
    "item_id", "dimension", "subcategory", "evaluation_type",
    "generalization", "difficulty", "scenario", "question",
    "options", "expected_answer", "explanation", "provenance"
}


def main():
    spec = json.loads(SPEC.read_text(encoding="utf-8-sig"))
    if not FILE.exists():
        raise FileNotFoundError(FILE)

    records = [json.loads(line) for line in FILE.read_text(encoding="utf-8-sig").splitlines()]
    errors, ids = [], []

    for i, r in enumerate(records, 1):
        missing = FIELDS - r.keys()
        if missing:
            errors.append(f"Record {i}: missing {sorted(missing)}")
            continue

        ids.append(r["item_id"])

        if not isinstance(r["item_id"], str) or not r["item_id"].strip():
            errors.append(f"Record {i}: invalid item_id")

        if r["dimension"] not in {d["dimension"] for d in spec["dimensions"]}:
            errors.append(f"Record {i}: invalid dimension")

        if not isinstance(r["generalization"], bool):
            errors.append(f"Record {i}: invalid generalization")

        if r["difficulty"] not in DIFFICULTIES:
            errors.append(f"Record {i}: invalid difficulty")

        if r["evaluation_type"] not in TYPES:
            errors.append(f"Record {i}: invalid evaluation_type")

        if not isinstance(r["scenario"], str) or (
            r["evaluation_type"] in {"scenario_reasoning", "counterfactual_reasoning"}
            and not r["scenario"].strip()
        ):
            errors.append(f"Record {i}: invalid or missing scenario")

        if not isinstance(r["question"], str) or not r["question"].strip():
            errors.append(f"Record {i}: invalid question")

        if not isinstance(r["options"], dict) or set(r["options"]) != OPTIONS or any(
            not isinstance(v, str) or not v.strip() for v in r["options"].values()
        ):
            errors.append(f"Record {i}: invalid options")

        if r["expected_answer"] not in OPTIONS:
            errors.append(f"Record {i}: invalid expected_answer")

        if not isinstance(r["explanation"], str) or not r["explanation"].strip():
            errors.append(f"Record {i}: missing explanation")

        if not isinstance(r["provenance"], dict) or not r["provenance"].get("source_type"):
            errors.append(f"Record {i}: invalid provenance")

    if len(ids) != len(set(ids)):
        errors.append("Duplicate item IDs")

    difficulty = dict(Counter(r["difficulty"] for r in records if r.get("difficulty") in DIFFICULTIES))

    if len(sys.argv) > 1:
        expected = {"easy": 30, "medium": 50, "hard": 20}
    else:
        expected = spec["difficulty_distribution"]
        if len(records) != spec["total_items"]:
            errors.append(f"Expected {spec['total_items']} records, found {len(records)}")

        for d in spec["dimensions"]:
            subset = [r for r in records if r.get("dimension") == d["dimension"]]
            familiar = sum(r.get("generalization") is False for r in subset)
            general = sum(r.get("generalization") is True for r in subset)

            if (len(subset), familiar, general) != (
                d["total"], d["familiar_items"], d["generalization_items"]
            ):
                errors.append(f"{d['dimension']}: allocation mismatch")

    if difficulty != expected:
        errors.append(f"Difficulty mismatch: expected {expected}, found {difficulty}")

    print("Records:", len(records))
    print("Unique IDs:", len(set(ids)))
    print("Difficulty:", difficulty)
    print("Validation:", "FAILED" if errors else "PASSED")

    for error in errors:
        print("-", error)

    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
