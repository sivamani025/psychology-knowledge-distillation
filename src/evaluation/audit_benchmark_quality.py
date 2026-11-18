
import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

FILE = Path("data/evaluation_benchmark/benchmark.jsonl")
OUTPUT = Path("results/evaluations/comprehensive/benchmark_quality_audit.json")
THRESHOLD = 0.82


def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.casefold())).strip()


def similarity(a, b):
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def main():
    records = [
        json.loads(line)
        for line in FILE.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    report = {
        "total_records": len(records),
        "dimensions": dict(Counter(r["dimension"] for r in records)),
        "difficulty": dict(Counter(r["difficulty"] for r in records)),
        "answer_distribution": dict(Counter(r["expected_answer"] for r in records)),
        "duplicate_questions": [],
        "duplicate_scenarios": [],
        "similar_questions": [],
        "similar_scenarios": [],
        "duplicate_options": [],
        "subcategory_counts": {},
    }

    questions = defaultdict(list)
    scenarios = defaultdict(list)
    subcategories = Counter()

    for r in records:
        item_id = r["item_id"]
        questions[normalize(r["question"])].append(item_id)

        if r["scenario"].strip():
            scenarios[normalize(r["scenario"])].append(item_id)

        subcategories[f'{r["dimension"]}/{r["subcategory"]}'] += 1

        options = [normalize(v) for v in r["options"].values()]
        if len(options) != len(set(options)):
            report["duplicate_options"].append(item_id)

    report["duplicate_questions"] = [
        ids for ids in questions.values() if len(ids) > 1
    ]
    report["duplicate_scenarios"] = [
        ids for ids in scenarios.values() if len(ids) > 1
    ]
    report["subcategory_counts"] = dict(subcategories)

    for field, target in [
        ("question", "similar_questions"),
        ("scenario", "similar_scenarios"),
    ]:
        pairs = []

        for i, a in enumerate(records):
            text_a = a[field].strip()

            if not text_a:
                continue

            for b in records[i + 1:]:
                text_b = b[field].strip()

                if not text_b:
                    continue

                score = similarity(text_a, text_b)

                if THRESHOLD <= score < 1:
                    pairs.append({
                        "item_1": a["item_id"],
                        "item_2": b["item_id"],
                        "similarity": round(score, 3),
                    })

        report[target] = sorted(
            pairs, key=lambda x: x["similarity"], reverse=True
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Records:", len(records))
    print("Duplicate questions:", len(report["duplicate_questions"]))
    print("Duplicate scenarios:", len(report["duplicate_scenarios"]))
    print("Similar question pairs:", len(report["similar_questions"]))
    print("Similar scenario pairs:", len(report["similar_scenarios"]))
    print("Duplicate option sets:", len(report["duplicate_options"]))
    print("Report:", OUTPUT)


if __name__ == "__main__":
    main()
