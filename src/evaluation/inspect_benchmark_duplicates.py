
import json
from pathlib import Path

FILE = Path("data/evaluation_benchmark/benchmark.jsonl")
REPORT = Path("results/evaluations/comprehensive/benchmark_quality_audit.json")

records = {
    r["item_id"]: r
    for r in map(
        json.loads,
        FILE.read_text(encoding="utf-8-sig").splitlines()
    )
}

audit = json.loads(REPORT.read_text(encoding="utf-8"))

for title, groups in [
    ("DUPLICATE QUESTIONS", audit["duplicate_questions"]),
    ("DUPLICATE SCENARIOS", audit["duplicate_scenarios"]),
]:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")

    for group in groups:
        print("\nGroup:", ", ".join(group))

        for item_id in group:
            r = records[item_id]
            print(f"\n[{item_id}] {r['dimension']} | {r['difficulty']}")
            print("Scenario:", r["scenario"])
            print("Question:", r["question"])
            print("Answer:", r["expected_answer"])
