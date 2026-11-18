#!/usr/bin/env python3
"""
Read-only audit for the Psychology Knowledge Distillation 700-item benchmark.

Does not edit benchmark inputs. Writes:
  benchmark_audit.json
  benchmark_item_audit.csv
  duplicate_questions.csv
  duplicate_scenarios.csv
  similar_pairs.csv
  component_comparison.csv (when --components-dir is supplied)
"""
import argparse
import csv
import hashlib
import itertools
import json
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

OPTIONS = {"A", "B", "C", "D"}
DIFFICULTIES = {"easy", "medium", "hard"}
REQUIRED = {
    "item_id", "dimension", "subcategory", "evaluation_type", "generalization",
    "difficulty", "scenario", "question", "options", "expected_answer",
    "explanation", "provenance"
}

def read_jsonl(path):
    records = []
    parse_errors = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except Exception as exc:
                parse_errors.append({"line": line_no, "error": str(exc)})
    return records, parse_errors

def norm(value):
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    value = re.sub(r"[^\w\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()

def text_hash(value):
    return hashlib.sha256(norm(value).encode("utf-8")).hexdigest()

def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, help="Path to canonical benchmark.jsonl")
    ap.add_argument("--spec", default="", help="Optional benchmark_spec.json")
    ap.add_argument("--components-dir", default="", help="Optional folder containing component batch JSONL files")
    ap.add_argument("--out", default="results/evaluations/comprehensive/audit_readonly",
                    help="Output directory; created separately from input files")
    ap.add_argument("--similarity-threshold", type=float, default=0.82)
    args = ap.parse_args()

    benchmark = Path(args.benchmark)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records, parse_errors = read_jsonl(benchmark)

    item_rows, errors = [], []
    ids = []
    exact_q, exact_s = defaultdict(list), defaultdict(list)
    q_hashes, s_hashes = defaultdict(list), defaultdict(list)
    dims, diffs, answer_counts, eval_types, gen_counts = Counter(), Counter(), Counter(), Counter(), Counter()
    suspicious_encoding = []
    empty_scenario = []
    duplicate_options = []
    invalid_answers = []
    missing_fields = []
    item_by_id = {}

    for idx, r in enumerate(records, 1):
        if not isinstance(r, dict):
            errors.append({"record": idx, "item_id": "", "issue": "record_not_object"})
            continue
        item_id = str(r.get("item_id", "")).strip()
        ids.append(item_id)
        if item_id:
            item_by_id[item_id] = r
        missing = sorted(REQUIRED - set(r))
        if missing:
            missing_fields.append({"record": idx, "item_id": item_id, "missing_fields": ";".join(missing)})
        dim = r.get("dimension", "")
        diff = r.get("difficulty", "")
        ans = r.get("expected_answer", "")
        etype = r.get("evaluation_type", "")
        dims[str(dim)] += 1
        diffs[str(diff)] += 1
        answer_counts[str(ans)] += 1
        eval_types[str(etype)] += 1
        gen_counts[str(r.get("generalization", ""))] += 1

        scenario = r.get("scenario", "")
        question = r.get("question", "")
        if not isinstance(scenario, str) or not scenario.strip():
            empty_scenario.append({"item_id": item_id, "evaluation_type": etype, "dimension": dim})
        if isinstance(question, str) and question.strip():
            exact_q[norm(question)].append(item_id)
            q_hashes[text_hash(question)].append(item_id)
        if isinstance(scenario, str) and scenario.strip():
            exact_s[norm(scenario)].append(item_id)
            s_hashes[text_hash(scenario)].append(item_id)

        options = r.get("options")
        option_issue = ""
        if not isinstance(options, dict) or set(options) != OPTIONS or any(
            not isinstance(v, str) or not v.strip() for v in options.values()
        ):
            option_issue = "options_must_be_A_B_C_D_nonempty"
        else:
            normalized_options = [norm(options[k]) for k in sorted(OPTIONS)]
            if len(set(normalized_options)) != 4:
                duplicate_options.append(item_id)
                option_issue = "duplicate_option_text"
        if ans not in OPTIONS:
            invalid_answers.append(item_id)
        if not item_id:
            errors.append({"record": idx, "item_id": "", "issue": "missing_item_id"})
        if dim == "" or diff not in DIFFICULTIES or etype == "":
            errors.append({"record": idx, "item_id": item_id, "issue": "missing_or_invalid_dimension_difficulty_or_type"})
        if not isinstance(r.get("question"), str) or not question.strip():
            errors.append({"record": idx, "item_id": item_id, "issue": "missing_question"})
        if not isinstance(r.get("explanation"), str) or not r.get("explanation", "").strip():
            errors.append({"record": idx, "item_id": item_id, "issue": "missing_explanation"})
        if option_issue:
            errors.append({"record": idx, "item_id": item_id, "issue": option_issue})

        combined = " ".join(str(r.get(k, "")) for k in ("scenario", "question", "explanation"))
        if re.search(r"(Ã.|Â.|â€|ï¿½)", combined):
            suspicious_encoding.append(item_id)

        item_rows.append({
            "item_id": item_id, "dimension": dim, "subcategory": r.get("subcategory", ""),
            "evaluation_type": etype, "generalization": r.get("generalization", ""),
            "difficulty": diff, "scenario_present": bool(isinstance(scenario, str) and scenario.strip()),
            "question_present": bool(isinstance(question, str) and question.strip()),
            "options_valid": not bool(option_issue), "expected_answer_valid": ans in OPTIONS,
            "explanation_present": bool(str(r.get("explanation", "")).strip()),
            "provenance_present": bool(r.get("provenance")),
            "encoding_suspect": item_id in suspicious_encoding
        })

    duplicate_ids = [k for k, n in Counter(ids).items() if k and n > 1]
    duplicate_question_groups = [
        {"normalized_question": k, "item_ids": ";".join(v), "count": len(v)}
        for k, v in exact_q.items() if len(v) > 1
    ]
    duplicate_scenario_groups = [
        {"normalized_scenario": k, "item_ids": ";".join(v), "count": len(v)}
        for k, v in exact_s.items() if len(v) > 1
    ]

    similar_pairs = []
    # Compare only non-empty question/scenario strings. Similarity is a review flag, not proof of duplication.
    for field in ("question", "scenario"):
        entries = [(str(r.get("item_id", "")), str(r.get(field, "")).strip())
                   for r in records if str(r.get(field, "")).strip()]
        for (id1, a), (id2, b) in itertools.combinations(entries, 2):
            na, nb = norm(a), norm(b)
            if na == nb:
                continue
            score = SequenceMatcher(None, na, nb).ratio()
            if score >= args.similarity_threshold:
                similar_pairs.append({
                    "field": field, "item_1": id1, "item_2": id2,
                    "similarity": round(score, 4), "review_status": "manual_review_required"
                })

    component_rows = []
    if args.components_dir:
        cdir = Path(args.components_dir)
        for path in sorted(cdir.glob("*.jsonl")):
            comp, comp_parse = read_jsonl(path)
            for row in comp:
                cid = str(row.get("item_id", ""))
                canonical = item_by_id.get(cid)
                if canonical is None:
                    status = "component_id_not_in_canonical"
                else:
                    fields = ("dimension", "question", "scenario", "expected_answer", "options")
                    changed = [f for f in fields if canonical.get(f) != row.get(f)]
                    status = "match" if not changed else "content_mismatch:" + ";".join(changed)
                component_rows.append({
                    "component_file": path.name, "item_id": cid, "comparison": status,
                    "component_parse_errors": len(comp_parse)
                })

    spec_summary = {}
    if args.spec:
        spec_path = Path(args.spec)
        spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
        spec_summary = {
            "expected_total": spec.get("total_items"),
            "actual_total": len(records),
            "total_matches_spec": len(records) == spec.get("total_items"),
            "expected_difficulty": spec.get("difficulty_distribution", {}),
            "actual_difficulty": dict(diffs),
            "expected_dimensions": spec.get("dimensions", [])
        }

    report = {
        "benchmark_file": str(benchmark),
        "record_count": len(records),
        "jsonl_parse_errors": parse_errors,
        "unique_nonempty_item_ids": len(set(x for x in ids if x)),
        "duplicate_item_ids": duplicate_ids,
        "dimension_counts": dict(dims),
        "difficulty_counts": dict(diffs),
        "answer_key_counts": dict(answer_counts),
        "evaluation_type_counts": dict(eval_types),
        "generalization_counts": dict(gen_counts),
        "missing_required_field_records": len(missing_fields),
        "empty_scenario_records": len(empty_scenario),
        "invalid_answer_key_item_ids": invalid_answers,
        "duplicate_option_item_ids": duplicate_options,
        "exact_duplicate_question_groups": len(duplicate_question_groups),
        "exact_duplicate_scenario_groups": len(duplicate_scenario_groups),
        "similarity_threshold": args.similarity_threshold,
        "similar_pairs_count": len(similar_pairs),
        "suspected_encoding_item_ids": sorted(set(suspicious_encoding)),
        "spec_check": spec_summary,
        "component_comparison_rows": len(component_rows),
        "notes": [
            "Similarity flags require human review and do not establish invalid duplication.",
            "An empty scenario is reported descriptively; whether it is valid depends on evaluation_type and benchmark policy.",
            "This script does not modify input benchmark files or answer keys."
        ]
    }

    (out / "benchmark_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(out / "benchmark_item_audit.csv", item_rows, list(item_rows[0].keys()) if item_rows else [])
    write_csv(out / "duplicate_questions.csv", duplicate_question_groups, ["normalized_question", "item_ids", "count"])
    write_csv(out / "duplicate_scenarios.csv", duplicate_scenario_groups, ["normalized_scenario", "item_ids", "count"])
    write_csv(out / "similar_pairs.csv", similar_pairs, ["field", "item_1", "item_2", "similarity", "review_status"])
    write_csv(out / "missing_fields.csv", missing_fields, ["record", "item_id", "missing_fields"])
    write_csv(out / "empty_scenarios.csv", empty_scenario, ["item_id", "evaluation_type", "dimension"])
    write_csv(out / "component_comparison.csv", component_rows, ["component_file", "item_id", "comparison", "component_parse_errors"])
    write_csv(out / "validation_errors.csv", errors, ["record", "item_id", "issue"])

    print(json.dumps({
        "records": len(records),
        "parse_errors": len(parse_errors),
        "duplicate_ids": len(duplicate_ids),
        "exact_duplicate_question_groups": len(duplicate_question_groups),
        "exact_duplicate_scenario_groups": len(duplicate_scenario_groups),
        "similar_pairs": len(similar_pairs),
        "empty_scenarios": len(empty_scenario),
        "suspected_encoding_items": len(set(suspicious_encoding)),
        "validation_errors": len(errors),
        "output_directory": str(out.resolve())
    }, indent=2))

if __name__ == "__main__":
    main()
