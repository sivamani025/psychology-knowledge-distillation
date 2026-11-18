import argparse
import csv
import gc
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE = "Qwen/Qwen3-1.7B"
TEACHER = "Qwen/Qwen3-8B"

MODELS = {
    "m0_base": {"base": BASE, "adapter": None},
    "m1_teacher_sft": {"base": TEACHER, "adapter": "models/m1_teacher_sft"},
    "m2_student_sft": {"base": BASE, "adapter": "models/m2_student_sft"},
    "m2_student_sft_seed43": {"base": BASE, "adapter": "models/m2_student_sft_seed43"},
    "m2_student_sft_seed44": {"base": BASE, "adapter": "models/m2_student_sft_seed44"},
    "m3_student_kd": {"base": BASE, "adapter": "models/m3_student_kd"},
    "m3_student_kd_seed43": {"base": BASE, "adapter": "models/m3_student_kd_seed43"},
    "m3_student_kd_seed44": {"base": BASE, "adapter": "models/m3_student_kd_seed44"},
}

SYSTEM_PROMPT = (
    "You are completing a psychology and social-cognitive reasoning assessment. "
    "Read the scenario and question carefully. Select the single best answer. "
    "Return only the option letter A, B, C, or D. Do not provide an explanation."
)

def extract_answer(text):
    if not text:
        return None
    # Strictly accept a leading standalone option letter; no guessing from later prose.
    match = re.match(r"^\s*[\(\[]?([ABCD])[\)\].:\s]*$", text.strip(), re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = re.match(r"^\s*([ABCD])\b", text.strip(), re.IGNORECASE)
    return match.group(1).upper() if match else None

def load_benchmark(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            row["_line"] = line_no
            rows.append(row)
    return rows

def make_messages(row):
    scenario = str(row.get("scenario") or "").strip()
    question = str(row.get("question") or "").strip()
    options = row.get("options") or {}
    parts = []
    if scenario:
        parts.append("Scenario:\n" + scenario)
    parts.append("Question:\n" + question)
    parts.append("Options:")
    for key in ("A", "B", "C", "D"):
        parts.append(f"{key}. {options.get(key, '')}")
    user_text = "\n\n".join(parts)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]

def macro_f1(rows):
    labels = ["A", "B", "C", "D"]
    scores = []
    for label in labels:
        tp = sum(r["prediction"] == label and r["expected_answer"] == label for r in rows)
        fp = sum(r["prediction"] == label and r["expected_answer"] != label for r in rows)
        fn = sum(r["prediction"] != label and r["expected_answer"] == label for r in rows)
        denom = 2 * tp + fp + fn
        scores.append((2 * tp / denom) if denom else 0.0)
    return sum(scores) / len(scores)

def summarize(rows):
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    valid = sum(r["valid_response"] for r in rows)
    result = {
        "items": n,
        "accuracy": correct / n if n else 0.0,
        "macro_f1": macro_f1(rows) if n else 0.0,
        "invalid_response_rate": (n - valid) / n if n else 0.0,
        "valid_responses": valid,
        "correct": correct,
    }
    for field in ("dimension", "difficulty", "generalization"):
        groups = defaultdict(list)
        for row in rows:
            groups[str(row[field])].append(row)
        result[field + "_accuracy"] = {
            key: sum(x["correct"] for x in group) / len(group)
            for key, group in sorted(groups.items())
        }
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="data/evaluation_benchmark/benchmark.jsonl")
    parser.add_argument("--out", default="results/evaluations/comprehensive")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--max-items", type=int, default=0,
                        help="Use 10 or 20 for a smoke test; 0 evaluates all items.")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Activate the intended environment and verify the GPU.")

    benchmark = load_benchmark(args.benchmark)
    if args.max_items > 0:
        benchmark = benchmark[:args.max_items]
    if not benchmark:
        raise RuntimeError("Benchmark is empty.")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    qconfig = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    run_manifest = {
        "benchmark": str(Path(args.benchmark).resolve()),
        "items": len(benchmark),
        "models_requested": args.models,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "quantization": "4bit-nf4-fp16-double-quant",
        "invalid_response_policy": "count_as_incorrect",
        "prompt_version": "kd_mcq_v1",
    }
    (out_root / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")

    all_summaries = {}
    for model_name in args.models:
        config = MODELS[model_name]
        print(f"\n{'='*72}\nStarting {model_name}\n{'='*72}", flush=True)
        model = None
        predictions = []
        start_model = time.time()
        peak_memory_mb = None
        try:
            tokenizer = AutoTokenizer.from_pretrained(config["base"])
            model = AutoModelForCausalLM.from_pretrained(
                config["base"],
                quantization_config=qconfig,
                device_map="auto",
            )
            if config["adapter"]:
                model = PeftModel.from_pretrained(model, config["adapter"])
            model.eval()

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            pred_path = out_root / f"{model_name}_predictions.jsonl"
            with pred_path.open("w", encoding="utf-8") as pred_file:
                for i, row in enumerate(benchmark, 1):
                    messages = make_messages(row)
                    encoded = tokenizer.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=False,
                        return_tensors="pt",
                        return_dict=True,
                    )
                    input_device = model.get_input_embeddings().weight.device
                    encoded = {k: v.to(input_device) for k, v in encoded.items()}

                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        output = model.generate(
                            **encoded,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                        )
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    latency = time.perf_counter() - t0

                    generated = output[0, encoded["input_ids"].shape[1]:]
                    response = tokenizer.decode(generated, skip_special_tokens=True).strip()
                    answer = extract_answer(response)
                    expected = str(row.get("expected_answer", "")).strip().upper()
                    result = {
                        "model": model_name,
                        "item_id": row.get("item_id"),
                        "dimension": row.get("dimension"),
                        "evaluation_type": row.get("evaluation_type"),
                        "generalization": row.get("generalization"),
                        "difficulty": row.get("difficulty"),
                        "response": response,
                        "prediction": answer,
                        "expected_answer": expected,
                        "valid_response": answer in {"A", "B", "C", "D"},
                        "correct": answer == expected,
                        "latency_seconds": latency,
                    }
                    predictions.append(result)
                    pred_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                    pred_file.flush()
                    if i % 25 == 0 or i == len(benchmark):
                        print(f"{model_name}: {i}/{len(benchmark)}", flush=True)

            summary = summarize(predictions)
            summary["total_runtime_seconds"] = time.time() - start_model
            if torch.cuda.is_available():
                peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            summary["peak_gpu_memory_mb"] = peak_memory_mb
            summary["mean_latency_seconds"] = (
                sum(r["latency_seconds"] for r in predictions) / len(predictions)
            )
            all_summaries[model_name] = summary
            (out_root / f"{model_name}_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            print(json.dumps({model_name: summary}, indent=2), flush=True)

        except Exception as exc:
            error = {"model": model_name, "error": repr(exc)}
            all_summaries[model_name] = error
            (out_root / f"{model_name}_ERROR.json").write_text(
                json.dumps(error, indent=2), encoding="utf-8"
            )
            print(f"ERROR in {model_name}: {exc}", flush=True)
        finally:
            if model is not None:
                del model
            gc.collect()
            torch.cuda.empty_cache()

    (out_root / "all_models_summary.json").write_text(
        json.dumps(all_summaries, indent=2), encoding="utf-8"
    )
    flat = []
    for model_name, summary in all_summaries.items():
        if "error" not in summary:
            flat.append({
                "model": model_name,
                "items": summary["items"],
                "accuracy": summary["accuracy"],
                "macro_f1": summary["macro_f1"],
                "invalid_response_rate": summary["invalid_response_rate"],
                "mean_latency_seconds": summary["mean_latency_seconds"],
                "peak_gpu_memory_mb": summary["peak_gpu_memory_mb"],
            })
    if flat:
        with (out_root / "model_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    print(f"\nEvaluation finished. Results: {out_root.resolve()}", flush=True)

if __name__ == "__main__":
    main()
