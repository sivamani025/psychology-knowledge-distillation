
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-1.7B"
OUTPUT_PATH = Path("results/evaluations/m0_baseline.json")

QUESTIONS = [
    {
        "id": "P01",
        "category": "learning",
        "question": "What is the difference between classical and operant conditioning?",
    },
    {
        "id": "P02",
        "category": "memory",
        "question": "Explain the difference between working memory and long-term memory.",
    },
    {
        "id": "P03",
        "category": "emotion",
        "question": "How can emotions influence human decision-making?",
    },
    {
        "id": "P04",
        "category": "social_psychology",
        "question": "What is cognitive dissonance? Give a simple example.",
    },
    {
        "id": "P05",
        "category": "development",
        "question": "What is the difference between reinforcement and punishment?",
    },
    {
        "id": "P06",
        "category": "research_methods",
        "question": "Why is a control group useful in a psychological experiment?",
    },
    {
        "id": "P07",
        "category": "cognition",
        "question": "How do attention and perception differ?",
    },
    {
        "id": "P08",
        "category": "personality",
        "question": "What is the difference between a personality trait and a temporary emotional state?",
    },
    {
        "id": "P09",
        "category": "motivation",
        "question": "What is the difference between intrinsic and extrinsic motivation?",
    },
    {
        "id": "P10",
        "category": "critical_thinking",
        "question": "Why does correlation alone not establish causation?",
    },
]


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="cuda:0",
    )
    model.eval()

    results = []

    for item in QUESTIONS:
        messages = [
            {
                "role": "user",
                "content": item["question"],
            }
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
        ).to("cuda:0")

        start = time.perf_counter()

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=180,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start
        new_tokens = output[0, inputs["input_ids"].shape[1]:]

        answer = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        )

        record = {
            **item,
            "model_id": MODEL_ID,
            "answer": answer,
            "generated_tokens": int(new_tokens.numel()),
            "generation_seconds": round(elapsed, 3),
        }
        results.append(record)

        print(f"\n[{item['id']}] {item['category']}")
        print(answer)
        print(f"Generation time: {elapsed:.2f}s")

    payload = {
        "experiment": "psychology_kd",
        "model": MODEL_ID,
        "model_stage": "M0_base",
        "question_count": len(results),
        "generation_settings": {
            "max_new_tokens": 180,
            "do_sample": False,
            "enable_thinking": False,
        },
        "results": results,
        "evaluation_note": (
            "Baseline generations only. This script does not "
            "calculate psychological correctness or quality scores."
        ),
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    print(f"\nSaved baseline results to: {OUTPUT_PATH}")
    print("M0 EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
