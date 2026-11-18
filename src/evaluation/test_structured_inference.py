
import gc
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

BASE_MODEL = "Qwen/Qwen3-1.7B"
TEACHER_MODEL = "Qwen/Qwen3-8B"

MODELS = {
    "m0_base": {
        "base": BASE_MODEL,
        "adapter": None,
    },
    "m1_teacher_sft": {
        "base": TEACHER_MODEL,
        "adapter": "models/m1_teacher_sft",
    },
    "m2_student_sft": {
        "base": BASE_MODEL,
        "adapter": "models/m2_student_sft",
    },
    "m2_student_sft_seed43": {
        "base": BASE_MODEL,
        "adapter": "models/m2_student_sft_seed43",
    },
    "m2_student_sft_seed44": {
        "base": BASE_MODEL,
        "adapter": "models/m2_student_sft_seed44",
    },
    "m3_student_kd": {
        "base": BASE_MODEL,
        "adapter": "models/m3_student_kd",
    },
    "m3_student_kd_seed43": {
        "base": BASE_MODEL,
        "adapter": "models/m3_student_kd_seed43",
    },
    "m3_student_kd_seed44": {
        "base": BASE_MODEL,
        "adapter": "models/m3_student_kd_seed44",
    },
}

MESSAGES = [
    {
        "role": "system",
        "content": (
            "You are answering a Theory of Mind assessment question. "
            "Choose the correct option. "
            "Respond with only A or B."
        ),
    },
    {
        "role": "user",
        "content": (
            "A person puts a chocolate bar in a drawer and leaves. "
            "Another person moves it to a cupboard. "
            "The first person does not know about the move.\n\n"
            "Where will the first person look first?\n\n"
            "A. Drawer\n"
            "B. Cupboard"
        ),
    },
]

QUANTIZATION_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)


def extract_answer(response):
    match = re.match(r"^\s*([AB])\b", response, re.IGNORECASE)

    if match:
        return match.group(1).upper()

    return None


def load_model(model_name, config):
    base_model = config["base"]
    adapter_path = config["adapter"]

    print(f"\nLoading tokenizer: {base_model}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=QUANTIZATION_CONFIG,
        device_map="auto",
    )

    if adapter_path:
        print(f"Loading adapter: {adapter_path}")
        model = PeftModel.from_pretrained(
            model,
            adapter_path,
        )

    model.eval()

    return model, tokenizer


def run_inference(model, tokenizer):
    inputs = tokenizer.apply_chat_template(
        MESSAGES,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    ).to("cuda")

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=(
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            ),
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[
        0, inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()

    return response


def main():
    results = []

    for model_name, config in MODELS.items():
        print("\n" + "=" * 55)
        print(f"MODEL: {model_name}")
        print("=" * 55)

        model = None

        try:
            model, tokenizer = load_model(
                model_name,
                config,
            )

            response = run_inference(
                model,
                tokenizer,
            )

            answer = extract_answer(response)

            result = {
                "model": model_name,
                "response": response,
                "answer": answer,
                "valid_format": answer in {"A", "B"},
                "expected_answer": "A",
                "correct": answer == "A",
                "error": None,
            }

            print("Response:", response)
            print("Extracted answer:", answer)
            print("Valid format:", result["valid_format"])
            print("Correct:", result["correct"])

        except Exception as e:
            result = {
                "model": model_name,
                "response": None,
                "answer": None,
                "valid_format": False,
                "expected_answer": "A",
                "correct": False,
                "error": str(e),
            }

            print("ERROR:", e)

        results.append(result)

        if model is not None:
            del model

        gc.collect()
        torch.cuda.empty_cache()

    output_path = Path("results/structured_inference")
    output_path.mkdir(parents=True, exist_ok=True)

    results_file = output_path / "results.json"

    with results_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\n" + "=" * 55)
    print("FINAL SUMMARY")
    print("=" * 55)

    print("Models tested:", len(results))
    print(
        "Valid answers:",
        sum(r["valid_format"] for r in results),
    )
    print(
        "Correct answers:",
        sum(r["correct"] for r in results),
    )
    print("Results saved:", results_file)


if __name__ == "__main__":
    main()
