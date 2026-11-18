import time
import torch

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel


BASE_MODEL = "Qwen/Qwen3-8B"
ADAPTER_PATH = Path("models/m1_teacher_sft")
OUTPUT_PATH = Path("results/m1_inference_test.txt")


QUESTIONS = [
    "What is the difference between classical conditioning and operant conditioning?",
    "Explain the role of working memory in human cognition.",
    "How does emotional intelligence influence human decision-making?",
]


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    if not (ADAPTER_PATH / "adapter_config.json").exists():
        raise FileNotFoundError("M1 adapter configuration not found.")

    if not (ADAPTER_PATH / "adapter_model.safetensors").exists():
        raise FileNotFoundError("M1 adapter weights not found.")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Loading M1 tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(ADAPTER_PATH),
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print("Loading Qwen3-8B base model...")

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quantization_config,
        dtype=torch.float16,
        device_map={"": 0},
        trust_remote_code=True,
    )

    print("Loading trained M1 adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_PATH),
        is_trainable=False,
    )

    model.eval()

    print("\nM1 model loaded successfully.")
    print("Starting inference...\n")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for index, question in enumerate(QUESTIONS, start=1):
            messages = [
                {
                    "role": "user",
                    "content": question,
                }
            ]

            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = tokenizer(
                prompt,
                return_tensors="pt",
            ).to("cuda")

            torch.cuda.synchronize()
            start_time = time.perf_counter()

            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_time

            new_tokens = generated[0][inputs["input_ids"].shape[1]:]
            response = tokenizer.decode(
                new_tokens,
                skip_special_tokens=True,
            )

            print("=" * 70)
            print(f"QUESTION {index}: {question}")
            print("\nRESPONSE:")
            print(response)
            print(f"\nInference time: {elapsed:.2f} seconds")

            output_file.write(f"QUESTION {index}: {question}\n")
            output_file.write(f"RESPONSE:\n{response}\n")
            output_file.write(f"Inference time: {elapsed:.2f} seconds\n\n")

    print("\nInference completed.")
    print("Results saved to:", OUTPUT_PATH.resolve())
    print(
        "Peak GPU memory:",
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "GiB",
    )


if __name__ == "__main__":
    main()
