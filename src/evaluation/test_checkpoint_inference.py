
import gc
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODELS = {
    "m1_teacher_sft": "Qwen/Qwen3-8B",
    "m2_student_sft": "Qwen/Qwen3-1.7B",
    "m2_student_sft_seed43": "Qwen/Qwen3-1.7B",
    "m2_student_sft_seed44": "Qwen/Qwen3-1.7B",
    "m3_student_kd": "Qwen/Qwen3-1.7B",
    "m3_student_kd_seed43": "Qwen/Qwen3-1.7B",
    "m3_student_kd_seed44": "Qwen/Qwen3-1.7B",
}

PROMPT = (
    "A person puts a chocolate bar in a drawer and leaves. "
    "Another person moves it to a cupboard. The first person returns. "
    "Where will the first person look for the chocolate?"
)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    tokenizer = None

    for adapter_name, base_model in BASE_MODELS.items():
        print(f"\n========== {adapter_name} ==========")

        model = None

        try:
            adapter_path = Path("models") / adapter_name

            tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))

            model = AutoModelForCausalLM.from_pretrained(
                base_model,
                dtype=torch.float16,
                device_map={"": 0},
            )

            model = PeftModel.from_pretrained(model, str(adapter_path))
            model.eval()

            inputs = tokenizer(
                PROMPT,
                return_tensors="pt",
            ).to("cuda")

            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=80,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )

            generated = outputs[0][inputs["input_ids"].shape[1]:]
            response = tokenizer.decode(
                generated,
                skip_special_tokens=True,
            )

            if not torch.isfinite(outputs.float()).all():
                raise RuntimeError("Non-finite output IDs detected.")

            print("Inference: PASS")
            print("Response:", response)

        except Exception as exc:
            print("Inference: FAIL")
            print(type(exc).__name__, str(exc))
            raise

        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()

    print("\nALL CHECKPOINTS PASSED INFERENCE TEST")


if __name__ == "__main__":
    main()
