
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen3-1.7B"

PROMPT = """A person puts a chocolate bar in a drawer and leaves.
Another person moves it to a cupboard.
The first person does not know about the move.

Where will the first person look?

Answer with only one word: drawer or cupboard.
"""

def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        device_map={"": 0},
    )

    model.eval()

    inputs = tokenizer(
        PROMPT,
        return_tensors="pt",
    ).to("cuda")

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]

    print(tokenizer.decode(generated, skip_special_tokens=True))

if __name__ == "__main__":
    main()
