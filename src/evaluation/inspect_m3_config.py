import json
from pathlib import Path
from transformers import AutoTokenizer

train_path = Path("data/cleaned_splits/train.jsonl")
adapter_path = Path("models/m1_teacher_sft/adapter_config.json")

with open(adapter_path, "r", encoding="utf-8") as f:
    adapter = json.load(f)

tokenizer = AutoTokenizer.from_pretrained(
    "models/m1_teacher_sft",
    trust_remote_code=True
)

total_tokens = 0
lengths = []

with open(train_path, "r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        ids = tokenizer(
            record["text"],
            truncation=True,
            max_length=512,
            add_special_tokens=True
        )["input_ids"]
        lengths.append(len(ids))
        total_tokens += len(ids)

print("Teacher base model:", adapter["base_model_name_or_path"])
print("LoRA rank:", adapter["r"])
print("LoRA alpha:", adapter["lora_alpha"])
print("Training records:", len(lengths))
print("Total tokens at max_length 512:", total_tokens)
print("Average tokens per record:", round(total_tokens / len(lengths), 2))
print("Minimum tokens:", min(lengths))
print("Maximum tokens:", max(lengths))
print("Estimated top-64 target storage (float16 logits + int32 IDs):",
      round(total_tokens * 64 * 6 / (1024**3), 3), "GiB")
