
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from distillation.m3_dataset import (
    M3DistillationDataset,
    M3DistillationCollator,
)

tokenizer = AutoTokenizer.from_pretrained(
    str(ROOT / "models/m2_student_sft"),
    trust_remote_code=True,
)

dataset = M3DistillationDataset(
    records_path=ROOT / "data/cleaned_splits/train.jsonl",
    targets_dir=ROOT / "data/distillation/m3_topk_full",
    tokenizer=tokenizer,
    max_length=512,
    top_k=64,
)

collator = M3DistillationCollator(
    tokenizer=tokenizer,
    top_k=64,
)

# Find two records with different token lengths.
lengths = [
    len(dataset[i]["input_ids"])
    for i in range(min(100, len(dataset)))
]

short_index = lengths.index(min(lengths))
long_index = lengths.index(max(lengths))

print(f"Short sequence: {lengths[short_index]} tokens")
print(f"Long sequence: {lengths[long_index]} tokens")

assert lengths[short_index] < lengths[long_index], (
    "No variable-length examples found in the first 100 records."
)

batch = collator([
    dataset[short_index],
    dataset[long_index],
])

for name, tensor in batch.items():
    print(
        f"{name}: shape={tuple(tensor.shape)}, "
        f"dtype={tensor.dtype}"
    )

# Check tensor dimensions.
assert batch["input_ids"].ndim == 2
assert batch["attention_mask"].shape == batch["input_ids"].shape
assert batch["labels"].shape == batch["input_ids"].shape

assert batch["teacher_topk_ids"].shape[:2] == (
    batch["input_ids"].shape[0],
    batch["input_ids"].shape[1] - 1,
)

assert batch["teacher_topk_logits"].shape == (
    batch["teacher_topk_ids"].shape
)

# Check right-padding and attention masks.
for i in range(batch["input_ids"].shape[0]):
    valid_length = int(batch["attention_mask"][i].sum())

    assert torch.all(batch["attention_mask"][i, :valid_length] == 1)
    assert torch.all(batch["attention_mask"][i, valid_length:] == 0)
    assert torch.all(batch["labels"][i, valid_length:] == -100)

    original = dataset[
    short_index if i == 0 else long_index
]

assert torch.equal(
    batch["labels"][i, :valid_length],
    original["labels"],
)

assert torch.equal(
    batch["teacher_topk_ids"][i, :valid_length - 1],
    original["teacher_topk_ids"],
)

assert torch.equal(
    batch["teacher_topk_logits"][i, :valid_length - 1],
    original["teacher_topk_logits"],
)

# Check that all valid teacher token IDs are within vocabulary.
valid_positions = batch["labels"][:, 1:].ne(-100)
valid_ids = batch["teacher_topk_ids"][valid_positions]

assert valid_ids.min() >= 0
assert valid_ids.max() < len(tokenizer)

assert torch.isfinite(batch["teacher_topk_logits"]).all()

print("\nM3 DATALOADER TEST PASSED")
print(f"Dataset size: {len(dataset)}")
print("Batch size: 2")
print("Right-padding: verified")
print("Teacher/student next-token alignment: verified")
print("Teacher top-k IDs and logits: verified")
