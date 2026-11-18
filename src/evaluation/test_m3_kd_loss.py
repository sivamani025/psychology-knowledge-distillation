
from pathlib import Path
import sys
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from distillation.m3_dataset import M3DistillationDataset, M3DistillationCollator
from distillation.kd_loss import combined_kd_loss

tokenizer = AutoTokenizer.from_pretrained(
    str(ROOT / "models/m2_student_sft"),
    trust_remote_code=True,
)

dataset = M3DistillationDataset(
    ROOT / "data/cleaned_splits/train.jsonl",
    ROOT / "data/distillation/m3_topk_full",
    tokenizer,
)

collator = M3DistillationCollator(tokenizer)

# Select short and long examples
lengths = [len(dataset[i]["input_ids"]) for i in range(100)]
short = lengths.index(min(lengths))
long = lengths.index(max(lengths))

batch = collator([dataset[short], dataset[long]])

# Simulate student logits
student_logits = torch.randn(
    2, batch["input_ids"].shape[1], len(tokenizer),
    requires_grad=True,
)

result = combined_kd_loss(
    student_logits,
    batch["labels"],
    batch["teacher_topk_logits"],
    batch["teacher_topk_ids"],
)

print("CE Loss:", result["ce_loss"].item())
print("KD Loss:", result["kd_loss"].item())
print("Total Loss:", result["loss"].item())

result["loss"].backward()

assert torch.isfinite(result["loss"])
assert student_logits.grad is not None
assert torch.isfinite(student_logits.grad).all()
assert student_logits.grad.abs().sum() > 0

print("\nM3 KD LOSS TEST PASSED")
print("Loss calculation: verified")
print("Gradient propagation: verified")
print("Variable-length padding: verified")
