
from pathlib import Path
import sys
import argparse
import json
import random
import hashlib
import platform
import time

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from distillation.m3_dataset import (
    M3DistillationDataset,
    M3DistillationCollator,
)

from distillation.kd_loss import combined_kd_loss, causal_ce_loss


BASE_MODEL = "Qwen/Qwen3-1.7B"

TRAIN_FILE = ROOT / "data/cleaned_splits/train.jsonl"
VALIDATION_FILE = ROOT / "data/cleaned_splits/validation.jsonl"
TARGET_DIR = ROOT / "data/distillation/m3_topk_full"

MAX_LENGTH = 512
TOP_K = 64
ALPHA = 0.5
TEMPERATURE = 2.0


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


class KDTrainer(Trainer):

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        labels = inputs.pop("labels")
        teacher_ids = inputs.pop("teacher_topk_ids", None)
        teacher_logits = inputs.pop("teacher_topk_logits", None)

        outputs = model(**inputs)

        if teacher_ids is None:
            loss = causal_ce_loss(outputs.logits, labels)
        else:
            loss = combined_kd_loss(
                outputs.logits,
                labels,
                teacher_logits,
                teacher_ids,
                ALPHA,
                TEMPERATURE,
            )["loss"]

        return (loss, outputs) if return_outputs else loss


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    if args.smoke_test:
        default_output = "models/m3_student_kd_smoke"
    elif args.seed == 42:
        default_output = "models/m3_student_kd"
    else:
        default_output = f"models/m3_student_kd_seed{args.seed}"

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else ROOT / default_output
    )

    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    output_dir = output_dir.resolve()

    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(
            f"Output directory is not empty: {output_dir}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(VALIDATION_FILE)

    if not TARGET_DIR.exists():
        raise FileNotFoundError(TARGET_DIR)

    set_seed(args.seed)

    torch.cuda.reset_peak_memory_stats()

    print("GPU:", torch.cuda.get_device_name(0))
    print("Mode:", "SMOKE TEST" if args.smoke_test else "FULL TRAINING")
    print("Seed:", args.seed)
    print("Output:", output_dir)

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = M3DistillationDataset(
        TRAIN_FILE,
        TARGET_DIR,
        tokenizer,
        MAX_LENGTH,
        TOP_K,
    )

    validation_dataset = M3DistillationDataset(
        VALIDATION_FILE,
        None,
        tokenizer,
        MAX_LENGTH,
        TOP_K,
        include_teacher=False,
    )

    if args.smoke_test:
        train_dataset.records = train_dataset.records[:8]
        validation_dataset.records = validation_dataset.records[:4]

    print("Training examples:", len(train_dataset))
    print("Validation examples:", len(validation_dataset))

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        device_map={"": 0},
    )

    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            bias="none",
        ),
    )

    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=(
            1 if args.smoke_test else 8
        ),
        max_steps=2 if args.smoke_test else -1,
        num_train_epochs=1,
        learning_rate=1e-4,
        warmup_steps=0 if args.smoke_test else 24,
        logging_steps=1 if args.smoke_test else 10,
        eval_strategy="steps" if args.smoke_test else "epoch",
        eval_steps=2 if args.smoke_test else None,
        save_strategy="no" if args.smoke_test else "epoch",
        report_to="none",
        fp16=True,
        gradient_checkpointing=True,
        dataloader_num_workers=0,
        optim="adamw_torch",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        prediction_loss_only=True,
        eval_accumulation_steps=1,
    )

    trainer = KDTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=M3DistillationCollator(
            tokenizer,
            TOP_K,
        ),
    )

    start_time = time.time()

    train_result = trainer.train()

    training_time = time.time() - start_time

    print("Training metrics:", train_result.metrics)

    validation_metrics = trainer.evaluate()

    print("Validation metrics:", validation_metrics)

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    metadata = {
        "experiment": "M3_offline_topk_kd",
        "seed": args.seed,
        "base_model": BASE_MODEL,
        "max_length": MAX_LENGTH,
        "top_k": TOP_K,
        "alpha": ALPHA,
        "temperature": TEMPERATURE,
        "learning_rate": 1e-4,
        "epochs": 1,
        "batch_size": 1,
        "gradient_accumulation_steps": (
            1 if args.smoke_test else 8
        ),
        "lora_rank": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "optimizer": "adamw_torch",
        "precision": "fp16",
        "training_examples": len(train_dataset),
        "validation_examples": len(validation_dataset),
        "training_time_seconds": training_time,
        "peak_gpu_memory_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
        ),
        "train_metrics": train_result.metrics,
        "validation_metrics": validation_metrics,
        "train_file_sha256": sha256_file(TRAIN_FILE),
        "validation_file_sha256": sha256_file(VALIDATION_FILE),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }

    with (output_dir / "run_config.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=4, default=str)

    print("Adapter saved:", output_dir)
    print("Metadata saved:", output_dir / "run_config.json")

    print(
        "Peak GPU memory:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "GiB",
    )


if __name__ == "__main__":
    main()
