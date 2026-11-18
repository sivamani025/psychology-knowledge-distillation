
import argparse
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

BASE_MODEL = "Qwen/Qwen3-1.7B"
TRAIN_FILE = Path("data/cleaned_splits/train.jsonl")
VALIDATION_FILE = Path("data/cleaned_splits/validation.jsonl")
MAX_LENGTH = 512


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset(path):
    if not path.exists():
        raise FileNotFoundError(path)

    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = row.get("text", "").strip()
            if text:
                rows.append({"text": text})

    if not rows:
        raise RuntimeError(f"No valid records found in {path}")

    return Dataset.from_list(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=[43, 44])
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    seed = args.seed
    output_dir = args.output_dir or Path(f"models/m2_student_sft_seed{seed}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    train_dataset = load_dataset(TRAIN_FILE)
    validation_dataset = load_dataset(VALIDATION_FILE)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        device_map={"": 0},
    )

    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_config = LoraConfig(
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
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )

    train_dataset = train_dataset.map(
        tokenize,
        batched=True,
        remove_columns=["text"],
    )
    validation_dataset = validation_dataset.map(
        tokenize,
        batched=True,
        remove_columns=["text"],
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=1e-4,
        warmup_steps=24,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        report_to="none",
        fp16=True,
        gradient_checkpointing=True,
        dataloader_num_workers=0,
        optim="adamw_torch",
        seed=seed,
        data_seed=seed,
        eval_accumulation_steps=1,
    )

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
    )

    start_time = time.time()
    torch.cuda.reset_peak_memory_stats()

    train_result = trainer.train()
    eval_result = trainer.evaluate()

    training_time = time.time() - start_time
    peak_vram_gib = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
    )

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metadata = {
        "experiment": "M2_student_sft",
        "seed": seed,
        "base_model": BASE_MODEL,
        "max_length": MAX_LENGTH,
        "train_examples": len(train_dataset),
        "validation_examples": len(validation_dataset),
        "epochs": 1,
        "learning_rate": 1e-4,
        "warmup_steps": 24,
        "batch_size": 1,
        "gradient_accumulation_steps": 8,
        "effective_batch_size": 8,
        "precision": "fp16",
        "optimizer": "adamw_torch",
        "lora": {
            "r": 8,
            "alpha": 16,
            "dropout": 0.05,
            "bias": "none",
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        },
        "train_loss": train_result.metrics.get("train_loss"),
        "validation_loss": eval_result.get("eval_loss"),
        "training_time_seconds": training_time,
        "peak_vram_gib": peak_vram_gib,
        "train_file_sha256": sha256_file(TRAIN_FILE),
        "validation_file_sha256": sha256_file(VALIDATION_FILE),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "transformers_version": __import__("transformers").__version__,
        "peft_version": __import__("peft").__version__,
        "platform": platform.platform(),
    }

    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print("\nM2 experiment completed")
    print(f"Seed: {seed}")
    print(f"Output: {output_dir}")
    print(f"Train loss: {metadata['train_loss']}")
    print(f"Validation loss: {metadata['validation_loss']}")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Peak VRAM: {peak_vram_gib:.2f} GiB")


if __name__ == "__main__":
    main()
