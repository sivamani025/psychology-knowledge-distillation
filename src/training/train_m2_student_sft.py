import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

BASE_MODEL = "Qwen/Qwen3-1.7B"

TRAIN_FILE = Path("data/cleaned_splits/train.jsonl")
VALIDATION_FILE = Path("data/cleaned_splits/validation.jsonl")

OUTPUT_DIR = Path("models/m2_student_sft")
MAX_LENGTH = 512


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
        raise RuntimeError(f"No valid examples found in {path}")

    return Dataset.from_list(rows)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise RuntimeError(
            f"{OUTPUT_DIR} already contains files. "
            "Choose a fresh output directory."
        )

    print("GPU:", torch.cuda.get_device_name(0))
    print("Loading training dataset...")

    train_dataset = load_dataset(TRAIN_FILE)
    validation_dataset = load_dataset(VALIDATION_FILE)

    print("Train examples:", len(train_dataset))
    print("Validation examples:", len(validation_dataset))

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading Qwen3-1.7B...")

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        device_map={"": 0},
    )

    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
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
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )

    print("Tokenizing training dataset...")

    train_tokens = train_dataset.map(
        tokenize,
        batched=True,
        remove_columns=["text"],
    )

    print("Tokenizing validation dataset...")

    validation_tokens = validation_dataset.map(
        tokenize,
        batched=True,
        remove_columns=["text"],
    )

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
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
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokens,
        eval_dataset=validation_tokens,
        data_collator=DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
        ),
    )

    print("\nStarting M2 full training...")

    result = trainer.train()

    print("\nTraining metrics:", result.metrics)

    print("\nRunning validation...")

    validation_metrics = trainer.evaluate()

    print("Validation metrics:", validation_metrics)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\nM2 adapter saved to:", OUTPUT_DIR.resolve())

    print(
        "Peak GPU memory allocated:",
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "GiB",
    )


if __name__ == "__main__":
    main()
