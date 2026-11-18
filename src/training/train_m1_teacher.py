import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

BASE_MODEL = "Qwen/Qwen3-8B"
TRAIN_FILE = Path("data/cleaned_splits/train.jsonl")
VALIDATION_FILE = Path("data/cleaned_splits/validation.jsonl")
OUTPUT_DIR = Path("models/m1_teacher_sft")
MAX_LENGTH = 512


def load_text_dataset(path: Path, limit: int | None = None) -> Dataset:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = row.get("text", "").strip()
            if text:
                rows.append({"text": text})
            if limit is not None and len(rows) >= limit:
                break

    if not rows:
        raise ValueError(f"No usable text examples found in {path}")

    return Dataset.from_list(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one optimizer step on a tiny subset.",
    )
    parser.add_argument(
        "--max-train-examples",
        type=int,
        default=None,
        help="Optional limit for debugging.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check your PyTorch installation.")

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"{OUTPUT_DIR} already contains files. "
            "Move it or choose a new output directory before training."
        )

    train_limit = 2 if args.smoke_test else args.max_train_examples
    validation_limit = 2 if args.smoke_test else None

    train_ds = load_text_dataset(TRAIN_FILE, train_limit)
    validation_ds = load_text_dataset(VALIDATION_FILE, validation_limit)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Train examples:", len(train_ds))
    print("Validation examples:", len(validation_ds))
    print("Smoke test:", args.smoke_test)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quant_config,
        torch_dtype=torch.float16,
        device_map={"": 0},
    )

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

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

    train_tokens = train_ds.map(
        tokenize,
        batched=True,
        remove_columns=["text"],
    )
    validation_tokens = validation_ds.map(
        tokenize,
        batched=True,
        remove_columns=["text"],
    )

    output_dir = (
        Path("models/m1_teacher_sft_smoke")
        if args.smoke_test
        else OUTPUT_DIR
    )

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"{output_dir} already contains files. "
            "Choose a fresh output directory before training."
        )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if args.smoke_test else 16,
        max_steps=1 if args.smoke_test else -1,
        num_train_epochs=1,
        learning_rate=1e-4,
        warmup_steps=10,
        logging_steps=1 if args.smoke_test else 10,
        eval_strategy="steps" if args.smoke_test else "epoch",
        eval_steps=1 if args.smoke_test else None,
        save_strategy="no" if args.smoke_test else "epoch",
        report_to="none",
        fp16=True,
        gradient_checkpointing=True,
        dataloader_num_workers=0,
        optim="paged_adamw_8bit",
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

    result = trainer.train()
    print("Training metrics:", result.metrics)

    if not args.smoke_test:
        print("Validation metrics:", trainer.evaluate())

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("Adapter saved to:", output_dir.resolve())
    print("Peak GPU memory allocated:",
          round(torch.cuda.max_memory_allocated() / 1024**3, 2), "GiB")


if __name__ == "__main__":
    main()

