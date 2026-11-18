import argparse
import gc
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

BASE_MODEL = "Qwen/Qwen3-8B"
ADAPTER_PATH = Path("models/m1_teacher_sft")
TRAIN_FILE = Path("data/cleaned_splits/train.jsonl")
OUTPUT_DIR = Path("data/distillation/m3_topk_full")

MAX_LENGTH = 512
TOP_K = 64
TEMPERATURE = 2.0
SCHEMA_VERSION = 1


def atomic_json(path, data):
    temp = path.with_name(path.name + ".tmp")

    with temp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    os.replace(temp, path)


def atomic_npy(path, array):
    temp = path.with_name(path.name + ".tmp")

    with temp.open("wb") as f:
        np.save(f, array)

    os.replace(temp, path)


def load_records():
    records = []

    with TRAIN_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = row.get("text", "").strip()

            if not text:
                continue

            records.append({
                "chunk_id": row["chunk_id"],
                "source_file": row["source_file"],
                "text": text,
                "text_sha256": row["text_sha256"],
            })

    if not records:
        raise ValueError("No usable training records found.")

    return records


def get_config():
    return {
        "schema_version": SCHEMA_VERSION,
        "teacher_base_model": BASE_MODEL,
        "teacher_adapter": str(ADAPTER_PATH),
        "dataset": str(TRAIN_FILE),
        "max_length": MAX_LENGTH,
        "top_k": TOP_K,
        "temperature": TEMPERATURE,
        "logit_representation": "temperature_scaled_logits",
        "kd_type": "top_k_restricted_kl",
        "tokenizer_vocab_size": 151669,
    }


def verify_chunk(folder, record, index):
    required = [
        "topk_ids.npy",
        "topk_logits.npy",
        "labels.npy",
        "metadata.json",
    ]

    if not folder.exists():
        return None

    if not all((folder / name).is_file() for name in required):
        raise RuntimeError(
            f"Incomplete chunk directory: {folder}. "
            "Inspect it before continuing."
        )

    metadata = json.loads(
        (folder / "metadata.json").read_text(encoding="utf-8")
    )

    if metadata["index"] != index:
        raise RuntimeError(f"Chunk index mismatch: {folder}")

    if metadata["chunk_id"] != record["chunk_id"]:
        raise RuntimeError(f"Chunk ID mismatch: {folder}")

    if metadata["text_sha256"] != record["text_sha256"]:
        raise RuntimeError(f"Source text hash mismatch: {folder}")

    ids = np.load(folder / "topk_ids.npy", mmap_mode="r")
    logits = np.load(folder / "topk_logits.npy", mmap_mode="r")
    labels = np.load(folder / "labels.npy", mmap_mode="r")

    if ids.shape != (len(labels), TOP_K):
        raise RuntimeError(f"Invalid top-k ID shape: {folder}")

    if logits.shape != ids.shape:
        raise RuntimeError(f"Invalid logit shape: {folder}")

    if ids.dtype != np.int32:
        raise RuntimeError(f"Invalid token ID dtype: {folder}")

    if logits.dtype != np.float16:
        raise RuntimeError(f"Invalid logit dtype: {folder}")

    if labels.dtype != np.int32:
        raise RuntimeError(f"Invalid label dtype: {folder}")

    if not np.all(np.isfinite(logits)):
        raise RuntimeError(f"Non-finite logits: {folder}")

    if not np.all((ids >= 0) & (ids < 151669)):
        raise RuntimeError(f"Token ID outside vocabulary: {folder}")

    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional record limit for testing.",
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if not (ADAPTER_PATH / "adapter_config.json").exists():
        raise FileNotFoundError("M1 adapter configuration missing.")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError("Cleaned training dataset missing.")

    records = load_records()

    if args.limit is not None:
        records = records[:args.limit]

    config = get_config()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_DIR / "manifest.json"

    if manifest_path.exists():
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if manifest["config"] != config:
            raise RuntimeError(
                "Existing manifest configuration differs. "
                "Use a separate output directory."
            )

        if manifest["expected_records"] != len(records):
            raise RuntimeError(
                "Dataset record count differs from existing manifest."
            )
    else:
        existing = list(OUTPUT_DIR.iterdir())

        if existing:
            raise FileExistsError(
                "Output directory contains files but no manifest. "
                "Inspect or archive it before proceeding."
            )

        manifest = {
            "config": config,
            "expected_records": len(records),
            "records": {},
            "status": "in_progress",
        }

        atomic_json(manifest_path, manifest)

    # Remove only abandoned temporary directories from interrupted writes.
    for temp_dir in OUTPUT_DIR.glob("*.tmp"):
        if temp_dir.is_dir():
            shutil.rmtree(temp_dir)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Records:", len(records))
    print("Top-k:", TOP_K)
    print("Temperature:", TEMPERATURE)

    tokenizer = AutoTokenizer.from_pretrained(
        str(ADAPTER_PATH),
        trust_remote_code=True,
    )

    if len(tokenizer) != 151669:
        raise RuntimeError("Teacher tokenizer vocabulary mismatch.")

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print("Loading M1 teacher...")

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quant_config,
        torch_dtype=torch.float16,
        device_map={"": 0},
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_PATH),
        is_trainable=False,
    )

    model.eval()

    print("Teacher loaded.")

    completed = 0

    for index, record in enumerate(records):
        folder = OUTPUT_DIR / f"chunk_{index:04d}"

        if str(index) in manifest["records"]:
            metadata = verify_chunk(folder, record, index)

            if metadata is None:
                raise RuntimeError(
                    f"Manifest lists chunk {index} as complete, "
                    "but its files are missing."
                )

            completed += 1
            continue

        if folder.exists():
            metadata = verify_chunk(folder, record, index)

            if metadata is None:
                raise RuntimeError(f"Cannot verify {folder}")

            manifest["records"][str(index)] = metadata
            atomic_json(manifest_path, manifest)
            completed += 1
            continue

        temp_folder = OUTPUT_DIR / f"chunk_{index:04d}.tmp"
        temp_folder.mkdir()

        try:
            encoded = tokenizer(
                record["text"],
                truncation=True,
                max_length=MAX_LENGTH,
                padding=False,
                return_tensors="pt",
            )

            input_ids = encoded["input_ids"].to("cuda")
            attention_mask = encoded["attention_mask"].to("cuda")

            if input_ids.shape[1] < 2:
                raise ValueError(
                    f"Chunk {record['chunk_id']} has fewer than "
                    "two tokens."
                )

            with torch.inference_mode():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )

                # Logits at t predict token t+1.
                teacher_logits = outputs.logits[:, :-1, :].float()
                labels = input_ids[:, 1:]

                scaled_logits = teacher_logits / TEMPERATURE

                topk_logits, topk_ids = torch.topk(
                    scaled_logits,
                    k=TOP_K,
                    dim=-1,
                )

                ids_array = (
                    topk_ids[0].cpu().numpy().astype(np.int32)
                )

                logits_array = (
                    topk_logits[0].cpu().numpy().astype(np.float16)
                )

                labels_array = (
                    labels[0].cpu().numpy().astype(np.int32)
                )

            if ids_array.shape != (len(labels_array), TOP_K):
                raise RuntimeError("Unexpected top-k ID shape.")

            if logits_array.shape != ids_array.shape:
                raise RuntimeError("Top-k arrays are misaligned.")

            if not np.all(np.isfinite(logits_array)):
                raise RuntimeError("Non-finite teacher logits.")

            metadata = {
                "index": index,
                "chunk_id": record["chunk_id"],
                "source_file": record["source_file"],
                "text_sha256": record["text_sha256"],
                "input_tokens": int(input_ids.shape[1]),
                "prediction_positions": int(len(labels_array)),
            }

            atomic_npy(temp_folder / "topk_ids.npy", ids_array)
            atomic_npy(temp_folder / "topk_logits.npy", logits_array)
            atomic_npy(temp_folder / "labels.npy", labels_array)
            atomic_json(temp_folder / "metadata.json", metadata)

            # Rename only after every file has been written.
            os.replace(temp_folder, folder)

            manifest["records"][str(index)] = metadata
            atomic_json(manifest_path, manifest)

            completed += 1

            print(
                f"Completed {index + 1}/{len(records)} | "
                f"positions: {len(labels_array)} | "
                f"GPU: {torch.cuda.memory_allocated() / 1024**3:.2f} GiB"
            )

            del outputs, teacher_logits, scaled_logits
            del topk_logits, topk_ids
            del ids_array, logits_array, labels_array
            del input_ids, attention_mask

        except Exception:
            if temp_folder.exists():
                shutil.rmtree(temp_folder)
            raise

    manifest["status"] = "completed"
    manifest["completed_records"] = completed
    manifest["total_prediction_positions"] = sum(
        item["prediction_positions"]
        for item in manifest["records"].values()
    )

    atomic_json(manifest_path, manifest)

    print("\nTeacher target generation completed.")
    print("Completed chunks:", completed)
    print(
        "Prediction positions:",
        manifest["total_prediction_positions"],
    )
    print("Output:", OUTPUT_DIR.resolve())
    print(
        "Peak GPU memory:",
        round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "GiB",
    )

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
