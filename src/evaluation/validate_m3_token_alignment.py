
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT / "data/cleaned_splits/train.jsonl"
TARGET_DIR = ROOT / "data/distillation/m3_topk_full"

TEACHER_TOKENIZER_PATH = ROOT / "models/m1_teacher_sft"
STUDENT_TOKENIZER_PATH = ROOT / "models/m2_student_sft"

MAX_LENGTH = 512
TOP_K = 64


def load_records(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    print("Loading teacher and student tokenizers...")

    teacher_tokenizer = AutoTokenizer.from_pretrained(
        str(TEACHER_TOKENIZER_PATH),
        trust_remote_code=True,
    )
    student_tokenizer = AutoTokenizer.from_pretrained(
        str(STUDENT_TOKENIZER_PATH),
        trust_remote_code=True,
    )

    teacher_vocab = teacher_tokenizer.get_vocab()
    student_vocab = student_tokenizer.get_vocab()

    if teacher_vocab != student_vocab:
        raise RuntimeError("Teacher and student vocabularies differ!")

    if teacher_tokenizer.special_tokens_map != student_tokenizer.special_tokens_map:
        raise RuntimeError("Special token configurations differ!")

    print(f"Vocabulary size: {len(student_vocab)}")
    print("Tokenizer compatibility: PASSED")

    records = load_records(TRAIN_FILE)
    print(f"Training records: {len(records)}")

    checked_positions = 0

    for index, record in enumerate(records):
        chunk_dir = TARGET_DIR / f"chunk_{index:04d}"

        if not chunk_dir.exists():
            raise FileNotFoundError(f"Missing target directory: {chunk_dir}")

        metadata_path = chunk_dir / "metadata.json"

        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)

        if metadata["index"] != index:
            raise ValueError(f"Index mismatch at chunk {index}")

        if metadata["chunk_id"] != record["chunk_id"]:
            raise ValueError(f"Chunk ID mismatch at chunk {index}")

        if metadata["text_sha256"] != record["text_sha256"]:
            raise ValueError(f"Text hash mismatch at chunk {index}")

        teacher_ids = teacher_tokenizer(
            record["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )["input_ids"]

        student_ids = student_tokenizer(
            record["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )["input_ids"]

        if teacher_ids != student_ids:
            raise ValueError(f"Token ID mismatch at chunk {index}")

        saved_labels = np.load(chunk_dir / "labels.npy")
        topk_ids = np.load(chunk_dir / "topk_ids.npy")
        topk_logits = np.load(chunk_dir / "topk_logits.npy")

        expected_labels = np.asarray(student_ids[1:], dtype=np.int32)

        if not np.array_equal(saved_labels, expected_labels):
            raise ValueError(f"Saved labels mismatch at chunk {index}")

        expected_positions = len(student_ids) - 1

        if len(saved_labels) != expected_positions:
            raise ValueError(f"Label length mismatch at chunk {index}")

        if topk_ids.shape != (expected_positions, TOP_K):
            raise ValueError(f"Top-k ID shape mismatch at chunk {index}")

        if topk_logits.shape != (expected_positions, TOP_K):
            raise ValueError(f"Top-k logits shape mismatch at chunk {index}")

        if metadata["input_tokens"] != len(student_ids):
            raise ValueError(f"Input token count mismatch at chunk {index}")

        if metadata["prediction_positions"] != expected_positions:
            raise ValueError(f"Prediction position mismatch at chunk {index}")

        checked_positions += expected_positions

        if (index + 1) % 500 == 0:
            print(f"Validated {index + 1}/{len(records)} chunks")

    print("\nTOKEN ALIGNMENT VALIDATION PASSED")
    print(f"Chunks validated: {len(records)}")
    print(f"Prediction positions validated: {checked_positions}")
    print("Teacher/student token IDs: identical")
    print("Saved labels: identical to student input_ids[1:]")
    print("Top-k target dimensions: valid")


if __name__ == "__main__":
    main()
