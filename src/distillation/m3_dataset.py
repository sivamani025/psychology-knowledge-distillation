
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class M3DistillationDataset(Dataset):

    def __init__(
        self,
        records_path,
        targets_dir,
        tokenizer,
        max_length=512,
        top_k=64,
        include_teacher=True,
    ):
        self.records_path = Path(records_path)
        self.targets_dir = Path(targets_dir) if targets_dir else None
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.top_k = top_k
        self.include_teacher = include_teacher

        with self.records_path.open("r", encoding="utf-8") as f:
            self.records = [
                json.loads(line) for line in f if line.strip()
            ]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        encoded = self.tokenizer(
            record["text"],
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

        item = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                attention_mask, dtype=torch.long
            ),
            "labels": torch.tensor(input_ids, dtype=torch.long),
        }

        if not self.include_teacher:
            return item

        target_dir = self.targets_dir / f"chunk_{index:04d}"

        with (target_dir / "metadata.json").open(
            "r", encoding="utf-8"
        ) as f:
            metadata = json.load(f)

        if (
            metadata["chunk_id"] != record["chunk_id"]
            or metadata["text_sha256"] != record["text_sha256"]
        ):
            raise ValueError(f"Metadata mismatch: chunk {index}")

        teacher_labels = np.load(target_dir / "labels.npy")
        teacher_ids = np.load(target_dir / "topk_ids.npy")
        teacher_logits = np.load(target_dir / "topk_logits.npy")

        if not np.array_equal(
            teacher_labels,
            np.asarray(input_ids[1:], dtype=np.int32),
        ):
            raise ValueError(f"Token alignment error: chunk {index}")

        item["teacher_topk_ids"] = torch.from_numpy(
            teacher_ids.astype(np.int64)
        )

        item["teacher_topk_logits"] = torch.from_numpy(
            teacher_logits.astype(np.float32)
        )

        return item


class M3DistillationCollator:

    def __init__(self, tokenizer, top_k=64):
        self.pad_id = tokenizer.pad_token_id
        self.top_k = top_k

    def __call__(self, features):
        batch_size = len(features)
        max_length = max(len(x["input_ids"]) for x in features)

        input_ids = torch.full(
            (batch_size, max_length),
            self.pad_id,
            dtype=torch.long,
        )

        attention_mask = torch.zeros(
            (batch_size, max_length),
            dtype=torch.long,
        )

        labels = torch.full(
            (batch_size, max_length),
            -100,
            dtype=torch.long,
        )

        has_teacher = "teacher_topk_ids" in features[0]

        if has_teacher:
            teacher_ids = torch.zeros(
                batch_size, max_length - 1, self.top_k,
                dtype=torch.long,
            )

            teacher_logits = torch.zeros(
                batch_size, max_length - 1, self.top_k,
                dtype=torch.float32,
            )

        for i, item in enumerate(features):
            length = len(item["input_ids"])

            input_ids[i, :length] = item["input_ids"]
            attention_mask[i, :length] = item["attention_mask"]
            labels[i, :length] = item["labels"]

            if has_teacher:
                target_length = length - 1

                teacher_ids[i, :target_length] = (
                    item["teacher_topk_ids"]
                )

                teacher_logits[i, :target_length] = (
                    item["teacher_topk_logits"]
                )

        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

        if has_teacher:
            batch["teacher_topk_ids"] = teacher_ids
            batch["teacher_topk_logits"] = teacher_logits

        return batch
