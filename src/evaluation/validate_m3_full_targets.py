import json
import numpy as np
from pathlib import Path

root = Path("data/distillation/m3_topk_full")
manifest_path = root / "manifest.json"

manifest = json.loads(
    manifest_path.read_text(encoding="utf-8")
)

assert manifest["status"] == "completed"
assert manifest["expected_records"] == 3076
assert len(manifest["records"]) == 3076

total_positions = 0

for index in range(3076):
    folder = root / f"chunk_{index:04d}"

    assert folder.exists(), f"Missing directory: {folder}"

    metadata = json.loads(
        (folder / "metadata.json").read_text(encoding="utf-8")
    )

    ids = np.load(folder / "topk_ids.npy", mmap_mode="r")
    logits = np.load(folder / "topk_logits.npy", mmap_mode="r")
    labels = np.load(folder / "labels.npy", mmap_mode="r")

    assert ids.shape == (len(labels), 64), f"ID shape error: {index}"
    assert logits.shape == ids.shape, f"Logit shape error: {index}"
    assert ids.dtype == np.int32
    assert logits.dtype == np.float16
    assert labels.dtype == np.int32

    assert np.all((ids >= 0) & (ids < 151669))
    assert np.all((labels >= 0) & (labels < 151669))
    assert np.all(np.isfinite(logits))
    assert np.all(np.diff(logits.astype(np.float32), axis=1) <= 0)

    assert len(labels) == metadata["prediction_positions"]
    assert metadata["chunk_id"] == manifest["records"][str(index)]["chunk_id"]

    total_positions += len(labels)

    if (index + 1) % 500 == 0:
        print(f"Validated {index + 1}/3076 chunks")

assert total_positions == manifest["total_prediction_positions"]
assert total_positions == 1346993

print("\nFULL DATASET VALIDATION PASSED")
print("Chunks:", 3076)
print("Prediction positions:", total_positions)
print("Top-k per position:", 64)
print("All arrays, labels, IDs and logits validated.")
