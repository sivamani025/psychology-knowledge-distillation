import json
import numpy as np
from pathlib import Path

root = Path("data/distillation/m3_topk")

manifest = json.loads(
    (root / "manifest.json").read_text(encoding="utf-8")
)

total = 0

for record in manifest["records"]:
    folder = root / f"chunk_{record['index']:04d}"

    ids = np.load(folder / "topk_ids.npy")
    logits = np.load(folder / "topk_logits.npy")
    labels = np.load(folder / "labels.npy")

    assert ids.shape == logits.shape
    assert ids.shape == (len(labels), 64)
    assert ids.dtype == np.int32
    assert logits.dtype == np.float16
    assert labels.dtype == np.int32

    assert np.all(ids >= 0)
    assert np.all(ids < 151669)
    assert np.all(np.isfinite(logits))

    # Top-k logits should be sorted in descending order.
    assert np.all(np.diff(logits.astype(np.float32), axis=1) <= 0)

    assert len(labels) == record["prediction_positions"]

    total += len(labels)

    print(
        record["chunk_id"],
        "| positions:", len(labels),
        "| shapes:", ids.shape, logits.shape,
        "| validation: PASS"
    )

assert total == manifest["total_prediction_positions"]

print("\nTotal validated positions:", total)
print("All target files passed validation.")
