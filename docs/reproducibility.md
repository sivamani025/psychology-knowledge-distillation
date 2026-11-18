# Reproducibility record

For every run preserve: run ID, timestamp, Git commit, seed, model and adapter revisions, train/validation/test hashes, full configuration, software versions, hardware, training time, peak memory, M3 target-generation time and target-manifest hash, checkpoint identifier, inference settings, prediction hash and evaluation-script commit.

Use immutable run folders, e.g. `experiments/runs/2026-11-18_m3_seed42_<commit>/`. Never overwrite historical outputs.
