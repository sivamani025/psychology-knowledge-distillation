from pathlib import Path

import torch
from safetensors.torch import load_file

MODELS = [
    "models/m1_teacher_sft",
    "models/m2_student_sft",
    "models/m2_student_sft_seed43",
    "models/m2_student_sft_seed44",
    "models/m3_student_kd",
    "models/m3_student_kd_seed43",
    "models/m3_student_kd_seed44",
]


def main():
    failed = False

    for model_dir in MODELS:
        path = Path(model_dir)
        weights_path = path / "adapter_model.safetensors"

        print(f"\n========== {model_dir} ==========")

        if not weights_path.exists():
            print("FAILED: Adapter weights missing")
            failed = True
            continue

        try:
            weights = load_file(str(weights_path))

            total_params = 0
            non_finite = []

            for name, tensor in weights.items():
                total_params += tensor.numel()

                if not torch.isfinite(tensor).all():
                    non_finite.append(name)

            if non_finite:
                print("FAILED: Non-finite tensors found")
                print(non_finite)
                failed = True
            else:
                print("Weight integrity: PASS")
                print(f"Tensor count: {len(weights)}")
                print(f"Total parameters: {total_params:,}")

        except Exception as exc:
            print(f"FAILED: {exc}")
            failed = True

    print("\n========== FINAL RESULT ==========")
    print("ALL CHECKPOINTS PASSED" if not failed else "CHECKPOINT ISSUES FOUND")


if __name__ == "__main__":
    main()