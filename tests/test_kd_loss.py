
import torch

from src.distillation.kd_loss import (
    topk_kd_loss,
    combined_kd_loss,
)


def test_topk_kd_loss():
    batch_size = 2
    sequence_length = 8
    vocab_size = 100
    top_k = 64

    student_logits = torch.randn(
        batch_size,
        sequence_length,
        vocab_size,
        requires_grad=True,
    )

    teacher_logits = torch.randn(
        batch_size,
        sequence_length,
        top_k,
    )

    teacher_ids = torch.randint(
        0,
        vocab_size,
        (batch_size, sequence_length, top_k),
    )

    loss = topk_kd_loss(
        student_logits,
        teacher_logits,
        teacher_ids,
        temperature=2.0,
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()

    assert student_logits.grad is not None


def test_combined_kd_loss():
    batch_size = 2
    sequence_length = 8
    vocab_size = 100
    top_k = 64

    student_logits = torch.randn(
        batch_size,
        sequence_length,
        vocab_size,
        requires_grad=True,
    )

    labels = torch.randint(
        0,
        vocab_size,
        (batch_size, sequence_length),
    )

    # Simulate right-padding.
    labels[0, -2:] = -100

    teacher_logits = torch.randn(
        batch_size,
        sequence_length - 1,
        top_k,
    )

    teacher_ids = torch.randint(
        0,
        vocab_size,
        (batch_size, sequence_length - 1, top_k),
    )

    result = combined_kd_loss(
        student_logits=student_logits,
        labels=labels,
        teacher_topk_logits=teacher_logits,
        teacher_topk_ids=teacher_ids,
        alpha=0.5,
        temperature=2.0,
    )

    assert set(result.keys()) == {
        "loss",
        "hard_loss",
        "kd_loss",
    }

    assert torch.isfinite(result["loss"])
    assert torch.isfinite(result["hard_loss"])
    assert torch.isfinite(result["kd_loss"])

    result["loss"].backward()

    assert student_logits.grad is not None


if __name__ == "__main__":
    test_topk_kd_loss()
    test_combined_kd_loss()
    print("KD LOSS TESTS PASSED")
