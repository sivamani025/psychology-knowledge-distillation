
import torch
import torch.nn.functional as F


def causal_ce_loss(student_logits, labels):
    logits = student_logits[:, :-1, :].float()
    labels = labels[:, 1:]

    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=-100,
    )


def combined_kd_loss(
    student_logits,
    labels,
    teacher_logits,
    teacher_ids,
    alpha=0.5,
    temperature=2.0,
):
    logits = student_logits[:, :-1, :].float()
    labels = labels[:, 1:]
    valid = labels != -100

    if not valid.any():
        raise ValueError("No valid tokens.")

    ce_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=-100,
    )

    selected_logits = torch.gather(
        logits, -1, teacher_ids.long()
    )

    student_log_probs = F.log_softmax(
        selected_logits / temperature, dim=-1
    )

    teacher_probs = F.softmax(
        teacher_logits.float(), dim=-1
    )

    kd_loss = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction="none",
    ).sum(dim=-1)

    kd_loss = kd_loss[valid].mean() * temperature**2

    loss = alpha * ce_loss + (1 - alpha) * kd_loss

    return {
        "loss": loss,
        "ce_loss": ce_loss.detach(),
        "kd_loss": kd_loss.detach(),
    }
