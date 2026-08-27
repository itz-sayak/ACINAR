"""The three-term training objective.

    L_total = L_LM + lambda_reg * L_reg + lambda_cls * L_grade_cls

    L_reg       = sum_j Huber( yhat'_j - y'_j )   over j in {grade, Gleason, volume},
                  computed on independently z-scored columns
    L_grade_cls = CE( grade logits, grade class in 0..5 )

Deliberately absent, per the method's "what should not be claimed" section:
no standalone presence BCE (grade class 0 already encodes no-tumour), and no
attention-entropy or attention-cosine diversity regulariser.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

REG_COLS = ("grade", "gleason", "volume")
LAMBDA_REG = 1.0
LAMBDA_CLS = 1.0
HUBER_DELTA = 1.0


def regression_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    active: tuple[bool, bool, bool] = (True, True, True),
    delta: float = HUBER_DELTA,
) -> tuple[torch.Tensor, dict[str, float]]:
    """pred/target: [3] in *normalised* units. Returns (sum of terms, per-column dict).

    Huber rather than MSE: clinical values are noisy and volume is coarsely
    reported, so a squared penalty lets a handful of extreme rows dominate the
    gradient on a cohort this small.
    """
    per = F.huber_loss(pred, target, reduction="none", delta=delta)
    mask = torch.tensor(active, device=per.device, dtype=per.dtype)
    total = (per * mask).sum()
    parts = {f"reg_{c}": float(v) for c, v, m in zip(REG_COLS, per.detach(), active) if m}
    return total, parts


def grade_classification_loss(logits: torch.Tensor, target: int,
                              label_smoothing: float = 0.0) -> torch.Tensor:
    """Six-way CE over grade groups 0..5, where 0 = no tumour."""
    t = torch.as_tensor([int(target)], device=logits.device, dtype=torch.long)
    return F.cross_entropy(logits.unsqueeze(0), t, label_smoothing=label_smoothing)


def total_loss(
    l_lm: torch.Tensor,
    reg_pred: torch.Tensor | None,
    reg_target: torch.Tensor | None,
    grade_logits: torch.Tensor | None,
    grade_target: int | None,
    lambda_reg: float = LAMBDA_REG,
    lambda_cls: float = LAMBDA_CLS,
    reg_active: tuple[bool, bool, bool] = (True, True, True),
    huber_delta: float = HUBER_DELTA,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Returns (total, parts). Setting a lambda to 0 drops that term entirely --
    that is how the loss-ablation rows A0..A3 are selected from the CLI."""
    parts: dict[str, float] = {"lm": float(l_lm.detach())}
    total = l_lm

    if lambda_reg > 0.0 and reg_pred is not None and reg_target is not None:
        l_reg, per = regression_loss(reg_pred, reg_target, reg_active, huber_delta)
        total = total + lambda_reg * l_reg
        parts["reg"] = float(l_reg.detach())
        parts.update(per)

    if lambda_cls > 0.0 and grade_logits is not None and grade_target is not None:
        l_cls = grade_classification_loss(grade_logits, grade_target, label_smoothing)
        total = total + lambda_cls * l_cls
        parts["cls"] = float(l_cls.detach())

    parts["total"] = float(total.detach())
    return total, parts
