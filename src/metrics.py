"""Text metrics (the competition score) and clinical metrics (the monitoring list).

The competition scores predictions as (BLEU-4 + ROUGE-L) / 2.

Reports contain a literal two-character `\\n`, not a newline. Nothing here
unescapes it -- predictions and references are compared as raw strings.
"""
from __future__ import annotations

from collections import Counter

import sacrebleu
import torch
from rouge_score import rouge_scorer

N_GRADE_CLASSES = 6
_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


# --------------------------------------------------------------------------- #
# text
# --------------------------------------------------------------------------- #
def bleu4(preds: list[str], refs: list[str]) -> float:
    """Corpus BLEU-4 with brevity penalty, 0-1."""
    if not preds:
        return 0.0
    return sacrebleu.corpus_bleu(preds, [refs]).score / 100.0


def rouge_l(preds: list[str], refs: list[str]) -> float:
    """Mean ROUGE-L F1, 0-1."""
    if not preds:
        return 0.0
    return sum(_ROUGE.score(r, p)["rougeL"].fmeasure for p, r in zip(preds, refs)) / len(preds)


def evaluate(preds: list[str], refs: list[str]) -> dict:
    b, r = bleu4(preds, refs), rouge_l(preds, refs)
    return {"bleu4": b, "rougeL": r, "score": (b + r) / 2.0}


def majority_baseline(train_reports: list[str], refs: list[str]) -> dict:
    """Sanity floor: always emit the most common training report."""
    common = Counter(train_reports).most_common(1)[0][0]
    return evaluate([common] * len(refs), refs)


def rouge_l_pair(a: str, b: str) -> float:
    return _ROUGE.score(b, a)["rougeL"].fmeasure


# --------------------------------------------------------------------------- #
# clinical
# --------------------------------------------------------------------------- #
def confusion_matrix(pred: list[int], true: list[int], n: int = N_GRADE_CLASSES) -> list[list[int]]:
    m = [[0] * n for _ in range(n)]
    for p, t in zip(pred, true):
        m[t][p] += 1
    return m


def macro_f1(pred: list[int], true: list[int], n: int = N_GRADE_CLASSES) -> float:
    """Unweighted mean per-class F1 over classes present in `true`.

    Classes absent from the reference are skipped rather than scored 0, so a
    24-slide validation split that happens to contain no grade-5 case is not
    penalised for it.
    """
    cm = confusion_matrix(pred, true, n)
    f1s = []
    for c in range(n):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(n)) - tp
        fn = sum(cm[c]) - tp
        if tp + fn == 0:  # class not present in the reference
            continue
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else 0.0


def _mae_rmse(pred: torch.Tensor, true: torch.Tensor) -> tuple[float, float]:
    d = (pred - true).float()
    return float(d.abs().mean()), float((d.pow(2).mean()).sqrt())


def clinical_metrics(
    reg_pred_raw: torch.Tensor,
    reg_true_raw: torch.Tensor,
    grade_pred: list[int],
    grade_true: list[int],
    tumour_prob: list[float] | None = None,
    threshold: float = 0.5,
) -> dict:
    """Regression tensors are [M, 3] in **raw clinical units** (inverse-normalised),
    so MAE/RMSE are readable as grade points, Gleason points and volume percent.

    `tumour_prob` is P(tumour) = 1 - P(grade = 0); presence sensitivity and
    specificity are derived from it rather than from a separate presence head.
    """
    out: dict = {
        "grade_acc": sum(p == t for p, t in zip(grade_pred, grade_true)) / max(len(grade_true), 1),
        "grade_macro_f1": macro_f1(grade_pred, grade_true),
        "grade_confusion": confusion_matrix(grade_pred, grade_true),
    }
    for i, col in enumerate(("grade", "gleason", "volume")):
        mae, rmse = _mae_rmse(reg_pred_raw[:, i], reg_true_raw[:, i])
        out[f"{col}_mae"] = mae
        out[f"{col}_rmse"] = rmse

    probs = tumour_prob if tumour_prob is not None else [float(g != 0) for g in grade_pred]
    pos = [(p, t) for p, t in zip(probs, grade_true) if t != 0]
    neg = [(p, t) for p, t in zip(probs, grade_true) if t == 0]
    out["tumour_sensitivity"] = sum(p >= threshold for p, _ in pos) / len(pos) if pos else float("nan")
    out["tumour_specificity"] = sum(p < threshold for p, _ in neg) / len(neg) if neg else float("nan")
    return out


def format_clinical(m: dict) -> str:
    return (
        f"grade acc {m['grade_acc']:.3f} macroF1 {m['grade_macro_f1']:.3f} | "
        f"MAE grade {m['grade_mae']:.2f} gleason {m['gleason_mae']:.2f} volume {m['volume_mae']:.1f}% | "
        f"tumour sens {m['tumour_sensitivity']:.3f} spec {m['tumour_specificity']:.3f}"
    )


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    try:  # `python -m task1.src.metrics`
        from .data import load_records
    except ImportError:  # `python task1/src/metrics.py`
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).parent))
        from data import load_records  # type: ignore[no-redef]

    tr = [r["report"] for r in load_records("train")]
    va = [r["report"] for r in load_records("val")]
    print("majority-report baseline on val:", majority_baseline(tr, va))
    print("perfect-copy sanity check     :", evaluate(va, va))

    pred = [0, 1, 2, 2, 0]
    true = [0, 1, 2, 3, 1]
    print("macro-F1 spot check           :", round(macro_f1(pred, true), 4))
    print("confusion spot check          :", confusion_matrix(pred, true))
