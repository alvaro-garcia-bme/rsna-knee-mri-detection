"""Evaluation metrics and strict StudyInstanceUID leakage checks."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from rsna_knee.clinical_engine import RSNA_TARGET_LABELS


def per_class_roc_auc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str] | None = None,
) -> dict[str, float]:
    """Compute ROC-AUC for each of the 12 target musculoskeletal pathologies."""
    names = labels or RSNA_TARGET_LABELS
    scores: dict[str, float] = {}
    for idx, name in enumerate(names):
        if len(np.unique(y_true[:, idx])) > 1:
            scores[name] = float(roc_auc_score(y_true[:, idx], y_pred[:, idx]))
        else:
            scores[name] = 0.5
    return scores


def macro_roc_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute macro-averaged ROC-AUC across all target labels."""
    return float(np.mean(list(per_class_roc_auc(y_true, y_pred).values())))


def verify_patient_group_split(
    train_studies: set[str] | list[str],
    val_studies: set[str] | list[str],
) -> None:
    """Raise ValueError if any StudyInstanceUID overlaps between training and validation."""
    overlap = set(train_studies).intersection(set(val_studies))
    if overlap:
        raise ValueError(f"Patient/study leakage detected: {len(overlap)} overlapping StudyInstanceUIDs.")
