"""Multi-label Knee MRI pathology detection, clinical conditioning, and Grad-CAM."""

from rsna_knee.clinical_engine import (
    ANATOMICAL_SUBGROUP_WEIGHTS,
    RSNA_TARGET_LABELS,
    ClinicalConditioningEngine,
    blend_anatomical_subgroups,
)
from rsna_knee.gradcam import GradCAM2D
from rsna_knee.losses import AsymmetricFocalLoss, MaskedMultiLabelBCE
from rsna_knee.metrics import macro_roc_auc, per_class_roc_auc, verify_patient_group_split
from rsna_knee.models import (
    AttentionSliceAggregator,
    DualBackboneKneeClassifier,
    EquidistantSlabSampler,
)

__all__ = [
    "ANATOMICAL_SUBGROUP_WEIGHTS",
    "RSNA_TARGET_LABELS",
    "ClinicalConditioningEngine",
    "blend_anatomical_subgroups",
    "GradCAM2D",
    "AsymmetricFocalLoss",
    "MaskedMultiLabelBCE",
    "macro_roc_auc",
    "per_class_roc_auc",
    "verify_patient_group_split",
    "AttentionSliceAggregator",
    "DualBackboneKneeClassifier",
    "EquidistantSlabSampler",
]
