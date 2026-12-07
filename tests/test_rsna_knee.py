"""Unit tests for K=16 slab sampling, dual-backbone head, ASL, clinical conditioning, and Grad-CAM."""

import numpy as np
import pandas as pd
import pytest
import torch

from rsna_knee import (
    RSNA_TARGET_LABELS,
    AsymmetricFocalLoss,
    ClinicalConditioningEngine,
    DualBackboneKneeClassifier,
    EquidistantSlabSampler,
    GradCAM2D,
    MaskedMultiLabelBCE,
    blend_anatomical_subgroups,
    macro_roc_auc,
    verify_patient_group_split,
)


def test_equidistant_slab_sampler_shapes() -> None:
    sampler = EquidistantSlabSampler(num_slices=16)
    vol_np = np.random.randn(37, 64, 64).astype(np.float32)
    slabs_np = sampler(vol_np)
    assert slabs_np.shape == (16, 64, 64)

    vol_pt = torch.randn(11, 1, 64, 64)
    slabs_pt = sampler(vol_pt)
    assert slabs_pt.shape == (16, 1, 64, 64)


def test_dual_backbone_classifier_and_gradcam() -> None:
    model = DualBackboneKneeClassifier(num_classes=12, in_channels=1)
    slabs = torch.randn(2, 16, 1, 64, 64)
    logits, attn = model(slabs)
    assert logits.shape == (2, 12)
    assert attn.shape == (2, 16)
    assert torch.allclose(attn.sum(dim=1), torch.ones(2), atol=1e-5)

    cam = GradCAM2D(model, model.global_backbone.features[-1])
    heatmap = cam.generate(slabs[:1], class_idx=0, slice_idx=3)
    cam.close()
    assert heatmap.shape == (64, 64)
    assert float(heatmap.min()) >= 0.0
    assert float(heatmap.max()) <= 1.0 + 1e-6


def test_asymmetric_focal_and_masked_bce_losses() -> None:
    logits = torch.randn(8, 12, requires_grad=True)
    targets = torch.randint(0, 2, (8, 12)).float()
    loss_asl = AsymmetricFocalLoss()(logits, targets)
    assert loss_asl.item() > 0.0
    loss_asl.backward()

    mask = torch.ones_like(targets)
    mask[:, -1] = 0.0
    loss_masked = MaskedMultiLabelBCE()(logits.detach(), targets, mask=mask)
    assert loss_masked.item() > 0.0


def test_clinical_conditioning_engine_orthopedic_rules() -> None:
    rng = np.random.default_rng(42)
    data = {lbl: rng.uniform(0.1, 0.4, size=10) for lbl in RSNA_TARGET_LABELS}
    df = pd.DataFrame(data)
    # Trigger Pivot-Shift (Contusion -> ACL) and Unhappy Triad (ACL+MCL -> Medial Meniscus)
    df.loc[0, "Contusion"] = 0.95
    df.loc[0, "ACL"] = 0.78
    df.loc[0, "MCL"] = 0.90
    df.loc[0, "Medial Meniscus"] = 0.50

    engine_raw = ClinicalConditioningEngine(rank_normalize=False)
    out_raw = engine_raw.apply(df)
    assert out_raw.loc[0, "ACL"] > df.loc[0, "ACL"]
    assert out_raw.loc[0, "Medial Meniscus"] > df.loc[0, "Medial Meniscus"]

    engine_rank = ClinicalConditioningEngine(rank_normalize=True)
    out_rank = engine_rank.apply(df)
    vals = out_rank[RSNA_TARGET_LABELS].to_numpy()
    assert np.all((vals >= 0.0) & (vals <= 1.0))

    blended = blend_anatomical_subgroups(df, df * 0.9)
    assert blended.shape == df.shape


def test_patient_group_leakage_check_and_auc() -> None:
    verify_patient_group_split(["s1", "s2"], ["s3", "s4"])
    with pytest.raises(ValueError, match="leakage"):
        verify_patient_group_split(["s1", "s2"], ["s2", "s3"])

    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=(50, 12))
    p = np.clip(y * 0.7 + rng.uniform(0.0, 0.3, size=(50, 12)), 0.01, 0.99)
    assert macro_roc_auc(y, p) > 0.85
