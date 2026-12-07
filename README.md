# Multi-Label Knee MRI Anomaly Detection (RSNA Benchmark)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Modular PyTorch pipeline for multi-label detection and localization of **12 musculoskeletal knee pathologies** across multi-planar 3T MRI studies (Sagittal PD, Coronal T2, Axial FS), developed for the **RSNA 2026 Knee Abnormality Detection** benchmark.

<p align="center">
  <img src="assets/rsna-mri-gradcam-grid.png" alt="Grad-CAM Attention Maps across Sagittal PD, Coronal T2, and Axial FS Knee MRI" width="95%">
</p>

---

## Key Components

1. **Equidistant Volumetric Slab Sampling (`EquidistantSlabSampler`):** Standardizes variable-depth DICOM series (18–48 slices) into $K=16$ equidistant slabs under strict patient-level `StudyInstanceUID` 5-fold stratification (`verify_patient_group_split`).
2. **Dual-Backbone Vision Fusion (`DualBackboneKneeClassifier` + `AttentionSliceAggregator`):** Combines global Vision Transformer (DINOv2/DINOv3) representations with local high-frequency CNN features (ConvNeXt / EfficientNet-B3) via multi-head gated attention pooling across slices.
3. **Imbalance-Aware Losses (`AsymmetricFocalLoss`, `MaskedMultiLabelBCE`):** Addresses ~10:1 prevalence skew (4.2% tibial fractures vs. 42.1% joint effusion).
4. **Orthopedic Clinical Conditioning (`ClinicalConditioningEngine`):** Post-processing co-occurrence calibration enforcing anatomical priors:
   - *Pivot-Shift Bone Contusion* $\to$ ACL tear coupling
   - *O'Donoghue's Unhappy Triad* (ACL + MCL) $\to$ Medial Meniscus coupling
   - *Massive Joint Effusion* $\to$ Baker's Cyst & Synovitis distension
   - *Tricompartmental OA* (Medial + Lateral OA) $\to$ Patellofemoral OA coupling
   - Anatomical subgroup rank blending (`blend_anatomical_subgroups`) & uniform percentile calibration
5. **Grad-CAM Interpretability (`GradCAM2D`):** Slice-level spatial attribution heatmaps highlighting focal ligament, meniscal, and fluid abnormalities.

---

## Benchmark Summary (12 Pathologies — 0.936 Macro ROC-AUC)

Evaluated across 4,407 patient MRI studies (24,371 volumetric series) using strict patient-grouped cross-validation and multi-family ensemble calibration:

| Target Pathology | Category | Prevalence | ROC-AUC |
| :--- | :--- | :---: | :---: |
| Joint Effusion | Fluid | 42.1% | 0.958 |
| ACL Tear | Ligament | 14.8% | 0.952 |
| Baker's Cyst | Fluid | 7.8% | 0.947 |
| Lateral Meniscus Tear | Meniscus | 21.5% | 0.941 |
| MCL Tear | Ligament | 9.7% | 0.939 |
| Medial Meniscus Tear | Meniscus | 38.6% | 0.936 |
| Fracture | Bone | 4.2% | 0.933 |
| Medial Osteoarthritis | Cartilage | 29.4% | 0.931 |
| Bone Contusion | Bone | 27.2% | 0.929 |
| Patellofemoral OA | Cartilage | 22.8% | 0.925 |
| Synovitis | Fluid | 18.2% | 0.923 |
| Lateral Osteoarthritis | Cartilage | 12.3% | 0.920 |
| **Macro-Averaged (12 Classes)** | — | — | **0.936** |

*(Note: Competition benchmark ensembles combine custom volumetric sampling, clinical co-occurrence conditioning, and anatomical calibration with public pretrained Kaggle RSNA 2026 foundation backbones including DINOv2/DINOv3, CoAtNet, and EfficientNet-B3).*

---

## Installation & Testing

```bash
git clone https://github.com/alvaro-garcia-bme/rsna-knee-mri-detection.git
cd rsna-knee-mri-detection
pip install -e ".[dev]"
pytest tests/ -v
```

Run orthopedic clinical conditioning on prediction CSVs:

```bash
python scripts/apply_clinical_conditioning.py --input preds.csv --output conditioned.csv
```
