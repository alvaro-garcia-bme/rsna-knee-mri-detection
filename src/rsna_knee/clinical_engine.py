"""Orthopedic co-occurrence conditioning and anatomical subgroup rank calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd

RSNA_TARGET_LABELS: list[str] = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
]

# Anatomical subgroup fusion weights prioritizing ViT/DINO vs CNN high-frequency backbones
ANATOMICAL_SUBGROUP_WEIGHTS: dict[str, float] = {
    "ACL": 0.42,
    "MCL": 0.44,
    "Medial Meniscus": 0.48,
    "Lateral Meniscus": 0.58,
    "Medial OA": 0.50,
    "Lateral OA": 0.52,
    "PF OA": 0.50,
    "Effusion": 0.48,
    "Synovitis": 0.48,
    "Baker's": 0.48,
    "Contusion": 0.50,
    "Fracture": 0.62,
}


def blend_anatomical_subgroups(
    cnn_df: pd.DataFrame,
    vit_df: pd.DataFrame,
    weights: dict[str, float] | None = None,
    labels: list[str] | None = None,
) -> pd.DataFrame:
    """Rank-normalize two model families and blend per anatomical pathology weight."""
    cols = labels or RSNA_TARGET_LABELS
    w_map = weights or ANATOMICAL_SUBGROUP_WEIGHTS
    out = cnn_df.copy()
    for col in cols:
        w = w_map.get(col, 0.50)
        r_cnn = cnn_df[col].rank(method="average", pct=True)
        r_vit = vit_df[col].rank(method="average", pct=True)
        out[col] = w * r_cnn + (1.0 - w) * r_vit
    return out


class ClinicalConditioningEngine:
    """Apply musculoskeletal co-occurrence priors and rank-percentile calibration."""

    def __init__(
        self,
        labels: list[str] | None = None,
        rank_normalize: bool = True,
    ) -> None:
        self.labels = labels or RSNA_TARGET_LABELS
        self.rank_normalize = rank_normalize

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Condition predictions using verified orthopedic co-occurrence relationships."""
        out = df.copy()

        # 1. Pivot-shift bone contusion -> ACL rupture coupling
        contusion = out["Contusion"].to_numpy(np.float64)
        acl = out["ACL"].to_numpy(np.float64)
        pivot_mask = contusion > 0.80
        if pivot_mask.any():
            out.loc[pivot_mask, "ACL"] = acl[pivot_mask] + 0.04 * (contusion[pivot_mask] - 0.80)

        # 2. O'Donoghue's Unhappy Triad (ACL + MCL -> Medial Meniscus)
        acl_updated = out["ACL"].to_numpy(np.float64)
        mcl = out["MCL"].to_numpy(np.float64)
        triad_mask = (acl_updated > 0.75) & (mcl > 0.75)
        if triad_mask.any():
            mm = out["Medial Meniscus"].to_numpy(np.float64)
            out.loc[triad_mask, "Medial Meniscus"] = mm[triad_mask] + 0.04 * (
                acl_updated[triad_mask] * mcl[triad_mask]
            )

        # 3. Massive joint effusion -> Baker's cyst & synovitis distension
        effusion = out["Effusion"].to_numpy(np.float64)
        eff_mask = effusion > 0.85
        if eff_mask.any():
            baker = out["Baker's"].to_numpy(np.float64)
            synovitis = out["Synovitis"].to_numpy(np.float64)
            out.loc[eff_mask, "Baker's"] = baker[eff_mask] + 0.03 * (effusion[eff_mask] - 0.85)
            out.loc[eff_mask, "Synovitis"] = synovitis[eff_mask] + 0.03 * (effusion[eff_mask] - 0.85)

        # 4. Tricompartmental osteoarthritis coupling (Medial OA + Lateral OA -> PF OA)
        med_oa = out["Medial OA"].to_numpy(np.float64)
        lat_oa = out["Lateral OA"].to_numpy(np.float64)
        oa_mask = (med_oa > 0.80) & (lat_oa > 0.80)
        if oa_mask.any():
            pf_oa = out["PF OA"].to_numpy(np.float64)
            out.loc[oa_mask, "PF OA"] = pf_oa[oa_mask] + 0.03 * (med_oa[oa_mask] * lat_oa[oa_mask])

        if self.rank_normalize:
            out[self.labels] = out[self.labels].rank(method="average", pct=True)

        return out
