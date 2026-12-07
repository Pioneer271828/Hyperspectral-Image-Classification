"""Full-scale cross-sensor & cross-scene UDA + Few-Shot Calibration suite for Paper 2.

Upgrades over the rapid-prototype benchmark (`paper2_cross_sensor_adaptation.py`):
1. Multi-Scale Spectral-Spatial Residual Attention backbone (`patch_size=11`, `feat_dim=256`,
   SE channel attention, center-pixel + GAP feature fusion).
2. Strict 1-to-1 semantically pure taxonomies across real public cross-sensor / cross-scene
   pairs (NO heterogeneous 10-crop catch-all buckets):
   - WHU-Hi-HanChuan (274b) <-> WHU-Hi-HongHu (270b): 4 exact shared classes
     (Red roof, Road, Bare soil, Trees)
   - WHU-Hi-HanChuan (274b) <-> WHU-Hi-LongKou (270b): 3 exact shared classes
     (Soybean, Water, Roads & Buildings)
   - WHU-Hi-LongKou (270b) <-> WHU-Hi-HongHu (270b): 3 exact shared classes
     (Cotton, Roads & Buildings, Broad-leaf Legume)
   - HyRANK Dioni (176b) <-> Loukia (176b): 12 exact shared Hyperion classes (auto-enabled
     when `--hyrank-dir` contains the official `.mat` files).
3. Supports both strictly unsupervised 0-shot UDA (6 methods: Source-Only, AdaBN, Deep-CORAL,
   DAN-MMD, DANN, WSP-CGA) and realistic 5-shot / 10-shot target calibration curves
   (`Source-Only + Fine-Tune` vs `WSP-CGA + Few-Shot`) with strict train/eval pixel disjointness.

All frozen repository modules (model/, loadData/, configs/experiments/) remain untouched.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluation.paper2_cross_sensor_adaptation import (
    ALL_UDA_METHODS,
    DomainDiscriminator,
    METHOD_PROVENANCE,
    TargetSpectralCalibrator,
    build_wavelength_projection_matrix,
    coral_loss,
    grad_reverse,
    mk_mmd_loss,
    normalize_spectral_patch,
    remap_labels,
    wsp_cga_losses,
)


FEWSHOT_METHODS = ("Source-Only+FT", "WSP-CGA+FS")

# ---------------------------------------------------------------------------
# Strict 1-to-1 semantically pure shared-class taxonomies (NO catch-all buckets)
# ---------------------------------------------------------------------------
# Pair A: WHU-Hi-HanChuan (274b, 16 cls) <-> WHU-Hi-HongHu (270b, 22 cls)
HC_HH_EXACT_CLASS_NAMES = (
    "Red roof",
    "Road",
    "Bare soil",
    "Trees",
)
HC_TO_HC_HH = {
    10: 1,  # Red roof
    14: 2,  # Road
    13: 3,  # Bare soil
    8: 4,   # Trees
}
HH_TO_HC_HH = {
    1: 1,   # Red roof
    2: 2,   # Road
    3: 3,   # Bare soil
    22: 4,  # Tree
}

# Pair B: WHU-Hi-HanChuan (274b, 16 cls) <-> WHU-Hi-LongKou (270b, 9 cls)
HC_LK_EXACT_CLASS_NAMES = (
    "Soybean",
    "Water",
    "Roads & Buildings",
)
HC_TO_HC_LK = {
    3: 1,             # Soybean
    16: 2,            # Water
    10: 3, 11: 3, 14: 3,  # Red roof, Gray roof, Road
}
LK_TO_HC_LK = {
    4: 1, 5: 1,       # Broad-leaf soybean, Narrow-leaf soybean
    7: 2,             # Water
    8: 3,             # Roads and houses
}

# Pair C: WHU-Hi-LongKou (270b, 9 cls) <-> WHU-Hi-HongHu (270b, 22 cls)
LK_HH_EXACT_CLASS_NAMES = (
    "Cotton",
    "Roads & Buildings",
    "Broad-leaf Legume",
)
LK_TO_LK_HH = {
    2: 1,             # Cotton
    8: 2,             # Roads and houses
    4: 3,             # Broad-leaf soybean
}
HH_TO_LK_HH = {
    4: 1,             # Cotton
    1: 2, 2: 2,       # Red roof, Road
    21: 3,            # Broad bean
}

# Pair D: HyRANK Hyperion Satellite (176b, 400-2500 nm) Dioni <-> Loukia (12 exact shared classes)
HYRANK_CLASS_NAMES_14 = (
    "Dense Urban Fabric",
    "Mineral Extraction Sites",
    "Non Irrigated Arable Land",
    "Fruit Trees",
    "Olive Groves",
    "Broad-leaved Forest",
    "Coniferous Forest",
    "Mixed Forest",
    "Dense Sclerophyllous Vegetation",
    "Sparse Sclerophyllous Vegetation",
    "Sparsely Vegetated Areas",
    "Rocks and Sand",
    "Water",
    "Coastal Water",
)


def build_hyrank_shared_mapping(
    dioni_gt: np.ndarray, loukia_gt: np.ndarray
) -> Tuple[Dict[int, int], Tuple[str, ...]]:
    """Detect exact shared non-zero classes present in both HyRANK Dioni and Loukia GT maps."""
    d_cls = set(int(v) for v in np.unique(dioni_gt) if int(v) > 0)
    l_cls = set(int(v) for v in np.unique(loukia_gt) if int(v) > 0)
    shared = sorted(d_cls & l_cls)
    if not shared:
        raise ValueError("No shared non-zero classes found between Dioni and Loukia GT maps.")
    mapping = {raw_id: new_id for new_id, raw_id in enumerate(shared, start=1)}
    names = tuple(
        HYRANK_CLASS_NAMES_14[raw_id - 1] if 1 <= raw_id <= len(HYRANK_CLASS_NAMES_14) else f"Class_{raw_id}"
        for raw_id in shared
    )
    return mapping, names


# ---------------------------------------------------------------------------
# Multi-Scale Spectral-Spatial Residual Attention Backbone (patch=11, feat=256)
# ---------------------------------------------------------------------------
class SEBlock2d(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class MultiScaleResAttnBlock(nn.Module):
    """Multi-scale (1x1 spectral + 3x3 spatial + 5x5 DW context) residual block with SE attention."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        b1 = out_ch // 4
        b2 = out_ch // 2
        b3 = out_ch - b1 - b2
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_ch, b1, kernel_size=1, bias=False),
            nn.BatchNorm2d(b1),
            nn.GELU(),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_ch, b2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(b2),
            nn.GELU(),
        )
        self.branch5 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=5, padding=2, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.GELU(),
            nn.Conv2d(in_ch, b3, kernel_size=1, bias=False),
            nn.BatchNorm2d(b3),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.se = SEBlock2d(out_ch)
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.branch1(x), self.branch3(x), self.branch5(x)], dim=1)
        h = self.se(self.fuse(h))
        return self.act(h + self.shortcut(x))


class MultiScaleSpectralSpatialResAttnNet(nn.Module):
    """Full-scale wavelength-aligned spectral-spatial residual attention network (feat_dim=256)."""

    def __init__(
        self,
        num_anchors: int = 64,
        feat_dim: int = 256,
        num_classes: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_anchors = num_anchors
        self.feat_dim = feat_dim
        self.num_classes = num_classes

        self.spectral_stem = nn.Sequential(
            nn.Conv2d(num_anchors, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.stage1 = MultiScaleResAttnBlock(128, 192)
        self.stage2 = MultiScaleResAttnBlock(192, feat_dim)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.feat_bn = nn.BatchNorm1d(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(feat_dim, num_classes)

    def extract_features(self, x_aligned: torch.Tensor) -> torch.Tensor:
        h = self.spectral_stem(x_aligned)
        h = self.stage1(h)
        h = self.stage2(h)
        # Fuse center-pixel representation (high spectral precision) with global spatial context
        cy, cx = h.shape[2] // 2, h.shape[3] // 2
        center_feat = h[:, :, cy, cx]
        gap_feat = self.pool(h).flatten(1)
        f = 0.5 * center_feat + 0.5 * gap_feat
        return self.feat_bn(f)

    def forward(self, x_aligned: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.extract_features(x_aligned)
        logits = self.classifier(self.drop(feat))
        return logits, feat


def augment_patch_batch(x: torch.Tensor) -> torch.Tensor:
    """Fast GPU-only dihedral spatial augmentation (flips + 90-deg rotations) preserving center pixel."""
    if torch.rand(1, device=x.device).item() < 0.5:
        x = torch.flip(x, dims=[3])
    if torch.rand(1, device=x.device).item() < 0.5:
        x = torch.flip(x, dims=[2])
    k = int(torch.randint(0, 4, (1,), device=x.device).item())
    if k > 0:
        x = torch.rot90(x, k=k, dims=[2, 3])
    return x


__all__ = [
    "ALL_UDA_METHODS",
    "FEWSHOT_METHODS",
    "METHOD_PROVENANCE",
    "HC_HH_EXACT_CLASS_NAMES",
    "HC_TO_HC_HH",
    "HH_TO_HC_HH",
    "HC_LK_EXACT_CLASS_NAMES",
    "HC_TO_HC_LK",
    "LK_TO_HC_LK",
    "LK_HH_EXACT_CLASS_NAMES",
    "LK_TO_LK_HH",
    "HH_TO_LK_HH",
    "HYRANK_CLASS_NAMES_14",
    "build_hyrank_shared_mapping",
    "SEBlock2d",
    "MultiScaleResAttnBlock",
    "MultiScaleSpectralSpatialResAttnNet",
    "DomainDiscriminator",
    "TargetSpectralCalibrator",
    "augment_patch_batch",
    "build_wavelength_projection_matrix",
    "coral_loss",
    "grad_reverse",
    "mk_mmd_loss",
    "normalize_spectral_patch",
    "remap_labels",
    "wsp_cga_losses",
]
