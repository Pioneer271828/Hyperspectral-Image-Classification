"""Cross-sensor & cross-scene unsupervised domain adaptation (UDA) suite for Paper 2.

Implements six same-backbone cross-domain methods (all strictly unsupervised on
the target domain — zero target labels used during training or selection):
1. Source-Only (zero-shot direct transfer)
2. AdaBN (Li et al., PR 2018 — target BatchNorm statistics adaptation)
3. Deep CORAL (Sun & Saenko, ECCV 2016 — second-order covariance alignment)
4. DAN / MK-MMD (Long et al., ICML 2015 — multi-kernel MMD alignment)
5. DANN (Ganin et al., JMLR 2016 — gradient-reversal domain-adversarial alignment)
6. WSP-CGA (Proposed: Wavelength-Aware Spectral-Prototype & Confidence-Gated Adaptation)

All frozen repository modules (model/, loadData/, configs/experiments/) stay untouched.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ALL_UDA_METHODS = ("Source-Only", "AdaBN", "Deep-CORAL", "DAN-MMD", "DANN", "WSP-CGA")

METHOD_PROVENANCE: Dict[str, Dict[str, str]] = {
    "Source-Only": {"venue": "Baseline", "provenance": "zero_shot_direct_transfer"},
    "AdaBN": {"venue": "PR 2018", "provenance": "independent_pytorch_from_paper"},
    "Deep-CORAL": {"venue": "ECCV 2016", "provenance": "independent_pytorch_from_paper"},
    "DAN-MMD": {"venue": "ICML 2015", "provenance": "independent_pytorch_from_paper"},
    "DANN": {"venue": "JMLR 2016", "provenance": "independent_pytorch_from_paper"},
    "WSP-CGA": {"venue": "Proposed (Paper 2)", "provenance": "original_paper2_method"},
}


# ---------------------------------------------------------------------------
# Official shared-class taxonomies for real LXC cross-scene & cross-sensor pairs
# ---------------------------------------------------------------------------
# Pair 1: WHU-Hi-LongKou (9 cls, 270 bands) <-> WHU-Hi-HongHu (22 cls, 270 bands)
WHU_SHARED_CLASS_NAMES = (
    "Cotton",
    "Built-up (Roads/Houses)",
    "Broad-leaf Crops",
    "Other Crops/Vegetation",
)
WHU_LONGKOU_TO_SHARED = {
    2: 1,                          # Cotton
    8: 2,                          # Roads and houses
    4: 3, 5: 3,                    # Broad-leaf / Narrow-leaf soybean
    1: 4, 3: 4, 6: 4, 9: 4,        # Corn, Sesame, Rice, Mixed weed
}
WHU_HONGHU_TO_SHARED = {
    4: 1,                                                  # Cotton
    1: 2, 2: 2,                                            # Red roof, Road
    6: 3, 7: 3, 9: 3, 10: 3, 11: 3, 12: 3, 13: 3, 21: 3,   # Rape, Cabbages, Brassicas, Broad bean
    5: 4, 8: 4, 14: 4, 15: 4, 16: 4, 17: 4, 18: 4, 19: 4, 20: 4, 22: 4,  # Other crops & trees
}

# Pair 2: PaviaU (ROSIS, 103 bands, 471-856 nm) <-> Xuzhou (HySpex, 436 bands, 415-2508 nm)
PU_XZ_SHARED_CLASS_NAMES = (
    "Trees",
    "Bare Soil/Land",
    "Impervious Built-up",
    "Meadows/Crops",
)
PAVIAU_TO_SHARED = {
    4: 1,              # Trees
    6: 2,              # Bare Soil
    1: 3, 7: 3, 8: 3,  # Asphalt, Bitumen, Bricks
    2: 4,              # Meadows
}
XUZHOU_TO_SHARED = {
    6: 1,              # Trees
    1: 2, 7: 2,        # Bareland 1, Bareland 2
    4: 3, 9: 3,        # Cement, Red-tiles
    5: 4, 8: 4,        # Crops-1, Crops-2
}


def remap_labels(gt_2d: np.ndarray, mapping: Dict[int, int]) -> np.ndarray:
    """Remap raw 1-indexed ground-truth labels to shared 1-indexed taxonomy (0 = unmapped/bg)."""
    out = np.zeros_like(gt_2d, dtype=np.int64)
    for src_cls, dst_cls in mapping.items():
        out[gt_2d == src_cls] = dst_cls
    return out


def resample_cube_gaussian_srf(
    cube: np.ndarray,
    src_wavelengths_nm: np.ndarray,
    dst_wavelengths_nm: np.ndarray,
    fwhm_nm: float = 8.0,
) -> np.ndarray:
    """Physically grounded Gaussian Spectral Response Function (SRF) resampling."""
    sigma = fwhm_nm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    diff = dst_wavelengths_nm[:, None] - src_wavelengths_nm[None, :]  # (C_dst, C_src)
    weights = np.exp(-0.5 * (diff / max(sigma, 1e-6)) ** 2).astype(np.float32)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    h, w, c_src = cube.shape
    flat = cube.reshape(h * w, c_src).astype(np.float32)
    return (flat @ weights.T).reshape(h, w, dst_wavelengths_nm.size).astype(np.float32)


def build_wavelength_projection_matrix(
    wavelengths_nm: np.ndarray,
    anchor_min_nm: float = 450.0,
    anchor_max_nm: float = 900.0,
    num_anchors: int = 64,
    sigma_nm: float = 12.0,
) -> torch.Tensor:
    """Project arbitrary sensor bands onto a shared physical wavelength RBF grid."""
    anchors = np.linspace(anchor_min_nm, anchor_max_nm, num_anchors, dtype=np.float32)
    wl = np.asarray(wavelengths_nm, dtype=np.float32)
    diff = anchors[:, None] - wl[None, :]  # (K, C)
    w = np.exp(-0.5 * (diff / sigma_nm) ** 2).astype(np.float32)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
    return torch.from_numpy(w)  # (K, C)


# ---------------------------------------------------------------------------
# Shared Wavelength-Continuous Spectral-Spatial Backbone (fair across all 6 UDA methods)
# ---------------------------------------------------------------------------
class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


class WavelengthSpectralSpatialNet(nn.Module):
    """Shared cross-sensor encoder + classifier operating on continuous wavelength-aligned patches."""

    def __init__(
        self,
        num_anchors: int = 64,
        feat_dim: int = 128,
        num_classes: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_anchors = num_anchors
        self.feat_dim = feat_dim
        self.num_classes = num_classes

        self.spectral_stem = nn.Sequential(
            nn.Conv2d(num_anchors, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 96, kernel_size=3, padding=1, groups=96, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(96, feat_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.feat_bn = nn.BatchNorm1d(feat_dim)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(feat_dim, num_classes)

    def extract_features(self, x_aligned: torch.Tensor) -> torch.Tensor:
        # x_aligned: (B, K, P, P)
        h = self.spectral_stem(x_aligned)
        h = self.block1(h)
        h = self.block2(h)
        f = self.pool(h).flatten(1)
        return self.feat_bn(f)

    def forward(self, x_aligned: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.extract_features(x_aligned)
        logits = self.classifier(self.drop(feat))
        return logits, feat


class DomainDiscriminator(nn.Module):
    def __init__(self, feat_dim: int = 128, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat).squeeze(-1)


class TargetSpectralCalibrator(nn.Module):
    """Lightweight residual affine spectral-shift calibrator initialized at exact identity."""

    def __init__(self, num_anchors: int = 64) -> None:
        super().__init__()
        self.delta_scale = nn.Parameter(torch.zeros(1, num_anchors, 1, 1))
        self.delta_bias = nn.Parameter(torch.zeros(1, num_anchors, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + 0.5 * torch.tanh(self.delta_scale)) + 0.5 * torch.tanh(self.delta_bias)

    def reg_loss(self) -> torch.Tensor:
        return self.delta_scale.pow(2).mean() + self.delta_bias.pow(2).mean()


# ---------------------------------------------------------------------------
# Alignment Losses: CORAL, MK-MMD, and WSP-CGA Prototype + Confidence-Gated Loss
# ---------------------------------------------------------------------------
def coral_loss(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Deep CORAL second-order covariance alignment loss (Sun & Saenko, ECCV 2016)."""
    d = src.shape[1]
    ns, nt = src.shape[0], tgt.shape[0]
    if ns < 2 or nt < 2:
        return src.new_tensor(0.0)
    src_c = src - src.mean(dim=0, keepdim=True)
    tgt_c = tgt - tgt.mean(dim=0, keepdim=True)
    cov_s = (src_c.t() @ src_c) / (ns - 1)
    cov_t = (tgt_c.t() @ tgt_c) / (nt - 1)
    return (cov_s - cov_t).pow(2).sum() / (4.0 * d * d)


def mk_mmd_loss(
    src: torch.Tensor,
    tgt: torch.Tensor,
    kernel_mul: float = 2.0,
    kernel_num: int = 5,
) -> torch.Tensor:
    """Multi-Kernel Gaussian RBF MMD loss (Long et al., ICML 2015)."""
    ns, nt = src.shape[0], tgt.shape[0]
    if ns < 2 or nt < 2:
        return src.new_tensor(0.0)
    total = torch.cat([src, tgt], dim=0)
    dist2 = torch.cdist(total, total, p=2).pow(2)
    bandwidth = dist2.detach().sum() / max(1, (ns + nt) * (ns + nt - 1))
    bandwidth = bandwidth.clamp_min(1e-4)
    bandwidth /= kernel_mul ** (kernel_num // 2)
    kernels = sum(
        torch.exp(-dist2 / (bandwidth * (kernel_mul ** i)).clamp_min(1e-5))
        for i in range(kernel_num)
    )
    xx = kernels[:ns, :ns].mean()
    yy = kernels[ns:, ns:].mean()
    xy = kernels[:ns, ns:].mean()
    return (xx + yy - 2.0 * xy).clamp_min(0.0)


def wsp_cga_losses(
    src_feat: torch.Tensor,
    src_y: torch.Tensor,
    tgt_feat: torch.Tensor,
    tgt_logits: torch.Tensor,
    src_proto: torch.Tensor,
    num_classes: int,
    *,
    conf_threshold: float = 0.75,
    ema_momentum: float = 0.9,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized, zero-GPU-sync WSP-CGA prototype alignment, confidence-gated ST, and diversity loss."""
    sf_norm = F.normalize(src_feat, dim=1)
    tf_norm = F.normalize(tgt_feat, dim=1)

    # 1. Vectorized EMA update of source class prototypes (zero host syncs)
    src_oh = F.one_hot(src_y, num_classes=num_classes).float()  # (B, C)
    src_cnt = src_oh.sum(dim=0, keepdim=True).t()  # (C, 1)
    src_sum = src_oh.t() @ sf_norm.detach()  # (C, D)
    has_src = (src_cnt > 0.5).float()
    batch_proto = F.normalize(src_sum / src_cnt.clamp_min(1.0), dim=1)
    prev_init = (src_proto.abs().sum(dim=1, keepdim=True) > 1e-6).float()
    blended = F.normalize(ema_momentum * src_proto + (1.0 - ema_momentum) * batch_proto, dim=1)
    updated = prev_init * blended + (1.0 - prev_init) * batch_proto
    new_proto = (has_src * updated + (1.0 - has_src) * src_proto).detach()

    probs_t = F.softmax(tgt_logits, dim=1)
    conf, pseudo_y = probs_t.max(dim=1)

    # 2. Vectorized class-conditional prototype alignment (soft confidence-weighted target -> source)
    weights = probs_t * (conf >= 0.5).float().unsqueeze(1)  # (B, C)
    w_sum = weights.sum(dim=0, keepdim=True).t()  # (C, 1)
    tgt_proto = F.normalize((weights.t() @ tf_norm) / w_sum.clamp_min(1e-3), dim=1)  # (C, D)
    active_mask = ((w_sum > 1e-3) & (new_proto.abs().sum(dim=1, keepdim=True) > 1e-6)).float().squeeze(1)
    per_cls_sq = (tgt_proto - new_proto).pow(2).sum(dim=1)  # (C,)
    proto_loss = (per_cls_sq * active_mask).sum() / active_mask.sum().clamp_min(1.0)

    # 3. Vectorized confidence-gated self-training (zero host syncs)
    high_mask = (conf >= conf_threshold).float()
    per_sample_ce = F.cross_entropy(tgt_logits, pseudo_y, reduction="none")
    st_loss = (per_sample_ce * high_mask).sum() / high_mask.sum().clamp_min(1.0)

    # 4. Marginal entropy (class-balance diversity) regularization preventing single-class collapse
    mean_p = probs_t.mean(dim=0).clamp_min(1e-6)
    marginal_entropy = -(mean_p * mean_p.log()).sum()
    div_loss = (math.log(num_classes) - marginal_entropy).clamp_min(0.0)

    return proto_loss, st_loss, div_loss, new_proto


def normalize_spectral_patch(x: torch.Tensor) -> torch.Tensor:
    """Per-pixel spectral z-normalization to suppress cross-sensor gain/offset shifts."""
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True).clamp_min(1e-4)
    return (x - mean) / std
