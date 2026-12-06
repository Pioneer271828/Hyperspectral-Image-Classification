"""Six representative external SOTA baselines for Paper 1 same-protocol benchmarking.

All six models are clean, independent pure-PyTorch implementations (with WFCG
faithfully mirroring ``model/WFCG.py`` while replacing the O(N^2 * F) dense
concatenation in GAT with the algebraically identical O(N^2) linear score
decomposition so large superpixel graphs such as HongHu N=4418 fit in 24 GB
VRAM). Existing repository models and defaults are never modified.

Provenance summary (see docs/guides/reference-code-reuse.md):
- HybridSN: Roy et al., IEEE GRSL 2020 (independent PyTorch implementation)
- WFCG: Dong et al., IEEE TGRS 2022 (faithful adapter to repo ``model/WFCG.py``)
- SpectralFormer: Hong et al., IEEE TGRS 2022 (independent PyTorch implementation, GSE + CAF)
- SSFTT: Sun et al., IEEE TGRS 2022 (independent PyTorch implementation, Conv3D/2D + Tokenizer + ViT)
- GAHT: Mei et al., IEEE TGRS 2022 (independent PyTorch implementation, GPE + Hierarchical ViT)
- MambaHSI: Li et al., IEEE TGRS 2024 (independent pure-PyTorch Spatial-Spectral Selective SSM;
  ``mamba_ssm`` is not installed in the target LXC environment)
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


PATCH_MODELS = ("HybridSN", "SpectralFormer", "SSFTT", "GAHT")
FULL_SCENE_MODELS = ("WFCG", "MambaHSI")
ALL_SOTA_MODELS = ("HybridSN", "WFCG", "SpectralFormer", "SSFTT", "GAHT", "MambaHSI")

MODEL_PROVENANCE: Dict[str, Dict[str, str]] = {
    "HybridSN": {
        "venue": "IEEE GRSL 2020",
        "paradigm": "patch_3d_2d_cnn",
        "provenance": "independent_pytorch_from_paper",
    },
    "WFCG": {
        "venue": "IEEE TGRS 2022",
        "paradigm": "full_scene_superpixel_gat_cnn",
        "provenance": "faithful_adapter_of_repo_model_WFCG",
    },
    "SpectralFormer": {
        "venue": "IEEE TGRS 2022",
        "paradigm": "patch_spectral_transformer_caf",
        "provenance": "independent_pytorch_from_paper",
    },
    "SSFTT": {
        "venue": "IEEE TGRS 2022",
        "paradigm": "patch_cnn_tokenizer_transformer",
        "provenance": "independent_pytorch_from_paper",
    },
    "GAHT": {
        "venue": "IEEE TGRS 2022",
        "paradigm": "patch_group_hierarchical_transformer",
        "provenance": "independent_pytorch_from_paper",
    },
    "MambaHSI": {
        "venue": "IEEE TGRS 2024",
        "paradigm": "full_scene_spatial_spectral_ssm",
        "provenance": "independent_pure_pytorch_selective_ssm_no_mamba_ssm",
    },
}


# ---------------------------------------------------------------------------
# 1. HybridSN (IEEE GRSL 2020)
# ---------------------------------------------------------------------------
class HybridSN(nn.Module):
    """3D-2D hybrid CNN with end-to-end 1x1 spectral projection (zero test leakage)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: int = 11,
        spectral_dim: int = 30,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.patch_size = patch_size

        self.spectral_proj = nn.Sequential(
            nn.Conv2d(in_channels, spectral_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(spectral_dim),
            nn.ReLU(inplace=True),
        )
        self.conv3d_1 = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(7, 3, 3), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True),
        )
        self.conv3d_2 = nn.Sequential(
            nn.Conv3d(8, 16, kernel_size=(5, 3, 3), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
        )
        self.conv3d_3 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )
        rem_spectral = spectral_dim - 6 - 4 - 2  # 18
        self.conv2d = nn.Sequential(
            nn.Conv2d(32 * rem_spectral, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((3, 3))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 9, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, P, P)
        x = self.spectral_proj(x)
        x = x.unsqueeze(1)  # (B, 1, D, P, P)
        x = self.conv3d_1(x)
        x = self.conv3d_2(x)
        x = self.conv3d_3(x)
        b, ch, d, h, w = x.shape
        x = x.reshape(b, ch * d, h, w)
        x = self.conv2d(x)
        x = self.pool(x)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# 2. WFCG (IEEE TGRS 2022) — faithful memory-safe adapter to model/WFCG.py
# ---------------------------------------------------------------------------
class _CAMModule(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        flat = x.reshape(b, c, -1)
        # Scale by 1/sqrt(H*W) for numerical stability across large scenes while
        # preserving channel-wise attention structure of model/WFCG.py.
        scale = math.sqrt(max(1, h * w))
        energy = torch.bmm(flat, flat.transpose(1, 2)) / scale
        energy_new = energy.max(dim=-1, keepdim=True).values - energy
        attn = F.softmax(energy_new, dim=-1)
        out = torch.bmm(attn, flat).reshape(b, c, h, w)
        return self.gamma * out + x


class _SSConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(in_ch)
        self.point_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.act1 = nn.LeakyReLU()
        self.depth_conv = nn.Conv2d(
            out_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2, groups=out_ch
        )
        self.act2 = nn.LeakyReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.point_conv(self.bn(x)))
        return self.act2(self.depth_conv(out))


class _EfficientGATLayer(nn.Module):
    """Algebraically identical GAT layer using a1^T Wh_i + a2^T Wh_j (O(N^2) memory)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dropout: float = 0.4,
        alpha: float = 0.2,
        concat: bool = True,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.concat = concat
        self.W = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.W, gain=1.414)
        self.a_src = nn.Parameter(torch.empty(out_features, 1))
        self.a_dst = nn.Parameter(torch.empty(out_features, 1))
        nn.init.xavier_uniform_(self.a_src, gain=1.414)
        nn.init.xavier_uniform_(self.a_dst, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(alpha)

    def forward(self, h: torch.Tensor, adj_mask: torch.Tensor) -> torch.Tensor:
        wh = torch.mm(h, self.W)  # (N, F)
        f1 = torch.mm(wh, self.a_src)  # (N, 1)
        f2 = torch.mm(wh, self.a_dst)  # (N, 1)
        e = self.leakyrelu(f1 + f2.t())  # (N, N)
        e = e.masked_fill(~adj_mask, -1e9)
        attn = F.softmax(e, dim=1)
        attn = F.dropout(attn, p=self.dropout, training=self.training)
        h_prime = torch.mm(attn, wh)
        return F.elu(h_prime) if self.concat else h_prime


class WFCGBaseline(nn.Module):
    """Faithful full-scene WFCG (Dong et al., IEEE TGRS 2022) matching model/WFCG.py."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        Q: torch.Tensor,
        A: torch.Tensor,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        # Store Q in exact sparse index form so large scenes (e.g. HongHu 446k x 4418)
        # use ~10 MB instead of >14 GB while remaining algebraically identical to Q @ H.
        Q_sp = Q.coalesce() if Q.is_sparse else Q.float().to_sparse().coalesce()
        self.num_superpixels = int(Q_sp.shape[1])
        q_rows = Q_sp.indices()[0].long().contiguous()
        q_cols = Q_sp.indices()[1].long().contiguous()
        q_vals = Q_sp.values().float().contiguous()
        col_sum = torch.zeros(self.num_superpixels, dtype=torch.float32, device=q_vals.device)
        col_sum.index_add_(0, q_cols, q_vals)
        q_norm_vals = (q_vals / col_sum.clamp_min(1e-8)[q_cols]).contiguous()
        self.register_buffer("q_rows", q_rows)
        self.register_buffer("q_cols", q_cols)
        self.register_buffer("q_vals", q_vals)
        self.register_buffer("q_norm_vals", q_norm_vals)

        A_dense = A.to_dense().float() if A.is_sparse else A.float()
        adj_mask = (A_dense > 0) | torch.eye(A_dense.shape[0], dtype=torch.bool, device=A_dense.device)
        self.register_buffer("adj_mask", adj_mask)

        self.cnn_denoise = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, 128, kernel_size=1),
            nn.LeakyReLU(),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 128, kernel_size=1),
            nn.LeakyReLU(),
        )
        self.cnn_branch = nn.Sequential(
            _CAMModule(128),
            _SSConv(128, 128, kernel_size=3),
            _CAMModule(128),
            _SSConv(128, 64, kernel_size=5),
        )
        self.gat_heads = nn.ModuleList(
            [_EfficientGATLayer(128, 30, dropout=dropout, alpha=0.2, concat=True) for _ in range(4)]
        )
        self.gat_out = _EfficientGATLayer(120, 64, dropout=dropout, alpha=0.2, concat=False)
        self.gat_dropout = dropout

        self.linear1 = nn.Linear(64, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.act1 = nn.LeakyReLU()
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (H, W, C)
        h, w, _ = x.shape
        x_nchw = x.permute(2, 0, 1).unsqueeze(0)
        clean = self.cnn_denoise(x_nchw)  # (1, 128, H, W)
        clean_flat = clean.squeeze(0).permute(1, 2, 0).reshape(h * w, 128)

        sp = torch.zeros(
            (self.num_superpixels, clean_flat.shape[1]),
            device=clean_flat.device,
            dtype=clean_flat.dtype,
        )
        sp.index_add_(0, self.q_cols, clean_flat[self.q_rows] * self.q_norm_vals.unsqueeze(1))
        cnn_feat = self.cnn_branch(clean).squeeze(0).permute(1, 2, 0).reshape(h * w, 64)

        sp_in = F.dropout(sp, p=self.gat_dropout, training=self.training)
        sp_h = torch.cat([head(sp_in, self.adj_mask) for head in self.gat_heads], dim=1)
        sp_h = F.dropout(sp_h, p=self.gat_dropout, training=self.training)
        sp_out = F.elu(self.gat_out(sp_h, self.adj_mask))

        gat_feat = torch.zeros(
            (h * w, sp_out.shape[1]),
            device=sp_out.device,
            dtype=sp_out.dtype,
        )
        gat_feat.index_add_(0, self.q_rows, sp_out[self.q_cols] * self.q_vals.unsqueeze(1))
        gat_feat = self.act1(self.bn1(self.linear1(gat_feat)))
        fused = 0.05 * cnn_feat + 0.95 * gat_feat
        return self.classifier(fused)


# ---------------------------------------------------------------------------
# 3. SpectralFormer (IEEE TGRS 2022) — GSE + Cross-Layer Adaptive Fusion
# ---------------------------------------------------------------------------
class _TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class SpectralFormer(nn.Module):
    """Group-wise Spectral Embedding (GSE) + Cross-Layer Adaptive Fusion (CAF)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: int = 7,
        dim: int = 64,
        depth: int = 5,
        num_heads: int = 4,
        mlp_dim: int = 128,
        num_groups: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.num_groups = min(num_groups, in_channels)

        # Spatial neighborhood aggregation per spectral band (depthwise conv + GAP -> (B, C))
        self.spatial_agg = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        # Group-wise Spectral Embedding via 1D conv along spectral axis
        kernel = max(3, (in_channels // self.num_groups) * 2 + 1)
        self.gse_conv = nn.Conv1d(1, dim, kernel_size=kernel, padding=kernel // 2)
        self.gse_pool = nn.AdaptiveAvgPool1d(self.num_groups)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_groups + 1, dim) * 0.02)
        self.emb_drop = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [_TransformerBlock(dim, num_heads, mlp_dim, dropout=dropout) for _ in range(depth)]
        )
        # Cross-Layer Adaptive Fusion (CAF): fuse layer l with layer l-2 for l >= 2
        self.caf_weights = nn.ParameterList(
            [nn.Parameter(torch.tensor([0.5, 0.5])) for _ in range(max(0, depth - 2))]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, P, P)
        b = x.shape[0]
        spec = self.spatial_agg(x).squeeze(-1).squeeze(-1).unsqueeze(1)  # (B, 1, C)
        tokens = self.gse_pool(self.gse_conv(spec)).transpose(1, 2)  # (B, G, dim)
        cls = self.cls_token.expand(b, -1, -1)
        tokens = self.emb_drop(torch.cat([cls, tokens], dim=1) + self.pos_emb)

        history = []
        for idx, layer in enumerate(self.layers):
            tokens = layer(tokens)
            if idx >= 2:
                w = F.softmax(self.caf_weights[idx - 2], dim=0)
                tokens = w[0] * tokens + w[1] * history[idx - 2]
            history.append(tokens)

        return self.head(self.norm(tokens[:, 0]))


# ---------------------------------------------------------------------------
# 4. SSFTT (IEEE TGRS 2022) — Spectral-Spatial Feature Tokenization Transformer
# ---------------------------------------------------------------------------
class SSFTT(nn.Module):
    """3D+2D Conv stem -> Gaussian-initialized Feature Tokenizer -> Transformer."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: int = 11,
        spectral_dim: int = 30,
        num_tokens: int = 4,
        dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        mlp_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.patch_size = patch_size

        self.spectral_proj = nn.Sequential(
            nn.Conv2d(in_channels, spectral_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(spectral_dim),
            nn.ReLU(inplace=True),
        )
        self.conv3d = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True),
        )
        self.conv2d = nn.Sequential(
            nn.Conv2d(8 * spectral_dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        # Semantic Feature Tokenizer (W_A, W_V)
        self.token_wA = nn.Parameter(torch.empty(1, num_tokens, dim))
        self.token_wV = nn.Parameter(torch.empty(1, dim, dim))
        nn.init.xavier_normal_(self.token_wA)
        nn.init.xavier_normal_(self.token_wV)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_emb = nn.Parameter(torch.randn(1, num_tokens + 1, dim) * 0.02)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [_TransformerBlock(dim, num_heads, mlp_dim, dropout=dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, P, P)
        b = x.shape[0]
        x = self.spectral_proj(x).unsqueeze(1)
        x = self.conv3d(x)
        x = x.reshape(b, -1, x.shape[-2], x.shape[-1])
        x = self.conv2d(x)  # (B, dim, P, P)
        x = x.flatten(2).transpose(1, 2)  # (B, P*P, dim)

        wa = torch.matmul(x, self.token_wA.transpose(1, 2)).transpose(1, 2)  # (B, T, P*P)
        wa = F.softmax(wa, dim=-1)
        wv = torch.matmul(x, self.token_wV)  # (B, P*P, dim)
        tokens = torch.bmm(wa, wv)  # (B, T, dim)

        cls = self.cls_token.expand(b, -1, -1)
        tokens = self.dropout(torch.cat([cls, tokens], dim=1) + self.pos_emb)
        for blk in self.blocks:
            tokens = blk(tokens)
        return self.head(self.norm(tokens[:, 0]))


# ---------------------------------------------------------------------------
# 5. GAHT (IEEE TGRS 2022) — Group-Aware Hierarchical Transformer
# ---------------------------------------------------------------------------
class _GroupAwareStage(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_heads: int,
        stride: int = 1,
        groups: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        g = math.gcd(in_dim, out_dim)
        g = min(groups, g) if g > 0 else 1
        self.gpe = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=3, stride=stride, padding=1, groups=g, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            nn.Conv2d(out_dim, out_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )
        self.norm1 = nn.LayerNorm(out_dim)
        self.attn = nn.MultiheadAttention(out_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(out_dim)
        self.ffn_fc1 = nn.Linear(out_dim, out_dim * 2)
        self.ffn_dw = nn.Conv2d(out_dim * 2, out_dim * 2, kernel_size=3, padding=1, groups=out_dim * 2)
        self.ffn_fc2 = nn.Linear(out_dim * 2, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.gpe(x)  # (B, C, H, W)
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        t_norm = self.norm1(tokens)
        attn_out, _ = self.attn(t_norm, t_norm, t_norm, need_weights=False)
        tokens = tokens + self.drop(attn_out)

        ffn = self.ffn_fc1(self.norm2(tokens)).transpose(1, 2).reshape(b, c * 2, h, w)
        ffn = F.gelu(self.ffn_dw(ffn)).flatten(2).transpose(1, 2)
        tokens = tokens + self.drop(self.ffn_fc2(ffn))
        return tokens.transpose(1, 2).reshape(b, c, h, w)


class GAHT(nn.Module):
    """3-stage Group-Aware Hierarchical Transformer (Mei et al., IEEE TGRS 2022)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: int = 11,
        dims: tuple[int, int, int] = (64, 128, 256),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.patch_size = patch_size

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], kernel_size=1, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.GELU(),
        )
        self.stage1 = _GroupAwareStage(dims[0], dims[0], num_heads=4, stride=1, groups=4, dropout=dropout)
        self.stage2 = _GroupAwareStage(dims[0], dims[1], num_heads=4, stride=2, groups=4, dropout=dropout)
        self.stage3 = _GroupAwareStage(dims[1], dims[2], num_heads=8, stride=2, groups=4, dropout=dropout)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.norm = nn.LayerNorm(dims[2])
        self.head = nn.Linear(dims[2], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        return self.head(self.norm(x))


# ---------------------------------------------------------------------------
# 6. MambaHSI (IEEE TGRS 2024) — Pure-PyTorch Spatial-Spectral Selective SSM
# ---------------------------------------------------------------------------
class _PurePyTorchSelectiveSSM1D(nn.Module):
    """Pure-PyTorch Selective State Space scan (parallel associative prefix scan).

    Implements input-dependent discretization (Delta, B, C) with diagonal state
    decay A = -exp(A_log) and exact Blelloch/Hillis-Steele O(log L) parallel scan
    along sequence length L, requiring zero custom CUDA kernels.
    """

    def __init__(self, d_model: int, d_state: int = 8, conv_kernel: int = 3) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.dw_conv = nn.Conv1d(
            d_model, d_model, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=d_model
        )
        self.x_proj = nn.Linear(d_model, d_model + 2 * d_state, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(d_model, 1))
        self.D = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    @staticmethod
    def _parallel_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Exact parallel prefix scan for h_t = a_t * h_{t-1} + b_t along dim=1."""
        seq_len = a.shape[1]
        a_cur = a
        b_cur = b
        step = 1
        while step < seq_len:
            a_shift = a_cur[:, :-step]
            b_shift = b_cur[:, :-step]
            a_right = a_cur[:, step:]
            b_right = b_cur[:, step:]
            a_cur = torch.cat([a_cur[:, :step], a_right * a_shift], dim=1)
            b_cur = torch.cat([b_cur[:, :step], a_right * b_shift + b_right], dim=1)
            step <<= 1
        return b_cur

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        xz = self.in_proj(x)
        u, z = xz.chunk(2, dim=-1)
        u = F.silu(self.dw_conv(u.transpose(1, 2)).transpose(1, 2))

        params = self.x_proj(u)
        delta_raw, b_proj, c_proj = torch.split(params, [self.d_model, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(delta_raw)  # (B, L, D)
        a_neg = -torch.exp(self.A_log)  # (D, N)

        # Discretize: a_bar = exp(delta * A), b_bar_u = (delta * u) * B
        a_bar = torch.exp(delta.unsqueeze(-1) * a_neg.unsqueeze(0).unsqueeze(0))  # (B, L, D, N)
        b_u = (delta * u).unsqueeze(-1) * b_proj.unsqueeze(2)  # (B, L, D, N)

        h = self._parallel_scan(a_bar, b_u)  # (B, L, D, N)
        y = (h * c_proj.unsqueeze(2)).sum(dim=-1) + u * self.D.unsqueeze(0).unsqueeze(0)
        return self.out_proj(y * F.silu(z))


class _BothMambaBlock(nn.Module):
    """Spatial (bidirectional row+col) + Spectral (grouped channel) Mamba block."""

    def __init__(self, dim: int, d_state: int = 8, spectral_groups: int = 8) -> None:
        super().__init__()
        self.spectral_groups = spectral_groups
        assert dim % spectral_groups == 0
        self.group_dim = dim // spectral_groups

        self.norm_spa = nn.GroupNorm(8, dim)
        self.row_ssm = _PurePyTorchSelectiveSSM1D(dim, d_state=d_state)
        self.col_ssm = _PurePyTorchSelectiveSSM1D(dim, d_state=d_state)

        self.norm_spe = nn.GroupNorm(8, dim)
        self.spe_ssm = _PurePyTorchSelectiveSSM1D(self.group_dim, d_state=d_state)

        self.fuse_alpha = nn.Parameter(torch.tensor(0.5))
        self.local_refine = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
        )

    @staticmethod
    def _bidir_chunked(ssm: nn.Module, seq: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
        out_chunks = []
        for i in range(0, seq.shape[0], chunk_size):
            c = seq[i : i + chunk_size]
            if seq.requires_grad:
                y = torch.utils.checkpoint.checkpoint(
                    lambda t: (ssm(t) + ssm(t.flip(1)).flip(1)) * 0.5,
                    c,
                    use_reentrant=False,
                )
            else:
                y = (ssm(c) + ssm(c.flip(1)).flip(1)) * 0.5
            out_chunks.append(y)
        return torch.cat(out_chunks, dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (1, D, H, W)
        b, d, h, w = x.shape
        # Spatial bidirectional row & column SSM (chunked + checkpointed for VRAM safety)
        xs = self.norm_spa(x)
        row_seq = xs.permute(0, 2, 3, 1).reshape(b * h, w, d)
        row_chunk = max(32, min(256, 131072 // max(1, w)))
        row_out = self._bidir_chunked(self.row_ssm, row_seq, chunk_size=row_chunk).reshape(b, h, w, d).permute(0, 3, 1, 2)

        col_seq = xs.permute(0, 3, 2, 1).reshape(b * w, h, d)
        col_chunk = max(32, min(256, 131072 // max(1, h)))
        col_out = self._bidir_chunked(self.col_ssm, col_seq, chunk_size=col_chunk).reshape(b, w, h, d).permute(0, 3, 2, 1)
        spa = (row_out + col_out) * 0.5

        # Spectral SSM across grouped channel sequence (chunked over spatial pixels for VRAM safety)
        xc = self.norm_spe(x).permute(0, 2, 3, 1).reshape(b * h * w, self.spectral_groups, self.group_dim)
        chunk_size = 65536
        spe_chunks = []
        for i in range(0, xc.shape[0], chunk_size):
            c = xc[i : i + chunk_size]
            if xc.requires_grad:
                spe_chunks.append(torch.utils.checkpoint.checkpoint(self.spe_ssm, c, use_reentrant=False))
            else:
                spe_chunks.append(self.spe_ssm(c))
        spe = torch.cat(spe_chunks, dim=0).reshape(b, h, w, d).permute(0, 3, 1, 2)

        alpha = torch.sigmoid(self.fuse_alpha)
        mixed = x + alpha * spa + (1.0 - alpha) * spe
        return mixed + self.local_refine(mixed)


class MambaHSI(nn.Module):
    """Full-scene Spatial-Spectral Mamba (Li et al., IEEE TGRS 2024, pure-PyTorch SSM)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        hidden_dim: int = 64,
        d_state: int = 8,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [_BothMambaBlock(hidden_dim, d_state=d_state, spectral_groups=8) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (H, W, C)
        h, w, _ = x.shape
        feat = self.stem(x.permute(2, 0, 1).unsqueeze(0))
        for blk in self.blocks:
            feat = blk(feat)
        logits = self.head(feat)  # (1, num_classes, H, W)
        return logits.squeeze(0).permute(1, 2, 0).reshape(h * w, self.num_classes)


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------
def build_sota_model(
    name: str,
    in_channels: int,
    num_classes: int,
    *,
    patch_size: Optional[int] = None,
    Q: Optional[torch.Tensor] = None,
    A: Optional[torch.Tensor] = None,
) -> nn.Module:
    if name == "HybridSN":
        return HybridSN(in_channels, num_classes, patch_size=patch_size or 11)
    if name == "WFCG":
        if Q is None or A is None:
            raise ValueError("WFCG requires superpixel matrices Q and A")
        return WFCGBaseline(in_channels, num_classes, Q=Q, A=A)
    if name == "SpectralFormer":
        return SpectralFormer(in_channels, num_classes, patch_size=patch_size or 7)
    if name == "SSFTT":
        return SSFTT(in_channels, num_classes, patch_size=patch_size or 11)
    if name == "GAHT":
        return GAHT(in_channels, num_classes, patch_size=patch_size or 11)
    if name == "MambaHSI":
        return MambaHSI(in_channels, num_classes)
    raise ValueError(f"Unknown SOTA baseline model: {name!r}; expected one of {ALL_SOTA_MODELS}")


def default_patch_size(name: str) -> int:
    if name == "SpectralFormer":
        return 7
    if name in PATCH_MODELS:
        return 11
    return 0
