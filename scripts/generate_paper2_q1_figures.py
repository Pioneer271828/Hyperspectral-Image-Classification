"""Generate 600-DPI IEEE TGRS publication figures (PNG/PDF/SVG) for Paper 2."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def _save_all(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def make_fig1(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 3.3))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.3)
    ax.axis("off")

    boxes = [
        (0.2, 1.85, 2.1, 1.1, "#E8F1FA", "#1F4E79", "Native Product Ingress\nNEON HDF5 / EMIT NC4\nEd25519 Custody"),
        (0.2, 0.35, 2.1, 1.1, "#EBF5EB", "#2E6B3E", "Adaptive Cross-CRS\n4->8->16->32 Subdivision\nHausdorff-Bounded"),
        (2.8, 1.10, 2.2, 1.1, "#FFF4E5", "#A65A00", "Wavelength RBF Anchor\n450-900 nm (K=64)\nRobust [1%, 99%] Scale"),
        (5.5, 1.10, 2.1, 1.1, "#F3E8FA", "#5B2C83", "Label-Free Physical Gate\nMean Shift (δμ > 0.50)\nStd Ratio (ρσ < 0.95)"),
        (8.1, 1.85, 2.2, 1.1, "#FCE8E6", "#991B1B", "Regime A (Severe Shift)\nSpec-Norm + Calibrator\nProto + CORAL Align"),
        (8.1, 0.35, 2.2, 1.1, "#E6F4EA", "#137333", "Regime B (Prior Shift)\nFrozen Source BN\nHigh-Conf. Proto Refine"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                                       facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.2,
                fontfamily="DejaVu Serif", fontweight="bold", color="#111111")

    arrows = [
        ((2.35, 2.40), (2.78, 1.80)),
        ((2.35, 0.90), (2.78, 1.50)),
        ((5.05, 1.65), (5.48, 1.65)),
        ((7.65, 1.85), (8.08, 2.35)),
        ((7.65, 1.45), (8.08, 0.95)),
    ]
    for p1, p2 in arrows:
        ax.annotate("", xy=p2, xytext=p1,
                    arrowprops=dict(arrowstyle="->", color="#333333", lw=1.5))

    ax.set_title("Audited Cross-Sensor Product Ingress and Radiometric-Shift-Gated WSP-CGA Pipeline",
                 fontsize=10.5, fontweight="bold", pad=6)
    _save_all(fig, out_dir, "Fig1_Paper2_Ingress_and_WSP_CGA")


def make_fig2(out_dir: Path) -> None:
    tasks = ["LK->HH\n(UAV)", "HH->LK\n(UAV)", "PU->XZ\n(103->436)", "XZ->PU\n(436->103)",
             "LK270->\nHH135", "HH270->\nLK135", "6-Task\nMean"]
    oa_so = [20.49, 72.70, 36.21, 24.87, 20.23, 72.38, 41.15]
    oa_ad = [25.44, 36.65, 45.40, 37.22, 25.43, 36.75, 34.48]
    oa_co = [19.14, 59.33, 29.46, 36.46, 19.31, 60.09, 37.30]
    oa_dn = [18.67, 58.43, 21.84, 16.52, 19.42, 62.09, 32.83]
    oa_ws = [34.30, 69.78, 40.59, 27.86, 43.79, 69.66, 47.66]

    f1_methods = ["Source-Only", "AdaBN", "Deep-CORAL", "DAN-MMD", "DANN", "WSP-CGA"]
    mean_oa = [41.15, 34.48, 37.30, 37.13, 32.83, 47.66]
    mean_f1 = [31.90, 31.25, 32.74, 30.87, 28.77, 39.11]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    x = np.arange(len(tasks))
    w = 0.16
    ax1.bar(x - 2 * w, oa_so, w, label="Source-Only", color="#7F8C8D")
    ax1.bar(x - 1 * w, oa_ad, w, label="AdaBN", color="#E67E22")
    ax1.bar(x + 0 * w, oa_co, w, label="Deep-CORAL", color="#3498DB")
    ax1.bar(x + 1 * w, oa_dn, w, label="DANN", color="#C0392B")
    ax1.bar(x + 2 * w, oa_ws, w, label="WSP-CGA (Ours)", color="#1E8449", edgecolor="#0B5345", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=7.6)
    ax1.set_ylabel("Target OA (%)", fontsize=8.8)
    ax1.set_ylim(0, 85)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(ncol=3, fontsize=7.2, loc="upper left", frameon=True)
    ax1.set_title("(a) Per-Task Target OA Across 6 Transfer Scenarios", fontsize=9.2, fontweight="bold")
    ax1.annotate("AdaBN -36.1 pp collapse", xy=(1 - w, 37.5), xytext=(1.30, 77.5),
                 arrowprops=dict(arrowstyle="->", color="#B03A2E", lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#B03A2E", alpha=0.92),
                 fontsize=7.0, color="#B03A2E", fontweight="bold")

    y = np.arange(len(f1_methods))
    h = 0.36
    ax2.barh(y - h / 2, mean_oa, h, label="Mean OA (%)", color="#2E86C1")
    ax2.barh(y + h / 2, mean_f1, h, label="Mean Macro-F1 (%)", color="#28B463")
    ax2.axvline(41.15, color="#555555", linestyle="--", lw=1.0, label="Source-Only OA")
    ax2.set_yticks(y)
    ax2.set_yticklabels(f1_methods, fontsize=8.0)
    ax2.set_xlabel("6-Task Macro Score (%)", fontsize=8.8)
    ax2.set_xlim(0, 56)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.0, loc="lower right")
    ax2.set_title("(b) 6-Task Macro OA & Macro-F1 Summary", fontsize=9.2, fontweight="bold")
    for idx, (vo, vf) in enumerate(zip(mean_oa, mean_f1)):
        ax2.text(vo + 0.6, idx - h / 2, f"{vo:.1f}", va="center", fontsize=7.0)
        ax2.text(vf + 0.6, idx + h / 2, f"{vf:.1f}", va="center", fontsize=7.0)

    fig.tight_layout()
    _save_all(fig, out_dir, "Fig2_Paper2_UDA_Comparison")


def make_fig3(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 3.7))
    ax.axvspan(0.50, 1.85, color="#FADBD8", alpha=0.35, label="Regime A: Severe Shift (δμ > 0.50 or ρσ < 0.95)")
    ax.axhspan(0.70, 0.95, color="#FADBD8", alpha=0.20)
    ax.add_patch(mpatches.Rectangle((0.0, 0.95), 0.50, 0.40, facecolor="#D4EFDF", alpha=0.45,
                                    label="Regime B: Prior-Dominated (Frozen BN)"))
    ax.axvline(0.50, color="#922B21", linestyle="--", lw=1.2)
    ax.axhline(0.95, color="#922B21", linestyle="--", lw=1.2)

    # Exact LXC measured unlabeled diagnostics (delta_mu, rho_sigma)
    pts = [
        ("LK->HH (+13.8 pp)", 0.153, 0.835, "#C0392B", (8, -12)),
        ("LK270->HH135 (+23.6 pp)", 0.144, 0.868, "#922B21", (8, 5)),
        ("PU->XZ (+4.4 pp)", 1.247, 0.812, "#B03A2E", (-72, 9)),
        ("XZ->PU (+3.0 pp)", 1.536, 1.231, "#D35400", (-85, -14)),
        ("HH->LK (+3.8 pp F1)", 0.184, 1.198, "#1E8449", (8, -12)),
        ("HH270->LK135 (+3.6 pp F1)", 0.174, 1.209, "#145A32", (8, 6)),
    ]
    for lbl, dx, dr, col, offset in pts:
        ax.scatter([dx], [dr], s=68, color=col, edgecolor="black", zorder=5)
        ax.annotate(lbl, (dx, dr), xytext=offset, textcoords="offset points", fontsize=7.3, fontweight="bold")

    ax.set_xlim(0.02, 1.80)
    ax.set_ylim(0.74, 1.32)
    ax.set_xlabel("Unlabeled Normalized Mean Shift (δμ)", fontsize=8.8)
    ax.set_ylabel("Unlabeled Dynamic-Range Ratio (ρσ = σ_tgt / σ_src)", fontsize=8.8)
    ax.set_title("Measured Label-Free Radiometric-Shift Gating Across Six Transfer Tasks",
                 fontsize=9.4, fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()
    _save_all(fig, out_dir, "Fig3_Paper2_Radiometric_Gate")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    make_fig1(args.out_dir)
    make_fig2(args.out_dir)
    make_fig3(args.out_dir)
    print(f"Generated 3 600-DPI Paper 2 figures in {args.out_dir}")


if __name__ == "__main__":
    main()
