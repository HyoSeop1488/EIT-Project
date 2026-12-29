"""Generate <= 2 crisp PNG plots (dpi=150, < 1 MB total) from bias-fix CSVs."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"

VARIANT_ORDER = [
    "C0_baseline",
    "C1a_unweighted_3to1",
    "C1b_bal_train_val",
    "C2_wn_null_aug",
    "C3_bal_plus_wn",
    "C4_wn_plus_std",
    "C5_bal_wn_plus_std",
]
SHORT_LBL = {
    "C0_baseline": "C0\nbase",
    "C1a_unweighted_3to1": "C1a\n3:1u",
    "C1b_bal_train_val": "C1b\nb+v",
    "C2_wn_null_aug": "C2\nWN",
    "C3_bal_plus_wn": "C3\nb+WN",
    "C4_wn_plus_std": "C4\nWN+s",
    "C5_bal_wn_plus_std": "C5\nbW+s",
}
COLORS = {
    "C0_baseline": "#d62728",
    "C1a_unweighted_3to1": "#8c564b",
    "C1b_bal_train_val": "#ff7f0e",
    "C2_wn_null_aug": "#2ca02c",
    "C3_bal_plus_wn": "#1f77b4",
    "C4_wn_plus_std": "#9467bd",
    "C5_bal_wn_plus_std": "#17becf",
}


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    summ = load_csv(RES_DIR / "bias_fix_summary.csv")
    sweep = load_csv(RES_DIR / "bias_fix_norm_sweep.csv")

    # ------------------------------------------------------------------
    # Plot 1: Zero-input P(anom|x=0), white-noise FPR @ 78 dB & norm sweep
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 7.6), dpi=150)
    combos = [
        ("opp_unique_d8", "H0_r32"),
        ("opp_unique_d8", "Ens_M_r32"),
        ("skip5_d6", "H0_r32"),
        ("skip5_d6", "Ens_M_r32"),
    ]
    # Top row: grouped bars for prob_zero & white_fpr_val95 @ 78 dB
    for j, (proto, pp) in enumerate(combos):
        ax = axes[0, j]
        sub = [
            r for r in summ
            if r["protocol"] == proto and r["projector"] == pp
            and float(r["snr_db"]) == 78.0 and r["calibration"] == "val_th_95"
            and r["split"] == "test_ID"
        ]
        by_v = {r["variant"]: r for r in sub}
        vs = [v for v in VARIANT_ORDER if v in by_v]
        x = np.arange(len(vs))
        w = 0.38
        p0 = [float(by_v[v]["prob_zero"]) for v in vs]
        wf = [float(by_v[v]["white_fpr_val95"]) for v in vs]
        ax.bar(x - w / 2, p0, w, label="P(anom | x=0)", color="#4c78a8", edgecolor="white", linewidth=0.5)
        ax.bar(x + w / 2, wf, w, label="white78 FPR @ val_th95", color="#e45756", edgecolor="white", linewidth=0.5)
        ax.axhline(0.05, color="#2ca02c", linestyle="--", linewidth=1.0, label="5% FPR target")
        ax.axhline(0.10, color="#777777", linestyle=":", linewidth=0.9, label="10% ref")
        ax.set_ylim(0.0, 1.08)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_LBL[v] for v in vs], fontsize=7.0)
        ax.set_title(f"{'opp8' if proto == 'opp_unique_d8' else 'skip5'} | {pp} @ 78 dB", fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        if j == 0:
            ax.set_ylabel("Probability / FPR", fontsize=9)
        if j == 3:
            ax.legend(fontsize=7, loc="upper right", framealpha=0.9)

    # Bottom row: M_val_null norm-sweep logit_p50 curves (0.0x .. 2.0x) @ 78 dB
    for j, (proto, pp) in enumerate(combos):
        ax = axes[1, j]
        for v in VARIANT_ORDER:
            sub = [
                r for r in sweep
                if r["variant"] == v and r["protocol"] == proto
                and r["projector"] == pp and float(r["snr_db"]) == 78.0
            ]
            if not sub:
                continue
            sub.sort(key=lambda r: float(r["scale_factor"]))
            xs = [float(r["scale_factor"]) for r in sub]
            ys = [float(r["logit_p50"]) for r in sub]
            ls = "--" if v in ("C0_baseline", "C1a_unweighted_3to1") else "-"
            lw = 2.0 if v in ("C0_baseline", "C2_wn_null_aug", "C3_bal_plus_wn", "C5_bal_wn_plus_std") else 1.4
            ax.plot(xs, ys, marker="o", markersize=3.5, linestyle=ls, linewidth=lw, color=COLORS[v], label=SHORT_LBL[v].replace("\n", " "))
        ax.axhline(0.0, color="black", linestyle=":", linewidth=0.9)
        ax.set_xlabel("M_val_null scale (+ fixed 78 dB WN)", fontsize=8.5)
        ax.set_title(f"Norm sweep logit_p50 ({'opp8' if proto == 'opp_unique_d8' else 'skip5'} | {pp})", fontsize=9.5)
        ax.grid(alpha=0.25)
        if j == 0:
            ax.set_ylabel("Median binary logit", fontsize=9)
        if j == 3:
            ax.legend(fontsize=6.6, loc="lower left", framealpha=0.9)

    fig.suptitle(
        "Stage 3D Low-Norm / Zero-Input Bias Fix (5.0 mm G2a, SharedEquivCircCNN H=8, 78 dB)",
        fontsize=12, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = PLOT_DIR / "fix1_zero_bias_and_norm_sweep.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot 2: test_ID Spec vs OOD_thick AUROC/Rec/Sec8/bal2 @ 71 & 78 dB
    # ------------------------------------------------------------------
    main_vs = [v for v in VARIANT_ORDER if v != "C1a_unweighted_3to1"]
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 7.6), dpi=150)
    metrics_cfg = [
        ("test_ID", "actual_spec", "test_ID Spec (val_th_95)", (0.0, 1.26)),
        ("test_OOD_thick", "auroc", "OOD_thick AUROC", (0.90, 1.01)),
        ("test_OOD_thick", "sec8", "OOD_thick Sec8", (0.35, 0.72)),
        ("test_OOD_thick", "bal2", "OOD_thick 2-cls bal", (0.88, 1.01)),
    ]
    for row_i, snr in enumerate((78.0, 71.0)):
        for col_j, (spl, mkey, title, ylim) in enumerate(metrics_cfg):
            ax = axes[row_i, col_j]
            x = np.arange(len(main_vs))
            w = 0.20
            series = [
                ("opp_unique_d8", "H0_r32", "opp8 H0", "#d62728"),
                ("opp_unique_d8", "Ens_M_r32", "opp8 EnsM", "#1f77b4"),
                ("skip5_d6", "H0_r32", "skip5 H0", "#ff7f0e"),
                ("skip5_d6", "Ens_M_r32", "skip5 EnsM", "#2ca02c"),
            ]
            for k, (proto, pp, lbl, col) in enumerate(series):
                vals = []
                for v in main_vs:
                    hit = [
                        r for r in summ
                        if r["variant"] == v and r["protocol"] == proto and r["projector"] == pp
                        and float(r["snr_db"]) == snr and r["calibration"] == "val_th_95" and r["split"] == spl
                    ]
                    vals.append(float(hit[0][mkey]) if hit else np.nan)
                ax.bar(x + (k - 1.5) * w, vals, w, label=lbl, color=col, edgecolor="white", linewidth=0.4)
            if mkey == "actual_spec":
                ax.axhline(0.95, color="black", linestyle="--", linewidth=0.9, label="0.95 target")
            ax.set_ylim(*ylim)
            ax.set_xticks(x)
            ax.set_xticklabels([SHORT_LBL[v] for v in main_vs], fontsize=7.0)
            ax.set_title(f"{title} ({snr:.0f} dB)", fontsize=9.8, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)
            if row_i == 0 and col_j == 0:
                ax.legend(fontsize=6.3, loc="upper left", ncol=2, framealpha=0.92)

    fig.suptitle(
        "Bias-Fix Accuracy & Specificity Trade-off (val_th_95, N_MC=20, 5.0 mm G2a, SharedEquivCircCNN H=8)",
        fontsize=12, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = PLOT_DIR / "fix2_spec_recall_and_ood_tradeoff.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    tot_kib = (p1.stat().st_size + p2.stat().st_size) / 1024.0
    print(f"Saved {p1.name} ({p1.stat().st_size/1024:.1f} KiB) and {p2.name} ({p2.stat().st_size/1024:.1f} KiB); total={tot_kib:.1f} KiB")


if __name__ == "__main__":
    main()
