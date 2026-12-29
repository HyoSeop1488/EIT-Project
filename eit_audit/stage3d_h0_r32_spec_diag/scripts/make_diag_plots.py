"""Generate the 2 compact diagnostic PNGs for stage3d_h0_r32_spec_diag (dpi=150, < 1 MB total)."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_eit")

import matplotlib
matplotlib.use("Agg")
from matplotlib.ticker import FixedFormatter, FixedLocator
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent
PAYLOAD_PATH = OUT_DIR / "logs" / "plot_payload_tmp.json"
ABL_CSV = OUT_DIR / "results" / "diag_ablation_summary.csv"
PLOTS_DIR = OUT_DIR / "plots"


def _ecdf(vals: np.ndarray):
    s = np.sort(np.asarray(vals, dtype=np.float64))
    y = np.arange(1, len(s) + 1, dtype=np.float64) / len(s)
    return s, y


def _logit(p: float) -> float:
    pc = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return float(np.log(pc / (1.0 - pc)))


def plot_diag1(payload: dict) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.9), dpi=150)
    groups = [
        ("M_train_null", "#6b7280", "-", 1.5, "M_train null (n=400)"),
        ("M_val_null", "#2563eb", "-", 1.8, "M_val null (n=100)"),
        ("test_ID_null", "#dc2626", "-", 2.2, "test_ID null (40x20)"),
        ("test_OOD_thick_null", "#f59e0b", "--", 1.7, "OOD_thick null (60x20)"),
        ("test_ID_pos", "#059669", ":", 1.8, "test_ID pos (60x20)"),
    ]
    for ri, proto in enumerate(("opp_unique_d8", "skip5_d6")):
        for ci, pp in enumerate(("H0_r32", "Ens_M_r32")):
            ax = axes[ri, ci]
            d = payload[f"{proto}__{pp}__78dB"]
            for gk, col, ls, lw, lbl in groups:
                x, y = _ecdf(d[f"{gk}_logit"])
                ax.plot(x, y, color=col, linestyle=ls, linewidth=lw, label=lbl)
            th_l = _logit(d["val_th_95"])
            sh_l = _logit(d["shape_max95_Mval"])
            ax.axvline(th_l, color="#111827", linestyle="--", linewidth=1.2, label=f"val_th_95 ({d['val_th_95']:.2f})")
            ax.axvline(sh_l, color="#7c3aed", linestyle="-.", linewidth=1.1, label=f"shape_max95 ({d['shape_max95_Mval']:.2f})")
            ax.set_title(f"{proto} | {pp} @ 78 dB (logits)", fontsize=9.5, fontweight="bold")
            ax.set_xlabel("Binary logit  (prob = sigmoid(logit))", fontsize=8.5)
            ax.set_ylabel("ECDF", fontsize=8.5)
            ax.set_ylim(-0.02, 1.03)
            ax.grid(True, alpha=0.25)
            ax.tick_params(labelsize=7.5)
            if ri == 0 and ci == 0:
                ax.legend(fontsize=6.3, loc="upper left", frameon=True, framealpha=0.9)
            else:
                ax.legend(handles=[ax.lines[-2], ax.lines[-1]],
                          labels=[f"val_th_95={d['val_th_95']:.2f}", f"shmax={d['shape_max95_Mval']:.2f}"],
                          fontsize=6.5, loc="upper left", frameon=True)

        # Col 3: ||P_perp x||_2 ECDF comparing H0_r32 vs Ens_M_r32
        axn = axes[ri, 2]
        dh = payload[f"{proto}__H0_r32__78dB"]
        de = payload[f"{proto}__Ens_M_r32__78dB"]
        for gk, col, lbl_s in [
            ("M_val_null", "#2563eb", "M_val null"),
            ("test_ID_null", "#dc2626", "test_ID null"),
            ("test_ID_pos", "#059669", "test_ID pos"),
        ]:
            xh, yh = _ecdf(dh[f"{gk}_norm"])
            xe, ye = _ecdf(de[f"{gk}_norm"])
            axn.plot(xh * 100.0, yh, color=col, linestyle="-", linewidth=1.8, label=f"H0: {lbl_s}")
            axn.plot(xe * 100.0, ye, color=col, linestyle="--", linewidth=1.5, label=f"EnsM: {lbl_s}")
        axn.set_xscale("log")
        axn.set_xticks([0.015, 0.02, 0.03, 0.04, 0.06, 0.10, 0.15])
        axn.xaxis.set_major_formatter(FixedFormatter(["0.015", "0.02", "0.03", "0.04", "0.06", "0.10", "0.15"]))
        axn.xaxis.set_minor_formatter(FixedFormatter([]))
        axn.set_title(f"{proto} @ 78 dB | ||P_perp x||_2 (%)", fontsize=9.5, fontweight="bold")
        axn.set_xlabel("Post-P_perp L2 norm (%)  [log scale]", fontsize=8.5)
        axn.set_ylabel("ECDF", fontsize=8.5)
        axn.set_ylim(-0.02, 1.03)
        axn.grid(True, which="both", alpha=0.22)
        axn.tick_params(labelsize=7.5)
        if ri == 0:
            axn.legend(fontsize=6.2, loc="lower right", frameon=True, framealpha=0.9)

    fig.suptitle(
        "Diagnostic 1: Raw Binary Logits & Post-P_perp Norms — H0_r32 Collapse vs Ens_M_r32 (3D FVM 5.0 mm, 78 dB)",
        fontsize=10.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = PLOTS_DIR / "diag1_h0_vs_ens_logit_distributions.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_diag2(rows: list[dict]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.2), dpi=150, sharey=True)
    order = [
        ("H0_r32", "A0_baseline_cb3ac82", "H0\nA0 base"),
        ("H0_r32", "A1_normalize_l2_true", "H0\nA1 L2"),
        ("H0_r32", "A2_std_scaler_Mtrain", "H0\nA2 StdSc"),
        ("H0_r32", "A3_low_norm_null_aug", "H0\nA3 lowN"),
        ("H0_r32", "B0_adj_nulls_paired", "H0\nB0 adj80"),
        ("H0_r32", "B1_exact_nl_nulls_only", "H0\nB1 nl80"),
        ("H0_r32", "B2_hybrid_nl_plus_adj", "H0\nB2 hyb"),
        ("Ens_M_r32", "A0_baseline_cb3ac82", "EnsM\nA0 base"),
    ]
    idx = {
        (r["protocol"], r["projector"], r["variant"], float(r["snr_db"]), r["calibration"], r["split"]): r
        for r in rows
    }
    x = np.arange(len(order))
    w = 0.26
    panels = [
        (0, 0, "opp_unique_d8", "test_ID"),
        (0, 1, "skip5_d6", "test_ID"),
        (1, 0, "opp_unique_d8", "test_OOD_thick"),
        (1, 1, "skip5_d6", "test_OOD_thick"),
    ]
    for ri, ci, proto, split in panels:
        ax = axes[ri, ci]
        specs, recs, aurocs = [], [], []
        for pp, var, _ in order:
            r = idx.get((proto, pp, var, 78.0, "val_th_95", split))
            specs.append(float(r["actual_spec"]) if r else np.nan)
            recs.append(float(r["recall"]) if r else np.nan)
            aurocs.append(float(r["auroc"]) if r else np.nan)
        b1 = ax.bar(x - w, specs, width=w, color="#2563eb", label="actual_Spec (@ val_th_95)")
        b2 = ax.bar(x, recs, width=w, color="#059669", label="Recall (@ val_th_95)")
        b3 = ax.bar(x + w, aurocs, width=w, color="#7c3aed", alpha=0.85, label="AUROC")
        ax.axhline(0.95, color="#dc2626", linestyle="--", linewidth=1.2, label="Spec target 0.95")
        ax.axvline(6.5, color="#374151", linestyle=":", linewidth=1.0)
        for bar, val in zip(b1, specs):
            if np.isfinite(val):
                ax.text(bar.get_x() + bar.get_width() / 2.0, min(val + 0.015, 1.01),
                        f"{val:.2f}", ha="center", va="bottom", fontsize=5.8, rotation=90, color="#1e3a8a")
        ax.set_xticks(x)
        ax.set_xticklabels([o[2] for o in order], fontsize=7.2)
        ax.set_ylim(0.0, 1.13)
        ax.set_title(f"{proto} | {split} @ 78 dB (val_th_95)", fontsize=9.5, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.25)
        ax.tick_params(axis="y", labelsize=7.5)
        if ci == 0:
            ax.set_ylabel("Metric value", fontsize=8.5)

    h, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lbls, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, fontsize=7.8, frameon=True, framealpha=0.95)
    fig.suptitle(
        "Diagnostic 2: Factor A (Scaling/Aug) & Factor B (Exact-NL Nulls) vs Ens_M_r32 @ 78 dB (3D FVM 5.0 mm)",
        fontsize=10.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.905])
    out = PLOTS_DIR / "diag2_ablation_fix_spec_recall.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
    with ABL_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    p1 = plot_diag1(payload)
    p2 = plot_diag2(rows)
    total_kb = (p1.stat().st_size + p2.stat().st_size) / 1024.0
    print(f"Saved {p1.name} ({p1.stat().st_size/1024:.1f} KiB), {p2.name} ({p2.stat().st_size/1024:.1f} KiB); total={total_kb:.1f} KiB")


if __name__ == "__main__":
    main()
