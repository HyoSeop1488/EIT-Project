#!/usr/bin/env python3
"""Step 3 — Generate 4 crisp publication-ready PNGs (dpi=150, < 2 MB total),
single summary JSON (stage3c_phase3c_3d_tinyml_metrics.json), and concise Markdown report.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_DIR = Path("/content/EIT-Project")
OUT_DIR = REPO_DIR / "eit_audit" / "stage3c_phase3c_3d_tinyml"
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "Tikhonov_192": "#6c757d",
    "NOSER_192": "#495057",
    "TinyGN_grid96_k12_int8sim": "#0d6efd",
    "TinyGN_grid48_k12_int8sim": "#0d6efd",
    "LogReg_Ridge": "#fd7e14",
    "MLP_fp32": "#dc3545",
    "MLP_qat_int8sim": "#a71d2a",
    "CircCNN_tiny_fp32": "#198754",
    "CircCNN_tiny_qat_int8sim": "#0f5132",
}


def pick_tinygn_model_name(df_m: pd.DataFrame, prot: str) -> str:
    cands = [m for m in df_m[df_m.protocol == prot]["model"].unique() if m.startswith("TinyGN_")]
    return sorted(cands)[0] if cands else "TinyGN"


def plot_1_loc(df_m: pd.DataFrame):
    """Exp 1: Classical vs TinyGN vs ML localization (PE/R, MAE deg, Sec8, deep vs mid, ID vs OOD)."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), constrained_layout=True)
    for row_i, prot in enumerate(("opp_unique_d8", "skip5_d6")):
        tg_name = pick_tinygn_model_name(df_m, prot)
        models = ["Tikhonov_192", "NOSER_192", tg_name, "LogReg_Ridge", "MLP_qat_int8sim", "CircCNN_tiny_qat_int8sim"]
        labels = ["Tikh", "NOSER", "TinyGN\n(int8)", "LogReg/\nRidge", "MLP\n(int8)", "CircCNN\n(int8)"]
        sub = df_m[(df_m.protocol == prot) & (df_m.projector == "ens_r32") & (df_m.snr_scenario == "K1_75dB")]
        x = np.arange(len(models))
        w = 0.20

        configs = [
            ("test_ID", "deep_small", "#4e79a7", "ID deep_small"),
            ("test_ID", "mid_periph", "#59a14f", "ID mid_periph"),
            ("test_OOD", "deep_small", "#f28e2b", "OOD deep_small"),
            ("test_OOD", "mid_periph", "#e15759", "OOD mid_periph"),
        ]
        for col_i, (metric, title_m) in enumerate([("sec8", "Sector-8 Acc (higher better)"), ("mae_deg_med", "Median MAE [deg] (lower better)"), ("pe_r_med", "Median PE/R (lower better)")]):
            ax = axes[row_i, col_i]
            for ci, (sp, tr, clr, lbl) in enumerate(configs):
                vals = []
                for mn in models:
                    r = sub[(sub.model == mn) & (sub.split == sp) & (sub.tier == tr)]
                    vals.append(float(r[metric].iloc[0]) if len(r) else np.nan)
                ax.bar(x + (ci - 1.5) * w, vals, width=w, color=clr, label=lbl if (row_i == 0 and col_i == 0) else None)
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_title(f"G2a {prot} @ 75 dB (ens_r32)\n{title_m}")
            if metric == "sec8":
                ax.set_ylim(0, 1.02)
                ax.axhline(0.125, color="k", ls=":", lw=0.8, alpha=0.6)
    axes[0, 0].legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9)
    fig.suptitle("Phase 3C — Classical Solvers vs TinyGN vs TinyML Localization (Exact NL 3D FVM, Single 49 y Male 3888381)", fontweight="bold")
    fig.savefig(PLOT_DIR / "exp1_classical_vs_tinygn_vs_ml_loc.png", dpi=150)
    plt.close(fig)


def plot_2_curves_and_gaps(df_c: pd.DataFrame, df_m: pd.DataFrame):
    """Exp 2: Per-epoch train/val loss curves + train/val/test_ID/test_OOD generalization gap bars."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), constrained_layout=True)

    # Top row: Learning curves for MLP & CircCNN_tiny on opp8 & skip5
    for col_i, prot in enumerate(("opp_unique_d8", "skip5_d6")):
        ax = axes[0, col_i]
        for mn, clr in (("MLP", "#dc3545"), ("CircCNN_tiny", "#198754")):
            dc = df_c[(df_c.protocol == prot) & (df_c.model == mn)]
            ax.plot(dc["epoch"], dc["train_loss"], color=clr, ls="--", alpha=0.75, label=f"{mn} train")
            ax.plot(dc["epoch"], dc["val_loss"], color=clr, ls="-", lw=1.8, label=f"{mn} val (75 dB)")
        # Mark QAT start
        qat_ep = df_c[(df_c.protocol == prot) & (df_c.phase == "qat")]["epoch"].min()
        if pd.notna(qat_ep):
            ax.axvline(qat_ep, color="gray", ls=":", lw=1.0, label="QAT start")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Multi-task Loss")
        ax.set_title(f"G2a {prot}: Train vs Val Learning Curves\n(MW-Born 4,000/800, SNR 65–82 dB aug)")
        ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Bottom row: Sector8 train_sub / val / test_ID / test_OOD bars @ 75 dB (ens_r32)
    for col_i, prot in enumerate(("opp_unique_d8", "skip5_d6")):
        ax = axes[1, col_i]
        sub = df_m[(df_m.protocol == prot) & (df_m.projector == "ens_r32") & (df_m.snr_scenario == "K1_75dB") & (df_m.tier == "all")]
        models = ["LogReg_Ridge", "MLP_qat_int8sim", "CircCNN_tiny_qat_int8sim", pick_tinygn_model_name(df_m, prot)]
        m_lbls = ["LogReg/Ridge\n(N=4,000)", "MLP\n(qat int8_sim)", "CircCNN_tiny\n(qat int8_sim)", "TinyGN\n(int8_sim)"]
        splits = ["train_sub", "val", "test_ID", "test_OOD"]
        s_clrs = ["#6c757d", "#0dcaf0", "#198754", "#e15759"]
        x = np.arange(len(models))
        w = 0.20
        for si, (sp, clr) in enumerate(zip(splits, s_clrs)):
            vals = []
            for mn in models:
                r = sub[(sub.model == mn) & (sub.split == sp)]
                vals.append(float(r["sec8"].iloc[0]) if len(r) else np.nan)
            ax.bar(x + (si - 1.5) * w, vals, width=w, color=clr, label=sp)
        ax.set_xticks(x)
        ax.set_xticklabels(m_lbls)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Sector-8 Accuracy")
        ax.set_title(f"G2a {prot} @ 75 dB: Generalization Gap Audit\n(train_sub/val MW-Born vs test_ID/OOD exact NL)")
        if col_i == 0:
            ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9)

    fig.suptitle("Phase 3C — Overfitting / Underfitting Audit (N_train=4,000 vs Stage 3C-Loc-Stress LogReg +34.7 pp Gap)", fontweight="bold")
    fig.savefig(PLOT_DIR / "exp2_train_val_id_ood_and_curves.png", dpi=150)
    plt.close(fig)


def plot_3_pareto(df_b: pd.DataFrame):
    """Exp 3: ESTIMATED_INT8_BYTES & MACs/frame vs Sec8 / AUROC / PE (24 KiB line + fp32->int8_sim arrows)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), constrained_layout=True)

    # Panel A: Bytes vs Sec8 (with fp32 -> qat_int8_sim arrow)
    ax = axes[0]
    for prot, mk in (("opp_unique_d8", "o"), ("skip5_d6", "s")):
        sub = df_b[df_b.protocol == prot]
        for _, r in sub.iterrows():
            if pd.isna(r["fp32_sec8"]):
                continue
            x_kb = r["est_int8_bytes"] / 1024.0
            y_fp = r["fp32_sec8"]
            y_q = r["int8_qat_sec8"] if ("int8_qat_sec8" in r and pd.notna(r["int8_qat_sec8"])) else r["int8_ptq_sec8"]
            clr = "#dc3545" if r["model"] == "MLP" else ("#198754" if r["model"] == "CircCNN_tiny" else "#0d6efd")
            ax.scatter(x_kb, y_fp, marker=mk, s=55, facecolor="none", edgecolor=clr, lw=1.4)
            ax.scatter(x_kb, y_q, marker=mk, s=55, color=clr, label=f"{r['model']} ({prot[:4]})" if r["model"] in ("MLP", "CircCNN_tiny") else None)
            if abs(y_q - y_fp) > 0.002:
                ax.annotate("", xy=(x_kb, y_q), xytext=(x_kb, y_fp), arrowprops=dict(arrowstyle="->", color=clr, lw=1.0))
    ax.axvline(24.0, color="k", ls="--", lw=1.2, label="24 KiB budget")
    ax.set_xlabel("ESTIMATED_INT8_BYTES [KiB]\n(weights+scales+biases only)")
    ax.set_ylabel("Sector-8 Acc (test_ID @ 75 dB)")
    ax.set_title("Bytes vs Sector-8 (open=fp32, filled=int8_sim)")
    ax.legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.9)

    # Panel B: MACs vs PE (mm)
    ax = axes[1]
    for prot, mk in (("opp_unique_d8", "o"), ("skip5_d6", "s")):
        sub = df_b[df_b.protocol == prot]
        for _, r in sub.iterrows():
            if pd.isna(r["fp32_pe_mm_med"]):
                continue
            xm = r["macs_per_frame"] / 1000.0
            y_q = r["int8_qat_pe_mm_med"] if ("int8_qat_pe_mm_med" in r and pd.notna(r["int8_qat_pe_mm_med"])) else r["int8_ptq_pe_mm_med"]
            clr = "#dc3545" if r["model"] == "MLP" else ("#198754" if r["model"] == "CircCNN_tiny" else "#0d6efd")
            ax.scatter(xm, y_q, marker=mk, s=55, color=clr)
            if r["model"] in ("MLP", "CircCNN_tiny", "TinyGN_grid96_k12"):
                ax.annotate(f"{r['model'][:7]}({prot[:4]})", (xm, y_q), textcoords="offset points", xytext=(4, 3), fontsize=6.2)
    ax.axvline(35.0, color="k", ls="--", lw=1.2, label="35k MACs limit")
    ax.set_xlabel("MACs / frame [thousands]")
    ax.set_ylabel("Median PE [mm] (lower better)")
    ax.set_title("MACs vs Median Localization Error (int8_sim)")
    ax.legend(loc="upper right", frameon=True)

    # Panel C: Combined TinyGN+CircCNN_tiny vs MLP Bytes
    ax = axes[2]
    bar_rows = []
    for prot in ("opp_unique_d8", "skip5_d6"):
        for _, r in df_b[df_b.protocol == prot].iterrows():
            if r["model"] in ("MLP", "CircCNN_tiny") or ("+CircCNN_tiny" in r["model"]):
                bar_rows.append((f"{prot[:4]}\n{r['model'].replace('_k12','k12').replace('TinyGN_','')}", r["est_int8_bytes"] / 1024.0, r["macs_per_frame"] / 1000.0))
    bx = np.arange(len(bar_rows))
    bvals = [b[1] for b in bar_rows]
    bclrs = ["#dc3545" if "MLP" in b[0] else ("#198754" if "grid" not in b[0] else "#0d6efd") for b in bar_rows]
    ax.bar(bx, bvals, color=bclrs, width=0.65)
    for xi, (lbl, kb, mc) in enumerate(bar_rows):
        ax.text(xi, kb + 0.4, f"{kb:.1f}K\n({mc:.1f}kM)", ha="center", va="bottom", fontsize=6.5)
    ax.axhline(24.0, color="k", ls="--", lw=1.2, label="24 KiB limit")
    ax.set_xticks(bx)
    ax.set_xticklabels([b[0] for b in bar_rows], fontsize=6.5)
    ax.set_ylabel("ESTIMATED_INT8_BYTES [KiB]")
    ax.set_title("Footprint Check (Excludes SRAM Buffers)")
    ax.set_ylim(0, 28)
    ax.legend(loc="upper right")

    fig.suptitle("Phase 3C — TinyML <=24 KiB / <=35k MAC Pareto Audit (fp32 vs int8_sim, Not On-MCU Execution)", fontweight="bold")
    fig.savefig(PLOT_DIR / "exp3_tinyml_pareto_24kib_and_int8.png", dpi=150)
    plt.close(fig)


def plot_4_drift_and_cls(df_m: pd.DataFrame, df_d: pd.DataFrame):
    """Exp 4: Binary AUROC / R@Spec95 / actual OOD Spec + 2-cls vs 3-cls + alpha=2.0x rank1_detrend recovery."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), constrained_layout=True)

    # Panel A: Binary AUROC, R@Spec95 & actual_spec on test_ID vs test_OOD @ 75 dB (opp8 vs skip5)
    ax = axes[0]
    items = []
    for prot in ("opp_unique_d8", "skip5_d6"):
        for mn, ml in (("MLP_qat_int8sim", "MLP"), ("CircCNN_tiny_qat_int8sim", "CNN")):
            r_id = df_m[(df_m.protocol == prot) & (df_m.projector == "ens_r32") & (df_m.snr_scenario == "K1_75dB") & (df_m.tier == "all") & (df_m.split == "test_ID") & (df_m.model == mn)].iloc[0]
            r_od = df_m[(df_m.protocol == prot) & (df_m.projector == "ens_r32") & (df_m.snr_scenario == "K1_75dB") & (df_m.tier == "all") & (df_m.split == "test_OOD") & (df_m.model == mn)].iloc[0]
            items.append((f"{prot[:4]}\n{ml}", r_id["auroc"], r_od["auroc"], r_od["r_at_spec95"], r_od["actual_spec"]))
    x = np.arange(len(items))
    w = 0.20
    ax.bar(x - 1.5 * w, [i[1] for i in items], w, color="#4e79a7", label="ID AUROC")
    ax.bar(x - 0.5 * w, [i[2] for i in items], w, color="#f28e2b", label="OOD AUROC")
    ax.bar(x + 0.5 * w, [i[3] for i in items], w, color="#59a14f", label="OOD R@valSpec95")
    ax.bar(x + 1.5 * w, [i[4] for i in items], w, color="#e15759", label="OOD actual Spec")
    ax.axhline(0.95, color="k", ls=":", lw=0.9, label="Target Spec 0.95")
    ax.set_xticks(x)
    ax.set_xticklabels([i[0] for i in items])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Binary Detection @ 75 dB (ens_r32)\n(val-locked threshold & actual OOD Spec)")
    ax.legend(loc="lower left", fontsize=6.5, frameon=True, framealpha=0.9)

    # Panel B: 2-class (Clot vs Cond) vs 3-class (Clot/GBM/Edema) bal acc @ 75 dB
    ax = axes[1]
    items_c = []
    for prot in ("opp_unique_d8", "skip5_d6"):
        for mn, ml in (("LogReg_Ridge", "LR"), ("MLP_qat_int8sim", "MLP"), ("CircCNN_tiny_qat_int8sim", "CNN")):
            r_id = df_m[(df_m.protocol == prot) & (df_m.projector == "ens_r32") & (df_m.snr_scenario == "K1_75dB") & (df_m.tier == "all") & (df_m.split == "test_ID") & (df_m.model == mn)].iloc[0]
            r_od = df_m[(df_m.protocol == prot) & (df_m.projector == "ens_r32") & (df_m.snr_scenario == "K1_75dB") & (df_m.tier == "all") & (df_m.split == "test_OOD") & (df_m.model == mn)].iloc[0]
            items_c.append((f"{prot[:4]}\n{ml}", r_id["sub2_bal_acc"], r_od["sub2_bal_acc"], r_id["sub3_bal_acc"]))
    xc = np.arange(len(items_c))
    wc = 0.25
    ax.bar(xc - wc, [i[1] for i in items_c], wc, color="#0d6efd", label="ID 2-cls (Clot vs Cond)")
    ax.bar(xc, [i[2] for i in items_c], wc, color="#6ea8fe", label="OOD 2-cls")
    ax.bar(xc + wc, [i[3] for i in items_c], wc, color="#adb5bd", label="ID 3-cls (diag. only)")
    ax.set_xticks(xc)
    ax.set_xticklabels([i[0] for i in items_c], fontsize=7)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("2-Class Primary vs 3-Class Diagnostic\n(GBM↔Edema overlap under Rasool 2023)")
    ax.legend(loc="lower left", fontsize=6.5, frameon=True, framealpha=0.9)

    # Panel C: Additive smooth_dipole_drift alpha=2.0x raw vs rank1_detrend recovery @ 75 dB (test_ID AUROC)
    ax = axes[2]
    dfd = df_d[(df_d.test_type == "smooth_dipole_drift") & (df_d.split == "test_ID")]
    d_items = []
    for prot in ("opp_unique_d8", "skip5_d6"):
        for mn, ml in (("MLP_qat_int8sim", "MLP"), ("CircCNN_tiny_qat_int8sim", "CNN")):
            s = dfd[(dfd.protocol == prot) & (dfd.model == mn)]
            a0 = float(s[(s.alpha_x_sigma == 0.0) & (s.mitigation == "raw")]["auroc"].iloc[0])
            a2r = float(s[(s.alpha_x_sigma == 2.0) & (s.mitigation == "raw")]["auroc"].iloc[0])
            a2d = float(s[(s.alpha_x_sigma == 2.0) & (s.mitigation == "rank1_detrend")]["auroc"].iloc[0])
            d_items.append((f"{prot[:4]}\n{ml}", a0, a2r, a2d))
    xd = np.arange(len(d_items))
    wd = 0.25
    ax.bar(xd - wd, [i[1] for i in d_items], wd, color="#6c757d", label="α=0 (white only)")
    ax.bar(xd, [i[2] for i in d_items], wd, color="#dc3545", label="α=2× raw")
    ax.bar(xd + wd, [i[3] for i in d_items], wd, color="#198754", label="α=2× rank1_detrend")
    ax.set_xticks(xd)
    ax.set_xticklabels([i[0] for i in d_items])
    ax.set_ylim(0.45, 1.05)
    ax.set_ylabel("Binary AUROC (test_ID @ 75 dB)")
    ax.set_title("Additive Dipole Drift (α=2.0× σ_white)\nraw vs src.robust_pperp.rank1_detrend")
    ax.legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.9)

    fig.suptitle("Phase 3C — Binary Detection, Subtype Overlap & Additive Drift Mitigation Summary", fontweight="bold")
    fig.savefig(PLOT_DIR / "exp4_drift_and_bin_2cls_summary.png", dpi=150)
    plt.close(fig)


def main():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    s0 = json.loads((RES_DIR / "step0_parity_gate.json").read_text())
    ea = json.loads((RES_DIR / "expA_parity_and_born_check.json").read_text())
    ms = json.loads((RES_DIR / "models_summary.json").read_text())

    df_m = pd.read_csv(RES_DIR / "expB_all_models_metrics.csv")
    df_g = pd.read_csv(RES_DIR / "expB_classical_greit_metrics.csv")
    df_b = pd.read_csv(RES_DIR / "expB_tinyml_budget_and_quant.csv")
    df_c = pd.read_csv(RES_DIR / "expB_learning_curves.csv")
    df_d = pd.read_csv(RES_DIR / "expC_drift_and_fault_check.csv")

    plot_1_loc(df_m)
    plot_2_curves_and_gaps(df_c, df_m)
    plot_3_pareto(df_b)
    plot_4_drift_and_cls(df_m, df_d)

    # Check plot sizes
    plot_sizes = {p.name: round(p.stat().st_size / 1024.0, 1) for p in sorted(PLOT_DIR.glob("*.png"))}
    tot_plot_kb = sum(plot_sizes.values())
    print(f"Plots saved ({len(plot_sizes)} files, {tot_plot_kb:.1f} KiB total): {plot_sizes}")

    # Extract concise headline table for JSON & Markdown report (@ 75 dB, ens_r32, tier=all)
    def _tbl_75(split_n):
        sub = df_m[(df_m.projector == "ens_r32") & (df_m.snr_scenario == "K1_75dB") & (df_m.split == split_n) & (df_m.tier == "all")]
        return sub[["protocol", "model", "auroc", "r_at_spec95", "actual_spec", "sub2_bal_acc", "sub3_bal_acc", "sec8", "sec8_pm1", "quad4", "mae_deg_med", "pe_mm_med", "pe_r_med"]].to_dict(orient="records")

    ens_cmp = df_m[(df_m.model == "LogReg_Ridge") & (df_m.snr_scenario == "K1_75dB") & (df_m.tier == "all") & (df_m.split.isin(["test_ID", "test_OOD"]))]

    summary = {
        "stage": "STAGE3C_PHASE3C_3D_TINYML",
        "step0_parity_all_pass": bool(s0["all_pass"]),
        "step0_parity_checks": s0["parity_checks"],
        "step0_numba_vs_scipy_3888381": s0["numba_vs_scipy_3888381_1rhs"],
        "circcnn_equivariance_max_err": ms["circcnn_equivariance_max_err"],
        "expA_counts": ea["counts"],
        "expA_solver_stats_fresh_nl": ea["solver_stats_fresh_nl"],
        "expA_mw_born_vs_nl_test_id": ea["mw_born_vs_nl_test_id"],
        "headline_test_ID_75dB_ens_r32": _tbl_75("test_ID"),
        "headline_test_OOD_75dB_ens_r32": _tbl_75("test_OOD"),
        "ens_r32_vs_ens_r48_logreg_75dB": ens_cmp[["protocol", "projector", "split", "auroc", "actual_spec", "sec8", "pe_r_med"]].to_dict(orient="records"),
        "classical_greit_75dB": df_g.to_dict(orient="records"),
        "tinyml_budget_and_quant": df_b.to_dict(orient="records"),
        "drift_and_fault_check": df_d.to_dict(orient="records"),
        "plot_sizes_kib": plot_sizes,
        "caveat_labels": [
            "single 49 y male MRI (3888381)",
            "+Y/-Y chirality UNVERIFIED",
            "APPROX_DIGITIZED",
            "CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET",
            "PARAMETRIC_MIXING_BRACKET",
            "NEEDS_MANUAL_CITATION_CHECK",
            "single-anatomy parametric cross-subject proxies",
            "K=64* ideal white-noise lower bound",
            "ESTIMATED_INT8_BYTES",
            "int8_sim (not on-MCU execution)",
            "DESKTOP_CPU_TIMING_ONLY",
        ],
    }
    (RES_DIR / "stage3c_phase3c_3d_tinyml_metrics.json").write_text(json.dumps(summary, indent=2))

    # Build clean Markdown report strictly from verified disk numbers
    def _fmt(v, nd=3):
        return "—" if pd.isna(v) else f"{float(v):.{nd}f}"

    md = []
    md.append("# Phase 3C — `3888381` Parity Gate, Larger `MW-Born` Benchmark, Classical vs `TinyGN` vs `MLP` vs `CircCNN_tiny` & `int8_sim` Audit")
    md.append("")
    md.append("## 1. Scope & Mandatory Honesty Labels")
    md.append("- **Head model:** `single 49 y male MRI (3888381)`, `odc-by`, `4.0 mm` FVM (`60,222` active voxels, `MD5=247d5f512295fb4fd8fe66031ba059fc`), `+Y/-Y chirality UNVERIFIED`.")
    md.append("- **Dielectric brackets:** `APPROX_DIGITIZED` (Yang 2016 rabbit *ex vivo* clot), `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET`, `PARAMETRIC_MIXING_BRACKET` (`edema` `U[0.118, 0.50] S/m`), `NEEDS_MANUAL_CITATION_CHECK` (`GBM` Rasool 2023 `200 kHz`).")
    md.append("- **OOD proxies:** `single-anatomy parametric cross-subject proxies` (`D2_spongiosa`, `skull_0.5x`, `ring_z_plus4mm`, own `subj_ci`, `D1`-ensemble `P⊥`).")
    md.append("- **Noise & hardware labels:** `K=64* ideal white-noise lower bound` (`-18.06 dB`), `ESTIMATED_INT8_BYTES` (weights/scales/biases/coords only; excludes SRAM activation buffers & MCU runtime overhead), `int8_sim (not on-MCU execution)`, `DESKTOP_CPU_TIMING_ONLY`.")
    md.append("")
    md.append("## 2. Step 0 — `3888381` & `numba` Parity Gate (`Poin 5` Open Caveat Closed)")
    md.append(f"- **Overall verdict:** **`{'ALL_PASS' if s0['all_pass'] else 'FAIL'}`** (`wall={s0['wall_s']} s`)")
    nb3 = s0["numba_vs_scipy_3888381_1rhs"]
    md.append(f"- **`numba` vs pure-NumPy/SciPy fallback (`3888381`, `1-RHS`, `sym_A2={nb3['sym_A2']}`):** `iters={nb3['numba_iters']}/{nb3['scipy_iters']}`, `rel_diff_x={nb3['rel_diff_x']:.3e}`, `numba={nb3['numba_time_s']} s` vs `scipy={nb3['scipy_time_s']} s` (`{nb3['scipy_time_s']/max(nb3['numba_time_s'],1e-9):.1f}×` speedup).")
    md.append(f"- **Exact cyclic-shift equivariance:** `skip5_d6` `(16, 12)` `max_err = {s0['cyclic_equivariance']['skip5_d6']['max_err']:.2e}`; `opp_unique_d8` expanded via exact antiparallel half-swap `-np.roll(v_rel, 6, axis=1)` to `(16, 12)` `max_err = {s0['cyclic_equivariance']['opp_unique_d8']['max_err']:.2e}`; `CircCNN_tiny` even-shift (`2..14`, `G2a`-preserving) `max_err = {ms['circcnn_equivariance_max_err']:.2e}`.")
    md.append("")
    md.append("| Parity Check | Got | Ref | Rel Diff (%) | Status |")
    md.append("|---|---:|---:|---:|---|")
    for ch in s0["parity_checks"]:
        md.append(f"| {ch['check']} | `{ch['got']:.8g}` | `{ch['ref']:.8g}` | `{ch['rel_diff_pct']:.5f}%` | `{'PASS' if ch['pass'] else 'FAIL'}` |")
    md.append("")
    md.append("## 3. Exp A — Larger `MW-Born` Dataset & Expanded Exact Nonlinear Test Sets")
    cnt = ea["counts"]
    ss = ea["solver_stats_fresh_nl"]
    md.append(f"- **`train` (`MW-Born`):** `{cnt['train_total']}` (`{cnt['train_null']}` healthy residual nulls + `{cnt['train_lesion']}` lesions), **`val`:** `{cnt['val_total']}` (`{cnt['val_null']}` nulls + `{cnt['val_lesion']}` lesions).")
    md.append(f"- **Exact nonlinear 3D FVM held-out test sets (zero inverse crime!):** `test_ID={cnt['test_id_lesion']}` lesions (`{cnt['test_id_cached']}` cached + `{cnt['test_id_fresh']}` fresh) + `{cnt['test_id_null_nl']}` NL jitter nulls; `test_OOD={cnt['test_ood_lesion']}` lesions (`{cnt['test_ood_cached']}` cached + `{cnt['test_ood_fresh']}` fresh) + `{cnt['test_ood_null_nl']}` NL jitter nulls.")
    md.append(f"- **Fresh NL solver stats:** `{ss['n_solves']}` solves, `{ss['n_fallbacks']}` fallbacks, `max_rel_res={ss['max_rel_res']:.2e}`, `max_recip={ss['max_recip_err']:.2e}`, `max_gauge={ss['max_gauge_err']:.2e}`.")
    md.append("")
    md.append("## 4. Exp B — Headline Results @ `75 dB` (`ens_r32`, `tier=all`)")
    md.append("### 4.1 Held-Out Exact Nonlinear `test_ID`")
    md.append("| Protocol | Model | AUROC | R@Spec95 | 2-cls bal | 3-cls bal | Sec8 | Sec8±1 | Quad4 | MAE° | PE mm | PE/R |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in _tbl_75("test_ID"):
        md.append(f"| `{r['protocol']}` | `{r['model']}` | {_fmt(r['auroc'])} | {_fmt(r['r_at_spec95'])} | {_fmt(r['sub2_bal_acc'])} | {_fmt(r['sub3_bal_acc'])} | {_fmt(r['sec8'])} | {_fmt(r['sec8_pm1'])} | {_fmt(r['quad4'])} | {_fmt(r['mae_deg_med'],1)} | {_fmt(r['pe_mm_med'],1)} | {_fmt(r['pe_r_med'])} |")
    md.append("")
    md.append("### 4.2 Held-Out Exact Nonlinear `test_OOD` (`D2_spongiosa`, `skull_0.5x`, `ring_z_plus4mm`)")
    md.append("| Protocol | Model | AUROC | R@valSpec95 | Actual OOD Spec | 2-cls bal | Sec8 | Sec8±1 | MAE° | PE mm | PE/R |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in _tbl_75("test_OOD"):
        md.append(f"| `{r['protocol']}` | `{r['model']}` | {_fmt(r['auroc'])} | {_fmt(r['r_at_spec95'])} | {_fmt(r['actual_spec'])} | {_fmt(r['sub2_bal_acc'])} | {_fmt(r['sec8'])} | {_fmt(r['sec8_pm1'])} | {_fmt(r['mae_deg_med'],1)} | {_fmt(r['pe_mm_med'],1)} | {_fmt(r['pe_r_med'])} |")
    md.append("")
    md.append("### 4.3 Classical Solvers GREIT-Style Metrics & CPU Timing (`75 dB`, `ens_r32`)")
    md.append("| Protocol | Model | Split | PE mm | PE/R | MAE° | Sec8 | RES | AR | SD | CPU ms/f |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in df_g.iterrows():
        md.append(f"| `{r['protocol']}` | `{r['model']}` | `{r['split']}` | {_fmt(r['pe_mm_med'],1)} | {_fmt(r['pe_r_med'])} | {_fmt(r['mae_deg_med'],1)} | {_fmt(r['sec8'])} | {_fmt(r['RES_med'])} | {_fmt(r['AR_med'])} | {_fmt(r['SD_med'])} | {_fmt(r['cpu_ms_per_frame'],3)} |")
    md.append("")
    md.append("### 4.4 TinyML Budget & `fp32 → int8_sim` Quantization (`ESTIMATED_INT8_BYTES`, Excludes SRAM Buffers)")
    md.append("| Protocol | Model | Params | Est `int8` B | MACs/f | `fp32` AUROC | `QAT` AUROC | `fp32` S8 | `PTQ` S8 | `QAT` S8 | `fp32→QAT` ΔPE mm |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in df_b.iterrows():
        qat_au = r["int8_qat_auroc"] if "int8_qat_auroc" in r else np.nan
        qat_s8 = r["int8_qat_sec8"] if "int8_qat_sec8" in r else np.nan
        dpe = r["delta_pe_mm_qat"] if ("delta_pe_mm_qat" in r and pd.notna(r["delta_pe_mm_qat"])) else r.get("delta_pe_mm_ptq", np.nan)
        md.append(f"| `{r['protocol']}` | `{r['model']}` | {int(r['n_params'])} | {int(r['est_int8_bytes'])} | {int(r['macs_per_frame'])} | {_fmt(r['fp32_auroc'])} | {_fmt(qat_au)} | {_fmt(r['fp32_sec8'])} | {_fmt(r['int8_ptq_sec8'])} | {_fmt(qat_s8)} | {_fmt(dpe,2)} |")
    md.append("")
    md.append("## 5. Exp C — Additive Dipole Drift (`α=2.0×`) & `e0` Fault Check")
    md.append("| Protocol | Test | Split | α | Mitigation | Model | AUROC | Sec8 | PE mm |")
    md.append("|---|---|---|---:|---|---|---:|---:|---:|")
    for _, r in df_d.iterrows():
        md.append(f"| `{r['protocol']}` | `{r['test_type']}` | `{r['split']}` | {_fmt(r['alpha_x_sigma'],1)} | `{r['mitigation']}` | `{r['model']}` | {_fmt(r['auroc'])} | {_fmt(r['sec8'])} | {_fmt(r['pe_mm_med'],1)} |")
    md.append("")
    md.append("## 6. Artifacts & Plots")
    md.append(f"- Plots (`{tot_plot_kb:.1f} KiB` total, `dpi=150`): " + ", ".join(f"`plots/{k}` ({v} KiB)" for k, v in plot_sizes.items()))
    md.append("- CSV/JSON outputs in `results/`: `step0_parity_gate.json`, `expA_test_lesions_meta.csv`, `expA_parity_and_born_check.json`, `expB_all_models_metrics.csv`, `expB_classical_greit_metrics.csv`, `expB_tinyml_budget_and_quant.csv`, `expB_learning_curves.csv`, `expC_drift_and_fault_check.csv`, `models_summary.json`, `stage3c_phase3c_3d_tinyml_metrics.json`.")
    (OUT_DIR / "stage3c_phase3c_3d_tinyml_report.md").write_text("\n".join(md) + "\n")
    print("Report & summary JSON written successfully.")


if __name__ == "__main__":
    main()
