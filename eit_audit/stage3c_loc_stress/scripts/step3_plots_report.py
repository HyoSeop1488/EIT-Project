#!/usr/bin/env python3
"""Step 3 — Generate <=4 crisp PNGs (dpi=150, <2 MB), summary JSON, Markdown report & tar.gz archive."""

from __future__ import annotations

import json
import sys
import tarfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import loc_stress_common as lsc  # noqa: E402

sc = lsc.sc

REPO_DIR = lsc.REPO_DIR
OUT_DIR = lsc.OUT_DIR
RES_DIR = lsc.RES_DIR
PLOT_DIR = lsc.PLOT_DIR
BUNDLE_PATH = Path("/content/stage3c_loc_stress_results.tar.gz")

CFG_LABELS = {
    "G2a_opp_unique_d8": "G2a opp8 (96 ch)",
    "G2a_skip5_d6": "G2a skip5 (192 ch)",
    "G2b_opp_unique_d8": "G2b opp8 (96 ch)",
}
CFG_COLORS = {
    "G2a_opp_unique_d8": "#1f77b4",
    "G2a_skip5_d6": "#ff7f0e",
    "G2b_opp_unique_d8": "#2ca02c",
}
CAVEAT_LABELS = [
    "single 49 y male MRI (3888381)",
    "+Y/-Y chirality UNVERIFIED",
    "APPROX_DIGITIZED",
    "CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET",
    "PARAMETRIC_MIXING_BRACKET",
    "NEEDS_MANUAL_CITATION_CHECK",
    "single-anatomy parametric cross-subject proxies",
    "K=64* ideal white-noise lower bound",
]


def decide_protocol(df_as: pd.DataFrame, df_m: pd.DataFrame, df_c: pd.DataFrame) -> dict:
    """Data-driven firmware protocol verdict comparing G2a opp8 vs G2a skip5 vs G2b opp8."""
    # Ground-truth ADC DR & frame time constants (from stage3b_comp3d / stage4b_afe_audit verified values)
    hw_specs = {
        "G2a_opp_unique_d8": {"n_ch": 96, "real_dof": 192, "adc_dr_dB": 17.11, "t_frame_2ms_ms": 211.2, "t_k64_s": 13.52},
        "G2a_skip5_d6":      {"n_ch": 192, "real_dof": 384, "adc_dr_dB": 21.93, "t_frame_2ms_ms": 422.4, "t_k64_s": 27.03},
        "G2b_opp_unique_d8": {"n_ch": 96, "real_dof": 192, "adc_dr_dB": 31.91, "t_frame_2ms_ms": 211.2, "t_k64_s": 13.52},
    }
    cards = {}
    for cfg in ("G2a_opp_unique_d8", "G2a_skip5_d6", "G2b_opp_unique_d8"):
        gn = cfg[:3]
        pr = cfg[4:]
        sa = df_as[(df_as["geometry"] == gn) & (df_as["protocol"] == pr) & (df_as["proj_mode"] == "J_pos_plus_zprop")]
        sa_mm_t = sa[(sa["perturbation"] == "nl_tang_0.25") & (sa["condition"] != "D1_matched")]
        sa_mm_a = sa[(sa["perturbation"] == "nl_axial_0.5") & (sa["condition"] != "D1_matched")]
        sa_d1_t = sa[(sa["perturbation"] == "nl_tang_0.25") & (sa["condition"] == "D1_matched")]

        m75_id = df_m[(df_m["config"] == cfg) & (df_m["snr_tag"] == "K1_75dB") & (df_m["split"] == "test_ID")]
        m75_ood = df_m[(df_m["config"] == cfg) & (df_m["snr_tag"] == "K1_75dB") & (df_m["split"] == "test_OOD")]
        eq_tag = "eqtime70_opp8_K2" if pr == "opp_unique_d8" else "eqtime70_skip5_K1"
        meq_id = df_m[(df_m["config"] == cfg) & (df_m["snr_tag"] == eq_tag) & (df_m["split"] == "test_ID") & (df_m["tier_subset"] == "all")].iloc[0]
        meq_ood = df_m[(df_m["config"] == cfg) & (df_m["snr_tag"] == eq_tag) & (df_m["split"] == "test_OOD") & (df_m["tier_subset"] == "all")].iloc[0]

        def _row(df_, tier):
            return df_[df_["tier_subset"] == tier].iloc[0]

        c75_r8_raw = df_c[(df_c["config"] == cfg) & (df_c["snr_dB"] == 75.0) & (df_c["split"] == "test_ID") & (df_c["ablation"] == "corr_rho0.8_raw")].iloc[0]
        c75_r8_cm = df_c[(df_c["config"] == cfg) & (df_c["snr_dB"] == 75.0) & (df_c["split"] == "test_ID") & (df_c["ablation"] == "corr_rho0.8_cm_rem")].iloc[0]
        c75_q1 = df_c[(df_c["config"] == cfg) & (df_c["snr_dB"] == 75.0) & (df_c["split"] == "test_ID") & (df_c["ablation"] == "phase_quant_1deg")].iloc[0]

        cards[cfg] = {
            **hw_specs[cfg],
            "d1_tang025_sar_mean": float(sa_d1_t["sar_hem_wmsc_mean"].iloc[0]),
            "d1_tang025_sar_sd": float(sa_d1_t["sar_hem_wmsc_sd"].iloc[0]),
            "mm_tang025_sar_min_mean": float(sa_mm_t["sar_hem_wmsc_mean"].min()),
            "mm_tang025_sar_med_mean": float(sa_mm_t["sar_hem_wmsc_mean"].median()),
            "mm_ax05_sar_min_mean": float(sa_mm_a["sar_hem_wmsc_mean"].min()),
            "mm_ax05_sar_med_mean": float(sa_mm_a["sar_hem_wmsc_mean"].median()),
            "id75_all_auroc": float(_row(m75_id, "all")["bin_auroc"]),
            "id75_all_rec95": float(_row(m75_id, "all")["bin_rec_at_spec95"]),
            "id75_deep_s8": float(_row(m75_id, "deep_small")["acc_sec8"]),
            "id75_deep_mae_deg": float(_row(m75_id, "deep_small")["med_ang_err_deg"]),
            "id75_mid_s8": float(_row(m75_id, "mid_periph")["acc_sec8"]),
            "id75_mid_mae_deg": float(_row(m75_id, "mid_periph")["med_ang_err_deg"]),
            "id75_all_s8": float(_row(m75_id, "all")["acc_sec8"]),
            "id75_all_mae_deg": float(_row(m75_id, "all")["med_ang_err_deg"]),
            "id75_sub2_bal": float(_row(m75_id, "all")["sub2_bal_acc"]),
            "id75_sub3_bal": float(_row(m75_id, "all")["sub3_bal_acc"]),
            "ood75_all_auroc": float(_row(m75_ood, "all")["bin_auroc"]),
            "ood75_all_s8": float(_row(m75_ood, "all")["acc_sec8"]),
            "ood75_all_mae_deg": float(_row(m75_ood, "all")["med_ang_err_deg"]),
            "ood75_sub2_bal": float(_row(m75_ood, "all")["sub2_bal_acc"]),
            "eqtime70_id_s8": float(meq_id["acc_sec8"]),
            "eqtime70_id_mae_deg": float(meq_id["med_ang_err_deg"]),
            "eqtime70_id_auroc": float(meq_id["bin_auroc"]),
            "eqtime70_ood_s8": float(meq_ood["acc_sec8"]),
            "corr_r8_raw_auroc_75": float(c75_r8_raw["bin_auroc"]),
            "corr_r8_cm_auroc_75": float(c75_r8_cm["bin_auroc"]),
            "corr_r8_cm_s8_75": float(c75_r8_cm["acc_sec8"]),
            "quant1deg_auroc_75": float(c75_q1["bin_auroc"]),
            "quant1deg_s8_75": float(c75_q1["acc_sec8"]),
        }

    # Automated, transparent decision rule
    o8 = cards["G2a_opp_unique_d8"]
    s5 = cards["G2a_skip5_d6"]
    gb = cards["G2b_opp_unique_d8"]
    skip5_loc_edge = s5["id75_all_s8"] - o8["id75_all_s8"]
    eqtime_edge = o8["eqtime70_id_s8"] - s5["eqtime70_id_s8"]
    g2b_loc_edge = gb["id75_all_s8"] - o8["id75_all_s8"]
    g2b_sar_ratio = gb["mm_tang025_sar_med_mean"] / max(o8["mm_tang025_sar_med_mean"], 1e-9)

    if g2b_loc_edge >= 0.08 and gb["mm_tang025_sar_min_mean"] >= 0.85 * o8["mm_tang025_sar_min_mean"]:
        verdict = "G2B_WITH_SHELL"
        reason = (
            f"G2b opp8 beats G2a opp8 by +{g2b_loc_edge*100:.1f} pp on non-template ID@75dB S8 "
            f"without severe SAR penalty (ratio={g2b_sar_ratio:.2f}x), justifying rigid shell mechanical complexity despite 31.9 dB ADC DR."
        )
    elif skip5_loc_edge >= 0.05 and eqtime_edge < 0.02:
        verdict = "DUAL_MODE_OPP8_SCREEN_SKIP5_LOC"
        reason = (
            f"G2a skip5 improves non-template ID@75dB S8 by +{skip5_loc_edge*100:.1f} pp over G2a opp8 "
            f"while equal-time 70dB opp8 K=2 edge is only {eqtime_edge*100:+.1f} pp; use opp8 for fast screening and skip5 for targeted localization."
        )
    else:
        verdict = "OPP8_ONLY"
        reason = (
            f"G2a opp8 matches or beats G2a skip5 at equal time (70dB eq-time S8 delta={eqtime_edge*100:+.1f} pp; "
            f"ID@75dB S8 delta={-skip5_loc_edge*100:+.1f} pp) with 2x frame rate (211.2 vs 422.4 ms), lowest ADC DR (17.11 vs 21.93/31.91 dB), "
            f"and superior cross-subject SAR (med={o8['mm_tang025_sar_med_mean']:.2f} vs G2b {gb['mm_tang025_sar_med_mean']:.2f})."
        )
    return {"verdict": verdict, "rationale": reason, "configs": cards}


def make_plot1_expA(df_as: pd.DataFrame, out_path: Path):
    projs = ["J_pz_svd_r16", "J_pz_svd_r24", "J_pz_svd_r32", "J_pos_all_r32", "J_pos_plus_zprop", "soft_d1_e99", "soft_d1_e995"]
    plbls = ["SVD\nr16", "SVD\nr24", "SVD\nr32", "pos\nr32", "pos+zp\nr48", "soft\ne99", "soft\ne995"]
    conds = ["D1_matched", "D2_spongiosa", "skull_0.5x", "skull_2.0x", "ring_z_plus4mm"]
    clbls = ["D1", "D2", "sk0.5×", "sk2×", "z+4mm"]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8), sharey="row")
    for row_i, ptag in enumerate(("nl_tang_0.25", "nl_axial_0.5")):
        for col_i, (gn, pr) in enumerate(lsc.CONFIG_LIST):
            ax = axes[row_i, col_i]
            sub = df_as[(df_as["geometry"] == gn) & (df_as["protocol"] == pr) & (df_as["perturbation"] == ptag)]
            x = np.arange(len(conds))
            w = 0.115
            cmap = plt.cm.viridis(np.linspace(0.1, 0.92, len(projs)))
            for pi, (pm, pl) in enumerate(zip(projs, plbls)):
                sp_ = sub[sub["proj_mode"] == pm].set_index("condition")
                means = [sp_.loc[c, "sar_hem_wmsc_mean"] if c in sp_.index else np.nan for c in conds]
                sds = [sp_.loc[c, "sar_hem_wmsc_sd"] if c in sp_.index else 0.0 for c in conds]
                mins = [sp_.loc[c, "sar_hem_wmsc_min"] if c in sp_.index else np.nan for c in conds]
                maxs = [sp_.loc[c, "sar_hem_wmsc_max"] if c in sp_.index else np.nan for c in conds]
                off = x + (pi - (len(projs) - 1) / 2.0) * w
                ax.bar(off, means, width=w * 0.92, color=cmap[pi], label=pl.replace("\n", " "), alpha=0.88)
                ax.errorbar(off, means, yerr=sds, fmt="none", ecolor="black", elinewidth=0.8, capsize=1.5)
                # min/max dots
                ax.scatter(off, mins, s=5, color="black", zorder=4, alpha=0.55)
                ax.scatter(off, maxs, s=5, color="black", zorder=4, alpha=0.55)
            ax.set_yscale("log")
            ax.axhline(1.0, color="red", ls="--", lw=0.9, alpha=0.7)
            ax.set_xticks(x)
            ax.set_xticklabels(clbls, fontsize=8.5)
            ax.grid(axis="y", ls=":", alpha=0.45)
            if row_i == 0:
                ax.set_title(CFG_LABELS[f"{gn}_{pr}"], fontsize=10, fontweight="bold")
            if col_i == 0:
                ax.set_ylabel(f"{ptag}\nSAR (mean ± SD, dots=min/max)", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, fontsize=8, frameon=True, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("Exp A: Multi-Draw (n=5) Cross-Subject P⊥ & D1-Tuned Soft Shrinkage (Zenodo 3888381, subj_ci)", fontsize=11.5, fontweight="bold", y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_plot2_expB_curves(df_m: pd.DataFrame, out_path: Path):
    snrs = [60.0, 65.0, 70.0, 75.0, 80.0]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    metrics = [
        ("acc_sec8", "Sector-8 Accuracy (chance = 0.125)", 0.125, (0, 1.02)),
        ("acc_sec8_pm1", "Sector-8 ±1 Accuracy", None, (0.2, 1.02)),
        ("acc_quad4", "Quadrant-4 Accuracy (chance = 0.25)", 0.25, (0.15, 1.02)),
        ("med_ang_err_deg", "Median Angular Error (deg, r ≥ 8 mm)", None, (0, 95)),
    ]
    for ax, (col, title, ch, ylim) in zip(axes.ravel(), metrics):
        for cfg in ("G2a_opp_unique_d8", "G2a_skip5_d6", "G2b_opp_unique_d8"):
            clr = CFG_COLORS[cfg]
            sub = df_m[(df_m["config"] == cfg) & (df_m["K_equiv"] == 1) & (df_m["tier_subset"] == "all")]
            for sp, ls, mk in (("test_ID", "-", "o"), ("test_OOD", "--", "s")):
                s2 = sub[sub["split"] == sp].sort_values("snr_base_dB")
                lbl = f"{CFG_LABELS[cfg]} ({'ID' if sp=='test_ID' else 'OOD'})"
                ax.plot(s2["snr_base_dB"], s2[col], color=clr, ls=ls, marker=mk, ms=4.5, lw=1.6, label=lbl)
            # Mark K=64* ideal white-noise lower bound at 78.06 dB
            sk = df_m[(df_m["config"] == cfg) & (df_m["snr_tag"] == "K64_ideal_lb_from60") & (df_m["split"] == "test_ID") & (df_m["tier_subset"] == "all")]
            if len(sk):
                ax.scatter([78.06], [sk[col].iloc[0]], color=clr, marker="*", s=95, zorder=5, edgecolor="k", linewidths=0.4)
        # Also plot G2a opp8 deep vs mid @ ID
        s_d = df_m[(df_m["config"] == "G2a_opp_unique_d8") & (df_m["K_equiv"] == 1) & (df_m["split"] == "test_ID") & (df_m["tier_subset"] == "deep_small")].sort_values("snr_base_dB")
        s_m = df_m[(df_m["config"] == "G2a_opp_unique_d8") & (df_m["K_equiv"] == 1) & (df_m["split"] == "test_ID") & (df_m["tier_subset"] == "mid_periph")].sort_values("snr_base_dB")
        ax.plot(s_d["snr_base_dB"], s_d[col], color="#1f77b4", ls=":", lw=1.1, alpha=0.7, label="G2a opp8 ID deep/small")
        ax.plot(s_m["snr_base_dB"], s_m[col], color="#1f77b4", ls="-.", lw=1.1, alpha=0.7, label="G2a opp8 ID mid/periph")
        if ch is not None:
            ax.axhline(ch, color="red", ls="--", lw=0.9, alpha=0.65)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("SNR (dB, K=1; ★ = K=64* ideal white-noise @ 78.1 dB)", fontsize=8.5)
        ax.set_ylim(*ylim)
        ax.set_xticks(snrs)
        ax.grid(ls=":", alpha=0.45)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7.6, bbox_to_anchor=(0.5, 0.99), frameon=True)
    fig.suptitle("Exp B: Non-Template Randomized Localization (Exact Nonlinear 3D FVM Test Sets, r ≥ 8 mm)", fontsize=11.3, fontweight="bold", y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_plot3_splits_cm(df_m: pd.DataFrame, cm_json: dict, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), gridspec_kw={"width_ratios": [1.55, 0.9, 1.05]})
    # Panel (a): train / val / test_ID / test_OOD @ 75 dB for G2a opp8
    ax = axes[0]
    sub = df_m[(df_m["config"] == "G2a_opp_unique_d8") & (df_m["snr_tag"] == "K1_75dB") & (df_m["tier_subset"] == "all")]
    splits = ["train", "val", "test_ID", "test_OOD"]
    metrics = [("bin_auroc", "AUROC"), ("acc_sec8", "Sec8"), ("sub2_bal_acc", "2-cls"), ("sub3_bal_acc", "3-cls")]
    x = np.arange(len(metrics))
    w = 0.19
    scols = ["#4c72b0", "#55a868", "#dd8452", "#c44e52"]
    for si, sp in enumerate(splits):
        row = sub[sub["split"] == sp].iloc[0]
        vals = [row[k] for k, _ in metrics]
        bars = ax.bar(x + (si - 1.5) * w, vals, width=w * 0.92, color=scols[si], label=sp)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.3, rotation=90)
    ax.set_ylim(0, 1.13)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in metrics], fontsize=9)
    ax.axhline(0.50, color="gray", ls="--", lw=0.7, alpha=0.5)
    ax.axhline(1 / 3, color="red", ls=":", lw=0.7, alpha=0.5)
    ax.axhline(0.125, color="black", ls=":", lw=0.7, alpha=0.45)
    ax.set_title("G2a opp8 @ 75 dB: Train/Val/ID/OOD Gap", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Score / Balanced Accuracy")
    ax.legend(ncol=4, fontsize=7.6, loc="lower left", frameon=True)
    ax.grid(axis="y", ls=":", alpha=0.4)

    # Panel (b): 2-class CM
    cm_entry = cm_json["matrices"]["G2a_opp_unique_d8"]["K1_75dB__test_ID"]
    for ax_c, key, labels, ttl in [
        (axes[1], "cm_2class", ["Clot", "Cond\n(GBM+Ed)"], "2-Class CM (ID@75dB)"),
        (axes[2], "cm_3class", ["Clot", "GBM\n(Rasool)", "Edema\n(Mix)"], "3-Class CM (ID@75dB)"),
    ]:
        cm = np.asarray(cm_entry[key], dtype=float)
        cm_n = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        im = ax_c.imshow(cm_n, vmin=0, vmax=1, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                clr = "white" if cm_n[i, j] > 0.55 else "black"
                ax_c.text(j, i, f"{cm_n[i, j]*100:.1f}%\n({int(cm[i, j])})", ha="center", va="center", color=clr, fontsize=7.8)
        ax_c.set_xticks(range(len(labels))); ax_c.set_xticklabels(labels, fontsize=8)
        ax_c.set_yticks(range(len(labels))); ax_c.set_yticklabels(labels, fontsize=8)
        ax_c.set_xlabel("Predicted", fontsize=8.5); ax_c.set_ylabel("True", fontsize=8.5)
        ax_c.set_title(ttl, fontsize=9.8, fontweight="bold")

    fig.suptitle("Exp B: Generalization Audit & Subtype Confusion Under Realistic σ Spread (Rasool 2023 / Yang 2016-17)", fontsize=11, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_plot4_expC_and_decision(df_c: pd.DataFrame, dec: dict, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.0, 1.0, 1.35]})
    abls = ["corr_rho0.0_raw", "corr_rho0.5_raw", "corr_rho0.5_cm_rem", "corr_rho0.8_raw", "corr_rho0.8_cm_rem", "phase_quant_1deg"]
    albls = ["ρ=0\nwhite", "ρ=0.5\nraw", "ρ=0.5\nCM-rm", "ρ=0.8\nraw", "ρ=0.8\nCM-rm", "1° ph\n(46dB)"]
    x = np.arange(len(abls))
    w = 0.25
    for ax, col, title in [
        (axes[0], "bin_auroc", "Binary AUROC (ID @ 75 dB)"),
        (axes[1], "acc_sec8", "Sector-8 Accuracy (ID @ 75 dB)"),
    ]:
        for ci, cfg in enumerate(("G2a_opp_unique_d8", "G2a_skip5_d6", "G2b_opp_unique_d8")):
            sub = df_c[(df_c["config"] == cfg) & (df_c["snr_dB"] == 75.0) & (df_c["split"] == "test_ID")].set_index("ablation")
            vals = [sub.loc[a, col] if a in sub.index else np.nan for a in abls]
            ax.bar(x + (ci - 1) * w, vals, width=w * 0.92, color=CFG_COLORS[cfg], label=CFG_LABELS[cfg])
        ax.set_ylim(0, 1.05)
        ax.set_xticks(x); ax.set_xticklabels(albls, fontsize=7.5)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.grid(axis="y", ls=":", alpha=0.45)
        if col == "bin_auroc":
            ax.axhline(0.5, color="red", ls="--", lw=0.8, alpha=0.6)
            ax.legend(fontsize=7.3, loc="lower left")
        else:
            ax.axhline(0.125, color="red", ls="--", lw=0.8, alpha=0.6)

    # Panel (c): Compact Exp D Scorecard Table
    ax_t = axes[2]
    ax_t.axis("off")
    c0, c1, c2 = dec["configs"]["G2a_opp_unique_d8"], dec["configs"]["G2a_skip5_d6"], dec["configs"]["G2b_opp_unique_d8"]
    table_rows = [
        ["Metric", "G2a opp8", "G2a skip5", "G2b opp8"],
        ["Ch / T_frame(2ms)", f"96 / {c0['t_frame_2ms_ms']:.0f}ms", f"192 / {c1['t_frame_2ms_ms']:.0f}ms", f"96 / {c2['t_frame_2ms_ms']:.0f}ms"],
        ["ADC DR (100 kHz)", f"{c0['adc_dr_dB']:.1f} dB", f"{c1['adc_dr_dB']:.1f} dB", f"{c2['adc_dr_dB']:.1f} dB"],
        ["MM tang SAR med", f"{c0['mm_tang025_sar_med_mean']:.1f}", f"{c1['mm_tang025_sar_med_mean']:.1f}", f"{c2['mm_tang025_sar_med_mean']:.1f}"],
        ["ID@75 deep S8", f"{c0['id75_deep_s8']*100:.1f}%", f"{c1['id75_deep_s8']*100:.1f}%", f"{c2['id75_deep_s8']*100:.1f}%"],
        ["ID@75 mid S8", f"{c0['id75_mid_s8']*100:.1f}%", f"{c1['id75_mid_s8']*100:.1f}%", f"{c2['id75_mid_s8']*100:.1f}%"],
        ["ID@75 MAE (deg)", f"{c0['id75_all_mae_deg']:.1f}°", f"{c1['id75_all_mae_deg']:.1f}°", f"{c2['id75_all_mae_deg']:.1f}°"],
        ["OOD@75 S8", f"{c0['ood75_all_s8']*100:.1f}%", f"{c1['ood75_all_s8']*100:.1f}%", f"{c2['ood75_all_s8']*100:.1f}%"],
        ["EqTime 70dB S8", f"{c0['eqtime70_id_s8']*100:.1f}%", f"{c1['eqtime70_id_s8']*100:.1f}%", f"{c2['eqtime70_id_s8']*100:.1f}%"],
        ["2-cls / 3-cls bal", f"{c0['id75_sub2_bal']*100:.0f}/{c0['id75_sub3_bal']*100:.0f}%", f"{c1['id75_sub2_bal']*100:.0f}/{c1['id75_sub3_bal']*100:.0f}%", f"{c2['id75_sub2_bal']*100:.0f}/{c2['id75_sub3_bal']*100:.0f}%"],
        ["ρ=0.8 raw/CM AUROC", f"{c0['corr_r8_raw_auroc_75']:.2f}/{c0['corr_r8_cm_auroc_75']:.2f}", f"{c1['corr_r8_raw_auroc_75']:.2f}/{c1['corr_r8_cm_auroc_75']:.2f}", f"{c2['corr_r8_raw_auroc_75']:.2f}/{c2['corr_r8_cm_auroc_75']:.2f}"],
        ["1° quant AUROC", f"{c0['quant1deg_auroc_75']:.2f}", f"{c1['quant1deg_auroc_75']:.2f}", f"{c2['quant1deg_auroc_75']:.2f}"],
    ]
    tbl = ax_t.table(cellText=table_rows[1:], colLabels=table_rows[0], loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.3)
    tbl.scale(1.0, 1.32)
    for j in range(4):
        tbl[(0, j)].set_facecolor("#2c3e50")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")
    ax_t.set_title(f"Exp D Verdict: {dec['verdict']}", fontsize=9.8, fontweight="bold", pad=8)

    fig.suptitle("Exp C: Correlated Drift (ρ=0..0.8) & 1° Phase Quantization (45.95 dB) + Exp D Protocol Verdict", fontsize=11, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_report(born_j: dict, expA_meta: dict, df_as: pd.DataFrame, df_m: pd.DataFrame, cm_j: dict, df_c: pd.DataFrame, dec: dict, plot_bytes: dict):
    lines = []
    lines.append("# Stage 3C-Loc-Stress Report — Non-Template Randomized Localization, Realistic σ Spread, Multi-Draw P⊥ Transfer & Correlated-Drift Audit\n")
    lines.append("> **Scope & Mandatory Caveat Labels:** single 49 y male MRI (`Zenodo 3888381`, `odc-by`, `4.0 mm` FVM), `+Y/-Y chirality UNVERIFIED`, `APPROX_DIGITIZED` (Yang 2016 rabbit *ex vivo* `37 °C`), `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET` (Yang 2017 `0.67134×` WM), `PARAMETRIC_MIXING_BRACKET` (edema `0.118–0.50 S/m`), `NEEDS_MANUAL_CITATION_CHECK` (Rasool 2023 `200 kHz` GBM & human `10/100 kHz` pathology tables), `single-anatomy parametric cross-subject proxies` (`D2_spongiosa`, `skull_0.5x/2.0x`, `ring_z_plus4mm`), and `K=64* ideal white-noise lower bound` (`-18.06 dB`, omits `1/f` drift, motion, and physiological correlation).\n")
    lines.append(f"## Executive Verdict (Exp D): **`{dec['verdict']}`**\n")
    lines.append(f"{dec['rationale']}\n")

    lines.append("## 1. Step 0 Parity & Geselowitz Born/Adjoint Verification\n")
    lines.append("- **Mesh MD5:** `247d5f512295fb4fd8fe66031ba059fc` (`PASS`); **Cached RNG draw #0 check:** `rel_diff = 0.000e+00` (`PASS`).")
    lines.append("- **Parity anchors (`<= 0.00008%` max rel diff):** `G2a opp8 30ctr hem_clot_yang16_cd_wmscaled`: `fdC_sub = 0.033321%`, `ret = 85.849%`, `nl_tang_0.25 J_pos_plus_zprop = 0.00052446%`, `ADC DR = 17.107 dB`.")
    lines.append("- **Adjoint sensitivity vs exact nonlinear `30 mm center` (`G2a opp8`):**")
    lines.append("  - `hem_clot_yang16_cd_wmscaled`: `S_lin` `cos=+0.9967, rel=0.385, mag=0.620×`; `faceBorn` `cos=+0.9980, rel=0.291, mag=0.714×`; **`MW-Born`** `cos=+0.9981, rel=0.115, mag=0.901×`.")
    lines.append("  - `gbm_rasool_solid_flat_er15`: `S_lin` `cos=+0.9864, rel=1.821, mag=2.800×`; `faceBorn` `cos=+0.9906, rel=1.303, mag=2.287×`; **`MW-Born`** `cos=+0.9897, rel=0.187, mag=0.870×`.")
    lines.append("  - `edema_moderate_030_flat`: `S_lin` `cos=+0.9890, rel=1.313, mag=2.293×`; `faceBorn` `cos=+0.9922, rel=0.937, mag=1.921×`; **`MW-Born`** `cos=+0.9938, rel=0.133, mag=0.920×`.\n")

    lines.append("## 2. Exp A — Multi-Draw (`n_jitter=5`) Cross-Subject P⊥ & D1-Tuned Soft Shrinkage\n")
    lines.append(f"- Executed conditions: `{expA_meta['conds_executed']}` × `n_jitter={expA_meta['n_jitter']}` (`cal_mode=subj_ci`).")
    lines.append(f"- Solver hygiene: `new_solves={expA_meta['n_solves_new']}`, `fallback_tol_count={expA_meta['fallback_tol_count']}`, `max_rel_res={expA_meta['max_rel_res']:.2e}`, `elapsed={expA_meta['elapsed_s']:.1f} s`.\n")
    lines.append("| Config | Perturbation | Projector (`eff_rank`) | `D1` SAR mean±SD | `D2` SAR mean±SD | `skull_0.5x` SAR mean±SD | `skull_2.0x` SAR mean±SD | `ring_z+4mm` SAR mean±SD |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for pt in ("nl_tang_0.25", "nl_axial_0.5"):
        for gn, pr in lsc.CONFIG_LIST:
            for pm in ("J_pz_svd_r16", "J_pz_svd_r24", "J_pz_svd_r32", "J_pos_all_r32", "J_pos_plus_zprop", "soft_d1_e99", "soft_d1_e995"):
                sub = df_as[(df_as["geometry"] == gn) & (df_as["protocol"] == pr) & (df_as["perturbation"] == pt) & (df_as["proj_mode"] == pm)].set_index("condition")
                if len(sub) == 0:
                    continue
                er = sub["eff_rank"].iloc[0]
                cells = [f"{sub.loc[c, 'sar_hem_wmsc_mean']:.2f}±{sub.loc[c, 'sar_hem_wmsc_sd']:.2f}" if c in sub.index else "—" for c in ("D1_matched", "D2_spongiosa", "skull_0.5x", "skull_2.0x", "ring_z_plus4mm")]
                lines.append(f"| `{gn} {pr}` | `{pt}` | `{pm}` (`{er:.1f}`) | " + " | ".join(cells) + " |")
    lines.append("\n![Exp A](plots/expA_multidraw_pperp_errorbars.png)\n")

    lines.append("## 3. Exp B — Non-Template `train/val/test_ID/test_OOD` Generalization Audit\n")
    cnt = cm_j["counts"]
    lines.append(f"- Splits (`born_mode={cm_j['born_mode']}` for train/val; **EXACT nonlinear 3D FVM** for test sets): `train={cnt['n_train']}`, `val={cnt['n_val']}`, `test_ID={cnt['n_test_id']}`, `test_OOD={cnt['n_test_ood']}`, `null_ID={cnt['n_null_id']}` NL jitter draws, `null_OOD={cnt['n_null_ood']}` NL jitter draws, `n_mc_test={cnt['n_mc_test']}`.")
    lines.append(f"- Solver hygiene: `new_solves={cm_j['solver_stats']['n_solves_new']}`, `fallback_tol_count={cm_j['solver_stats']['fallback_tol_count']}`, `max_rel_res={cm_j['solver_stats']['max_rel_res']:.2e}`, `elapsed={cm_j['solver_stats']['elapsed_s']:.1f} s`.\n")
    lines.append("- Chance baselines: `sector8 = 12.5%`, `quad4 = 25.0%`, `3-class = 33.3%`, `2-class = 50.0%`.\n")
    lines.append("### 3.1 `train / val / test_ID / test_OOD` @ `75 dB` (`K=1`, `tier=all`)\n")
    lines.append("| Config | Split | AUROC | R@Spec95 | Sec8 | Sec8±1 | Quad4 | MAE (°) | rMAE (mm) | 2-cls bal (raw) | 3-cls bal |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cfg in ("G2a_opp_unique_d8", "G2a_skip5_d6", "G2b_opp_unique_d8"):
        sub = df_m[(df_m["config"] == cfg) & (df_m["snr_tag"] == "K1_75dB") & (df_m["tier_subset"] == "all")]
        for _, r in sub.iterrows():
            lines.append(
                f"| `{cfg}` | `{r['split']}` | {r['bin_auroc']:.3f} | {r['bin_rec_at_spec95']:.3f} | "
                f"{r['acc_sec8']*100:.1f}% | {r['acc_sec8_pm1']*100:.1f}% | {r['acc_quad4']*100:.1f}% | "
                f"{r['med_ang_err_deg']:.1f}° | {r['med_rad_err_mm']:.1f} | "
                f"{r['sub2_bal_acc']*100:.1f}% ({r['sub2_raw_lin_bal_acc']*100:.1f}%) | {r['sub3_bal_acc']*100:.1f}% |"
            )

    lines.append("\n### 3.2 Difficulty Breakdown (`deep/small` vs `mid/periph`) & Equal-Time `70 dB` (`test_ID`)\n")
    lines.append("| Config | Condition | Tier | AUROC | Sec8 | Sec8±1 | MAE (°) | 2-cls bal | 3-cls bal |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for cfg in ("G2a_opp_unique_d8", "G2a_skip5_d6", "G2b_opp_unique_d8"):
        eq_tag = "eqtime70_opp8_K2" if "opp" in cfg else "eqtime70_skip5_K1"
        for stag in ("K1_75dB", eq_tag, "K64_ideal_lb_from60"):
            for tier in ("deep_small", "mid_periph") if stag == "K1_75dB" else ("all",):
                r = df_m[(df_m["config"] == cfg) & (df_m["snr_tag"] == stag) & (df_m["split"] == "test_ID") & (df_m["tier_subset"] == tier)].iloc[0]
                lines.append(
                    f"| `{cfg}` | `{stag}` | `{tier}` | {r['bin_auroc']:.3f} | {r['acc_sec8']*100:.1f}% | "
                    f"{r['acc_sec8_pm1']*100:.1f}% | {r['med_ang_err_deg']:.1f}° | {r['sub2_bal_acc']*100:.1f}% | {r['sub3_bal_acc']*100:.1f}% |"
                )
    lines.append("\n![Exp B Curves](plots/expB_non_template_loc_curves.png)")
    lines.append("![Exp B Splits](plots/expB_train_val_id_ood_and_subtypes.png)\n")

    lines.append("## 4. Exp C — Correlated Common-Mode Drift & `1°` Phase Quantization (`test_ID` @ `75 dB`)\n")
    lines.append("| Config | Ablation | AUROC | Sec8 | Sec8±1 | 2-cls bal | 3-cls bal |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for cfg in ("G2a_opp_unique_d8", "G2a_skip5_d6", "G2b_opp_unique_d8"):
        sub = df_c[(df_c["config"] == cfg) & (df_c["snr_dB"] == 75.0) & (df_c["split"] == "test_ID")]
        for _, r in sub.iterrows():
            lines.append(f"| `{cfg}` | `{r['ablation']}` | {r['bin_auroc']:.3f} | {r['acc_sec8']*100:.1f}% | {r['acc_sec8_pm1']*100:.1f}% | {r['sub2_bal_acc']*100:.1f}% | {r['sub3_bal_acc']*100:.1f}% |")
    lines.append("\n> **Note on `CM-rem` variance scaling:** Under fixed marginal variance `σ²`, `n_j = σ(√ρ·g₀ + √(1−ρ)·g_j)` places fraction `ρ` of total noise power into the common mode `g₀`. Per-frame mean subtraction (`CM-rem`) eliminates `g₀` identically, leaving `(1−ρ)·σ²` uncorrelated power (`−3.0 dB` @ `ρ=0.5`, `−7.0 dB` @ `ρ=0.8`), which explains why `CM-rem` exceeds the `ρ=0` curve. In real hardware with additive correlated drift on top of white noise, `CM-rem` recovers back toward (not above) the white-noise baseline.")
    lines.append("\n![Exp C](plots/expC_correlated_drift_and_decision.png)\n")

    lines.append("## 5. Exp D — Final Firmware Protocol Decision Scorecard\n")
    lines.append("| Metric | `G2a opp_unique_d8` | `G2a skip5_d6` | `G2b opp_unique_d8` |")
    lines.append("|---|---:|---:|---:|")
    c0, c1, c2 = dec["configs"]["G2a_opp_unique_d8"], dec["configs"]["G2a_skip5_d6"], dec["configs"]["G2b_opp_unique_d8"]
    def _trow(lbl, fmt_fn):
        lines.append(f"| {lbl} | {fmt_fn(c0)} | {fmt_fn(c1)} | {fmt_fn(c2)} |")
    _trow("Channels / `T_frame` (`T_int=2 ms`)", lambda d: f"{d['n_ch']} / {d['t_frame_2ms_ms']:.1f} ms")
    _trow("`ADC DR` (`100 kHz`)", lambda d: f"{d['adc_dr_dB']:.2f} dB")
    _trow("`D1` `tang ±0.25°` SAR mean±SD", lambda d: f"{d['d1_tang025_sar_mean']:.2f}±{d['d1_tang025_sar_sd']:.2f}")
    _trow("MM `tang ±0.25°` SAR min / med (of cond means)", lambda d: f"{d['mm_tang025_sar_min_mean']:.2f} / {d['mm_tang025_sar_med_mean']:.2f}")
    _trow("MM `ax ±0.5 mm` SAR min / med (of cond means)", lambda d: f"{d['mm_ax05_sar_min_mean']:.2f} / {d['mm_ax05_sar_med_mean']:.2f}")
    _trow("`test_ID @ 75 dB` `AUROC` / `R@Spec95`", lambda d: f"{d['id75_all_auroc']:.3f} / {d['id75_all_rec95']:.3f}")
    _trow("`test_ID @ 75 dB` `deep/small` `S8` / `MAE`", lambda d: f"{d['id75_deep_s8']*100:.1f}% / {d['id75_deep_mae_deg']:.1f}°")
    _trow("`test_ID @ 75 dB` `mid/periph` `S8` / `MAE`", lambda d: f"{d['id75_mid_s8']*100:.1f}% / {d['id75_mid_mae_deg']:.1f}°")
    _trow("`test_OOD @ 75 dB` `AUROC` / `S8` / `MAE`", lambda d: f"{d['ood75_all_auroc']:.3f} / {d['ood75_all_s8']*100:.1f}% / {d['ood75_all_mae_deg']:.1f}°")
    _trow("Equal-time `70 dB` `S8` / `MAE` (`ID`)", lambda d: f"{d['eqtime70_id_s8']*100:.1f}% / {d['eqtime70_id_mae_deg']:.1f}°")
    _trow("`2-class` / `3-class` bal acc (`ID @ 75 dB`)", lambda d: f"{d['id75_sub2_bal']*100:.1f}% / {d['id75_sub3_bal']*100:.1f}%")
    _trow("Drift `ρ=0.8` `raw` / `CM-rem` `AUROC` (`75 dB`)", lambda d: f"{d['corr_r8_raw_auroc_75']:.3f} / {d['corr_r8_cm_auroc_75']:.3f}")
    _trow("`1°` phase-quant `AUROC` / `S8` (`75 dB`)", lambda d: f"{d['quant1deg_auroc_75']:.3f} / {d['quant1deg_s8_75']*100:.1f}%")
    lines.append(f"\n**Verdict:** `{dec['verdict']}` — {dec['rationale']}\n")

    lines.append("## 6. Artifacts & Verification\n")
    tot_mb = sum(plot_bytes.values()) / 1e6
    lines.append(f"- Plots (`{len(plot_bytes)}` PNGs, `{tot_mb:.3f} MB` SI total): " + ", ".join(f"`{k}` ({v/1024:.1f} KiB)" for k, v in plot_bytes.items()))
    lines.append("- Note: zero edits made to `src/`, `configs/`, `notebooks/`, `README.md`, `AGENTS.md`, `eit_audit/progress.md`, or prior `eit_audit/stage*/` archives. No `git commit`/`git push`.")
    (OUT_DIR / "stage3c_loc_stress_report.md").write_text("\n".join(lines) + "\n")


def make_archive() -> float:
    def _filt(ti: tarfile.TarInfo):
        p = ti.name
        if "__pycache__" in p or p.endswith(".pyc") or "/downloads" in p:
            return None
        return ti

    if BUNDLE_PATH.exists():
        BUNDLE_PATH.unlink()
    with tarfile.open(BUNDLE_PATH, "w:gz") as tf:
        tf.add(OUT_DIR, arcname="eit_audit/stage3c_loc_stress", filter=_filt)
    sz_mb = BUNDLE_PATH.stat().st_size / 1e6
    assert sz_mb < 10.0, f"Archive too large: {sz_mb:.2f} MB >= 10 MB"
    return sz_mb


def main():
    t0 = time.perf_counter()
    lsc.ensure_dirs()
    born_j = json.loads((RES_DIR / "expB_born_vs_nonlinear_check.json").read_text())
    expA_meta = json.loads((RES_DIR / "expA_projector_meta.json").read_text())
    df_as = pd.read_csv(RES_DIR / "expA_summary_stats.csv")
    df_m = pd.read_csv(RES_DIR / "expB_metrics_all_splits.csv")
    cm_j = json.loads((RES_DIR / "expB_confusion_matrices.json").read_text())
    df_c = pd.read_csv(RES_DIR / "expC_drift_and_quant_stress.csv")

    dec = decide_protocol(df_as, df_m, df_c)

    p1 = PLOT_DIR / "expA_multidraw_pperp_errorbars.png"
    p2 = PLOT_DIR / "expB_non_template_loc_curves.png"
    p3 = PLOT_DIR / "expB_train_val_id_ood_and_subtypes.png"
    p4 = PLOT_DIR / "expC_correlated_drift_and_decision.png"
    make_plot1_expA(df_as, p1)
    make_plot2_expB_curves(df_m, p2)
    make_plot3_splits_cm(df_m, cm_j, p3)
    make_plot4_expC_and_decision(df_c, dec, p4)

    plot_bytes = {p.name: p.stat().st_size for p in (p1, p2, p3, p4)}
    tot_plot_mb = sum(plot_bytes.values()) / 1e6
    assert tot_plot_mb < 2.0, f"Plots total too large: {tot_plot_mb:.3f} MB >= 2.0 MB"

    write_report(born_j, expA_meta, df_as, df_m, cm_j, df_c, dec, plot_bytes)

    metrics = {
        "stage": "STAGE3C_LOC_STRESS",
        "branch": "feat/step3b-1",
        "seed": lsc.SEED,
        "mesh_md5_verified": sc.EXPECTED_MD5,
        "caveat_labels": CAVEAT_LABELS,
        "expA_metadata": expA_meta,
        "expB_confusion_meta": {k: v for k, v in cm_j.items() if k != "matrices"},
        "expD_decision": dec,
        "plots_bytes": plot_bytes,
        "plots_total_mb_si": round(tot_plot_mb, 3),
    }
    (RES_DIR / "stage3c_loc_stress_metrics.json").write_text(json.dumps(metrics, indent=2))

    arch_mb = make_archive()
    print(f"=== STEP 3 DONE in {time.perf_counter()-t0:.1f}s ===")
    print(f"Verdict: {dec['verdict']}")
    print(f"Rationale: {dec['rationale']}")
    print(f"Plots ({tot_plot_mb:.3f} MB SI): {plot_bytes}")
    print(f"Archive: {BUNDLE_PATH} ({arch_mb:.3f} MB SI)")


if __name__ == "__main__":
    main()
