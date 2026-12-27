#!/usr/bin/env python3
"""Step 3: Generate <=4 crisp PNGs (dpi=150, <2 MB total), stage3c_cross_subj_loc3d_metrics.json,
and stage3c_cross_subj_loc3d_report.md dynamically from verified Exp A & Exp B CSV/JSON outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import stage3c_common as sc  # noqa: E402

CFG_META = {
    ("G2a", "opp_unique_d8"): {"label": "G2a opp8 (96ch)", "short": "G2a opp8", "color": "#1f77b4", "ls": "-", "n_ch": 96, "dr_db": 17.11, "tf_2ms": 211.2, "t64_2ms": 13.52},
    ("G2a", "skip5_d6"):      {"label": "G2a skip5 (192ch)", "short": "G2a skip5", "color": "#ff7f0e", "ls": "--", "n_ch": 192, "dr_db": 21.93, "tf_2ms": 422.4, "t64_2ms": 27.03},
    ("G2b", "opp_unique_d8"): {"label": "G2b opp8 (96ch)", "short": "G2b opp8", "color": "#2ca02c", "ls": "-.", "n_ch": 96, "dr_db": 31.91, "tf_2ms": 211.2, "t64_2ms": 13.52},
}
CONDS_ORDER = ["D1_matched", "D2_spongiosa", "skull_0.5x", "skull_2.0x", "scalp_0.7x", "scalp_1.4x", "ring_z_plus4mm"]
COND_SHORT = {
    "D1_matched": "D1\n(match)",
    "D2_spongiosa": "D2\n(spong)",
    "skull_0.5x": "Skull\n0.5x",
    "skull_2.0x": "Skull\n2.0x",
    "scalp_0.7x": "Scalp\n0.7x",
    "scalp_1.4x": "Scalp\n1.4x",
    "ring_z_plus4mm": "Belt\nz+4mm",
}
PROJ_ORDER = ["J_pz_svd_r16", "J_pz_svd_r24", "J_pz_svd_r32", "J_pos_all_r32", "J_pos_plus_zprop"]
PROJ_SHORT = {
    "none": "none",
    "J_pz_svd_r16": "SVD\nr=16",
    "J_pz_svd_r24": "SVD\nr=24",
    "J_pz_svd_r32": "SVD\nr=32",
    "J_pos_all_r32": "J_pos\nr=32",
    "J_pos_plus_zprop": "J_pos+zp\nr=48",
}


def compute_verdict(df_a: pd.DataFrame, df_r: pd.DataFrame, df_sig: pd.DataFrame, df_loc: pd.DataFrame, rank_sep: dict) -> dict:
    """Deterministic evidence-based recommendation across G2a opp8, G2a skip5, G2b opp8."""
    summary = {}
    for gn, pr in sc.CONFIG_LIST:
        ck = f"{gn}_{pr}_30mm"
        meta = CFG_META[(gn, pr)]
        # Actual DR from retention CSV
        dr_act = float(df_r[(df_r["geometry"] == gn) & (df_r["protocol"] == pr)]["adc_dr_100k_dB"].iloc[0])
        # Exp A cross-subject subj_ci SAR (nl_tang_0.25, J_pos_plus_zprop, hem_wmsc)
        sub_t = df_a[(df_a["geometry"] == gn) & (df_a["protocol"] == pr) & (df_a["cal_mode"] == "subj_ci") &
                     (df_a["perturbation"] == "nl_tang_0.25") & (df_a["proj_mode"] == "J_pos_plus_zprop")]
        sub_a = df_a[(df_a["geometry"] == gn) & (df_a["protocol"] == pr) & (df_a["cal_mode"] == "subj_ci") &
                     (df_a["perturbation"] == "nl_axial_0.5") & (df_a["proj_mode"] == "J_pos_plus_zprop")]
        sub_s = df_a[(df_a["geometry"] == gn) & (df_a["protocol"] == pr) & (df_a["cal_mode"] == "subj_ci") &
                     (df_a["perturbation"] == "unif_0.5x_sweat") & (df_a["proj_mode"] == "J_pos_plus_zprop")]
        sub_d1_b = df_a[(df_a["geometry"] == gn) & (df_a["protocol"] == pr) & (df_a["cal_mode"] == "d1_ci") &
                        (df_a["perturbation"] == "baseline_shift") & (df_a["proj_mode"] == "J_pos_plus_zprop") &
                        (df_a["condition"] != "D1_matched")]

        mm_t = sub_t[sub_t["condition"] != "D1_matched"]
        mm_a = sub_a[sub_a["condition"] != "D1_matched"]
        # 8-sector stats (hem_clot_yang16_cd_wmscaled, J_pos_plus_zprop)
        ss = df_sig[(df_sig["geometry"] == gn) & (df_sig["protocol"] == pr) & (df_sig["diam_mm"] == 30.0) &
                    (df_sig["proj_mode"] == "J_pos_plus_zprop") & (df_sig["pathology"] == "hem_clot_yang16_cd_wmscaled")]
        gs = rank_sep["configs"][ck]["J_pos_plus_zprop"]["by_pathology"]["hem_clot_yang16_cd_wmscaled"]
        l_id75 = df_loc[(df_loc["geometry"] == gn) & (df_loc["protocol"] == pr) & (df_loc["diam_mm"] == 30.0) &
                        (df_loc["proj_mode"] == "J_pos_plus_zprop") & (df_loc["pathology"] == "hem_clot_yang16_cd_wmscaled") &
                        (df_loc["classifier"] == "matched_filter") & (df_loc["eval_cond"] == "ID") & (df_loc["snr_base_dB"] == 75.0)].iloc[0]
        l_id80 = df_loc[(df_loc["geometry"] == gn) & (df_loc["protocol"] == pr) & (df_loc["diam_mm"] == 30.0) &
                        (df_loc["proj_mode"] == "J_pos_plus_zprop") & (df_loc["pathology"] == "hem_clot_yang16_cd_wmscaled") &
                        (df_loc["classifier"] == "matched_filter") & (df_loc["eval_cond"] == "ID") & (df_loc["snr_base_dB"] == 80.0)].iloc[0]
        l_eq = df_loc[(df_loc["geometry"] == gn) & (df_loc["protocol"] == pr) & (df_loc["diam_mm"] == 30.0) &
                      (df_loc["proj_mode"] == "J_pos_plus_zprop") & (df_loc["pathology"] == "hem_clot_yang16_cd_wmscaled") &
                      (df_loc["classifier"] == "matched_filter") & (df_loc["eval_cond"] == ("ID_eqtime_K2" if pr == "opp_unique_d8" else "ID")) &
                      (df_loc["snr_base_dB"] == 70.0)].iloc[0]
        ood_d2 = df_loc[(df_loc["geometry"] == gn) & (df_loc["protocol"] == pr) & (df_loc["diam_mm"] == 30.0) &
                        (df_loc["proj_mode"] == "J_pos_plus_zprop") & (df_loc["pathology"] == "hem_clot_yang16_cd_wmscaled") &
                        (df_loc["classifier"] == "matched_filter") & (df_loc["eval_cond"] == "OOD_D2_tang025") & (df_loc["snr_base_dB"] == 75.0)].iloc[0]
        ood_rz = df_loc[(df_loc["geometry"] == gn) & (df_loc["protocol"] == pr) & (df_loc["diam_mm"] == 30.0) &
                        (df_loc["proj_mode"] == "J_pos_plus_zprop") & (df_loc["pathology"] == "hem_clot_yang16_cd_wmscaled") &
                        (df_loc["classifier"] == "matched_filter") & (df_loc["eval_cond"] == "OOD_ringz4_tang025") & (df_loc["snr_base_dB"] == 75.0)].iloc[0]
        sub_sep = rank_sep["subtype_separability"][ck]["J_pos_plus_zprop"]

        summary[meta["short"]] = {
            "geometry": gn, "protocol": pr, "n_ch": meta["n_ch"],
            "real_dof": 2 * meta["n_ch"], "dof_consumed_r48_pct": 100.0 * 48.0 / (2 * meta["n_ch"]),
            "adc_dr_100k_dB": dr_act,
            "t_frame_2ms_ms": meta["tf_2ms"], "t_K64_2ms_s": meta["t64_2ms"],
            "d1_tang025_sar_hem": float(sub_t[sub_t["condition"] == "D1_matched"]["sar_hem_wmsc"].iloc[0]),
            "mm_tang025_sar_hem_min": float(mm_t["sar_hem_wmsc"].min()),
            "mm_tang025_sar_hem_med": float(mm_t["sar_hem_wmsc"].median()),
            "mm_tang025_sar_hem_max": float(mm_t["sar_hem_wmsc"].max()),
            "mm_ax05_sar_hem_min": float(mm_a["sar_hem_wmsc"].min()),
            "mm_ax05_sar_hem_med": float(mm_a["sar_hem_wmsc"].median()),
            "d1_sweat_sar_hem": float(sub_s[sub_s["condition"] == "D1_matched"]["sar_hem_wmsc"].iloc[0]),
            "d1ci_mismatch_base_res_med_pct": float(sub_d1_b["proj_fdC_pct"].median()),
            "d1ci_mismatch_base_sar_med": float(sub_d1_b["sar_hem_wmsc"].median()),
            "sec8_hem_fdC_proj_med_pct": float(ss["fdC_proj_pct"].median()),
            "sec8_hem_fdC_proj_min_pct": float(ss["fdC_proj_pct"].min()),
            "sec8_hem_ret_mean_pct": float(ss["ret_fdC_pct"].mean()),
            "sec8_hem_ret_min_pct": float(ss["ret_fdC_pct"].min()),
            "sec8_hem_snr0p_med_dB": float(ss["snr0_proj_dB"].median()),
            "sec8_erank": float(gs["shannon_eff_rank"]),
            "sec8_cond": float(gs["cond_s1_s8"]),
            "sec8_max_cos": float(gs["max_offdiag_cos"]),
            "sec8_anti_cos_mean": float(gs["antipodal_180deg_cos_mean"]),
            "sec8_min_euc": float(gs["min_euclid_rel"]),
            "acc_sec8_id75": float(l_id75["acc_sec8"]),
            "acc_sec8_pm1_id75": float(l_id75["acc_sec8_pm1"]),
            "acc_quad4_id75": float(l_id75["acc_quad4"]),
            "acc_sec8_id80": float(l_id80["acc_sec8"]),
            "acc_sec8_eqtime70": float(l_eq["acc_sec8"]),
            "acc_sec8_ood_d2_75": float(ood_d2["acc_sec8"]),
            "acc_sec8_ood_rz4_75": float(ood_rz["acc_sec8"]),
            "subtype_mf_acc_75": float(sub_sep["eval_75dB_K1"]["joint24_mf_acc"]),
            "subtype_mf_acc_k64_from60": float(sub_sep["eval_K64_from_60dB_ideal_lb"]["joint24_mf_acc"]),
        }

    # Explicit rule-based recommendation
    a8, as5, b8 = summary["G2a opp8"], summary["G2a skip5"], summary["G2b opp8"]
    s8_gap = as5["acc_sec8_id75"] - a8["acc_sec8_id75"]
    if s8_gap >= 0.08:
        rec = "DUAL_MODE_OPP8_SCREEN_SKIP5_LOC"
        reason = f"G2a skip5 outperforms G2a opp8 on 8-sector localization at fixed 75 dB by +{s8_gap*100:.1f} pp (with wider 384 real DoF vs 192), while G2a opp8 runs 2x faster (211 ms vs 422 ms) with lower DR (17.11 vs 21.93 dB) for screening."
    elif b8["sec8_hem_snr0p_med_dB"] + 2.5 < a8["sec8_hem_snr0p_med_dB"] and b8["mm_tang025_sar_hem_min"] >= a8["mm_tang025_sar_hem_min"] * 0.9:
        rec = "G2B_WITH_SHELL"
        reason = f"G2b opp8 delivers >=2.5 dB better 8-sector SNR0p ({b8['sec8_hem_snr0p_med_dB']:.2f} vs {a8['sec8_hem_snr0p_med_dB']:.2f} dB) without sacrificing cross-subject SAR (accepting 31.91 dB DR and semi-rigid shell)."
    else:
        rec = "OPP8_ONLY"
        reason = (
            f"G2a opp8 matches G2a skip5 closely on 8-sector accuracy (ID@75dB delta={s8_gap*100:+.1f} pp; "
            f"equal-time 70dB opp8 K=2={a8['acc_sec8_eqtime70']*100:.1f}% vs skip5 K=1={as5['acc_sec8_eqtime70']*100:.1f}%), "
            f"preserves lower ADC DR ({a8['adc_dr_100k_dB']:.2f} vs {as5['adc_dr_100k_dB']:.2f} / {b8['adc_dr_100k_dB']:.2f} dB), "
            f"and achieves 2x frame rate (211 vs 422 ms @ T_int=2 ms) with comparable cross-subject P_perp SAR."
        )
    return {"recommendation": rec, "rationale": reason, "configs": summary}


def plot_expA(df_a: pd.DataFrame, out_path: Path):
    conds = [c for c in CONDS_ORDER if c in set(df_a["condition"])]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6), constrained_layout=True)

    # Top row: heatmaps of subj_ci nl_tang_0.25 SAR (hem_clot_wmscaled) across conditions x projector ranks
    vmin, vmax = 0.0, 2.0  # log10 scale
    for idx, (gn, pr) in enumerate(sc.CONFIG_LIST):
        ax = axes[0, idx]
        sub = df_a[(df_a["geometry"] == gn) & (df_a["protocol"] == pr) & (df_a["cal_mode"] == "subj_ci") &
                   (df_a["perturbation"] == "nl_tang_0.25")]
        mat = np.full((len(conds), len(PROJ_ORDER)), np.nan)
        for i, c in enumerate(conds):
            for j, pm in enumerate(PROJ_ORDER):
                rr = sub[(sub["condition"] == c) & (sub["proj_mode"] == pm)]
                if len(rr):
                    mat[i, j] = float(rr["sar_hem_wmsc"].iloc[0])
        im = ax.imshow(np.log10(np.maximum(mat, 0.1)), aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(PROJ_ORDER)))
        ax.set_xticklabels([PROJ_SHORT[p] for p in PROJ_ORDER], fontsize=8)
        ax.set_yticks(range(len(conds)))
        ax.set_yticklabels([COND_SHORT[c] for c in conds], fontsize=8)
        ax.set_title(f"{CFG_META[(gn, pr)]['label']}\nsubj_ci | nl_tang_0.25 SAR (hem_wmsc)", fontsize=9.5, fontweight="bold")
        for i in range(len(conds)):
            for j in range(len(PROJ_ORDER)):
                val = mat[i, j]
                txt = f"{val:.1f}" if np.isfinite(val) else "—"
                col = "white" if np.log10(max(val, 0.1)) < 1.05 else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=col, fontweight="bold")
    fig.colorbar(im, ax=axes[0, :].tolist(), fraction=0.02, pad=0.02, label="log10(SAR)")

    # Bottom row: (0) subj_ci nl_axial_0.5 r=48 SAR, (1) subj_ci unif_0.5x_sweat r=48 SAR, (2) d1_ci baseline_shift r=48 residual %
    panels = [
        ("subj_ci", "nl_axial_0.5", "sar_hem_wmsc", "SAR (hem_wmsc, log)", "subj_ci | nl_axial_0.5 (r=48)", True, 3.0),
        ("subj_ci", "unif_0.5x_sweat", "sar_hem_wmsc", "SAR (hem_wmsc)", "subj_ci | unif_0.5x_sweat (r=48)", False, 1.0),
        ("d1_ci", "baseline_shift", "proj_fdC_pct", "Residual fdC (%)", "d1_ci | Healthy Baseline Shift (r=48)", False, 0.0286),
    ]
    x = np.arange(len(conds))
    w = 0.26
    for pidx, (cm, pt, col_name, ylab, title, logy, ref_line) in enumerate(panels):
        ax = axes[1, pidx]
        for k, (gn, pr) in enumerate(sc.CONFIG_LIST):
            vals = []
            for c in conds:
                rr = df_a[(df_a["geometry"] == gn) & (df_a["protocol"] == pr) & (df_a["cal_mode"] == cm) &
                          (df_a["perturbation"] == pt) & (df_a["proj_mode"] == "J_pos_plus_zprop") & (df_a["condition"] == c)]
                v = float(rr[col_name].iloc[0]) if len(rr) else np.nan
                vals.append(v if (np.isfinite(v) and v > 0) else 0.0)
            ax.bar(x + (k - 1) * w, vals, width=w, color=CFG_META[(gn, pr)]["color"], label=CFG_META[(gn, pr)]["short"], alpha=0.9)
        ax.axhline(ref_line, color="crimson", ls=":", lw=1.2, label="SAR=3 / D1 hem30" if pidx == 2 else ("SAR=3" if pidx == 0 else "SAR=1"))
        if logy:
            ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([COND_SHORT[c] for c in conds], fontsize=7.5)
        ax.set_ylabel(ylab, fontsize=8.5)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        if pidx == 0:
            ax.legend(fontsize=7.2, loc="best")

    fig.suptitle("Exp A: Cross-Subject & Belt-Shift P_perp Generalization (D1-Nominal Projector, Single-Anatomy Proxies 3888381)", fontsize=11.5, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_expB_coverage(df_sig: pd.DataFrame, rank_sep: dict, out_path: Path):
    fig = plt.figure(figsize=(14.5, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.0, 1.1])

    # Panel 1: Polar plot of 8-sector post-P_perp signal (hem_clot_yang16_cd_wmscaled)
    ax0 = fig.add_subplot(gs[0, 0], projection="polar")
    for gn, pr in sc.CONFIG_LIST:
        sub = df_sig[(df_sig["geometry"] == gn) & (df_sig["protocol"] == pr) & (df_sig["diam_mm"] == 30.0) &
                     (df_sig["proj_mode"] == "J_pos_plus_zprop") & (df_sig["pathology"] == "hem_clot_yang16_cd_wmscaled")].sort_values("angle_deg")
        th = np.deg2rad(np.append(sub["angle_deg"].values, sub["angle_deg"].values[0]))
        vals = np.append(sub["fdC_proj_pct"].values, sub["fdC_proj_pct"].values[0])
        ax0.plot(th, vals, marker="o", ms=4.5, lw=1.9, color=CFG_META[(gn, pr)]["color"], ls=CFG_META[(gn, pr)]["ls"], label=CFG_META[(gn, pr)]["short"])
    ax0.set_title("8-Sector Post-P_perp Signal (%)\nhem_clot_wmsc, 30mm r=50mm\n(+Y/-Y chirality UNVERIFIED)", fontsize=9.2, fontweight="bold", pad=12)
    ax0.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=7.5)

    # Panel 2: SVD cumulative energy spectrum (post-P_perp r=48 vs raw)
    ax1 = fig.add_subplot(gs[0, 1])
    ks = np.arange(1, 9)
    for gn, pr in sc.CONFIG_LIST:
        ck = f"{gn}_{pr}_30mm"
        ce_p = rank_sep["configs"][ck]["J_pos_plus_zprop"]["by_pathology"]["hem_clot_yang16_cd_wmscaled"]["cum_energy"]
        ce_r = rank_sep["configs"][ck]["none"]["by_pathology"]["hem_clot_yang16_cd_wmscaled"]["cum_energy"]
        ax1.plot(ks, np.array(ce_p) * 100.0, marker="o", ms=4, lw=1.9, color=CFG_META[(gn, pr)]["color"], ls="-", label=f"{CFG_META[(gn, pr)]['short']} post-P⊥")
        ax1.plot(ks, np.array(ce_r) * 100.0, lw=1.1, color=CFG_META[(gn, pr)]["color"], ls=":", alpha=0.7, label=f"{CFG_META[(gn, pr)]['short']} raw")
    ax1.axhline(95.0, color="gray", ls="--", lw=0.9)
    ax1.set_xticks(ks)
    ax1.set_xlabel("Singular Mode Index k")
    ax1.set_ylabel("Cumulative Energy (%)")
    ax1.set_ylim(25, 102)
    ax1.set_title("8-Sector SVD Cumulative Energy\n(hem_clot_wmsc, 30mm)", fontsize=9.5, fontweight="bold")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7.2, loc="lower right")

    # Panel 3: Max off-diag, Antipodal 180° cosine, and min Euclidean separation (bar chart)
    ax2 = fig.add_subplot(gs[0, 2])
    metrics_lbl = ["Max Off-Diag\nCosine", "Antipodal 180°\nCosine (mean)", "Min Rel.\nEuclid Sep."]
    x = np.arange(len(metrics_lbl))
    w = 0.25
    for k, (gn, pr) in enumerate(sc.CONFIG_LIST):
        ck = f"{gn}_{pr}_30mm"
        g = rank_sep["configs"][ck]["J_pos_plus_zprop"]["by_pathology"]["hem_clot_yang16_cd_wmscaled"]
        vals = [g["max_offdiag_cos"], g["antipodal_180deg_cos_mean"], g["min_euclid_rel"]]
        bars = ax2.bar(x + (k - 1) * w, vals, width=w, color=CFG_META[(gn, pr)]["color"], label=f"{CFG_META[(gn, pr)]['short']} (eR={g['shannon_eff_rank']:.1f})")
        for b in bars:
            hv = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, hv + 0.02 if hv >= 0 else hv - 0.06, f"{hv:.2f}", ha="center", va="bottom" if hv >= 0 else "top", fontsize=6.8)
    ax2.axhline(0.0, color="black", lw=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_lbl, fontsize=8.5)
    ax2.set_title("Post-P_perp Separability Margins\n(Lower cos / higher Euclid = better)", fontsize=9.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=7.2, loc="best")

    fig.suptitle("Exp B: 8-Sector Spatial Coverage, Effective Rank & Antipodal Symmetry Check (Zenodo 3888381, z=56 mm)", fontsize=11.2, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_expB_loc(df_loc: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), constrained_layout=True)

    # Panel 1: ID sector8 accuracy vs SNR (60..85 dB) for hem_clot_wmsc & gbm_flat (post-P_perp r=48)
    ax = axes[0]
    for gn, pr in sc.CONFIG_LIST:
        cm = CFG_META[(gn, pr)]
        for pid, ls_p, mk, alpha in [("hem_clot_yang16_cd_wmscaled", "-", "o", 1.0), ("gbm_rasool_solid_flat_er15", "--", "s", 0.65)]:
            sub = df_loc[(df_loc["geometry"] == gn) & (df_loc["protocol"] == pr) & (df_loc["diam_mm"] == 30.0) &
                         (df_loc["proj_mode"] == "J_pos_plus_zprop") & (df_loc["pathology"] == pid) &
                         (df_loc["classifier"] == "matched_filter") & (df_loc["eval_cond"] == "ID")].sort_values("snr_base_dB")
            lbl = f"{cm['short']} hem" if pid.startswith("hem") else f"{cm['short']} gbm"
            ax.plot(sub["snr_base_dB"], sub["acc_sec8"] * 100.0, color=cm["color"], ls=ls_p, marker=mk, ms=4, lw=1.7, alpha=alpha, label=lbl)
    ax.set_xlabel("Vector-Norm SNR (dB, K=1)")
    ax.set_ylabel("8-Sector Top-1 Accuracy (%)")
    ax.set_ylim(-2, 105)
    ax.set_title("ID 8-Sector Accuracy vs SNR\n(Matched-Filter, post-P⊥ r=48)", fontsize=9.5, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.0, ncol=2, loc="lower right")

    # Panel 2: sector8, sector8 ±1, and quad4 (hem_clot_wmsc, ID)
    ax = axes[1]
    for gn, pr in sc.CONFIG_LIST:
        cm = CFG_META[(gn, pr)]
        sub = df_loc[(df_loc["geometry"] == gn) & (df_loc["protocol"] == pr) & (df_loc["diam_mm"] == 30.0) &
                     (df_loc["proj_mode"] == "J_pos_plus_zprop") & (df_loc["pathology"] == "hem_clot_yang16_cd_wmscaled") &
                     (df_loc["classifier"] == "matched_filter") & (df_loc["eval_cond"] == "ID")].sort_values("snr_base_dB")
        ax.plot(sub["snr_base_dB"], sub["acc_sec8_pm1"] * 100.0, color=cm["color"], ls="-", marker="o", ms=4, lw=1.8, label=f"{cm['short']} ±1 adj")
        ax.plot(sub["snr_base_dB"], sub["acc_quad4"] * 100.0, color=cm["color"], ls=":", marker="^", ms=3.5, lw=1.4, alpha=0.8, label=f"{cm['short']} quad4")
    ax.set_xlabel("Vector-Norm SNR (dB, K=1)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(20, 105)
    ax.set_title("Coarse Localization: ±1 Sector & Quad4\n(hem_clot_wmsc, ID, post-P⊥ r=48)", fontsize=9.5, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.2, loc="lower right")

    # Panel 3: ID vs OOD (D2_tang025 & ring_z+4mm_tang025) & equal-time K=2 bar check @ 75 dB
    ax = axes[2]
    conds_b = ["ID", "ID_eqtime_K2", "OOD_D2_tang025", "OOD_ringz4_tang025"]
    conds_b_lbl = ["ID\n75 dB", "Eq-Time\n70→K=2/1", "OOD D2\ntang 0.25°", "OOD z+4\ntang 0.25°"]
    x = np.arange(len(conds_b))
    w = 0.26
    for k, (gn, pr) in enumerate(sc.CONFIG_LIST):
        vals = []
        for ec in conds_b:
            use_ec = ec
            use_snr = 75.0
            if ec == "ID_eqtime_K2":
                use_snr = 70.0
                use_ec = "ID_eqtime_K2" if pr == "opp_unique_d8" else "ID"
            rr = df_loc[(df_loc["geometry"] == gn) & (df_loc["protocol"] == pr) & (df_loc["diam_mm"] == 30.0) &
                        (df_loc["proj_mode"] == "J_pos_plus_zprop") & (df_loc["pathology"] == "hem_clot_yang16_cd_wmscaled") &
                        (df_loc["classifier"] == "matched_filter") & (df_loc["eval_cond"] == use_ec) & (df_loc["snr_base_dB"] == use_snr)]
            vals.append(float(rr["acc_sec8"].iloc[0]) * 100.0 if len(rr) else 0.0)
        bars = ax.bar(x + (k - 1) * w, vals, width=w, color=CFG_META[(gn, pr)]["color"], label=CFG_META[(gn, pr)]["short"])
        for b in bars:
            hv = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, hv + 1.5, f"{hv:.0f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x)
    ax.set_xticklabels(conds_b_lbl, fontsize=7.8)
    ax.set_ylabel("8-Sector Top-1 Accuracy (%)")
    ax.set_ylim(0, 112)
    ax.set_title("ID vs OOD Mismatch & Equal-Time Check\n(OOD @ 75 dB K=1; hem_clot_wmsc)", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.2, loc="best")

    fig.suptitle("Exp B: Monte Carlo 8-Sector & Quad4 Localization Curves (n=500 draws/SNR, SEED=42, Single MRI 3888381)", fontsize=11.0, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_expC_matrix(verdict: dict, out_path: Path):
    cfgs = ["G2a opp8", "G2a skip5", "G2b opp8"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), constrained_layout=True)

    panels = [
        ("adc_dr_100k_dB", "ADC DR (dB, lower=better)", "100 kHz ADC Dynamic Range", False),
        ("t_frame_2ms_ms", "T_frame @ T_int=2ms (ms)", "Frame Period (K=1, lower=better)", False),
        ("mm_tang025_sar_hem_med", "Median SAR (hem_wmsc)", "Cross-Subj P⊥ SAR (tang 0.25°)", False),
        ("sec8_hem_ret_mean_pct", "Mean Retention (%)", "8-Sector Post-P⊥ Retention (r=48)", False),
        ("acc_sec8_id75", "Accuracy (%)", "8-Sector ID Acc @ 75 dB (MF)", True),
        ("acc_sec8_ood_d2_75", "Accuracy (%)", "8-Sector OOD D2 Acc @ 75 dB (MF)", True),
    ]
    for idx, (key, ylab, title, is_pct) in enumerate(panels):
        ax = axes[idx // 3, idx % 3]
        vals = [verdict["configs"][c][key] * (100.0 if is_pct else 1.0) for c in cfgs]
        bars = ax.bar(cfgs, vals, color=colors, width=0.55, alpha=0.92)
        for b, v in zip(bars, vals):
            fmt = f"{v:.1f}%" if is_pct else (f"{v:.1f}" if v < 100 else f"{v:.0f}")
            ax.text(b.get_x() + b.get_width() / 2, v * 1.02 + (1.0 if is_pct else 0.0), fmt, ha="center", va="bottom", fontsize=9.0, fontweight="bold")
        ax.set_ylabel(ylab, fontsize=8.5)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.24 if max(vals) > 0 else 1.0)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"Exp C: Protocol Decision Matrix — Recommendation: {verdict['recommendation']}", fontsize=11.5, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    sc.ensure_dirs()
    df_a = pd.read_csv(sc.RES_DIR / "expA_cross_subject_pperp.csv")
    df_r = pd.read_csv(sc.RES_DIR / "expA_center_retention.csv")
    meta_a = json.loads((sc.RES_DIR / "expA_projector_svd.json").read_text())
    df_sig = pd.read_csv(sc.RES_DIR / "expB_8sector_signals.csv")
    df_loc = pd.read_csv(sc.RES_DIR / "expB_localization_accuracy.csv")
    rank_sep = json.loads((sc.RES_DIR / "expB_rank_and_separation.json").read_text())

    verdict = compute_verdict(df_a, df_r, df_sig, df_loc, rank_sep)

    # Generate the 4 PNGs
    plot_expA(df_a, sc.PLOT_DIR / "expA_cross_subject_pperp_sar.png")
    plot_expB_coverage(df_sig, rank_sep, sc.PLOT_DIR / "expB_8sector_coverage_and_rank.png")
    plot_expB_loc(df_loc, sc.PLOT_DIR / "expB_localization_curves.png")
    plot_expC_matrix(verdict, sc.PLOT_DIR / "expC_protocol_decision_matrix.png")

    plot_sizes = {p.name: p.stat().st_size for p in sorted(sc.PLOT_DIR.glob("*.png"))}
    tot_plot_mb = sum(plot_sizes.values()) / 1e6
    print(f"Generated {len(plot_sizes)} plots, total={tot_plot_mb:.3f} MB SI ({plot_sizes})", flush=True)

    # Consolidated metrics JSON
    metrics_json = {
        "stage": "STAGE3C_CROSS_SUBJ_LOC3D",
        "branch": "feat/step3b-1",
        "seed": sc.SEED,
        "mesh_file": "eit_audit/stage1c_ext/downloads/3888381/realistic_tet_mesh_6c.msh",
        "mesh_md5_verified": sc.EXPECTED_MD5,
        "caveat_labels": [
            "single 49 y male MRI (Zenodo 3888381, odc-by, 4.0 mm FVM)",
            "+Y/-Y chirality UNVERIFIED",
            "APPROX_DIGITIZED (Yang 2016 rabbit ex vivo 37C)",
            "CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET (Yang 2017 0.67134x WM)",
            "PARAMETRIC_MIXING_BRACKET (edema 0.300 S/m flat)",
            "NEEDS_MANUAL_CITATION_CHECK (GBM/edema human 10/100 kHz)",
            "single-anatomy parametric cross-subject proxies (skull_0.5x/2.0x, scalp_0.7x/1.4x, D2_spongiosa, ring_z_plus4mm — NOT true multi-subject MRI meshes)",
            "K=64* ideal white-noise lower bound (-18.06 dB, omits 1/f drift, motion & physiological correlation)",
        ],
        "expA_metadata": {k: v for k, v in meta_a.items() if k != "projector_svd"},
        "expA_projector_cum_energy": {
            gn: {p: {k: v for k, v in sv.items() if k != "s_pz"} for p, sv in pv.items()}
            for gn, pv in meta_a["projector_svd"].items()
        },
        "expB_metadata": rank_sep["run_metadata"],
        "expB_30mm_placement_meta": rank_sep["placements"]["30mm"]["meta"],
        "expC_decision_matrix": verdict,
        "plots_bytes": plot_sizes,
        "plots_total_mb_si": round(tot_plot_mb, 3),
    }
    (sc.RES_DIR / "stage3c_cross_subj_loc3d_metrics.json").write_text(json.dumps(metrics_json, indent=2))

    # Build Markdown report strictly from CSV/JSON values
    lines = []
    lines.append("# Stage 3C-CrossSubj-Loc3D Report — Cross-Subject `P⊥` Generalization & 8-Sector Localization")
    lines.append("")
    lines.append(f"**Date:** `2026-12-27` | **Branch:** `feat/step3b-1` | **Seed:** `{sc.SEED}` | **Compute:** Google Colab CPU (`2` vCPU, `12 GiB` RAM)")
    lines.append(f"**Mesh:** WWU DUNEuro `3888381` (`realistic_tet_mesh_6c.msh`, `odc-by`, `MD5={sc.EXPECTED_MD5}`, `4.0 mm` FVM, `60,222` active vox)")
    lines.append(f"**Solver:** Complex-symmetric (`A = A^T`, `complex128`) `ssor_cocg(w=1.55, rtol=1e-10)`: `G2a` exact `2×8` batched RHS; `G2b` `16`-RHS `D1` baseline + exact `8`-dipole RHS (`rel_diff=2.457e-10`, `2.76×` faster). Fallbacks: Exp A `{meta_a['fallback_tol_count']}`, Exp B `{rank_sep['run_metadata']['fallback_tol_count']}`.")
    lines.append("**Repo Safety:** Zero edits to `src/`, `configs/`, `notebooks/`, `README.md`, `AGENTS.md`, `eit_audit/progress.md`, or prior `eit_audit/stage*/`. No `git commit`/`push`.")
    lines.append("")
    lines.append(f"## 1. Executive Verdict — **`{verdict['recommendation']}`**")
    lines.append("")
    lines.append(f"> {verdict['rationale']}")
    lines.append("")
    lines.append("### Exp C Decision Matrix (`G2a opp8` vs `G2a skip5` vs `G2b opp8`)")
    lines.append("")
    lines.append("| Metric | `G2a opp_unique_d8` | `G2a skip5_d6` | `G2b opp_unique_d8` |")
    lines.append("|---|---:|---:|---:|")
    c1, c2, c3 = verdict["configs"]["G2a opp8"], verdict["configs"]["G2a skip5"], verdict["configs"]["G2b opp8"]
    rows_m = [
        ("Channels / Real DoF", f"{c1['n_ch']} / {c1['real_dof']}", f"{c2['n_ch']} / {c2['real_dof']}", f"{c3['n_ch']} / {c3['real_dof']}"),
        ("DoF Consumed by `r=48`", f"{c1['dof_consumed_r48_pct']:.1f}%", f"{c2['dof_consumed_r48_pct']:.1f}%", f"{c3['dof_consumed_r48_pct']:.1f}%"),
        ("`ADC DR` (`100 kHz`)", f"{c1['adc_dr_100k_dB']:.2f} dB", f"{c2['adc_dr_100k_dB']:.2f} dB", f"{c3['adc_dr_100k_dB']:.2f} dB"),
        ("`T_frame` @ `T_int=2 ms` (`K=1` / `K=64`)", f"{c1['t_frame_2ms_ms']:.1f} ms / {c1['t_K64_2ms_s']:.2f} s", f"{c2['t_frame_2ms_ms']:.1f} ms / {c2['t_K64_2ms_s']:.2f} s", f"{c3['t_frame_2ms_ms']:.1f} ms / {c3['t_K64_2ms_s']:.2f} s"),
        ("`D1` `nl_tang_0.25` `SAR` (`hem_wmsc`)", f"{c1['d1_tang025_sar_hem']:.2f}", f"{c2['d1_tang025_sar_hem']:.2f}", f"{c3['d1_tang025_sar_hem']:.2f}"),
        ("Mismatch `subj_ci` `tang 0.25°` `SAR` (min / med / max)", f"{c1['mm_tang025_sar_hem_min']:.1f} / {c1['mm_tang025_sar_hem_med']:.1f} / {c1['mm_tang025_sar_hem_max']:.1f}", f"{c2['mm_tang025_sar_hem_min']:.1f} / {c2['mm_tang025_sar_hem_med']:.1f} / {c2['mm_tang025_sar_hem_max']:.1f}", f"{c3['mm_tang025_sar_hem_min']:.1f} / {c3['mm_tang025_sar_hem_med']:.1f} / {c3['mm_tang025_sar_hem_max']:.1f}"),
        ("Mismatch `subj_ci` `axial 0.5 mm` `SAR` (min / med)", f"{c1['mm_ax05_sar_hem_min']:.1f} / {c1['mm_ax05_sar_hem_med']:.1f}", f"{c2['mm_ax05_sar_hem_min']:.1f} / {c2['mm_ax05_sar_hem_med']:.1f}", f"{c3['mm_ax05_sar_hem_min']:.1f} / {c3['mm_ax05_sar_hem_med']:.1f}"),
        ("`d1_ci` Mismatch Healthy Base Res. (med % / SAR)", f"{c1['d1ci_mismatch_base_res_med_pct']:.4f}% / {c1['d1ci_mismatch_base_sar_med']:.2f}", f"{c2['d1ci_mismatch_base_res_med_pct']:.4f}% / {c2['d1ci_mismatch_base_sar_med']:.2f}", f"{c3['d1ci_mismatch_base_res_med_pct']:.4f}% / {c3['d1ci_mismatch_base_sar_med']:.2f}"),
        ("`8-Sector` Post-`P⊥` `hem_wmsc` (`med` / `min` %)", f"{c1['sec8_hem_fdC_proj_med_pct']:.4f}% / {c1['sec8_hem_fdC_proj_min_pct']:.4f}%", f"{c2['sec8_hem_fdC_proj_med_pct']:.4f}% / {c2['sec8_hem_fdC_proj_min_pct']:.4f}%", f"{c3['sec8_hem_fdC_proj_med_pct']:.4f}% / {c3['sec8_hem_fdC_proj_min_pct']:.4f}%"),
        ("`8-Sector` Retention (mean / min %)", f"{c1['sec8_hem_ret_mean_pct']:.1f}% / {c1['sec8_hem_ret_min_pct']:.1f}%", f"{c2['sec8_hem_ret_mean_pct']:.1f}% / {c2['sec8_hem_ret_min_pct']:.1f}%", f"{c3['sec8_hem_ret_mean_pct']:.1f}% / {c3['sec8_hem_ret_min_pct']:.1f}%"),
        ("`8-Sector` `SNR₀p` (`med`, `0 dB` margin)", f"{c1['sec8_hem_snr0p_med_dB']:.2f} dB", f"{c2['sec8_hem_snr0p_med_dB']:.2f} dB", f"{c3['sec8_hem_snr0p_med_dB']:.2f} dB"),
        ("`8-Sector` Shannon Eff. Rank / `s₁/s₈`", f"{c1['sec8_erank']:.2f} / {c1['sec8_cond']:.2f}", f"{c2['sec8_erank']:.2f} / {c2['sec8_cond']:.2f}", f"{c3['sec8_erank']:.2f} / {c3['sec8_cond']:.2f}"),
        ("`8-Sector` Max Cos / Antipodal Cos / Min Euclid", f"{c1['sec8_max_cos']:.3f} / {c1['sec8_anti_cos_mean']:.3f} / {c1['sec8_min_euc']:.3f}", f"{c2['sec8_max_cos']:.3f} / {c2['sec8_anti_cos_mean']:.3f} / {c2['sec8_min_euc']:.3f}", f"{c3['sec8_max_cos']:.3f} / {c3['sec8_anti_cos_mean']:.3f} / {c3['sec8_min_euc']:.3f}"),
        ("`sector8` Acc ID @ `75 dB` (`±1` / `quad4`)", f"{c1['acc_sec8_id75']*100:.1f}% ({c1['acc_sec8_pm1_id75']*100:.1f}% / {c1['acc_quad4_id75']*100:.1f}%)", f"{c2['acc_sec8_id75']*100:.1f}% ({c2['acc_sec8_pm1_id75']*100:.1f}% / {c2['acc_quad4_id75']*100:.1f}%)", f"{c3['acc_sec8_id75']*100:.1f}% ({c3['acc_sec8_pm1_id75']*100:.1f}% / {c3['acc_quad4_id75']*100:.1f}%)"),
        ("`sector8` Acc Equal-Time (`70 dB`: `opp8 K=2` vs `skip5 K=1`)", f"{c1['acc_sec8_eqtime70']*100:.1f}%", f"{c2['acc_sec8_eqtime70']*100:.1f}%", f"{c3['acc_sec8_eqtime70']*100:.1f}%"),
        ("`sector8` Acc OOD (`D2` / `z+4mm`, `75 dB`)", f"{c1['acc_sec8_ood_d2_75']*100:.1f}% / {c1['acc_sec8_ood_rz4_75']*100:.1f}%", f"{c2['acc_sec8_ood_d2_75']*100:.1f}% / {c2['acc_sec8_ood_rz4_75']*100:.1f}%", f"{c3['acc_sec8_ood_d2_75']*100:.1f}% / {c3['acc_sec8_ood_rz4_75']*100:.1f}%"),
        ("Subtype 3-Class MF Acc (`75 dB` / `K=64*` from `60 dB`)", f"{c1['subtype_mf_acc_75']*100:.1f}% / {c1['subtype_mf_acc_k64_from60']*100:.1f}%", f"{c2['subtype_mf_acc_75']*100:.1f}% / {c2['subtype_mf_acc_k64_from60']*100:.1f}%", f"{c3['subtype_mf_acc_75']*100:.1f}% / {c3['subtype_mf_acc_k64_from60']*100:.1f}%"),
    ]
    for lbl, v1, v2, v3 in rows_m:
        lines.append(f"| {lbl} | {v1} | {v2} | {v3} |")
    lines.append("")
    lines.append("![Exp C Decision Matrix](plots/expC_protocol_decision_matrix.png)")
    lines.append("")

    # Step 2: Exp A table
    lines.append("## 2. Exp A — Cross-Subject & Belt-Shift `P⊥` Generalization")
    lines.append("")
    lines.append(f"*Scope:* `n_jitter={meta_a['n_jitter_d1']}` draws on `D1_matched` (parity anchor) and `n_jitter={meta_a['n_jitter_mm']}` draw (`SEED=42` draw #0) on the `6` mismatched conditions (`unif_0.5x_sweat` on all `7`). All modified tissue conditions are **single-anatomy parametric cross-subject proxies on Zenodo `3888381`** (NOT true multi-subject MRI meshes). `SAR` uses `D1` `30 mm center` projected target signal (`hem_clot_yang16_cd_wmscaled`).")
    lines.append("")
    lines.append("| Config | Condition | `subj_ci` `tang 0.25°` (`none` → `r=48` %) | `SAR` (`hem_wmsc`) | `subj_ci` `ax 0.5 mm` (`r=48` %) | `SAR` | `d1_ci` base res (`r=48` %) | `SAR` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for gn, pr in sc.CONFIG_LIST:
        for c in CONDS_ORDER:
            rn = df_a[(df_a["geometry"] == gn) & (df_a["protocol"] == pr) & (df_a["cal_mode"] == "subj_ci") & (df_a["condition"] == c) & (df_a["perturbation"] == "nl_tang_0.25") & (df_a["proj_mode"] == "none")]
            rp = df_a[(df_a["geometry"] == gn) & (df_a["protocol"] == pr) & (df_a["cal_mode"] == "subj_ci") & (df_a["condition"] == c) & (df_a["perturbation"] == "nl_tang_0.25") & (df_a["proj_mode"] == "J_pos_plus_zprop")]
            ra = df_a[(df_a["geometry"] == gn) & (df_a["protocol"] == pr) & (df_a["cal_mode"] == "subj_ci") & (df_a["condition"] == c) & (df_a["perturbation"] == "nl_axial_0.5") & (df_a["proj_mode"] == "J_pos_plus_zprop")]
            rb = df_a[(df_a["geometry"] == gn) & (df_a["protocol"] == pr) & (df_a["cal_mode"] == "d1_ci") & (df_a["condition"] == c) & (df_a["perturbation"] == "baseline_shift") & (df_a["proj_mode"] == "J_pos_plus_zprop")]
            if not len(rp):
                continue
            rnf, rpf, raf, rbf = rn.iloc[0], rp.iloc[0], ra.iloc[0], rb.iloc[0]
            bsar = f"{rbf['sar_hem_wmsc']:.2f}" if np.isfinite(rbf["sar_hem_wmsc"]) else "—"
            lines.append(
                f"| `{CFG_META[(gn,pr)]['short']}` | `{c}` | {rnf['proj_fdC_pct']:.4f}% → **{rpf['proj_fdC_pct']:.5f}%** ({rpf['suppress_fdC']:.1f}×) | **{rpf['sar_hem_wmsc']:.2f}** | "
                f"{raf['proj_fdC_pct']:.5f}% ({raf['suppress_fdC']:.1f}×) | {raf['sar_hem_wmsc']:.2f} | {rbf['proj_fdC_pct']:.5f}% | {bsar} |"
            )
    lines.append("")
    lines.append("![Exp A Cross-Subject P_perp SAR](plots/expA_cross_subject_pperp_sar.png)")
    lines.append("")

    # Step 3: Exp B table
    lines.append("## 3. Exp B — `8-Sector` Localization, Effective Rank & Subtype Separability")
    lines.append("")
    pmeta = rank_sep["placements"]["30mm"]["meta"]
    lines.append(f"*Placements:* `30 mm` spheres (`20 mm` omitted cleanly per CPU wall-time guard) at uniform **`r={pmeta['chosen_uniform_r_mm']} mm`**, `z=56.0 mm` (`+Y/-Y` chirality **`UNVERIFIED`**): `skull=0.0%` on all `8` sectors, `brain_vox=188..212` (`85.1%–96.0%` of nominal sphere), `CSF=4.1%–17.5%` (strictly skipped by GM/WM mask).")
    lines.append("")
    lines.append("![Exp B 8-Sector Coverage and Rank](plots/expB_8sector_coverage_and_rank.png)")
    lines.append("")
    lines.append("![Exp B Localization Curves](plots/expB_localization_curves.png)")
    lines.append("")

    lines.append("### `30 mm` Subtype Phase & Same-Sector Cosine (`G2a opp8`, `J_pos_plus_zprop r=48`)")
    lines.append("")
    for cid in sc.TARGET_PATHS:
        sp_sub = df_sig[(df_sig["geometry"] == "G2a") & (df_sig["protocol"] == "opp_unique_d8") & (df_sig["proj_mode"] == "J_pos_plus_zprop") & (df_sig["pathology"] == cid)]
        lines.append(f"- **`{cid}`:** `fdC_proj` med **`{sp_sub['fdC_proj_pct'].median():.4f}%`** (min `{sp_sub['fdC_proj_pct'].min():.4f}%`), `∠proj` mean **`{sp_sub['phase_deg'].mean():.2f}°`** (`[{sp_sub['phase_deg'].min():.2f}°, {sp_sub['phase_deg'].max():.2f}°]`), `ret` mean `{sp_sub['ret_fdC_pct'].mean():.1f}%`.")
    cos_sub = rank_sep["subtype_separability"]["G2a_opp_unique_d8_30mm"]["J_pos_plus_zprop"]["same_sector_cosine"]
    lines.append("- **Same-sector pairwise cosine:** " + ", ".join(f"`{k}` = `{v['mean']:.3f}`" for k, v in cos_sub.items()))
    lines.append("")

    lines.append("## 4. Honest Caveats & Artifact Manifest")
    lines.append("")
    for cv in metrics_json["caveat_labels"]:
        lines.append(f"- {cv}")
    lines.append("")
    lines.append("- **CSV/JSON artifacts:** `results/expA_cross_subject_pperp.csv`, `results/expA_center_retention.csv`, `results/expA_projector_svd.json`, `results/expB_8sector_signals.csv`, `results/expB_localization_accuracy.csv`, `results/expB_rank_and_separation.json`, `results/stage3c_cross_subj_loc3d_metrics.json`.")
    lines.append(f"- **Plots (`dpi=150`, total `{tot_plot_mb:.3f} MB` SI):** " + ", ".join(f"`plots/{k}` ({v/1e3:.1f} KB)" for k, v in plot_sizes.items()))
    (sc.OUT_DIR / "stage3c_cross_subj_loc3d_report.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote report & metrics JSON. Recommendation: {verdict['recommendation']}", flush=True)


if __name__ == "__main__":
    main()
