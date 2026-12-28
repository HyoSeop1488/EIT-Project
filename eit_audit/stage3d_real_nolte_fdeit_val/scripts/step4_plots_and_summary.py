#!/usr/bin/env python3
"""Step 4 — Generate 4 crisp diagnostic PNGs (dpi=150, < 2 MB total) and consolidate
`results/stage3d_real_nolte_fdeit_val_metrics.json` directly from Step 0–3 outputs.
"""

from __future__ import annotations

import csv
import json
import pathlib
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

REPO_DIR = pathlib.Path(__file__).resolve().parents[3]
OUT_DIR = REPO_DIR / "eit_audit/stage3d_real_nolte_fdeit_val"
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"
CACHE_DIR = OUT_DIR / "lit_cache/14833292"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.facecolor": "white",
})


def load_csv(path: pathlib.Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def make_plot_expA(expA: dict, expB: dict) -> pathlib.Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), dpi=150)
    fig.suptitle("Zenodo 14833292 (Nolte, 1/500 kHz complex128) — Mismatch, Run Jump, Noise & Reciprocity", fontweight="bold", y=0.98)

    # Panel A: Per-channel gain & phase mismatch
    ax = axes[0, 0]
    ch = np.arange(208)
    g = np.array(expA["hw_mismatch"]["ch_gain_med"])
    ph = np.array(expA["hw_mismatch"]["ch_phase_med_deg"])
    l1 = ax.plot(ch, g, color="#1f77b4", lw=1.0, label="|V500|/|V1| med (p10-90: 0.55-2.84x)")
    ax.axhline(1.0, color="#1f77b4", ls=":", lw=0.7, alpha=0.6)
    ax.set_xlabel("adj_d1 Channel Index (0..207)")
    ax.set_ylabel("Gain Ratio |V500| / |V1|", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.set_ylim(0, max(g) * 1.15)
    ax2 = ax.twinx()
    l2 = ax2.plot(ch, ph, color="#d62728", lw=0.8, alpha=0.75, label="∠V500-∠V1 (circ. med +162.7°)")
    ax2.set_ylabel("Phase Offset (deg)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(-190, 190)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", frameon=True)
    ax.set_title("A. Static 500 vs 1 kHz Hardware Mismatch")
    ax.grid(alpha=0.25)

    # Panel B: Run-to-run step jumps (vec % vs prev run)
    ax = axes[0, 1]
    jumps = expA["run_stability"]["r2r_jumps"]
    xs = np.arange(len(jumps))
    labels = [f"{j['from_run']}->{j['to_run']}" for j in jumps]
    v1j = [j["V1_vec_jump_pct"] for j in jumps]
    v5j = [j["V500_vec_jump_pct"] for j in jumps]
    w = 0.38
    ax.bar(xs - w / 2, v1j, w, color="#2ca02c", label="1 kHz vec jump (%)")
    ax.bar(xs + w / 2, v5j, w, color="#ff7f0e", label="500 kHz vec jump (%)")
    ax.annotate("Session A->B\nc_i med 21.9%", xy=(5 + w / 2, v5j[5]), xytext=(5.6, 13.5),
                arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=7.5, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=35)
    ax.set_ylabel("Median ||V_r - V_{r-1}|| / ||V_{r-1}|| (%)")
    ax.set_title("B. Run-to-Run Complex Vector Step Jumps")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: noise.pkl (1 kHz, n=100) temporal drift & SNR
    ax = axes[1, 0]
    rel_f = np.array(expA["noise_1khz"]["rel_err_frames_cplx_pct"])
    ax.plot(np.arange(len(rel_f)), rel_f, color="#9467bd", lw=1.2, label="1f vs mean(noise)")
    ax.axhline(np.median(rel_f), color="#9467bd", ls="--", lw=0.9,
               label=f"1f med={np.median(rel_f):.2f}% ({expA['noise_1khz']['snr_1f_cplx_med_db']:.1f} dB)")
    pair_pct = 100.0 * (10.0 ** (-expA["noise_1khz"]["snr_pair_cplx_med_db"] / 20.0))
    ax.axhline(pair_pct, color="#17becf", ls="-.", lw=1.0,
               label=f"pair-diff={pair_pct:.2f}% ({expA['noise_1khz']['snr_pair_cplx_med_db']:.1f} dB)")
    ax.set_xlabel("Empty-Tank Frame Index (0..99, 1 kHz only)")
    ax.set_ylabel("Relative Complex Deviation (%)")
    ax.set_title(f"C. noise.pkl Drift (norm r={expA['noise_1khz']['norm_drift_vs_idx_r']:+.2f}; no 500 kHz)")
    ax.legend(loc="upper center")
    ax.grid(alpha=0.25)

    # Panel D: 4-wire reciprocity (104 adj_d1 pairs)
    ax = axes[1, 1]
    rec_names = ["v0\n(mag)", "noise\n(1k)", "pot\n(1k)", "pot\n(500k)", "pot 500k\n(H_cal)", "c_i\nratio"]
    rec_vals = [
        expA["reciprocity"]["v0_mag_1khz"]["cplx_med_pct"],
        expA["reciprocity"]["noise_1khz"]["cplx_med_pct"],
        expA["reciprocity"]["potato_1khz"]["cplx_med_pct"],
        expA["reciprocity"]["potato_500khz"]["cplx_med_pct"],
        expB["reciprocity_after_H_cal"]["V500_Hcal_r6_pct"],
        expA["reciprocity"]["mismatch_ci"]["cplx_med_pct"],
    ]
    colors = ["#4c78a8", "#4c78a8", "#2ca02c", "#d62728", "#17becf", "#e45756"]
    bars = ax.bar(np.arange(len(rec_names)), rec_vals, color=colors)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 450)
    for b, v in zip(bars, rec_vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.13, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(np.arange(len(rec_names)))
    ax.set_xticklabels(rec_names)
    ax.set_ylabel("Median Reciprocity Error (%, log scale)")
    ax.set_title("D. 4-Wire Reciprocity (104 Pairs) & Static H_500 Fix")
    ax.grid(axis="y", alpha=0.25, which="both")

    fig.tight_layout(rect=[0, 0.01, 1, 0.95])
    out = PLOT_DIR / "expA_14833292_mismatch_noise_recip.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def make_plot_expB_cv(cv_rows: list, expB: dict) -> pathlib.Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), dpi=150)
    fig.suptitle("Exp B — Complex vs Magnitude-Only fdEIT CV, Calibration & Session-Jump Sensitivity", fontweight="bold", y=0.98)

    # Panel A: all11 pos_group5 & spatial_blk4x4 median angular error
    ax = axes[0, 0]
    m_order = ["td_1khz_cplx", "td_1khz_mag", "sf_500khz_cplx", "fd_raw_cplx", "fd_raw_mag", "fdW_alpha_cplx", "fdW_mag", "fdC_ci_cplx", "fdC_ci_mag"]
    m_short = ["td1k\ncplx", "td1k\nmag", "500k\ncplx", "raw\ncplx", "raw\nmag", "fdW\ncplx", "fdW\nmag", "fdC\ncplx", "fdC\nmag"]
    lookup = {(r["dataset"], r["cv_split"], r["mode"], r["drift_mit"]): float(r["med_err_deg"]) for r in cv_rows}
    y_pg = [lookup[("all11", "pos_group5", m, "none")] for m in m_order]
    y_bk = [lookup[("all11", "spatial_blk4x4", m, "none")] for m in m_order]
    xs = np.arange(len(m_order))
    w = 0.38
    ax.bar(xs - w / 2, y_pg, w, color="#1f77b4", label="Pos-group 5-fold")
    ax.bar(xs + w / 2, y_bk, w, color="#ff7f0e", label="4x4 spatial block")
    ax.set_xticks(xs)
    ax.set_xticklabels(m_short, fontsize=7.2)
    ax.set_ylabel("Median Angular Error (deg)")
    ax.set_title("A. Complex vs Mag-Only Ridge CV (all11, n=13,717)")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Uncentered fdEIT residual reduction
    ax = axes[0, 1]
    cs = expB["calibration_and_session"]
    b_labels = ["A:\nraw fd", "A:\nfdW", "A:\nfdC (c_A)", "B:\nstale c_A", "B: c_A\n+rank1", "B:\nfresh c_B", "B: c_B\n+rank1"]
    b_vals = [
        cs["A_raw_fd_pct"], cs["A_fdW_alpha_pct"], cs["A_fdC_ciA_pct"],
        cs["B_fdC_ciA_stale_pct"], cs["B_fdC_ciA_after_rank1_pct"],
        cs["B_fdC_ciB_fresh_pct"], cs["B_fdC_ciB_after_rank1_pct"],
    ]
    b_cols = ["#d62728", "#ff7f0e", "#2ca02c", "#e45756", "#f58518", "#17becf", "#1f77b4"]
    bars = ax.bar(np.arange(len(b_labels)), b_vals, color=b_cols)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 450)
    for b, v in zip(bars, b_vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(np.arange(len(b_labels)))
    ax.set_xticklabels(b_labels, fontsize=7.4)
    ax.set_ylabel("Median ||dV|| / ||V500_ref|| (%, log)")
    ax.set_title("B. Uncentered fdEIT Residual: c_i vs Session Jump")
    ax.grid(axis="y", alpha=0.25, which="both")

    # Panel C: Cross-session transfer (Train A -> Test B)
    ax = axes[1, 0]
    tr_rows = expB["cross_session_transfer"]
    t_lbls = ["stale c_A\nnone", "stale c_A\nCM-rem", "stale c_A\nrank1", "fresh c_B\nnone", "fresh c_B\nrank1"]
    t_s8 = [100.0 * r["sec8_acc"] for r in tr_rows]
    t_err = [r["med_err_deg"] for r in tr_rows]
    xs = np.arange(len(t_lbls))
    ax.bar(xs, t_s8, color=["#d62728", "#e45756", "#f58518", "#2ca02c", "#1f77b4"], width=0.58)
    for i, (s, e) in enumerate(zip(t_s8, t_err)):
        ax.text(i, s + 2.0, f"{s:.1f}%\n({e:.1f}°)", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(xs)
    ax.set_xticklabels(t_lbls, fontsize=7.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Sector-8 Accuracy (%)")
    ax.set_title("C. Cross-Session Transfer (Train A r0-5 -> Test B r6-10)")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: all11 4x4 spatial-block drift mitigation (Sec8)
    ax = axes[1, 1]
    lookup_s8 = {(r["dataset"], r["cv_split"], r["mode"], r["drift_mit"]): 100.0 * float(r["sec8_acc"]) for r in cv_rows}
    dm_modes = ["fd_raw_cplx", "fdW_alpha_cplx", "fdC_ci_cplx"]
    dm_lbls = ["fd_raw_cplx", "fdW_alpha_cplx", "fdC_ci_cplx"]
    x3 = np.arange(3)
    w3 = 0.25
    for k, (dm, col) in enumerate([("none", "#7f7f7f"), ("cm_remove", "#ff7f0e"), ("rank1_detrend", "#1f77b4")]):
        vals = [lookup_s8[("all11", "spatial_blk4x4", m, dm)] for m in dm_modes]
        bs = ax.bar(x3 + (k - 1) * w3, vals, w3, color=col, label=dm)
        for b, v in zip(bs, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x3)
    ax.set_xticklabels(dm_lbls)
    ax.set_ylim(58, 86)
    ax.set_ylabel("Sector-8 Accuracy (%)")
    ax.set_title("D. 4x4 Spatial-Block Drift Mitigation (all11)")
    ax.legend(loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout(rect=[0, 0.01, 1, 0.95])
    out = PLOT_DIR / "expB_complex_fdeit_cv_and_drift.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def make_plot_expB_recon(bundle: dict) -> pathlib.Path:
    fig = plt.figure(figsize=(11.6, 7.2), dpi=150)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], hspace=0.38, wspace=0.30)
    fig.suptitle("Exp B — Complex fdEIT Reconstructions (src.cem_2d Surrogate) & TinyGN_grid96_k12 Regime", fontweight="bold", y=0.98)

    nodes = np.array(bundle["nodes_mm"])
    elems = np.array(bundle["tri_elems"])
    triang = mtri.Triangulation(nodes[:, 0], nodes[:, 1], elems)
    R_mm = float(bundle["R_tank_mm"])
    th_c = np.linspace(0, 2 * np.pi, 200)

    # Top row: 3 representative reconstructions (same potato position!)
    specs = [
        ("fd_Hcal_Lcurve", "NOSER", "fd_Hcal | NOSER L-curve", False),
        ("fd_Hcal_damped_10", "TinyGN_i8", "fd_Hcal | TinyGN k12 int8 (λ=10)", True),
        ("fdC_raw_Lcurve", "NOSER", "fdC raw glob-ph | NOSER L-curve", False),
    ]
    for col, (key, fld, title, is_grid) in enumerate(specs):
        ax = fig.add_subplot(gs[0, col])
        ex = bundle["examples"][key]
        vals = np.array(ex[fld])
        vabs = max(float(np.max(np.abs(vals))), 1e-12)
        if not is_grid:
            ax.tripcolor(triang, vals / vabs, shading="flat", cmap="RdBu_r", vmin=-1, vmax=1)
        else:
            xy_g = np.array(ex["xy_g_mm"])
            ax.scatter(xy_g[:, 0], xy_g[:, 1], c=vals / vabs, cmap="RdBu_r", vmin=-1, vmax=1, s=110, edgecolors="k", linewidths=0.3)
        ax.plot(R_mm * np.cos(th_c), R_mm * np.sin(th_c), "k-", lw=1.0)
        tx, ty = ex["true_xy_mm"]
        ax.plot(tx, ty, "o", mfc="none", mec="lime", mew=2.0, ms=9, label="True potato")
        ax.set_aspect("equal")
        ax.set_xlim(-R_mm * 1.08, R_mm * 1.08)
        ax.set_ylim(-R_mm * 1.08, R_mm * 1.08)
        ax.set_title(f"{title}\n(λ_rel={ex['lam_rel']:.2f})", fontsize=9)
        ax.set_xlabel("x (mm)")
        if col == 0:
            ax.set_ylabel("y (mm)")
            ax.legend(loc="lower left", fontsize=7)

    # Bottom row left: cos(k12, direct) & cos(fp32, int8_sim) vs lambda_rel
    rc = bundle["regime_curve"]
    ax1 = fig.add_subplot(gs[1, 0])
    for mod, col, lbl in [("fd_500_1k_Hcal_Re", "#1f77b4", "fd_Hcal cos(k12, dir)"), ("td_1khz_Hcal_Re", "#ff7f0e", "td_1kHz cos(k12, dir)")]:
        sub = [r for r in rc if r["modality"] == mod]
        ax1.semilogx([r["lam_rel"] for r in sub], [r["cos_k12_vs_dir"] for r in sub], "o-", color=col, lw=1.5, ms=4, label=lbl)
        ax1.semilogx([r["lam_rel"] for r in sub], [r["cos_fp32_vs_int8"] for r in sub], "--", color=col, lw=1.0, alpha=0.75, label=f"{mod[:6]} cos(fp32, int8)")
    ax1.axvspan(10, 100, color="#2ca02c", alpha=0.10, label="Damped TinyGN zone")
    ax1.set_ylim(0.25, 1.03)
    ax1.set_xlabel("Tikhonov λ_rel")
    ax1.set_ylabel("Vector Cosine Similarity")
    ax1.set_title("D. Low-Rank k=12 & int8_sim Fidelity")
    ax1.legend(loc="lower right", fontsize=6.5)
    ax1.grid(alpha=0.25, which="both")

    # Bottom row middle: s12/s1 spectrum decay
    ax2 = fig.add_subplot(gs[1, 1])
    sub_fd = [r for r in rc if r["modality"] == "fd_500_1k_Hcal_Re"]
    ax2.semilogx([r["lam_rel"] for r in sub_fd], [r["s12_over_s1"] for r in sub_fd], "s-", color="#9467bd", lw=1.5, ms=4.5)
    ax2.axvspan(10, 100, color="#2ca02c", alpha=0.10)
    ax2.set_xlabel("Tikhonov λ_rel")
    ax2.set_ylabel("Singular Value Ratio s₁₂ / s₁")
    ax2.set_title("E. grid96 Projector Spectrum vs λ_rel")
    ax2.grid(alpha=0.25, which="both")

    # Bottom row right: med PE/R direct vs k12 int8_sim
    ax3 = fig.add_subplot(gs[1, 2])
    for mod, col, lbl in [("fd_500_1k_Hcal_Re", "#1f77b4", "fd_Hcal"), ("td_1khz_Hcal_Re", "#ff7f0e", "td_1kHz")]:
        sub = [r for r in rc if r["modality"] == mod]
        ax3.semilogx([r["lam_rel"] for r in sub], [r["med_pe_r_dir"] for r in sub], "o--", color=col, lw=1.1, ms=3.5, label=f"{lbl} dir")
        ax3.semilogx([r["lam_rel"] for r in sub], [r["med_pe_r_k12_i8"] for r in sub], "s-", color=col, lw=1.5, ms=4, label=f"{lbl} k12 int8")
    ax3.axvspan(10, 100, color="#2ca02c", alpha=0.10)
    ax3.set_xlabel("Tikhonov λ_rel")
    ax3.set_ylabel("Median PE / R")
    ax3.set_title("F. Localization Error: Direct vs k12 int8 (4.41 KiB)")
    ax3.legend(loc="upper right", fontsize=7)
    ax3.grid(alpha=0.25, which="both")

    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.09)
    out = PLOT_DIR / "expB_recon_and_tinygn_regimes.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def make_plot_expC(fault_rows: list, expC: dict) -> pathlib.Path:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.3), dpi=150)
    fig.suptitle("Exp C — Real Complex fdEIT e0 Fault Stress Test (156/208) & NOSER s_col Guard", fontweight="bold", y=0.98)

    strats = [
        ("unmasked_Tikh_p000", "Unmsk\nTikh", "#7f7f7f"),
        ("Huber_IRLS_raw_p000", "Huber\nraw", "#ff7f0e"),
        ("Huber_IRLS_post_CM_trap", "Huber\npost-CM", "#d62728"),
        ("masked_e0_Tikh_p000", "Mask e0\nTikh", "#17becf"),
        ("masked_e0_NOSER_unfloored", "Mask e0\nNOSER\nunfl.", "#9467bd"),
        ("masked_e0_NOSER_frozen_scol", "Mask e0\nNOSER\nfrozen", "#2ca02c"),
        ("masked_e0_NOSER_floor25med", "Mask e0\nNOSER\nflr25%", "#1f77b4"),
    ]
    lk = {(r["modality"], r["lam_tag"], r["fault_severity"], r["strategy"]): r for r in fault_rows}

    # Panel A: fd_500_1k_Hcal PE (mm) at fault_5x & fault_20x
    ax = axes[0]
    xs = np.arange(len(strats))
    w = 0.36
    pe5 = [float(lk[("fd_500_1k_Hcal", "Lcurve", "fault_5x", s[0])]["med_pe_mm"]) for s in strats]
    pe20 = [float(lk[("fd_500_1k_Hcal", "Lcurve", "fault_20x", s[0])]["med_pe_mm"]) for s in strats]
    ax.bar(xs - w / 2, pe5, w, color="#ff9896", edgecolor="#d62728", lw=0.6, label="fault 5x RMS")
    ax.bar(xs + w / 2, pe20, w, color="#d62728", edgecolor="#7f0000", lw=0.6, label="fault 20x RMS")
    ax.set_xticks(xs)
    ax.set_xticklabels([s[1] for s in strats], fontsize=7.0)
    ax.set_ylabel("Median PE (mm)")
    ax.set_title("A. Complex fdEIT Error (n=36, L-curve)")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Sec8 (%) at fault_5x & fault_20x
    ax = axes[1]
    s8_5 = [100.0 * float(lk[("fd_500_1k_Hcal", "Lcurve", "fault_5x", s[0])]["sec8_acc"]) for s in strats]
    s8_20 = [100.0 * float(lk[("fd_500_1k_Hcal", "Lcurve", "fault_20x", s[0])]["sec8_acc"]) for s in strats]
    ax.bar(xs - w / 2, s8_5, w, color="#98df8a", edgecolor="#2ca02c", lw=0.6, label="fault 5x RMS")
    ax.bar(xs + w / 2, s8_20, w, color="#2ca02c", edgecolor="#00441b", lw=0.6, label="fault 20x RMS")
    ax.set_xticks(xs)
    ax.set_xticklabels([s[1] for s in strats], fontsize=7.0)
    ax.set_ylim(0, 96)
    ax.set_ylabel("Sector-8 Accuracy (%)")
    ax.set_title("B. Complex fdEIT Sec8 (L-curve)")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Blind-spot sensitivity row ||R[w]|| ratio (Nolte adj208 vs KIT4 full1264 note)
    ax = axes[2]
    amp_l = float(lk[("fd_500_1k_Hcal", "Lcurve", "clean_0x", "masked_e0_NOSER_unfloored")]["blindspot_row_amp_vs_full"])
    amp_f = float(lk[("fd_500_1k_Hcal", "Lcurve", "clean_0x", "masked_e0_NOSER_frozen_scol")]["blindspot_row_amp_vs_full"])
    amp_25 = float(lk[("fd_500_1k_Hcal", "Lcurve", "clean_0x", "masked_e0_NOSER_floor25med")]["blindspot_row_amp_vs_full"])
    amp_d1 = float(lk[("fd_500_1k_Hcal", "damped_1.0", "clean_0x", "masked_e0_NOSER_unfloored")]["blindspot_row_amp_vs_full"])
    bars_c = [
        ("Nolte adj208\nunfl. (L)", amp_l, "#9467bd"),
        ("Nolte adj208\nunfl. (λ=1)", amp_d1, "#c5b0d5"),
        ("Nolte adj208\nflr25% (L)", amp_25, "#1f77b4"),
        ("Nolte adj208\nfrozen (L)", amp_f, "#2ca02c"),
        ("KIT4 full1264\nunfl.* (ref)", 116.1, "#d62728"),
    ]
    bs = ax.bar(np.arange(len(bars_c)), [b[1] for b in bars_c], color=[b[2] for b in bars_c])
    ax.set_yscale("log")
    ax.set_ylim(0.02, 400)
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    for b, (_, val, _) in zip(bs, bars_c):
        ax.text(b.get_x() + b.get_width() / 2, val * 1.2, f"{val:.2f}x", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(np.arange(len(bars_c)))
    ax.set_xticklabels([b[0] for b in bars_c], fontsize=6.8)
    ax.set_ylabel("Blind-Spot ||R[w]|| / ||R_full[w]|| (log)")
    ax.set_title("C. Blind-Spot Gain (*Poin 4A KIT4 Ref)")
    ax.grid(axis="y", alpha=0.25, which="both")

    fig.tight_layout(rect=[0, 0.01, 1, 0.93])
    out = PLOT_DIR / "expC_complex_e0_noser_floor_fix.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    t0 = time.perf_counter()
    expA = json.loads((RES_DIR / "expA_summary.json").read_text())
    expB = json.loads((RES_DIR / "expB_summary.json").read_text())
    expC = json.loads((RES_DIR / "expC_summary.json").read_text())
    cv_rows = load_csv(RES_DIR / "expB_calibration_and_cv.csv")
    rec_rows = load_csv(RES_DIR / "expB_recon_and_tinygn.csv")
    fault_rows = load_csv(RES_DIR / "expC_complex_e0_faults.csv")
    bundle = json.loads((CACHE_DIR / "expB_plot_bundle.json").read_text())

    # Double-check KIT4 full_1264 exact blow-up ratio from Poin 4A report (43.198/0.372 = 116.12x)
    # Wait: keep plot label honest (`116.1x` from Poin 4A report text `0.372 -> 43.198`!)
    p1 = make_plot_expA(expA, expB)
    p2 = make_plot_expB_cv(cv_rows, expB)
    p3 = make_plot_expB_recon(bundle)
    p4 = make_plot_expC(fault_rows, expC)
    plot_sizes = {p.name: p.stat().st_size for p in (p1, p2, p3, p4)}
    tot_plot_bytes = sum(plot_sizes.values())
    print(f"Plots created ({tot_plot_bytes:,} B total): {plot_sizes}")

    # Consolidate master JSON directly from disk outputs
    metrics = {
        "stage": "stage3d_real_nolte_fdeit_val",
        "zenodo_id": 14833292,
        "doi": "10.5281/zenodo.14833292",
        "license": "cc-by-4.0",
        "seed": 42,
        "scope_labels": [
            "NON_CLINICAL_PHANTOM",
            "1_500_KHZ_NOT_10_100_KHZ",
            "NO_500KHZ_EMPTY_TANK_NOISE",
            "SURROGATE_TANK_MESH_APPROX",
            "ESTIMATED_INT8_BYTES",
            "SIMULATED_INT8_EVAL",
            "DESKTOP_CPU_TIMING_ONLY",
            "SYNTHETIC_E0_FAULT_INJECTED_INTO_REAL_FRAME",
        ],
        "expA_summary": {
            "no_500khz_empty_tank_noise": expA["no_500khz_empty_tank_noise"],
            "voltage_diff_exact_formula": "(V_1kHz - V_500kHz) / V_500kHz (max_abs_err=0.000e+00)",
            "dr_summary_db": expA["dr_summary_db"],
            "gain_percentiles": expA["hw_mismatch"]["gain_percentiles"],
            "phase_stats_deg": expA["hw_mismatch"]["phase_stats_deg"],
            "ci_drift_run0_5_to_6_10_med_pct": expA["hw_mismatch"]["ci_drift_run0_5_to_6_10_med_pct"],
            "ci_drift_run0_5_to_6_10_max_pct": expA["hw_mismatch"]["ci_drift_run0_5_to_6_10_max_pct"],
            "run_stability": {k: v for k, v in expA["run_stability"].items() if k not in ("run_med_norm_V1", "run_med_norm_V500", "r2r_jumps")},
            "noise_1khz": {k: v for k, v in expA["noise_1khz"].items() if k != "rel_err_frames_cplx_pct"},
            "reciprocity": expA["reciprocity"],
        },
        "expB_summary": expB,
        "expB_tinygn_key_rows": [
            r for r in rec_rows
            if r["method"] in ("TinyGN_grid96_dir", "TinyGN_grid96_k12_fp32", "TinyGN_grid96_k12_int8sim", "NOSER_p050", "Huber_IRLS_GN_p050")
            and r["lam_tag"] in ("Lcurve", "damped_10", "damped_50")
        ],
        "expC_summary": expC,
        "plots_bytes": plot_sizes,
        "plots_total_bytes": tot_plot_bytes,
        "plot_build_s": round(time.perf_counter() - t0, 2),
    }
    out_json = RES_DIR / "stage3d_real_nolte_fdeit_val_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Saved {out_json.name} ({out_json.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
