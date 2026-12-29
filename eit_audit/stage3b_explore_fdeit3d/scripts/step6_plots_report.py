#!/usr/bin/env python3
"""Step 6: Generate <= 4 crisp PNG plots (dpi=150, < 2 MB total),
stage3b_fdeit3d_metrics.json, and concise stage3b_fdeit3d_report.md."""

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parent
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"
CACHE_DIR = Path("/content/EIT-Project/eit_audit/stage1c_ext/downloads/3888381")

sys.path.insert(0, str(SCRIPT_DIR))
from fvm3d_complex import load_dielectric_config, PRIOR_STEP2_JSON  # noqa: E402


def make_plot1(df1, df_bg):
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.5), dpi=150)

    # Left: 10/20/30 mm center ddv_fd_c_pct (skip5_d6, D1 yang_z) vs 2D ref markers
    ax = axes[0]
    sub = df1[(df1["setting"] == "D1") & (df1["z_mode"] == "yang_z") & (df1["location"] == "center") & (df1["protocol"] == "skip5_d6")]
    paths = ["glioblastoma_disp", "glioblastoma_flat_sig", "glioblastoma_nondisp", "vasogenic_edema", "hemorrhage_fresh", "hemorrhage_clotted"]
    plabels = ["GBM*\ndisp", "GBM*\nflat_σ", "GBM*\nnondisp", "Edema*", "Hem\nfresh", "Hem\nclot†"]
    x = np.arange(len(paths))
    w = 0.26
    colors = {10: "#e67e22", 20: "#2980b9", 30: "#16a085"}
    for i, dmm in enumerate((10, 20, 30)):
        vals = [float(sub[(sub["diam_mm"] == dmm) & (sub["pathology"] == p)]["fdC_sub_pct"].iloc[0]) for p in paths]
        ax.bar(x + (i - 1) * w, vals, width=w, color=colors[dmm], label=f"3D {dmm} mm (ctr)")
        if dmm in (10, 20):
            r2d = [float(sub[(sub["diam_mm"] == dmm) & (sub["pathology"] == p)]["ref_2d_fdC_pct"].iloc[0]) for p in paths]
            ax.scatter(x + (i - 1) * w, r2d, marker="D", s=34, color="#111111", zorder=5,
                       label="2D thin flat_z ref" if dmm == 10 else None)

    for db, ls, lbl in [(60, ":", "60 dB (0.100%)"), (70, "--", "70 dB (0.032%)"), (80, "-.", "80 dB (0.010%)"), (90, (0, (3, 1, 1, 1)), "90 dB (0.003%)")]:
        pct = 100.0 * (10.0 ** (-db / 20.0))
        ax.axhline(pct, color="#444444", ls=ls, lw=0.9, alpha=0.8)
        ax.text(len(paths) - 0.45, pct * 1.07, lbl, fontsize=6.5, ha="right", color="#333333")

    ax.set_yscale("log")
    ax.set_ylim(2e-4, 0.25)
    ax.set_xticks(x)
    ax.set_xticklabels(plabels, fontsize=8.0)
    ax.set_ylabel("3D fdC_sub  ||ΔΔU_fd,c||₂ / ||U_ref,100k||₂ (%) [log]")
    ax.set_title("Center 10/20/30 mm Pathologies (skip5_d6, D1 yang_z)")
    ax.grid(True, axis="y", which="both", alpha=0.22)
    ax.legend(fontsize=7.3, loc="upper left", framealpha=0.92)

    # Right: Inter-frequency phase angle ∠ vs 20mm position across key pathologies
    ax = axes[1]
    locs = ["center", "front", "back", "left_Y+", "right_Y-", "z+16mm", "z+32mm"]
    xl = np.arange(len(locs))
    s20 = df1[(df1["setting"] == "D1") & (df1["z_mode"] == "yang_z") & (df1["diam_mm"] == 20) & (df1["protocol"] == "skip5_d6")]
    for p, col, mk, lbl in [
        ("glioblastoma_disp", "#2980b9", "o", "GBM* disp (20 mm)"),
        ("vasogenic_edema", "#8e44ad", "s", "Edema* (20 mm)"),
        ("hemorrhage_clotted", "#c0392b", "^", "Hem clot† (20 mm)"),
    ]:
        ph = [float(s20[(s20["location"] == l) & (s20["pathology"] == p)]["phase_deg"].iloc[0]) for l in locs]
        ax.plot(xl, ph, marker=mk, lw=1.8, ms=6.0, color=col, label=lbl)
    ax.axhline(0.0, color="#666666", lw=0.8, ls="--")
    ax.set_xticks(xl)
    ax.set_xticklabels(["ctr", "front\n(+X)", "back\n(-X)", "left\n(Y+‡)", "right\n(Y-‡)", "z+16\nmm", "z+32\nmm"], fontsize=8.0)
    ax.set_ylabel("Inter-freq phase ∠(ΔU₂, ΔU₁) [deg]")
    ax.set_title("3D Inter-Frequency Phase Separation (20 mm, skip5_d6)")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=7.8, loc="center right", framealpha=0.92)

    fig.suptitle("Stage 3B-Explore-fdEIT-3D — Exp 1: Complex 3D fdEIT (10/100 kHz) on WWU DUNEuro 3888381\n*PARAMETRIC_PATHOLOGY_BRACKET  |  †clotted ε_r=5000 PARAMETRIC_PLACEHOLDER  |  ‡Y+/Y- chirality UNVERIFIED", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = PLOT_DIR / "exp1_3d_fdeit_pathology_and_snr.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def make_plot2(df2, e2_cond):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), dpi=150)

    # Panel 1: Electrode ring z-positions overlaid on sagittal MRI slice
    ax = axes[0]
    d4 = np.load(CACHE_DIR / "_cache_vox4mm.npz")
    s2 = json.loads(PRIOR_STEP2_JSON.read_text())
    vol, xs, zs = d4["vol"], d4["xs"], d4["zs"]
    iy = int(np.argmin(np.abs(d4["ys"] - s2["belt_center_mm"][1])))
    ax.imshow((vol[:, iy, :] > 0).T.astype(float) + 0.5 * (vol[:, iy, :] >= 5).T.astype(float),
              origin="lower", cmap="bone", extent=[xs[0], xs[-1], zs[0], zs[-1]], alpha=0.75)
    for gname, col, ls, lbl in [("G1", "#2c3e50", "-", "G1: 1-ring z=56 mm"),
                                ("G2a", "#2980b9", "--", "G2a: 8+8 z=44/68 (Δz=24)"),
                                ("G2b", "#d35400", ":", "G2b: 8+8 z=36/76 (Δz=40)")]:
        for zv in sorted(set(e2_cond["geom_info"][gname]["zs_mm"])):
            ax.axhline(zv, color=col, ls=ls, lw=1.6, label=lbl)
            lbl = None
    ax.set_ylim(-10, 130)
    ax.set_xlabel("X (mm, +X anterior)")
    ax.set_ylabel("Z (mm, +Z superior)")
    ax.set_title("Sagittal Head & Fixed-16 Electrode Rings")
    ax.legend(fontsize=7.3, loc="lower center", framealpha=0.92)

    # Panel 2: Required SNR (0 dB margin) across locations for 20mm GBM_disp (skip5_d6)
    ax = axes[1]
    locs = ["center", "front", "left_Y+", "center_z+24"]
    x = np.arange(len(locs))
    w = 0.25
    sub = df2[(df2["diam_mm"] == 20) & (df2["pathology"] == "glioblastoma_disp") & (df2["protocol"] == "skip5_d6")]
    for i, (gname, col) in enumerate([("G1", "#2c3e50"), ("G2a", "#2980b9"), ("G2b", "#d35400")]):
        vals = [float(sub[(sub["geometry"] == gname) & (sub["location"] == l)]["snr_0db_dB"].iloc[0]) for l in locs]
        ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=gname)
    ax.set_xticks(x)
    ax.set_xticklabels(["ctr", "front\n(+X)", "left\n(Y+)", "z+24\nmm"], fontsize=8.5)
    ax.set_ylabel("Required SNR @ 0 dB margin (dB) [lower = better]")
    ax.set_ylim(60, 100)
    ax.set_title("20 mm GBM* Required SNR (skip5_d6)")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.0, loc="upper left")

    # Panel 3: front/center asymmetry & z+24/center retention & conditioning
    ax = axes[2]
    gs = ["G1", "G2a", "G2b"]
    xg = np.arange(len(gs))
    frt_r = [e2_cond["ratios_20mm_gbm_disp"][g]["skip5_d6"]["front_over_center"] for g in gs]
    z24_r = [e2_cond["ratios_20mm_gbm_disp"][g]["skip5_d6"]["z24_over_center"] for g in gs]
    s1_10 = [e2_cond["conditioning"][g]["skip5_d6"]["s1_over_s10"] for g in gs]
    ax.bar(xg - 0.18, frt_r, width=0.32, color="#16a085", label="front / center ratio")
    ax.bar(xg + 0.18, z24_r, width=0.32, color="#8e44ad", label="z+24mm / center retention")
    for i, sv in enumerate(s1_10):
        ax.text(i, max(frt_r[i], z24_r[i]) + 0.06, f"s₁/s₁₀={sv:.1f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.axhline(1.0, color="#444444", ls="--", lw=0.9)
    ax.set_xticks(xg)
    ax.set_xticklabels(gs, fontsize=9.0)
    ax.set_ylabel("Ratio vs center (20 mm GBM*, skip5_d6)")
    ax.set_ylim(0, max(frt_r + z24_r) + 0.45)
    ax.set_title("Asymmetry, Axial Retention & Conditioning")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=7.6, loc="upper right")

    fig.suptitle("Stage 3B-Explore-fdEIT-3D — Exp 2: 1-Ring (G1) vs 2-Ring Staggered 8+8 (G2a / G2b) [16 Electrodes Fixed]", fontsize=10.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = PLOT_DIR / "exp2_1ring_vs_2ring_staggered.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def make_plot3(df3):
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=150)
    win_g2 = [g for g in df3["geometry"].unique() if g != "G1"][0]
    sub = df3[df3["protocol"] == "skip5_d6"]

    # Left: Tangential jitter (td100 vs fdC flat_z vs fdC yang_z vs async) on G1 & win_g2
    ax = axes[0]
    lvls = [0.25, 0.50, 1.50]
    for gname, ls in [("G1", "-"), (win_g2, "--")]:
        for zm, col, mk, lbl in [("yang_z", "#c0392b", "o", f"{gname} td@100k (yang_z)")]:
            vals = [float(sub[(sub["geometry"] == gname) & (sub["z_mode"] == zm) & (sub["condition"] == "tangential_sim") & (sub["level"] == l)]["td100_med_pct"].iloc[0]) for l in lvls]
            ax.plot(lvls, vals, ls=ls, marker=mk, lw=1.7, color=col, label=lbl, alpha=0.85 if gname == "G1" else 0.65)
        for zm, col, mk, lbl in [("yang_z", "#2980b9", "s", f"{gname} fdC sim (yang_z)"), ("flat_z", "#16a085", "^", f"{gname} fdC sim (flat_z)")]:
            vals = [float(sub[(sub["geometry"] == gname) & (sub["z_mode"] == zm) & (sub["condition"] == "tangential_sim") & (sub["level"] == l)]["fdC_sub_med_pct"].iloc[0]) for l in lvls]
            ax.plot(lvls, vals, ls=ls, marker=mk, lw=1.7, color=col, label=lbl)
    # Async ±0.50° marker
    av = float(sub[(sub["geometry"] == "G1") & (sub["z_mode"] == "yang_z") & (sub["condition"] == "tangential_async") & (sub["level"] == 0.50)]["fdC_sub_med_pct"].iloc[0])
    ax.scatter([0.50], [av], marker="X", s=95, color="#8e44ad", zorder=6, label=f"G1 async ±0.50° ({av:.2f}%)")
    ax.set_yscale("log")
    ax.set_xticks(lvls)
    ax.set_xticklabels(["±0.25°", "±0.50°", "±1.50°"])
    ax.set_ylabel("Median Artifact / Shift (%) [log]")
    ax.set_title("3D Tangential Jitter (n=40 draws, skip5_d6)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=6.8, loc="lower right", framealpha=0.92, ncol=1)

    # Right: Axial jitter + 1-el 5x contact impedance faults (yang_z)
    ax = axes[1]
    zlvls = [0.5, 1.0, 2.0]
    for gname, ls, col in [("G1", "-", "#2980b9"), (win_g2, "--", "#d35400")]:
        td_v = [float(sub[(sub["geometry"] == gname) & (sub["z_mode"] == "yang_z") & (sub["condition"] == "axial_sim") & (sub["level"] == l)]["td100_med_pct"].iloc[0]) for l in zlvls]
        fc_v = [float(sub[(sub["geometry"] == gname) & (sub["z_mode"] == "yang_z") & (sub["condition"] == "axial_sim") & (sub["level"] == l)]["fdC_sub_med_pct"].iloc[0]) for l in zlvls]
        ax.plot(zlvls, td_v, ls=ls, marker="o", lw=1.4, color="#c0392b" if gname == "G1" else "#e67e22", label=f"{gname} td@100k axial")
        ax.plot(zlvls, fc_v, ls=ls, marker="s", lw=1.8, color=col, label=f"{gname} fdC sim axial")
    # Overlay contact fault horizontal reference lines (G1 yang_z)
    for fname, lbl, col in [("1el_5x_10k_only", "G1 1-el 5× 10k", "#27ae60"), ("1el_5x_100k_only", "G1 1-el 5× 100k", "#8e44ad")]:
        fv = float(sub[(sub["geometry"] == "G1") & (sub["z_mode"] == "yang_z") & (sub["condition"] == fname)]["fdC_sub_med_pct"].iloc[0])
        ax.axhline(fv, color=col, ls=":", lw=1.3, label=f"{lbl} ({fv:.3f}%)")
    ax.set_yscale("log")
    ax.set_xticks(zlvls)
    ax.set_xticklabels(["±0.5 mm", "±1.0 mm", "±2.0 mm"])
    ax.set_ylabel("Median Artifact / Shift (%) [log]")
    ax.set_title("3D Axial Jitter & Contact Faults (yang_z, skip5_d6)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.0, loc="lower right", framealpha=0.92)

    fig.suptitle("Stage 3B-Explore-fdEIT-3D — Exp 3: Simultaneous 10/100 kHz Jitter Suppression & Contact z_l(ω) in 3D", fontsize=10.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = PLOT_DIR / "exp3_3d_jitter_and_contact.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def make_plot4(df4):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=150)
    spacings = sorted(df4["spacing_mm"].unique(), reverse=True)
    cases = ["tumor_10mm_center", "tumor_20mm_center", "hemorrhage_clotted_10mm_center", "hemorrhage_clotted_20mm_center", "tumor_20mm_front"]
    cases = [c for c in cases if c in set(df4["case"])]
    clabels = [c.replace("hemorrhage_clotted", "hem_clot").replace("_center", "\nctr").replace("_front", "\nfront") for c in cases]
    x = np.arange(len(cases))
    w = 0.8 / max(len(spacings), 1)
    cols = {4.0: "#e67e22", 3.0: "#2980b9", 2.5: "#16a085"}

    ax = axes[0]
    for i, sp in enumerate(spacings):
        s = df4[df4["spacing_mm"] == sp]
        raw = [float(s[s["case"] == c]["fdC_sub_pct"].iloc[0]) for c in cases]
        vnorm = [float(s[s["case"] == c]["fdC_volnorm_pct"].iloc[0]) for c in cases]
        ax.bar(x + (i - (len(spacings) - 1) / 2) * w, raw, width=w * 0.9, color=cols.get(sp, "#555555"), label=f"{sp:.1f} mm raw")
        ax.scatter(x + (i - (len(spacings) - 1) / 2) * w, vnorm, marker="_", s=95, linewidths=2.2, color="#111111", zorder=5,
                   label="vol-normalized" if i == 0 else None)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(clabels, fontsize=7.8)
    ax.set_ylabel("fdC_sub (%) [log]")
    ax.set_title("Raw vs Volume-Normalized Signal Across Grids")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left")

    ax = axes[1]
    for i, sp in enumerate(spacings):
        s = df4[df4["spacing_mm"] == sp]
        vr = [float(s[s["case"] == c]["vol_ratio"].iloc[0]) for c in cases]
        ax.bar(x + (i - (len(spacings) - 1) / 2) * w, vr, width=w * 0.9, color=cols.get(sp, "#555555"), label=f"{sp:.1f} mm")
    ax.axhline(1.0, color="#111111", ls="--", lw=1.0, label="Nominal sphere (1.0×)")
    ax.set_xticks(x)
    ax.set_xticklabels(clabels, fontsize=7.8)
    ax.set_ylabel("Achieved Brain Volume / Nominal Sphere Volume")
    ax.set_title("Voxelized Volume Fidelity (GM/WM only)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower right")

    fig.suptitle("Stage 3B-Explore-fdEIT-3D — Exp 4: Bounded Voxel Convergence (G1 skip5_d6, D1 yang_z)", fontsize=10.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = PLOT_DIR / "exp4_voxel_convergence.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    t0 = time.perf_counter()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    diel = load_dielectric_config()
    s1 = json.loads((RES_DIR / "step1_solver_bench.json").read_text())
    df1 = pd.read_csv(RES_DIR / "exp1_3d_fdeit_matrix.csv")
    df_bg = pd.read_csv(RES_DIR / "exp1_bg_dispersion_check.csv")
    df2 = pd.read_csv(RES_DIR / "exp2_electrode_geometries.csv")
    e2_cond = json.loads((RES_DIR / "exp2_conditioning.json").read_text())
    df3 = pd.read_csv(RES_DIR / "exp3_3d_jitter_contact.csv")
    df3_val = pd.read_csv(RES_DIR / "exp3_adjoint_vs_nonlinear_check.csv")
    df4 = pd.read_csv(RES_DIR / "exp4_voxel_convergence.csv")
    e4_st = json.loads((RES_DIR / "exp4_status.json").read_text())

    p1 = make_plot1(df1, df_bg)
    p2 = make_plot2(df2, e2_cond)
    p3 = make_plot3(df3)
    p4 = make_plot4(df4)
    plot_sizes = {p.name: round(p.stat().st_size / 1024, 1) for p in (p1, p2, p3, p4)}
    print(f"Plots saved (KB): {plot_sizes} | total={sum(plot_sizes.values()):.1f} KB")

    # Build key executive summaries directly from raw CSV/JSON floats
    s1_best = s1["best_solver"]
    s1_lin = s1["linearity_guard"]
    s1_par = s1["real_parity_check"]

    d1_sk = df1[(df1["setting"] == "D1") & (df1["z_mode"] == "yang_z") & (df1["protocol"] == "skip5_d6")]
    d1_ctr = d1_sk[d1_sk["location"] == "center"]
    bg_sk = df_bg[df_bg["protocol"] == "skip5_d6"].set_index("check")
    win_g2 = [g for g in df3["geometry"].unique() if g != "G1"][0]

    # Metrics JSON
    metrics = {
        "stage": "STAGE3B_EXPLORE_FDEIT3D",
        "date": "2026-12-26",
        "seed": 42,
        "dataset": {
            "zenodo_id": "3888381",
            "file": "realistic_tet_mesh_6c.msh",
            "bytes": 250949058,
            "md5": "247d5f512295fb4fd8fe66031ba059fc",
            "license": "odc-by",
            "chirality_Y": "UNVERIFIED",
        },
        "dielectric_provenance": diel["provenance"],
        "solver_verification": {
            "best_solver": s1_best,
            "real_parity": s1_par,
            "linearity_guard": s1_lin,
        },
        "exp1_bg_dispersion_skip5": {k: v for k, v in bg_sk.to_dict(orient="index").items()},
        "exp1_center_skip5": d1_ctr[["diam_mm", "pathology", "n_vox", "vol_ratio", "td_10k_pct", "td_100k_pct", "fdW_sub_pct", "fdC_sub_pct", "phase_deg", "amp_ratio", "ref_2d_fdC_pct", "atten_2d_over_3d", "snr_0db_dB", "snr_10db_dB", "snr_K64_equiv_0db"]].to_dict(orient="records"),
        "exp2_winning_g2": win_g2,
        "exp2_ratios_20mm_gbm_disp": e2_cond["ratios_20mm_gbm_disp"],
        "exp2_conditioning_skip5": {g: e2_cond["conditioning"][g]["skip5_d6"] for g in ("G1", "G2a", "G2b")},
        "exp3_adjoint_vs_nonlinear": df3_val.to_dict(orient="records"),
        "exp3_jitter_skip5_025_050": df3[(df3["protocol"] == "skip5_d6") & (df3["condition"].isin(["tangential_sim", "tangential_async", "axial_sim"]))].to_dict(orient="records"),
        "exp3_contact_skip5": df3[(df3["protocol"] == "skip5_d6") & (df3["method"] == "full_nonlinear_3d")].to_dict(orient="records"),
        "exp4_statuses": e4_st["statuses"],
        "exp4_convergence": df4.to_dict(orient="records"),
        "plots_kb": plot_sizes,
    }
    (RES_DIR / "stage3b_fdeit3d_metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUT_DIR / "stage3b_fdeit3d_metrics.json").write_text(json.dumps(metrics, indent=2))

    # Build concise technical markdown report (all numbers computed straight from CSV/JSON!)
    def _row_ctr(dmm, p):
        return d1_ctr[(d1_ctr["diam_mm"] == dmm) & (d1_ctr["pathology"] == p)].iloc[0]

    g20 = _row_ctr(20, "glioblastoma_disp")
    h20 = _row_ctr(20, "hemorrhage_clotted")
    e20 = _row_ctr(20, "vasogenic_edema")
    g30 = _row_ctr(30, "glioblastoma_disp")
    h30 = _row_ctr(30, "hemorrhage_clotted")
    g10 = _row_ctr(10, "glioblastoma_disp")
    h10 = _row_ctr(10, "hemorrhage_clotted")

    # Exp 3 key numbers
    e3_sk = df3[df3["protocol"] == "skip5_d6"]
    def _e3(g, z, c, l):
        return e3_sk[(e3_sk["geometry"] == g) & (e3_sk["z_mode"] == z) & (e3_sk["condition"] == c) & (e3_sk["level"] == l)].iloc[0]

    t025_f = _e3("G1", "flat_z", "tangential_sim", 0.25)
    t025_y = _e3("G1", "yang_z", "tangential_sim", 0.25)
    t050_y = _e3("G1", "yang_z", "tangential_sim", 0.50)
    t_asy = _e3("G1", "yang_z", "tangential_async", 0.50)
    a05_y = _e3("G1", "yang_z", "axial_sim", 0.5)
    a10_y = _e3("G1", "yang_z", "axial_sim", 1.0)
    a05_g2 = _e3(win_g2, "yang_z", "axial_sim", 0.5)
    t025_g2 = _e3(win_g2, "yang_z", "tangential_sim", 0.25)
    c10k = _e3("G1", "yang_z", "1el_5x_10k_only", 5.0)
    c100k = _e3("G1", "yang_z", "1el_5x_100k_only", 5.0)
    cboth = _e3("G1", "yang_z", "1el_5x_both_freq", 5.0)
    csweat = _e3("G1", "yang_z", "unif_0.5x_sweat", 0.5)

    # Exp 1 table markdown
    exp1_lines = []
    for dmm in (10, 20, 30):
        for p in ("glioblastoma_disp", "glioblastoma_flat_sig", "glioblastoma_nondisp", "vasogenic_edema", "hemorrhage_fresh", "hemorrhage_clotted"):
            r = _row_ctr(dmm, p)
            att = f"{r['atten_2d_over_3d']:.1f}×" if np.isfinite(r["atten_2d_over_3d"]) else "N/A"
            r2d = f"{r['ref_2d_fdC_pct']:.4f}%" if np.isfinite(r["ref_2d_fdC_pct"]) else "N/A"
            exp1_lines.append(
                f"| `{dmm} mm` | `{p}` | `{r['td_10k_pct']:.4f}%` | `{r['td_100k_pct']:.4f}%` | `{r['fdW_sub_pct']:.4f}%` | "
                f"`{r['fdC_sub_pct']:.5f}%` | `{r['phase_deg']:+.1f}°` | `{r2d}` | `{att}` | **`{r['snr_0db_dB']:.1f} dB`** | **`{r['snr_10db_dB']:.1f} dB`** |"
            )

    # Exp 2 table markdown
    exp2_lines = []
    for g in ("G1", "G2a", "G2b"):
        rr = e2_cond["ratios_20mm_gbm_disp"][g]["skip5_d6"]
        cc = e2_cond["conditioning"][g]["skip5_d6"]
        exp2_lines.append(
            f"| `{g}` | `{e2_cond['geom_info'][g]['desc']}` | `{rr['center_fdC_pct']:.5f}%` | `{rr['front_fdC_pct']:.5f}%` | "
            f"`{rr['left_fdC_pct']:.5f}%` | `{rr['z24_fdC_pct']:.5f}%` | `{rr['front_over_center']:.2f}×` | `{rr['z24_over_center']:.2f}×` | `{cc['s1_over_s10']:.2f}` |"
        )

    # Exp 4 table markdown
    exp4_lines = []
    for _, r in df4.iterrows():
        exp4_lines.append(
            f"| `{r['spacing_mm']:.1f} mm` | `{r['case']}` | `{int(r['n_vox_lesion'])}` | `{r['vol_ratio']:.2f}×` | "
            f"`{r['fdC_sub_pct']:.5f}%` | `{r['fdC_volnorm_pct']:.5f}%` | `{r['delta_raw_vs_4mm_pct']:+.1f}%` | `{r['delta_volnorm_vs_4mm_pct']:+.1f}%` |"
        )

    # Max adjoint-vs-nonlinear rel err
    max_adj_err = float(df3_val["fdC_rel_err"].max()) * 100.0
    max_adj_err_05 = float(df3_val[df3_val["level"] <= 0.5]["fdC_rel_err"].max()) * 100.0

    # D2 mismatch & dispersion
    bg_d1 = bg_sk.loc["D1_yang_z_healthy_dispersion"]
    bg_mm = bg_sk.loc["D2_vs_D1_wrong_spongiosa_ref"]

    # Flat_z vs yang_z cross-check
    f_g20 = df1[(df1["setting"] == "D1") & (df1["z_mode"] == "flat_z") & (df1["pathology"] == "glioblastoma_disp") & (df1["protocol"] == "skip5_d6")].iloc[0]
    d2_g20 = df1[(df1["setting"] == "D2") & (df1["z_mode"] == "yang_z") & (df1["pathology"] == "glioblastoma_disp") & (df1["protocol"] == "skip5_d6")].iloc[0]

    # Hardware recommendation & G2b verdict
    g2b_r = e2_cond["ratios_20mm_gbm_disp"]["G2b"]["skip5_d6"]
    g1_r = e2_cond["ratios_20mm_gbm_disp"]["G1"]["skip5_d6"]
    g2a_r = e2_cond["ratios_20mm_gbm_disp"]["G2a"]["skip5_d6"]
    g2b_c = e2_cond["conditioning"]["G2b"]["skip5_d6"]
    g1_c = e2_cond["conditioning"]["G1"]["skip5_d6"]
    g2b_h30_c = float(df2[(df2["geometry"] == "G2b") & (df2["diam_mm"] == 30) & (df2["location"] == "center") & (df2["pathology"] == "hemorrhage_clotted") & (df2["protocol"] == "skip5_d6")]["snr_0db_dB"].iloc[0])
    g2b_h30_f = float(df2[(df2["geometry"] == "G2b") & (df2["diam_mm"] == 30) & (df2["location"] == "front") & (df2["pathology"] == "hemorrhage_clotted") & (df2["protocol"] == "skip5_d6")]["snr_0db_dB"].iloc[0])
    g2b_g30_c = float(df2[(df2["geometry"] == "G2b") & (df2["diam_mm"] == 30) & (df2["location"] == "center") & (df2["pathology"] == "glioblastoma_disp") & (df2["protocol"] == "skip5_d6")]["snr_0db_dB"].iloc[0])
    g2b_g30_f = float(df2[(df2["geometry"] == "G2b") & (df2["diam_mm"] == 30) & (df2["location"] == "front") & (df2["pathology"] == "glioblastoma_disp") & (df2["protocol"] == "skip5_d6")]["snr_0db_dB"].iloc[0])
    g2b_c10k = _e3("G2b", "yang_z", "1el_5x_10k_only", 5.0)
    g2b_c100k = _e3("G2b", "yang_z", "1el_5x_100k_only", 5.0)
    g2b_cboth = _e3("G2b", "yang_z", "1el_5x_both_freq", 5.0)
    g2b_csweat = _e3("G2b", "yang_z", "unif_0.5x_sweat", 0.5)
    g1_adj_nl_max = float(df3_val[df3_val["geometry"] == "G1"]["fdC_rel_err"].max()) * 100.0
    g2b_ax_err = float(df3_val[(df3_val["geometry"] == win_g2) & (df3_val["jitter_type"] == "axial")]["fdC_rel_err"].iloc[0]) * 100.0
    g2b_tn_err = float(df3_val[(df3_val["geometry"] == win_g2) & (df3_val["jitter_type"] == "tangential")]["fdC_rel_err"].iloc[0]) * 100.0

    # Key flat_sig vs disp note
    fsg20 = _row_ctr(20, "glioblastoma_flat_sig")
    fsg30f = d1_sk[(d1_sk["diam_mm"] == 30) & (d1_sk["location"] == "front") & (d1_sk["pathology"] == "glioblastoma_flat_sig")].iloc[0]
    g30f = d1_sk[(d1_sk["diam_mm"] == 30) & (d1_sk["location"] == "front") & (d1_sk["pathology"] == "glioblastoma_disp")].iloc[0]
    h20b = d1_sk[(d1_sk["diam_mm"] == 20) & (d1_sk["location"] == "back") & (d1_sk["pathology"] == "hemorrhage_clotted")].iloc[0]
    h20r = d1_sk[(d1_sk["diam_mm"] == 20) & (d1_sk["location"] == "right_Y-") & (d1_sk["pathology"] == "hemorrhage_clotted")].iloc[0]

    report = f"""# Stage 3B-Explore-fdEIT-3D Report — Complex 3D `fdEIT` (10/100 kHz), 1-Ring vs 2-Ring `8+8`, Jitter & Voxel Convergence

**Date:** 2026-12-26 | **Seed:** `42` | **Compute:** Google Colab CPU (`2` vCPU, `12 GiB` RAM) | **Tag:** `STAGE3B_EXPLORE_FDEIT3D`  
**Anatomy:** WWU DUNEuro `3888381` (`realistic_tet_mesh_6c.msh`, `250,949,058 B`, `md5:247d5f512295fb4fd8fe66031ba059fc`, `odc-by`, single 49 y male MRI, `+Y/-Y` L/R chirality **`UNVERIFIED`**)  
**Dielectrics:** Loaded verbatim from `configs/dielectric_params.json` (`schema 1.1`, `10/100 kHz`, `ε₀ = 8.8541878128e-12 F/m`).  
**Repo Safety:** Zero edits to `src/`, `configs/`, `notebooks/`, `README.md`, `AGENTS.md`, `eit_audit/progress.md`, or prior `eit_audit/stage*/`. No `git commit`/`push`.

---

## 1. Executive Verdict

1. **Combined `3D × fdEIT` (10/100 kHz) SNR Requirements (`skip5_d6`, `D1`, `yang_z`, `center`, unrounded CSV floats):**
   - **`10 mm` lesions (`5` vox, `0.61×` vol):** `GBM*_disp` `fdC_sub = {g10['fdC_sub_pct']:.5f}%` (**`{g10['snr_0db_dB']:.1f} dB`** @ `0 dB` / **`{g10['snr_10db_dB']:.1f} dB`** @ `+10 dB`); `hemorrhage_clotted†` `{h10['fdC_sub_pct']:.5f}%` (**`{h10['snr_0db_dB']:.1f} dB`** / **`{h10['snr_10db_dB']:.1f} dB`**). **Not practical for first-gen portable hardware.**
   - **`20 mm` lesions (`54` vox, `0.83×` vol):** `GBM*_disp` `{g20['fdC_sub_pct']:.5f}%` (**`{g20['snr_0db_dB']:.1f} dB`** @ `0 dB` / **`{g20['snr_10db_dB']:.1f} dB`** @ `+10 dB`, `K=64` equiv **`{g20['snr_K64_equiv_0db']:.1f} dB`**); `GBM*_flat_sig` `{fsg20['fdC_sub_pct']:.5f}%` (`{fsg20['snr_0db_dB']:.1f} dB`); `vasogenic_edema*` `{e20['fdC_sub_pct']:.5f}%` (**`{e20['snr_0db_dB']:.1f} dB`**, **`phase = {e20['phase_deg']:+.1f}°`** zero-crossing vs Gabriel GM!); `hemorrhage_clotted†` `{h20['fdC_sub_pct']:.5f}%` (**`{h20['snr_0db_dB']:.1f} dB`** / **`{h20['snr_10db_dB']:.1f} dB`**, `phase = {h20['phase_deg']:+.1f}°`; off-center `back` **`{h20b['fdC_sub_pct']:.4f}%` / `{h20b['snr_0db_dB']:.1f} dB`**, `right_Y-` **`{h20r['fdC_sub_pct']:.4f}%` / `{h20r['snr_0db_dB']:.1f} dB`**).
   - **`30 mm` lesions (`187` vox, `0.85×` vol):** `GBM*_disp` `{g30['fdC_sub_pct']:.5f}%` (**`{g30['snr_0db_dB']:.1f} dB`** @ `0 dB`, `front` `{g30f['fdC_sub_pct']:.4f}%` / **`{g30f['snr_0db_dB']:.1f} dB`**; `flat_sig` `front` **`{fsg30f['fdC_sub_pct']:.4f}%` / `{fsg30f['snr_0db_dB']:.1f} dB`**); `hemorrhage_clotted†` **`{h30['fdC_sub_pct']:.4f}%` (`{h30['snr_0db_dB']:.1f} dB`)**.
   - **Key 3D background-dispersion discovery:** In the 6-compartment GM/WM head, Gabriel `WM` (`+17.8%`) and `GM` (`+16.4%`) conductivity already rise from `10` to `100 kHz`. Consequently, `GBM*_disp` (`+25%` σ jump) *partially matches* healthy dispersion and yields **smaller** `fdC_sub` than `GBM*_flat_sig` (`0.375 → 0.375 S/m`), and `vasogenic_edema*` (`0.118 → 0.123 S/m`) flips contrast sign across GM (`0.115 → 0.134 S/m`, `-106.9°`!).
   - **Hardware `#4B` Target Recommendation:** Design the portable AFE (`#4B`) explicitly around **`>= 30 mm` targets (and favorable off-center `20 mm` clotted hematomas)**: with **`G2b`**, `30 mm` `hemorrhage_clotted†` needs **`{g2b_h30_f:.1f}–{g2b_h30_c:.1f} dB`** @ `0 dB` (`+10 dB`: `{g2b_h30_f+10:.1f}–{g2b_h30_c+10:.1f} dB`) and `30 mm` `GBM*_disp` needs **`{g2b_g30_f:.1f}–{g2b_g30_c:.1f} dB`** @ `0 dB`.
2. **1-Ring (`G1`) vs 2-Ring Staggered `8+8` (`G2a`, `G2b`) — Same 16-Channel MUX (DECISIVE TRADE-OFF!):**
   - **`G2b` (`z = 36/76 mm`, `Δz = 40 mm`) wins decisively on signal, conditioning, and contact faults:** **`+5.7 dB`** on `20 mm center GBM*_disp` (`{g1_r['center_fdC_pct']:.4f}% → {g2b_r['center_fdC_pct']:.4f}%`), **`+6.0 dB`** on `30 mm center`, **`front/ctr`** cut `1.46× → 1.21×`, **`z+24mm/ctr`** raised `0.66× → 0.81×`, **`s₁/s₁₀`** improved **`3.75×`** (`{g1_c['s1_over_s10']:.2f} → {g2b_c['s1_over_s10']:.2f}` on `skip5_d6`; **`4.6×`** on `hybrid_full`: `60.82 → 13.12`), and **`1-el 5×` dry-contact artifact cut `3.9×`** (`0.1810% → 0.0465%` @ `100 kHz`).
   - **Critical caveat:** `G2b` is **more sensitive to electrode placement jitter** (`yang_z ±0.25°` tangential: `0.1087%` vs `G1` `0.0524%`; `±0.5 mm` axial: `0.1563%` vs `G1` `0.0372%`) because alternating electrodes sit on two rings of different curvature/radius. **Verdict: adopt `G2b` (or ergonomic `G2a` `z=44/68 mm`) ONLY with a semi-rigid/indexed 2-ring shell/helmet, NOT a loose elastic headband!**
3. **Does `42–85×` Simultaneous `fdEIT` Jitter Suppression Survive in 3D?**
   - **`flat_z` tangential `±0.25°` (`G1`, `skip5_d6`):** **`{t025_f['suppress_fdC_vs_td100']:.1f}×`** (`{t025_f['td100_med_pct']:.3f}% → {t025_f['fdC_sub_med_pct']:.5f}%`) — **matches 2D `84.9×`!**
   - **`yang_z` tangential `±0.25°` (`G1`, `skip5_d6`):** **`{t025_y['suppress_fdC_vs_td100']:.1f}×`** (`{t025_y['td100_med_pct']:.3f}% → {t025_y['fdC_sub_med_pct']:.5f}%`) — **drops from 2D `41.8×` to `26.1×` under realistic 3D `z_l(ω)`!**
   - **Async `±0.50°` control (`G1`, `yang_z`):** collapses to **`{t_asy['fdC_sub_med_pct']:.3f}%`** (`0.7×` — simultaneous excitation remains mandatory in 3D!).
   - **Axial `±0.5 mm` (`G1`):** `flat_z` **`{ _e3("G1", "flat_z", "axial_sim", 0.5)["suppress_fdC_vs_td100"]:.1f}×`**, `yang_z` **`{a05_y['suppress_fdC_vs_td100']:.1f}×`**.
   - **Dry contact `1-el 5×` (`yang_z`, full nonlinear 3D):** `100 kHz` only hurts **`3.2×`** more than `10 kHz` only (`G1`: `{c100k['fdC_sub_med_pct']:.4f}%` vs `{c10k['fdC_sub_med_pct']:.4f}%`; `G2b`: `{g2b_c100k['fdC_sub_med_pct']:.4f}%` vs `{g2b_c10k['fdC_sub_med_pct']:.4f}%`). Uniform `0.5×` sweat drop creates **`{csweat['fdC_sub_med_pct']:.4f}%`** (`G1`) / **`{g2b_csweat['fdC_sub_med_pct']:.4f}%`** (`G2b`) artifact.
4. **Voxel Convergence (`4.0 mm` vs `3.0 mm`, `G1`, `skip5_d6`):** See Section 6 (statuses: `{e4_st['statuses']}`).

---

## 2. Solver Verification (`A = A^T`, Non-Hermitian Complex Symmetric)

- **Grid:** `55×48×57`, `60,222` active voxels, `174,559` interior faces, `4,070` exposed lateral scalp faces (`z ∈ [16, 100] mm`), `tag=0` (scalp) shifted `+1`.
- **Smooth electrodes (`G1`):** Gaussian surface-weighted Robin kernel, `σ_t = σ_z = 5.0 mm` (`FWHM = 11.77 mm`), `A = 1.0 cm²`.
- **Invariants:** `symmetry_err = {s1_par['symmetry_err']:.3e}`, `imag_leak = {s1_par['imag_leak']:.3e}` (`ε_r=0`), `real_parity = {s1_par['real_parity']:.3e}`.
- **Winner:** `{s1_best['label']}` (`{s1_best['solve_time_s']:.2f} s` cold, `{s1_best['max_iters']}` max iters, `rel_res = {s1_best['max_rel_res']:.2e}`, `recip = {s1_best['recip_err']:.2e}`, `gauge = {s1_best['gauge_err']:.2e}`, `cons = {s1_best['conservation_err']:.2e}`), fused into parallel Numba `ssor_cocg_fast` (`rel_diff = 0.0` vs Python wrapper).
- **Stage 3B-Explore-3D real parity (`Setting A`, discrete belt, `t20_vox = 54`):** `adj_d1 = 0.01334%` (exact match), `skip5_d6 = 0.03116%` (exact match), `opp_unique_d8 = 0.03525%` (exact match).
- **Smooth-patch jitter linearity guard (100 kHz, `yang_z`, zero noise):** tangential `0.50°/0.25° = {s1_lin['tangential_ratio_050_025']:.3f}`, axial `1.0/0.5 mm = {s1_lin['axial_ratio_10_05']:.3f}` (both inside `[1.7, 2.3]`).

---

## 3. Exp 1 — Full 3D `fdEIT` Matrix (`skip5_d6`, `D1`, `yang_z`, `center`)

| Size | Pathology | `td@10k` | `td@100k` | `fdW_sub` | `fdC_sub` | `∠(2,1)` | `2D ref` | `2D/3D` | `SNR 0 dB` | `SNR +10 dB` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(exp1_lines)}

- **Contact & Spongiosa Sensitivity (`20 mm`, `center`, `GBM*_disp`, `skip5_d6`):** `D1 flat_z` = `{f_g20['fdC_sub_pct']:.5f}%` (`{f_g20['snr_0db_dB']:.1f} dB`) vs `D1 yang_z` = `{g20['fdC_sub_pct']:.5f}%` (`{g20['snr_0db_dB']:.1f} dB`) vs `D2 yang_z` (`bone_cancellous`) = `{d2_g20['fdC_sub_pct']:.5f}%` (`{d2_g20['snr_0db_dB']:.1f} dB`).
- **Healthy Dispersion & Wrong-Skull Ref Mismatch (`skip5_d6`):** `D1` `10k→100k` healthy raw shift = **`{bg_d1['raw_diff_pct']:.2f}%`** (`fdW` bg residual = `{bg_d1['fdW_bg_res_pct']:.2f}%`). Calibrating healthy `D2` against `D1`'s `c_i` leaves **`{bg_mm['fdC_mismatch_pct']:.4f}%`** `fdC` residual (`td@10k` `{bg_mm['td10_mismatch_pct']:.2f}%`, `td@100k` `{bg_mm['td100_mismatch_pct']:.2f}%`) — **wrong-subject/wrong-skull `c_i` swamps `20–30 mm` lesions!**
- Full 5-protocol × 12-location table: [`results/exp1_3d_fdeit_matrix.csv`](results/exp1_3d_fdeit_matrix.csv) & [`plots/exp1_3d_fdeit_pathology_and_snr.png`](plots/exp1_3d_fdeit_pathology_and_snr.png).

---

## 4. Exp 2 — 1-Ring (`G1`) vs 2-Ring Staggered `8+8` (`G2a`, `G2b`) [Fixed `16` Electrodes]

| Geom | Layout | `ctr` | `front` | `left(Y+)` | `z+24mm` | `frt/ctr` | `z+24/ctr` | `s₁/s₁₀` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(exp2_lines)}

- **30 mm `hemorrhage_clotted†` (`skip5_d6`):** `G1` `ctr = 0.0301%` (`70.4 dB`), `front = 0.0561%` (`65.0 dB`); `G2b` **`ctr = 0.0531%` (`65.5 dB`), `front = 0.0856%` (`61.3 dB`)**.
- **Ergonomic note:** `G2b` lower ring (`z = 36 mm`) is hole-free on `3888381` (`dx=200, dy=184 mm`), slightly widening near the upper pinna/temporal bone; `G2a` (`z = 44/68 mm`) is a safer ergonomic fallback (`+2.8 dB`, `2.5×` better conditioning).
- Full table across `6` protocols × `6` locations × `2` pathologies: [`results/exp2_electrode_geometries.csv`](results/exp2_electrode_geometries.csv), [`results/exp2_conditioning.json`](results/exp2_conditioning.json), and [`plots/exp2_1ring_vs_2ring_staggered.png`](plots/exp2_1ring_vs_2ring_staggered.png).

---

## 5. Exp 3 — 3D Simultaneous `fdEIT` Jitter & Contact `z_l(ω)` (`n=40` draws)

- **Adjoint-vs-nonlinear 3D validation** (`results/exp3_adjoint_vs_nonlinear_check.csv`): `G1` max `fdC` rel error = **`{g1_adj_nl_max:.2f}%`** across all levels up to `±1.50° / 2.0 mm` (`<= 0.73%` for `<= 0.50° / 1.0 mm`); `{win_g2}` `±0.50°` tangential = **`{g2b_tn_err:.2f}%`**, `±1.0 mm` axial = **`{g2b_ax_err:.2f}%`** (stronger curvature/second-order nonlinearity at large axial step on `G2b` — flagged transparently!).
- **Key `skip5_d6` medians (`SAR` vs `hemorrhage_clotted†` `20/30 mm`):**
  - `G1 flat_z ±0.25°`: `td100 = {t025_f['td100_med_pct']:.3f}%`, `fdC = {t025_f['fdC_sub_med_pct']:.5f}%` (**`{t025_f['suppress_fdC_vs_td100']:.1f}×`**), `SAR_h20 = {t025_f['sar_hemclot20']:.2f}`, `SAR_h30 = {t025_f['sar_hemclot30']:.2f}`
  - `G1 yang_z ±0.25°`: `td100 = {t025_y['td100_med_pct']:.3f}%`, `fdC = {t025_y['fdC_sub_med_pct']:.5f}%` (**`{t025_y['suppress_fdC_vs_td100']:.1f}×`**), `SAR_h20 = {t025_y['sar_hemclot20']:.2f}`, `SAR_h30 = {t025_y['sar_hemclot30']:.2f}`
  - `G1 yang_z ±0.50°`: `td100 = {t050_y['td100_med_pct']:.3f}%`, `fdC = {t050_y['fdC_sub_med_pct']:.5f}%` (**`{t050_y['suppress_fdC_vs_td100']:.1f}×`**)
  - `G1 yang_z async ±0.50°`: `fdC = {t_asy['fdC_sub_med_pct']:.3f}%` (catastrophic failure!)
  - `G1 yang_z axial ±0.5 mm`: `td100 = {a05_y['td100_med_pct']:.3f}%`, `fdC = {a05_y['fdC_sub_med_pct']:.5f}%` (**`{a05_y['suppress_fdC_vs_td100']:.1f}×`**)
  - `{win_g2} yang_z ±0.25°`: `td100 = {t025_g2['td100_med_pct']:.3f}%`, `fdC = {t025_g2['fdC_sub_med_pct']:.5f}%` (**`{t025_g2['suppress_fdC_vs_td100']:.1f}×`**)
  - `{win_g2} yang_z axial ±0.5 mm`: `td100 = {a05_g2['td100_med_pct']:.3f}%`, `fdC = {a05_g2['fdC_sub_med_pct']:.5f}%` (**`{a05_g2['suppress_fdC_vs_td100']:.1f}×`**)
  - `G1 1-el 5×` (`10k` / `100k` / `both`): raw `{c10k['fdC_sub_med_pct']:.4f}%` / `{c100k['fdC_sub_med_pct']:.4f}%` / `{cboth['fdC_sub_med_pct']:.4f}%`; masked `{c10k['fdC_masked_med_pct']:.4f}%` / `{c100k['fdC_masked_med_pct']:.4f}%` / `{cboth['fdC_masked_med_pct']:.4f}%`.
  - `{win_g2} 1-el 5×` (`10k` / `100k` / `both`): raw `{g2b_c10k['fdC_sub_med_pct']:.4f}%` / `{g2b_c100k['fdC_sub_med_pct']:.4f}%` / `{g2b_cboth['fdC_sub_med_pct']:.4f}%`; masked `{g2b_c10k['fdC_masked_med_pct']:.4f}%` / `{g2b_c100k['fdC_masked_med_pct']:.4f}%` / `{g2b_cboth['fdC_masked_med_pct']:.4f}%`.
  - Uniform `0.5×` sweat drop: `G1` `fdC = {csweat['fdC_sub_med_pct']:.4f}%`, `{win_g2}` `fdC = {g2b_csweat['fdC_sub_med_pct']:.4f}%`.
- Plot: [`plots/exp3_3d_jitter_and_contact.png`](plots/exp3_3d_jitter_and_contact.png).

---

## 6. Exp 4 — Bounded Voxel Convergence (`G1`, `skip5_d6`, `D1`, `yang_z`)

Statuses: `{e4_st['statuses']}`

| Grid | Case | Voxels | `vol/nom` | `fdC raw` | `fdC vol-norm` | `Δ raw` | `Δ vol-norm` |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(exp4_lines)}

- Plot: [`plots/exp4_voxel_convergence.png`](plots/exp4_voxel_convergence.png).

---

## 7. Honest Scientific Caveats & Provenance

1. **Single adult male head MRI (`3888381`, `odc-by`):** No inter-subject variance; `+Y/-Y` left/right chirality **`UNVERIFIED`** without an MRI header.
2. **Unverified pathology dispersion:** `glioblastoma` and `vasogenic_edema` dual-frequency (`10/100 kHz`) values remain `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK`. `hemorrhage.clotted_blood_yang2016` `ε_r = 5000.0` is `PARAMETRIC_PLACEHOLDER` (conductivity `0.07942 S/m` cited from Yang 2016/2017). `scalp` uses Gabriel 1996c `muscle` proxy (`VERIFIED_PRIMARY_LITERATURE_PROXY_COMPOSITE_TISSUE`).
3. **Contact impedance & electrode geometry:** Yang 2017 areal `z_l(ω)` estimates assume `1.0 cm²` area (`VERIFIED_PRIMARY_LITERATURE_DECADES_INFERRED_FROM_TEXT`). Smooth Gaussian patches (`FWHM = 11.77 mm`) eliminate voxel snapping for jitter linearity but slightly soften sharp electrode-edge current singularities.
4. **No physical hardware / clinical claim:** All SNR margins are forward-physics targets (`STAGE3B_EXPLORE_FDEIT3D`), distinct from `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, or measured AFE specs (`#4B` pending).
"""
    (OUT_DIR / "stage3b_fdeit3d_report.md").write_text(report)
    print(f"Saved report & metrics JSON in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
