"""Step 3 — Generate 4 crisp publication-grade PNGs (dpi=150, < 2 MB total) for
stage3d_real_kit4_kit5_val (Zenodo 24120439 KIT4 & KIT5).
"""

from __future__ import annotations

import csv
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

REPO_DIR = pathlib.Path("/content/EIT-Project")
OUT_DIR = REPO_DIR / "eit_audit/stage3d_real_kit4_kit5_val"
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"
CACHE = OUT_DIR / "lit_cache/plot_cache_expB.npz"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
})


def read_csv(p: pathlib.Path) -> list[dict]:
    with open(p, "r", newline="") as f:
        return list(csv.DictReader(f))


def plot_expA() -> pathlib.Path:
    rows = read_csv(RES_DIR / "expA_kit4_kit5_measurement_audit.csv")
    summ = json.loads((RES_DIR / "expA_summary.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=150)

    # Panel A: Empirical repeat SNR vs benchmarks & #4B target envelope
    ax = axes[0, 0]
    labels = [
        "19934632\n(r2-4 raw)",
        "19934632\n(det. z)",
        "18407993\n(DF L1 1M)",
        "KIT5 3o10\n(NoSk NoInc)",
        "KIT5 Med\n(8 pairs)",
        "KIT5 Best\n(Front Sk)",
    ]
    vals = [
        29.48,
        38.43,
        43.31,
        50.16,
        float(np.median([d["diff_snr_dB"] for d in summ["kit5_repeat_pairs"][1:]])),
        float(np.max([d["diff_snr_dB"] for d in summ["kit5_repeat_pairs"]])),
    ]
    colors = ["#8d99ae", "#6c757d", "#457b9d", "#e9c46a", "#2a9d8f", "#1d7874"]
    bars = ax.bar(labels, vals, color=colors, edgecolor="#222", linewidth=0.5, width=0.65)
    ax.axhspan(64.55, 74.80, color="#e63946", alpha=0.14, label="#4B target (64.6–74.8 dB)")
    ax.axhline(64.55, color="#e63946", ls="--", lw=1.0)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_ylabel("SNR / Pair Repeatability (dB)")
    ax.set_title("(A) Empirical Repeat SNR vs Prior Benchmarks & #4B Target")
    ax.set_ylim(0, 82)
    ax.legend(loc="upper left")

    # Panel B: KIT5 Front_Skull attenuation & contrast shift by excitation pattern
    ax = axes[0, 1]
    pats = ["skip1_d2_rows32_47", "skip3_d4_rows48_63", "skip5_d6_rows0_15", "non_uniform_rows16_31"]
    p_lbls = ["skip-1\n(d=2)", "skip-3\n(d=4)", "skip-5\n(d=6)", "non-uniform\n(wide)"]
    x = np.arange(len(pats))
    w = 0.20
    for j, (cond, sk, col, lab) in enumerate([
        ("Front_SmallInc", "NoSkull", "#90be6d", "Small NoSkull"),
        ("Front_SmallInc", "Skull", "#277da1", "Small Skull"),
        ("Front_LargeInc", "NoSkull", "#f9c74f", "Large NoSkull"),
        ("Front_LargeInc", "Skull", "#f94144", "Large Skull"),
    ]):
        vs = [float(next(r["rel_shift_pct"] for r in rows if r["tank"]=="KIT5_HeadPhantom" and r["condition"]==cond and r["skull"]==sk and r["pattern"]==p)) for p in pats]
        ax.bar(x + (j - 1.5) * w, vs, width=w, color=col, edgecolor="#222", lw=0.4, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(p_lbls)
    ax.set_ylabel("Relative Shift ||ΔV|| / ||V_ref|| (%)")
    ax.set_title("(B) KIT5 Frontal 1.175× Inclusion Shift vs Pattern")
    ax.set_ylim(0, 6.6)
    ax.legend(ncol=2, loc="upper left", fontsize=6.8)

    # Panel C: 4-wire Reciprocity error (median %) across KIT4 & KIT5 patterns
    ax = axes[1, 0]
    k4_pats = [("adj_d1_rows0_15", "K4 adj\n(d=1)"), ("skip1_d2_rows16_31", "K4 skip-1\n(d=2)"),
               ("skip2_d3_rows32_47", "K4 skip-2\n(d=3)"), ("skip3_d4_rows48_63", "K4 skip-3\n(d=4)")]
    k5_pats = [("skip1_d2_rows32_47", "K5 skip-1\n(d=2)"), ("skip3_d4_rows48_63", "K5 skip-3\n(d=4)"),
               ("skip5_d6_rows0_15", "K5 skip-5\n(d=6)"), ("non_uniform_rows16_31", "K5 non-unif\n(wide)")]
    rlbls = [l for _, l in k4_pats] + [l for _, l in k5_pats]
    rvals = []
    for p, _ in k4_pats:
        rvals.append(float(next(r["recip_ref_med_pct"] for r in rows if r["tank"]=="KIT4_AgarCylinder" and r["pattern"]==p)))
    for p, _ in k5_pats:
        rvals.append(float(next(r["recip_ref_med_pct"] for r in rows if r["tank"]=="KIT5_HeadPhantom" and r["condition"]=="Front_SmallInc" and r["skull"]=="Skull" and r["pattern"]==p)))
    rcols = ["#457b9d"] * 4 + ["#e76f51"] * 4
    bars = ax.bar(rlbls, rvals, color=rcols, edgecolor="#222", lw=0.5, width=0.62)
    for b, v in zip(bars, rvals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.0)
    ax.set_ylabel("Median 4-Wire Reciprocity Error (%)")
    ax.set_title("(C) 4-Wire Reciprocity Error (KIT4 Ref & KIT5 Front Skull Ref)")
    ax.set_ylim(0, max(rvals) * 1.25)

    # Panel D: KIT4 bipolar ADC DR & KIT5 repeat residual drift structure
    ax = axes[1, 1]
    dr_lbls = ["18407993\nmed", "G2a opp8\n(sim)", "K4 adj\n208ch", "K4 skip1\n192ch", "K4 skip2\n192ch", "K4 skip3\n192ch"]
    dr_vals = [
        13.15,
        17.11,
        float(next(r["adc_dr_ref_dB"] for r in rows if r["pattern"]=="adj_d1_bipolar_208ch")),
        float(next(r["adc_dr_ref_dB"] for r in rows if r["pattern"]=="skip1_d2_bipolar_192_adjmeas")),
        float(next(r["adc_dr_ref_dB"] for r in rows if r["pattern"]=="skip2_d3_bipolar_192_adjmeas")),
        float(next(r["adc_dr_ref_dB"] for r in rows if r["pattern"]=="skip3_d4_bipolar_192_adjmeas")),
    ]
    bars = ax.bar(dr_lbls, dr_vals, color=["#6c757d", "#e63946", "#2a9d8f", "#2a9d8f", "#2a9d8f", "#2a9d8f"], edgecolor="#222", lw=0.5, width=0.6)
    for b, v in zip(bars, dr_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_ylabel("Empirical ADC Dynamic Range (dB)")
    ax.set_title("(D) Bipolar Non-Current-Carrying ADC DR (KIT4 vs Targets)")
    ax.set_ylim(0, 27)
    ax.text(0.02, 0.92, f"KIT5 n=9 repeat: mean cos(dV,V)={summ['kit5_repeat_residual_corr']['mean_cos_with_V']:+.2f}, mean_r={summ['kit5_repeat_residual_corr']['ch128_mean_r']:+.3f}",
            transform=ax.transAxes, fontsize=6.7, bbox=dict(boxstyle="round,pad=0.25", fc="#fff8e1", ec="#ccc"))

    fig.suptitle("Exp A — Zenodo 24120439 (KIT4 & KIT5) Empirical Measurement, Repeat SNR, Reciprocity & DR Audit\n(Excitation frequency UNKNOWN in both tanks; single-frequency real voltage data)", fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = PLOT_DIR / "expA_kit4_kit5_dr_snr_reciprocity.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_kit4_recon() -> pathlib.Path:
    z = np.load(CACHE)
    nodes = z["k4_nodes"]
    xy_g = z["k4_xy_g"]
    ref_p = z["k4_ref_pos"]
    ref_n = z["k4_ref_neg"]
    sur_xy = z["k4_sur_xy"]

    tri = mtri.Triangulation(nodes[:, 0], nodes[:, 1])
    tri_s = mtri.Triangulation(sur_xy[:, 0], sur_xy[:, 1])

    panels = [
        ("Tikhonov L-curve\n(SHIPPED full_1264)", z["k4_tikh"], tri, nodes),
        ("NOSER p=0.50 L-curve\n(SHIPPED full_1264)", z["k4_noser"], tri, nodes),
        ("TinyGN grid96 k=12 int8_sim\n(SHIPPED full_1264)", z["k4_tinygn_i8"], None, xy_g),
        ("Huber_IRLS_GN p=0.50\n(SHIPPED full_1264)", z["k4_huber"], tri, nodes),
        ("src.cem_2d SURROGATE*\n(adj_d1_208, NOSER)", z["k4_sur_noser"], tri_s, sur_xy),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.3), dpi=150)
    th = np.linspace(0, 2 * np.pi, 200)
    for ax, (title, vals, trg, pts) in zip(axes, panels):
        vm = float(np.max(np.abs(vals)))
        if trg is not None:
            im = ax.tripcolor(trg, vals, shading="gouraud", cmap="RdBu_r", vmin=-vm, vmax=vm)
        else:
            im = ax.scatter(pts[:, 0], pts[:, 1], c=vals, s=75, cmap="RdBu_r", vmin=-vm, vmax=vm, edgecolors="k", linewidths=0.25)
        ax.plot(14.0 * np.cos(th), 14.0 * np.sin(th), "k-", lw=1.0)
        ax.plot(ref_p[0], ref_p[1], "k*", markersize=7, label="+Small (3.05)")
        ax.plot(ref_n[0], ref_n[1], "ko", mfc="none", markersize=6, mew=1.1, label="-Large (0.67)")
        ax.set_aspect("equal")
        ax.set_xlim(-15.2, 15.2)
        ax.set_ylim(-15.2, 15.2)
        ax.set_title(title, fontsize=8.3)
        ax.set_xticks([-10, 0, 10])
        ax.set_yticks([-10, 0, 10])
        ax.grid(False)
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=6.5)

    axes[0].set_ylabel("y (cm)")
    axes[0].legend(loc="lower left", fontsize=6.0, framealpha=0.85)
    fig.suptitle("Exp B — KIT4 AgarCylinderPhantom (1o1_2Incs vs 1o0_NoInc, r=14 cm, freq UNKNOWN)\n*Rightmost panel uses promoted src.cem_2d SURROGATE_TANK_MESH_APPROX (V_ref r=0.9988, sym=0.0); ★/+ = conductive (SE), ○/- = resistive (NW/N)", fontsize=9.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    out = PLOT_DIR / "expB_kit4_recon_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_kit5_recon_and_metrics() -> pathlib.Path:
    z = np.load(CACHE)
    nodes = z["k5_nodes"]
    sur_c = z["k5_sur_coords"]
    rows = read_csv(RES_DIR / "expB_real_recon_metrics.csv")
    k5_rows = [r for r in rows if r["tank"] == "KIT5_HeadPhantom" and r["mesh_source"] == "SHIPPED_MESH_EXACT"]

    fig = plt.figure(figsize=(12.2, 6.2), dpi=150)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.40, wspace=0.35)

    # Top row: XY projection max-intensity slices of KIT5 Skull LargeInc (Back, Middle, Front) + fvm3d surrogate Front
    slice_specs = [
        ("Back_Skull_LargeInc\n(SHIPPED NOSER)", nodes, z["k5_back_sk_noser"], z["k5_ref_back"]),
        ("Middle_Skull_LargeInc\n(SHIPPED NOSER)", nodes, z["k5_mid_sk_noser"], z["k5_ref_mid"]),
        ("Front_Skull_LargeInc\n(SHIPPED NOSER)", nodes, z["k5_front_sk_noser"], z["k5_ref_front"]),
        ("Front_Skull_LargeInc\n(src.fvm3d_cem*)", sur_c, z["k5_front_sk_sur"], z["k5_ref_front"]),
    ]
    for idx, (title, crd, vals, ref) in enumerate(slice_specs):
        ax = fig.add_subplot(gs[0, idx])
        # Show top slab (|z| <= 2.5 cm) ordered by value so peak sits visibly on top
        sl = np.abs(crd[:, 2]) <= 3.0
        c_s, v_s = crd[sl], vals[sl]
        ord_i = np.argsort(v_s)
        vm = float(np.max(np.abs(v_s)))
        sc = ax.scatter(c_s[ord_i, 0], c_s[ord_i, 1], c=v_s[ord_i], s=7, cmap="RdBu_r", vmin=-vm, vmax=vm, alpha=0.85)
        ax.plot(ref[0], ref[1], "k*", markersize=8, label="NoSkull ref")
        ax.set_aspect("equal")
        ax.set_xlim(-7.5, 7.5)
        ax.set_ylim(-10.5, 10.5)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("x (cm)")
        if idx == 0:
            ax.set_ylabel("y (cm)")
            ax.legend(loc="upper left", fontsize=6.5)
        ax.grid(False)
        cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=6.2)

    # Bottom row: summary metrics bars across both KIT4 (SHIPPED full_1264) & KIT5 (SHIPPED full_2048, n=18)
    methods = ["Tikhonov_Lcurve", "NOSER_p050_Lcurve", "TinyGN_grid96_k12_int8sim", "Huber_IRLS_GN_p050"]
    m_lbls = ["Tikhonov\nL-curve", "NOSER\np=0.50", "TinyGN\nint8_sim", "Huber\nIRLS"]
    k4_sub = [r for r in rows if r["tank"] == "KIT4_AgarCylinder" and r["mesh_source"] == "SHIPPED_MESH_EXACT" and r["pattern"] == "full_1264"]

    metric_panels = [
        ("pe_r", "Median PE/R (↓)", True),
        ("mae_deg", "Median MAE (°) (↓)", True),
        ("sec8_ok", "Sector-8 Acc (↑)", False),
        ("res", "Median RES (↓)", True),
    ]
    x = np.arange(len(methods))
    w = 0.34
    for j, (col, ylab, use_med) in enumerate(metric_panels):
        ax = fig.add_subplot(gs[1, j])
        agg = np.median if use_med else np.mean
        v4 = [float(agg([float(r[col]) for r in k4_sub if r["method"] == m])) for m in methods]
        v5 = [float(agg([float(r[col]) for r in k5_rows if r["method"] == m])) for m in methods]
        b1 = ax.bar(x - w / 2, v4, width=w, color="#457b9d", edgecolor="#222", lw=0.4, label="KIT4 (N=1, 2 inc)")
        b2 = ax.bar(x + w / 2, v5, width=w, color="#e76f51", edgecolor="#222", lw=0.4, label="KIT5 (N=18)")
        for b in list(b1) + list(b2):
            hv = b.get_height()
            fmt = f"{hv:.2f}" if col != "mae_deg" else f"{hv:.1f}"
            ax.text(b.get_x() + b.get_width() / 2, hv + 0.015 * max(max(v4 + v5), 0.1), fmt, ha="center", va="bottom", fontsize=6.0)
        ax.set_xticks(x)
        ax.set_xticklabels(m_lbls, fontsize=7.0)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, max(max(v4 + v5) * 1.25, 0.25) if col != "sec8_ok" else 1.15)
        if j == 0:
            ax.legend(fontsize=6.5, loc="upper left")

    fig.suptitle("Exp B — KIT5 3D Head Tank Reconstructions (|z| ≤ 3 cm slab) & Multi-Geometry Metrics\n*SURROGATE_TANK_MESH_APPROX (h=8.0 mm FVM-CEM, no interior skull); ★ = NoSkull LargeInc consensus anchor (not ruler ground truth)", fontsize=9.6, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.09, top=0.83)
    out = PLOT_DIR / "expB_kit5_headtank_recon_and_metrics.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_e0_fault_and_tinygn() -> pathlib.Path:
    f_rows = read_csv(RES_DIR / "expB_real_e0_fault_check.csv")
    q_rows = read_csv(RES_DIR / "expB_tinygn_quant_and_budget.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), dpi=150)

    strats = [
        ("clean_baseline_Tikh", "Clean\nTikh", "#2a9d8f"),
        ("unmasked_Tikh_e0fault", "Unmasked\nTikh (e0)", "#e63946"),
        ("Huber_IRLS_post_CM_Pperp_trap", "Huber post-\nCM P⊥", "#f4a261"),
        ("Huber_IRLS_raw_residual", "Huber raw\nresidual", "#457b9d"),
        ("dynamic_masked_e0_rebuilt", "Masked e0\nTikh (p=0)", "#1d3557"),
        ("masked_e0_NOSER_blindspot_trap", "Masked e0\nNOSER*", "#9b2226"),
    ]

    # Panel A: KIT4 adj_d1_208 e0 fault (+small & -large PE mm)
    ax = axes[0]
    k4a = [r for r in f_rows if r["tank"] == "KIT4_AgarCylinder" and r["pattern"] == "adj_d1_208"]
    x = np.arange(len(strats))
    w = 0.36
    vp = [float(next(r["pe_mm_pos"] for r in k4a if r["strategy"] == s)) for s, _, _ in strats]
    vn = [float(next(r["pe_mm_neg"] for r in k4a if r["strategy"] == s)) for s, _, _ in strats]
    b1 = ax.bar(x - w / 2, vp, width=w, color="#277da1", edgecolor="#222", lw=0.4, label="+Small (3.05)")
    b2 = ax.bar(x + w / 2, vn, width=w, color="#f94144", edgecolor="#222", lw=0.4, label="-Large (0.67)")
    for b in list(b1) + list(b2):
        hv = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, hv + 1.5, f"{hv:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in strats], fontsize=6.8)
    ax.set_ylabel("PE (mm) vs Shipped Anchor (↓)")
    ax.set_title("(A) KIT4 adj_d1_208 e0 Fault\n(surviving: 156/208 ch when masked)")
    ax.legend(fontsize=6.8, loc="upper right")
    ax.set_ylim(0, max(vp + vn) * 1.22)

    # Panel B: KIT5 Skull (n=6) e0 fault median PE (mm)
    ax = axes[1]
    k5f = [r for r in f_rows if r["tank"] == "KIT5_HeadPhantom"]
    v5 = [float(np.median([float(r["pe_mm_pos"]) for r in k5f if r["strategy"] == s])) for s, _, _ in strats]
    s5 = [float(np.mean([float(r["sec8_pos"]) for r in k5f if r["strategy"] == s])) for s, _, _ in strats]
    bars = ax.bar(x, v5, color=[c for _, _, c in strats], edgecolor="#222", lw=0.5, width=0.58)
    for b, hv, sc in zip(bars, v5, s5):
        ax.text(b.get_x() + b.get_width() / 2, hv + 1.0, f"{hv:.1f}mm\n(S8={sc:.2f})", ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in strats], fontsize=6.8)
    ax.set_ylabel("Median PE (mm) vs NoSkull Anchor (↓)")
    ax.set_title("(B) KIT5 Skull (n=6) e0 Fault\n(surviving: 1,705/2,048 ch when masked)")
    ax.set_ylim(0, max(v5) * 1.30)

    # Panel C: TinyGN_grid96_k12 fp32 -> int8_sim delta & ESTIMATED_INT8_BYTES
    ax = axes[2]
    q_sel = [
        next(r for r in q_rows if r["tank"] == "KIT4_AgarCylinder" and r["mesh_source"] == "SHIPPED_MESH_EXACT" and r["pattern"] == "adj_d1_208"),
        next(r for r in q_rows if r["tank"] == "KIT4_AgarCylinder" and r["mesh_source"] == "SHIPPED_MESH_EXACT" and r["pattern"] == "full_1264"),
        next(r for r in q_rows if r["tank"] == "KIT5_HeadPhantom"),
    ]
    qlbls = ["KIT4\nadj_d1_208", "KIT4\nfull_1264", "KIT5\nfull_2048"]
    qx = np.arange(len(q_sel))
    kb_vals = [float(r["est_int8_bytes"]) / 1024.0 for r in q_sel]
    dpe_vals = [abs(float(r["d_pe_mm_pos"])) for r in q_sel]
    cos_vals = [float(r["cos_ds_fp32_i8"]) for r in q_sel]
    bars = ax.bar(qx, kb_vals, color=["#2a9d8f", "#457b9d", "#e76f51"], edgecolor="#222", lw=0.5, width=0.52)
    for b, kb, dp, cs in zip(bars, kb_vals, dpe_vals, cos_vals):
        ax.text(b.get_x() + b.get_width() / 2, kb + 0.6, f"{kb:.1f} KiB\n|ΔPE|={dp:.2f}mm\ncos={cs:.4f}", ha="center", va="bottom", fontsize=6.4)
    ax.axhline(24.0, color="#e63946", ls="--", lw=1.0, label="24 KiB budget")
    ax.set_xticks(qx)
    ax.set_xticklabels(qlbls)
    ax.set_ylabel("ESTIMATED_INT8_BYTES (KiB)")
    ax.set_title("(C) TinyGN grid96 k=12 Footprint\n& SIMULATED_INT8_EVAL Parity")
    ax.set_ylim(0, max(kb_vals) * 1.38)
    ax.legend(fontsize=6.8, loc="upper left")

    fig.suptitle("Exp B — Real-Data e0 Fault Recovery (p=0.0 Safe vs *NOSER p=0.50 Blind-Spot Blow-up) & TinyGN int8_sim\n(e0 fault = SYNTHETIC_E0_FAULT_INJECTED_INTO_REAL_FRAME; bytes/eval = ESTIMATED_INT8_BYTES / SIMULATED_INT8_EVAL)", fontsize=9.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out = PLOT_DIR / "expB_real_e0_fault_and_tinygn_fp32_int8.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    outs = [plot_expA(), plot_kit4_recon(), plot_kit5_recon_and_metrics(), plot_e0_fault_and_tinygn()]
    total = sum(p.stat().st_size for p in outs)
    for p in outs:
        print(f"Saved {p.name}: {p.stat().st_size / 1024:.1f} KiB")
    print(f"Total PNG size: {total / 1024:.1f} KiB ({total / 1e6:.3f} MB SI)")


if __name__ == "__main__":
    main()
