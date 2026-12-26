#!/usr/bin/env python3
"""Step 5: Generate 4 crisp diagnostic PNGs (dpi=150, < 2 MB total) for Stage 1C-C."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_DIR = Path("/content/EIT-Project")
sys.path.insert(0, str(REPO_DIR))
from src import sim_pyeit

OUT_DIR = REPO_DIR / "eit_audit" / "stage1c_ext" / "stage1c_c"
PLOTS_DIR = OUT_DIR / "plots"
CACHE_DIR = REPO_DIR / "eit_audit" / "stage1c_ext" / "downloads" / "14833292" / "cache"


def plot_kit5_head_attenuation():
    det = json.loads((OUT_DIR / "kit4_kit5_detail.json").read_text(encoding="utf-8"))
    ins = json.loads((OUT_DIR / "kit4_kit5_inspect.json").read_text(encoding="utf-8"))
    pairs = ins["kit5"]["pairs_full"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)

    # Panel A: Full-channel relative boundary shift NoSkull vs Skull (1.175x contrast)
    cats, ns_vals, sk_vals = [], [], []
    for pos in ["Middle", "Back", "Front"]:
        for inc in ["SmallInc", "LargeInc"]:
            d = pairs[pos]["inclusions"][inc]
            cats.append(f"{pos}\n{inc.replace('Inc','')}")
            ns_vals.append(d["rel_shift_NoSkull_pct"])
            sk_vals.append(d["rel_shift_Skull_pct"])
    x = np.arange(len(cats))
    w = 0.36
    axes[0].bar(x - w/2, ns_vals, w, label="NoSkull (4.00→4.70 mS/cm)", color="#2b6cb0")
    axes[0].bar(x + w/2, sk_vals, w, label="With Resistive Skull", color="#c53030")
    for i, (nv, sv) in enumerate(zip(ns_vals, sk_vals)):
        axes[0].text(i - w/2, nv + 0.08, f"{nv:.2f}%", ha="center", va="bottom", fontsize=7.5)
        axes[0].text(i + w/2, sv + 0.08, f"{sv:.2f}%", ha="center", va="bottom", fontsize=7.5)
    axes[0].axhline(0.10, color="#718096", ls=":", lw=1.1, label="KIT5 dup noise (~0.04–0.31%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats, fontsize=8.5)
    axes[0].set_ylabel("||V_Inc − V_NoInc||₂ / ||V_NoInc||₂ (%)")
    axes[0].set_title("A. KIT5 3D Head Boundary Shift (1.175× Contrast)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Signal attenuation ratio (rel_NS / rel_SK) by pattern vs Stage 2A proxy voltage-boost refs
    pats = [("rows_32_48", "skip-1\n(dist 2)"), ("rows_48_64", "skip-3\n(dist 4)"),
            ("rows_0_16", "skip-5\n(dist 6)"), ("rows_16_32", "non-unif\n(wide)")]
    xp = np.arange(len(pats))
    for pos, col, mk in [("Middle", "#38a169", "o"), ("Back", "#d69e2e", "s"), ("Front", "#c53030", "^")]:
        ys_s = [det["kit5_per_block"][pos][pk]["Small"]["rel_ratio"] for pk, _ in pats]
        ys_l = [det["kit5_per_block"][pos][pk]["Large"]["rel_ratio"] for pk, _ in pats]
        axes[1].plot(xp, ys_s, marker=mk, color=col, lw=1.8, label=f"{pos} Small (rel)")
        axes[1].plot(xp, ys_l, marker=mk, color=col, lw=1.2, ls="--", alpha=0.75, label=f"{pos} Large (rel)")
    axes[1].axhline(7.29, color="#4a5568", ls="-.", lw=1.1, label="Stage 2A 2D V_ref boost n=8 (7.29×)")
    axes[1].axhline(5.82, color="#718096", ls=":", lw=1.1, label="Stage 2A 2D V_ref boost n=10 (5.82×)")
    axes[1].axhline(1.34, color="#805ad5", ls="--", lw=1.1, label="KIT5 V_NoInc boost (1.33–1.35×)")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels([pl for _, pl in pats], fontsize=8.5)
    axes[1].set_ylabel("Ratio (NoSkull / Skull)")
    axes[1].set_title("B. Real 3D Skull Attenuation by Pattern vs 2D Refs")
    axes[1].legend(fontsize=6.8, ncol=2, loc="upper right")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("Zenodo 24120439 KIT5 HeadPhantom (32-el 3D) vs Stage 2A 2D Circular Proxy", fontsize=11, y=1.01)
    fig.tight_layout()
    out = PLOTS_DIR / "kit5_head_attenuation_vs_contrast.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_nolte_signal_vs_noise():
    vn = np.load(CACHE_DIR / "v0_noise_cache.npz")
    pla = np.load(CACHE_DIR / "pla_cache.npz")
    pot = np.load(CACHE_DIR / "potato_cache.npz")

    v0 = vn["v0"].astype(np.float64)
    Vn = vn["V_noise"].astype(np.complex128)
    mn_c = Vn.mean(0)
    mn_abs = np.abs(Vn).mean(0)

    pV = pla["V"].real.astype(np.float64)
    tV1 = pot["V1"].astype(np.complex128)
    tV5 = pot["V500"].astype(np.complex128)

    a_c = np.sum(tV5 * np.conj(tV1), axis=1, keepdims=True) / np.maximum(np.sum(np.abs(tV1)**2, axis=1, keepdims=True), 1e-30)

    data = [
        ("Noise |V|\nvs v0", np.linalg.norm(np.abs(Vn) - v0, axis=1) / np.linalg.norm(v0) * 100, "#718096"),
        ("Noise cplx\nvs mean(N)", np.linalg.norm(Vn - mn_c, axis=1) / np.linalg.norm(mn_c) * 100, "#4a5568"),
        ("PLA 1kHz |V|\nvs v0", np.linalg.norm(pV - v0, axis=1) / np.linalg.norm(v0) * 100, "#2b6cb0"),
        ("PLA 1kHz |V|\nvs mean|N|", np.linalg.norm(pV - mn_abs, axis=1) / np.linalg.norm(mn_abs) * 100, "#3182ce"),
        ("Potato 1kHz\ncplx vs mean(N)", np.linalg.norm(tV1 - mn_c, axis=1) / np.linalg.norm(mn_c) * 100, "#38a169"),
        ("Potato fdEIT\n|V500|−|V1|", np.linalg.norm(np.abs(tV5) - np.abs(tV1), axis=1) / np.linalg.norm(np.abs(tV1), axis=1) * 100, "#d69e2e"),
        ("Potato fdEIT\nα_cplx resid", np.linalg.norm(tV5 - a_c * tV1, axis=1) / np.linalg.norm(tV5, axis=1) * 100, "#dd6b20"),
        ("Potato fdEIT\nraw V500−V1", np.linalg.norm(tV5 - tV1, axis=1) / np.linalg.norm(tV1, axis=1) * 100, "#c53030"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=150)
    vals = [d[1] for d in data]
    bp = ax.boxplot(vals, patch_artist=True, showfliers=False, widths=0.58)
    for patch, (_, _, col) in zip(bp["boxes"], data):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.4)

    ax.set_yscale("log")
    # Overlay liuxx012 & 25520786 human CV reference bands
    refs = [
        (0.048, "#00b5d8", ":", "25520786 brachial 100kHz (0.048%)"),
        (0.91, "#319795", "--", "liuxx012 leg motion (0.91%)"),
        (2.90, "#b83280", "--", "liuxx012 arm motion (2.90%)"),
        (3.18, "#805ad5", "-.", "25520786 carotid 100kHz (3.18%)"),
    ]
    for yv, col, ls, lab in refs:
        ax.axhline(yv, color=col, ls=ls, lw=1.2, label=lab)

    ax.set_xticks(np.arange(1, len(data) + 1))
    ax.set_xticklabels([d[0] for d in data], fontsize=8)
    ax.set_ylabel("Relative Shift ||ΔV||₂ / ||V_ref||₂ (%) [log scale]")
    ax.set_title("Nolte 14833292 Signal Shift Distributions (tdEIT vs fdEIT) & Human Noise References")
    ax.legend(fontsize=7.3, loc="upper left", ncol=2)
    ax.grid(axis="y", which="both", alpha=0.25)
    fig.tight_layout()
    out = PLOTS_DIR / "nolte_signal_vs_noise_td_vs_fd.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_nolte_channel_alignment():
    vn = np.load(CACHE_DIR / "v0_noise_cache.npz")
    audit = json.loads((OUT_DIR / "nolte_audit_and_stats.json").read_text(encoding="utf-8"))
    v0 = vn["v0"].astype(np.float64)
    mn_abs = np.abs(vn["V_noise"].astype(np.complex128)).mean(0)

    mesh = sim_pyeit.build_mesh(n_el=16, n_layer=8, perm_init=1.0, n_fan=8)
    proto = sim_pyeit.build_protocol(n_el=16, dist_exc=1, step_meas=1, parser_meas="std")
    from pyeit.eit.fem import EITForward
    v_py = np.asarray(sim_pyeit.solve_frame(EITForward(mesh, proto), np.ones(mesh.n_elems)), dtype=np.float64)

    v0_n = v0 / np.linalg.norm(v0)
    mn_n = mn_abs / np.linalg.norm(mn_abs)
    py_n = v_py / np.linalg.norm(v_py)

    r_un = audit["alignment"]["v0_vs_pyeit"]["unshifted_pearson_r"]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.2), dpi=150)

    ch = np.arange(208)
    axes[0].plot(ch, v0_n, lw=1.2, label="Nolte v0 (|V|)", color="#2b6cb0")
    axes[0].plot(ch, mn_n, lw=1.0, ls="--", label="Nolte mean(|noise|)", color="#38a169")
    axes[0].plot(ch, py_n, lw=1.1, ls=":", label="pyEIT 1.2.4 adj-208 (n_layer=8)", color="#c53030")
    axes[0].set_title(f"A. Full 208-Channel Adjacent Profile (Pearson r = {r_un:.5f}, shift=0, no flip)")
    axes[0].set_ylabel("L2-Normalized |V|")
    axes[0].set_xlim(0, 207)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(alpha=0.3)

    # Panel B: Zoom on first 3 excitation blocks (39 channels)
    axes[1].plot(ch[:39], v0_n[:39], "o-", ms=3.5, lw=1.2, label="Nolte v0 (|V|)", color="#2b6cb0")
    axes[1].plot(ch[:39], py_n[:39], "s--", ms=3.0, lw=1.1, label="pyEIT adj-208", color="#c53030")
    for b in (13, 26):
        axes[1].axvline(b - 0.5, color="#718096", ls="--", lw=0.8)
    axes[1].set_title("B. Zoom: First 3 Excitation Blocks (Classic 13-Ch U-Shape Match)")
    axes[1].set_xlabel("Channel Index (row-major 16 exc × 13 meas)")
    axes[1].set_ylabel("L2-Normalized |V|")
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out = PLOTS_DIR / "nolte_channel_profile_alignment.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_nolte_localization_cdf():
    errs = np.load(OUT_DIR / "nolte_oof_ang_errors.npz")
    bench = json.loads((OUT_DIR / "nolte_benchmarks.json").read_text(encoding="utf-8"))
    pos_res = bench["indomain_grouped_localization"]["position_grouped_5fold"]

    curves = [
        ("pla_td_mag_v0_208d", "PLA tdEIT 1kHz (|V|−v0, 208d)", "#2b6cb0", "-"),
        ("pot_td_complex_416d", "Potato tdEIT 1kHz (cplx 416d)", "#38a169", "-"),
        ("pot_fd_raw_complex_416d", "Potato fdEIT raw (500−1k, 416d)", "#c53030", "--"),
        ("pot_fd_alpha_cplx_complex_416d", "Potato fdEIT α_cplx (416d)", "#dd6b20", "-."),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
    for k, label, col, ls in curves:
        if k not in errs:
            continue
        e = np.sort(errs[k])
        y = np.linspace(0, 1, len(e))
        med = pos_res[k]["ang_err_median_deg"]
        p90 = pos_res[k]["ang_err_p90_deg"]
        ax.plot(e, y, lw=2.0, ls=ls, color=col, label=f"{label} — med {med:.1f}°, p90 {p90:.1f}°")
    ax.axvline(22.5, color="#718096", ls=":", lw=1.0, label="Half sector-8 width (22.5°)")
    ax.axvline(45.0, color="#4a5568", ls=":", lw=1.0, label="Half quadrant-4 width (45°)")
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Out-of-Fold Angular Error (deg) — 5-Fold Position-Grouped CV")
    ax.set_ylabel("Cumulative Fraction of Frames")
    ax.set_title("Nolte 14833292 Localization Error CDF: Ridge(cos θ, sin θ) on Shared 1,247 Positions")
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = PLOTS_DIR / "nolte_localization_cdf_td_vs_fd.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    outs = [
        plot_kit5_head_attenuation(),
        plot_nolte_signal_vs_noise(),
        plot_nolte_channel_alignment(),
        plot_nolte_localization_cdf(),
    ]
    total = 0
    for p in outs:
        sz = p.stat().st_size
        total += sz
        print(f"Saved {p.name}: {sz/1e3:.1f} KB")
    print(f"Total plots size: {total/1e6:.3f} MB SI")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
