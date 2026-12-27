"""Generate 2 crisp summary PNGs for Stage 3D-Solver-Diel-Verify (dpi=150, <1.5 MB total)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "eit_audit" / "stage3d_solver_diel_verify"
RESULTS_DIR = OUT_DIR / "results"
PLOTS_DIR = OUT_DIR / "plots"


def plot_exp1() -> Path:
    s = json.loads((RESULTS_DIR / "cem_robin_summary.json").read_text())
    rows = list(csv.DictReader((RESULTS_DIR / "cem_robin_vs_src_check.csv").open()))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=150)

    # Panel A: z_l sweep parity & Neumann asymptote
    ax = axes[0]
    zl = [r["z_l_ohm_m2"] for r in s["zl_sweep"]]
    u_err = [r["u_rel_err"] for r in s["zl_sweep"]]
    ratio = [r["diag_ratio_to_asymp"] for r in s["zl_sweep"]]
    l1 = ax.loglog(zl, u_err, "o-", color="#1f77b4", lw=1.8, ms=5, label="Robin vs src rel err")
    ax.set_xlabel("Contact impedance $z_l$ ($\\Omega\\cdot$m$^2$)")
    ax.set_ylabel("Relative voltage error", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.set_ylim(1e-16, 1e-10)
    ax.grid(True, which="both", alpha=0.25)
    ax2 = ax.twinx()
    l2 = ax2.loglog(zl, ratio, "s--", color="#d62728", lw=1.5, ms=4.5, label="$\\bar{U}_{ll} / (z_l(1-1/L)/|e_l|)$")
    ax2.axhline(1.0, color="#d62728", ls=":", lw=1.0, alpha=0.6)
    ax2.set_ylabel("Ratio to high-$z_l$ asymptote", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax.set_title("(a) $z_l$ Sweep: Parity & Asymptote")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=7.5)

    # Panel B: Complex 10/100 kHz parity vs Hermitian bug demo
    ax = axes[1]
    c_rows = [r for r in rows if r["test_group"] == "complex_4layer_head"]
    labels = [r["case"].replace("head_", "").replace("opp_unique_d8", "opp8") for r in c_rows]
    v_errs = [float(r["u_rel_err"]) for r in c_rows]
    im_errs = [float(r["imag_rel_err"]) for r in c_rows]
    labels += ["10k $C^H$ bug", "100k $C^H$ bug"]
    v_errs += [s["complex_4layer_head"]["10kHz"]["hermitian_bug_U_rel"], s["complex_4layer_head"]["100kHz"]["hermitian_bug_U_rel"]]
    im_errs += [s["complex_4layer_head"]["10kHz"]["hermitian_bug_imag_rel"], s["complex_4layer_head"]["100kHz"]["hermitian_bug_imag_rel"]]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, v_errs, width=w, color="#1f77b4", label="$|V|$ rel err")
    ax.bar(x + w / 2, im_errs, width=w, color="#ff7f0e", label="$\\mathrm{Im}(V)$ rel err")
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 1e1)
    ax.axhline(1e-11, color="green", ls="--", lw=1.0, alpha=0.7, label="1e-11 pass gate")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=7.5)
    ax.set_ylabel("Relative error (log scale)")
    ax.set_title("(b) Complex 4-Layer Head vs $C^H$ Bug")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left")

    # Panel C: Mesh-refinement convergence
    ax = axes[2]
    lvls = s["mesh_refinement"]["levels"]
    hs = [lv["h_char_m"] * 1e3 for lv in lvls]
    er_rich = [lv["err_vs_richardson_rel"] for lv in lvls]
    er_fine = [lv["err_vs_fine_rel"] for lv in lvls[:2]]
    ax.loglog(hs, er_rich, "o-", color="#2ca02c", lw=1.8, ms=6, label="vs Richardson ext.")
    ax.loglog(hs[:2], er_fine, "s--", color="#9467bd", lw=1.5, ms=5, label="vs fine mesh ($N=4577$)")
    # Reference O(h^1) slope line anchored at medium
    h_ref = np.array([hs[2], hs[0]])
    y_ref = er_rich[1] * (h_ref / hs[1]) ** 1.0
    ax.loglog(h_ref, y_ref, ":", color="black", lw=1.2, label=f"$O(h^1)$ (obs $p={s['mesh_refinement']['obs_convergence_order_p']:.3f}$)")
    offsets = {"coarse": (-18, -22), "medium": (-28, 8), "fine": (24, -14)}
    for lv, h_mm, er in zip(lvls, hs, er_rich):
        ax.annotate(f"{lv['level']}\n$N={lv['n_nodes']}$", (h_mm, er), textcoords="offset points", xytext=offsets[lv["level"]], ha="center", fontsize=7)
    ax.set_xlabel("Characteristic element size $h$ (mm)")
    ax.set_ylabel("Relative error $\\|U - U_{ref}\\| / \\|U_{ref}\\|$")
    ax.set_title("(c) 2D CEM Disk Mesh Refinement")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower right")

    fig.suptitle("Stage 3D — CEM Saddle-Point (src/cem_2d.py) vs Robin-BC CEM (Zenodo 23239050)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = PLOTS_DIR / "exp1_cem_robin_vs_src_and_zl.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_exp2() -> Path:
    rows = list(csv.DictReader((RESULTS_DIR / "dielectric_gabriel_vs_itis_v5.csv").open()))
    s = json.loads((RESULTS_DIR / "itis_v5_summary.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=150)

    # Panel A: Exact-match tissues max |Δ%| (tiny rounding diffs!)
    ax = axes[0]
    exact_keys = [
        ("scalp", "Muscle", "scalp (muscle proxy)"),
        ("compact_skull", "Bone (Cortical)", "compact_skull"),
        ("csf", "Cerebrospinal Fluid", "csf"),
        ("white_matter", "Brain (White Matter)", "white_matter"),
        ("gray_matter", "Brain (Grey Matter)", "gray_matter"),
        ("blood", "Blood", "blood"),
        ("muscle", "Muscle", "muscle"),
        ("fat", "Fat (Average Infiltrated)", "fat (infiltrated)"),
        ("bone_cancellous_extra", "Bone (Cancellous)", "cancellous*"),
        ("skin_dry_extra", "Skin", "skin_dry*"),
        ("fat_not_infiltrated_extra", "Fat (Not Infiltrated)", "fat_not_inf*"),
    ]
    names = [lbl for _, _, lbl in exact_keys]
    ds_10 = []
    de_10 = []
    ds_100 = []
    de_100 = []
    for ck, itn, _ in exact_keys:
        r10 = next(r for r in rows if r["cfg_key"] == ck and r["itis_name"] == itn and int(r["freq_hz"]) == 10000)
        r100 = next(r for r in rows if r["cfg_key"] == ck and r["itis_name"] == itn and int(r["freq_hz"]) == 100000)
        ds_10.append(abs(float(r10["delta_sigma_pct"])))
        de_10.append(abs(float(r10["delta_eps_r_pct"])))
        ds_100.append(abs(float(r100["delta_sigma_pct"])))
        de_100.append(abs(float(r100["delta_eps_r_pct"])))

    y = np.arange(len(names))
    h = 0.20
    ax.barh(y - 1.5 * h, ds_10, height=h, color="#1f77b4", label="|Δσ%| 10 kHz")
    ax.barh(y - 0.5 * h, ds_100, height=h, color="#6baed6", label="|Δσ%| 100 kHz")
    ax.barh(y + 0.5 * h, de_10, height=h, color="#d62728", label="|Δε_r%| 10 kHz")
    ax.barh(y + 1.5 * h, de_100, height=h, color="#fc9272", label="|Δε_r%| 100 kHz")
    ax.axvline(0.01, color="green", ls="--", lw=1.0, alpha=0.7, label="0.01% rounding band")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("Absolute relative difference |IT'IS − config| (%)")
    ax.set_xlim(0, 0.012)
    ax.set_title("(a) Direct-Matched Tissues (max 0.0036%)")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(fontsize=7.2, loc="lower right")

    # Panel B: Naming / variant gaps & PDF single-range vs IT'IS V5.0 (σ @ 100 kHz)
    ax = axes[1]
    variant_items = [
        ("scalp: Muscle proxy", 0.361849, 0.361848),
        ("scalp: IT'IS 'Scalp' (Dry)", 0.361849, 0.000451),
        ("scalp: Fat (Infiltrated)", 0.361849, 0.043402),
        ("fat: Fat (Infiltrated)", 0.043402, 0.043402),
        ("fat: Fat (Not Infiltrated)", 0.043402, 0.024414),
        ("fat: Breast Fat", 0.043402, 0.025049),
        ("skull: PDF nom vs Cortical", 0.010, 0.020791),
        ("csf: PDF 1.79 vs IT'IS 2.0", 1.79, 2.000000),
        ("WM: PDF nom vs IT'IS 100k", 0.107, 0.081846),
    ]
    v_labels = [x[0] for x in variant_items]
    v_pct = [100.0 * (x[2] - x[1]) / x[1] for x in variant_items]
    yv = np.arange(len(v_labels))
    colors = ["#2ca02c" if abs(p) <= 1 else ("#ff7f0e" if abs(p) <= 50 else "#d62728") for p in v_pct]
    ax.barh(yv, v_pct, color=colors, height=0.62, alpha=0.88)
    ax.axvline(0.0, color="black", lw=0.9)
    ax.axvline(-5.0, color="gray", ls=":", lw=0.9)
    ax.axvline(5.0, color="gray", ls=":", lw=0.9)
    ax.axvline(-1.0, color="green", ls="--", lw=0.8, alpha=0.5)
    ax.axvline(1.0, color="green", ls="--", lw=0.8, alpha=0.5)
    for i, p in enumerate(v_pct):
        ha = "left" if p >= 0 else "right"
        dx = 2.0 if p >= 0 else -2.0
        ax.text(p + dx, i, f"{p:+.1f}%", va="center", ha=ha, fontsize=7.5)
    ax.set_yticks(yv)
    ax.set_yticklabels(v_labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(-130, 145)
    ax.set_xlabel("Relative σ difference @ 100 kHz: (IT'IS − ref) / ref (%)")
    ax.set_title("(b) Naming Variants & PDF Single-Range vs IT'IS V5.0")
    ax.grid(True, axis="x", alpha=0.25)

    fig.suptitle(
        "Stage 3D — configs/dielectric_params.json (schema 1.1) vs IT'IS V5.0 (Zenodo 21376087)\n"
        f"Exact matches <= {s['max_exact_match_delta_sigma_pct']:.4f}% (σ), {s['max_exact_match_delta_eps_r_pct']:.4f}% (ε_r); "
        "3 pathology slots ABSENT from IT'IS V5.0",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS_DIR / "exp2_gabriel_vs_itis_v5_sigma_er.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    p1 = plot_exp1()
    p2 = plot_exp2()
    for p in (p1, p2):
        print(f"Saved {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} B)")
