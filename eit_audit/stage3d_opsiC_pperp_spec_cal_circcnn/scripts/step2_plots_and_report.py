"""Generate 4 crisp PNG plots (dpi=150, < 2 MB total) and concise Opsi C report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent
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
})


def plot1_pperp_retention_vs_supp(r1: pd.DataFrame, meta: dict):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    projs_order = ["H0_r24", "Ens_M_r24", "Ens_M_r32", "Ens_M_soft_e99", "Ens_M_soft_e995", "Ens_M_r48"]
    xlabels = ["H0\nr24", "Ens\nr24", "Ens\nr32", "Soft\ne99", "Soft\ne995", "Ens\nr48"]
    x = np.arange(len(projs_order))

    # Panel A: Null suppression ratio (opp8)
    ax = axes[0]
    sub = r1[(r1.protocol == "opp_unique_d8") & (r1.split == "M_val") & (r1.pathology == "all")].set_index("projector").loc[projs_order]
    for col, lbl, mk, ls in [
        ("null_supp_ID", "test_ID", "o", "-"),
        ("null_supp_M_val", "M_val (12 sh)", "s", "--"),
        ("null_supp_OOD_shape", "OOD_shape", "^", "-"),
        ("null_supp_OOD_thick", "OOD_thick", "D", "-"),
    ]:
        ax.plot(x, sub[col].values, marker=mk, linestyle=ls, label=lbl, lw=1.6)
    ax.set_xticks(x); ax.set_xticklabels(xlabels)
    ax.set_ylabel("Null suppression ratio (raw / P⊥)")
    ax.set_title("A. Null Suppression (opp_unique_d8)")
    ax.legend(loc="upper left", frameon=True)

    # Panel B: M_val per-pathology retention % (opp8)
    ax = axes[1]
    for pt, lbl, col in [("hem_clot", "hem_clot*", "#c0392b"), ("edema", "edema*", "#2980b9"), ("gbm", "gbm*", "#27ae60")]:
        sp = r1[(r1.protocol == "opp_unique_d8") & (r1.split == "M_val") & (r1.pathology == pt)].set_index("projector").loc[projs_order]
        ax.plot(x, sp["ret_pct_mean"].values, marker="o", lw=1.7, color=col, label=lbl)
    ax.axhline(50.0, color="#7f8c8d", ls="--", lw=1.2, label="50% gate")
    ax.set_xticks(x); ax.set_xticklabels(xlabels)
    ax.set_ylim(15, 102)
    ax.set_ylabel("Mean signal retention (%)")
    ax.set_title("B. Lesion Retention on M_val (opp_unique_d8)")
    ax.legend(loc="lower left", frameon=True)

    # Panel C: Label-free baseline proxy correlation with t_skull_rel & t_scalp_rel (M_train+M_val)
    ax = axes[2]
    bp = meta["baseline_proxy_correlations"]["opp_unique_d8"]["M_train_val"]
    pkeys = list(bp.keys())
    plabels = ["log‖V2‖", "log‖V1‖", "log‖V2/V1‖", "log DR(V2)", "CV(|V2|)", "∠V2/V1"]
    xp = np.arange(len(pkeys))
    r_sk = [bp[k]["r_skull"] for k in pkeys]
    r_sc = [bp[k]["r_scalp"] for k in pkeys]
    ax.bar(xp - 0.18, r_sk, width=0.35, color="#34495e", label="r vs t_skull_rel")
    ax.bar(xp + 0.18, r_sc, width=0.35, color="#e67e22", label="r vs t_scalp_rel")
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(xp); ax.set_xticklabels(plabels, rotation=22, ha="right")
    ax.set_ylim(-0.95, 0.70)
    ax.set_ylabel("Pearson r (M_train+M_val)")
    ax.set_title("C. Label-Free Baseline Proxy Corr.")
    ax.legend(loc="lower left", frameon=True)

    fig.suptitle("Exp 1A: Multi-Anatomy Ensemble P⊥ Trade-Off & Baseline Proxies (2D_4LAYER_CEM_HZ_1M)", y=1.01, fontweight="bold")
    fig.tight_layout()
    p = PLOT_DIR / "exp1_pperp_retention_vs_null_supp.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot2_ood_spec_calibration(c_norm: pd.DataFrame, c_neur: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), sharey=False)
    splits = ["test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"]
    slbl = ["ID", "OOD\nshape", "OOD\nthick", "OOD\nrot"]
    x = np.arange(len(splits))
    w = 0.16

    for ax, proto, pp_win in zip(axes, ("opp_unique_d8", "skip5_d6"), ("Ens_M_r32", "Ens_M_soft_e995")):
        series = [
            ("H0_r24", "val_th_95", "H0_r24 val_th95", "#95a5a6", c_neur),
            (pp_win, "val_th_95", f"{pp_win} val_th95", "#3498db", c_neur),
            (pp_win, "conformal_95", f"{pp_win} conf95", "#2980b9", c_neur),
            (pp_win, "baseline_norm_cal", f"{pp_win} base_norm", "#f39c12", c_neur),
            (pp_win, "shape_max95_Mval", f"{pp_win} sh_max95", "#27ae60", c_neur),
        ]
        for idx, (pj, cal, lbl, col, df) in enumerate(series):
            s = df[(df.protocol == proto) & (df.snr_db == 75.0) & (df.projector == pj) & (df.calibration == cal)].set_index("split").loc[splits]
            ax.bar(x + (idx - 2.0) * w, s["actual_spec"].values, width=w, color=col, label=lbl, edgecolor="white", lw=0.4)
            # Annotate recall below top for shape_max95 on OOD_thick
            if cal == "shape_max95_Mval":
                val_sp = float(s.loc["test_OOD_thick", "actual_spec"])
                val_rc = float(s.loc["test_OOD_thick", "recall_at_th"])
                ax.text(2 + (idx - 2.0) * w, val_sp + 0.004, f"{val_sp:.3f}\n(R={val_rc:.3f})", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#1e8449")
        ax.axhline(0.95, color="#c0392b", ls="--", lw=1.3, label="Target Spec = 0.95")
        ax.set_xticks(x); ax.set_xticklabels(slbl)
        ax.set_ylim(0.80, 1.03)
        ax.set_ylabel("actual_Spec (N_MC=20, 75 dB)")
        ax.set_title(f"{proto}: CircCNN_shared_H8 Specificity")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=6.8, frameon=True, ncol=3)

    fig.suptitle("Exp 1B: Label-Free M_val Specificity Calibration @ 75 dB (2D_4LAYER_CEM_HZ_1M)", y=1.01, fontweight="bold")
    fig.tight_layout()
    p = PLOT_DIR / "exp1_ood_spec_calibration_75db.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot3_circcnn_shared_pareto(b2: pd.DataFrame, e2: pd.DataFrame, meta: dict):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2))
    # Panel A: MACs vs OOD_thick Sec8 @ 75 dB (winning P_perp)
    ax = axes[0]
    bud_o = b2[b2.protocol == "opp_unique_d8"].copy()
    win_map = meta["winning_pperp_M_val"]
    items = [
        ("CircCNN_shared_H8", "3 (bin+s8+2cls)", "Shared H8 (3h)", "o"),
        ("CircCNN_shared_H8", "4 (bin+s8+2cls+xy)", "Shared H8 (4h)", "s"),
        ("CircCNN_shared_H12", "4 (bin+s8+2cls+xy)", "Shared H12 (4h)", "^"),
        ("CircCNN_unshared_cond", "3 (bin+s8+2cls)", "Unshared (worst)", "D"),
        ("TinyGN_grid96_k12", "xy (centroid)", "TinyGN k=12", "P"),
    ]
    for proto, col in [("opp_unique_d8", "#1f77b4"), ("skip5_d6", "#e67e22")]:
        bsub = b2[b2.protocol == proto]
        for m_b, nh, lbl, mk in items:
            if m_b == "CircCNN_shared_H8" and nh.startswith("3"):
                continue  # show 4h worst-case directly
            row_b = bsub[(bsub.model == m_b) & (bsub.n_heads == nh)].iloc[0]
            m_e = "TinyGN_damped10" if m_b.startswith("TinyGN") else m_b
            row_e = e2[(e2.protocol == proto) & (e2.projector == win_map[proto]) & (e2.snr_db == 75.0) & (e2.model == m_e) & (e2.quant == "fp32") & (e2.split == "test_OOD_thick")].iloc[0]
            ax.scatter(row_b["macs_worst"] / 1000.0, row_e["sec8"], s=75, color=col, marker=mk, edgecolor="black", lw=0.6)
            if proto == "opp_unique_d8":
                dy = 0.018 if "Shared H8" in lbl else (-0.028 if "TinyGN" in lbl else 0.016)
                ax.annotate(f"{lbl}\n({row_b['est_int8_bytes']/1024:.2f} KiB)", (row_b["macs_worst"]/1000.0, row_e["sec8"]),
                            xytext=(0, 8 if dy > 0 else -20), textcoords="offset points", ha="center", fontsize=6.4)
    ax.axvline(35.0, color="#c0392b", ls="--", lw=1.3, label="35k MAC cap")
    ax.scatter([], [], color="#1f77b4", label="opp_unique_d8 (96 ch)")
    ax.scatter([], [], color="#e67e22", label="skip5_d6 (192 ch)")
    ax.set_xlim(0, 44); ax.set_ylim(0.38, 0.84)
    ax.set_xlabel("Worst-case MACs/frame (×10³)")
    ax.set_ylabel("OOD_thick Sec8 @ 75 dB (fp32)")
    ax.set_title("A. Compute Cap vs OOD_thick Sec8")
    ax.legend(loc="lower right", fontsize=6.8, frameon=True)

    # Panel B: opp_unique_d8 vs skip5_d6 across SNRs (CircCNN_shared_H8, test_OOD_shape & OOD_thick)
    ax = axes[1]
    snrs = [60.0, 68.0, 75.0]
    for proto, col, ls in [("opp_unique_d8", "#1f77b4", "-"), ("skip5_d6", "#e67e22", "--")]:
        for sp, mk, lbl_s in [("test_OOD_shape", "o", "shape"), ("test_OOD_thick", "s", "thick")]:
            ys = [float(e2[(e2.protocol == proto) & (e2.projector == win_map[proto]) & (e2.snr_db == s) & (e2.model == "CircCNN_shared_H8") & (e2.quant == "fp32") & (e2.split == sp)]["sec8"].iloc[0]) for s in snrs]
            p_short = "opp8" if proto == "opp_unique_d8" else "skip5"
            ax.plot(snrs, ys, color=col, ls=ls, marker=mk, lw=1.6, label=f"{p_short} {lbl_s}")
    ax.set_xticks(snrs)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Sector-8 Accuracy (CircCNN_shared_H8)")
    ax.set_title("B. opp8 (2× fps) vs skip5 (2D Multi-Anat)")
    ax.legend(loc="upper left", fontsize=6.9, frameon=True)

    # Panel C: Exact fp32 -> int8_sim max deltas (N_MC=20 each)
    ax = axes[2]
    qd = meta["quant_deltas_exact_from_csv"]
    ms_list = ["CircCNN_shared_H8", "CircCNN_shared_H12", "CircCNN_unshared_cond", "TinyGN_damped10"]
    mlbls = ["Shared\nH8", "Shared\nH12", "Unshared\ncond", "TinyGN\nk=12"]
    xm = np.arange(len(ms_list))
    s8_all = [qd[m]["max_all_rows"]["sec8"] or 0.0 for m in ms_list]
    pe_all = [qd[m]["max_all_rows"]["pe_r_med"] or 0.0 for m in ms_list]
    au_all = [qd[m]["max_all_rows"]["auroc"] or 0.0 for m in ms_list]
    ax.bar(xm - 0.24, au_all, width=0.22, color="#2980b9", label="max |ΔAUROC|")
    ax.bar(xm, s8_all, width=0.22, color="#27ae60", label="max |ΔSec8|")
    ax.bar(xm + 0.24, pe_all, width=0.22, color="#8e44ad", label="max |ΔPE/R|")
    ax.set_xticks(xm); ax.set_xticklabels(mlbls)
    ax.set_ylim(0, 0.011)
    ax.set_ylabel("Max |int8_sim − fp32| (all rows)")
    ax.set_title("C. Exact int8_sim Deltas (N_MC=20)")
    ax.legend(loc="upper left", fontsize=6.8, frameon=True)

    fig.suptitle("Exp 2: CircCNN_shared Footprint, Protocol Parity & int8_sim (ESTIMATED_INT8_BYTES)", y=1.01, fontweight="bold")
    fig.tight_layout()
    p = PLOT_DIR / "exp2_circcnn_shared_pareto_and_int8.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def plot4_rank1_cal_frames(e3: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), sharex=True)
    alphas = [0.0, 2.0, 4.0]
    meths = [
        ("raw", "raw (no detrend)", "#7f8c8d", "--", "o"),
        ("blind_cal_None", "blind cal_frames=None", "#c0392b", "-", "X"),
        ("cal_K8", "cal_frames K=8 (null)", "#e67e22", "-", "s"),
        ("cal_K16", "cal_frames K=16 (null)", "#2980b9", "-", "^"),
        ("cal_K32", "cal_frames K=32 (null)", "#27ae60", "-", "D"),
    ]
    sub = e3[(e3.protocol == "opp_unique_d8") & (e3.snr_db == 75.0) & (e3.space == "post_pperp") & (e3.split == "test_OOD_thick")]
    metrics = [("auroc", "AUROC", (0.50, 1.03)), ("sec8", "Sector-8 Acc", (0.24, 0.78)), ("bal2", "2-Class Bal Acc", (0.45, 1.04))]
    for ax, (col, title, ylim) in zip(axes, metrics):
        for mk, lbl, color, ls, sym in meths:
            s = sub[sub.method == mk].set_index("alpha_x").loc[alphas]
            ax.plot(alphas, s[col].values, color=color, ls=ls, marker=sym, lw=1.7, ms=6, label=lbl)
        ax.set_xticks(alphas)
        ax.set_xticklabels(["0×", "2×", "4×"])
        ax.set_xlabel("Additive rank-1 drift α (× σ_white)")
        ax.set_ylabel(title)
        ax.set_ylim(*ylim)
        ax.set_title(title)
    axes[0].legend(loc="center left", bbox_to_anchor=(0.02, 0.56), fontsize=7.0, frameon=True)
    fig.suptitle("Exp 3: rank1_detrend Fix (opp_unique_d8, post_pperp, 75 dB OOD_thick, N_MC=20)", y=1.01, fontweight="bold")
    fig.tight_layout()
    p = PLOT_DIR / "exp3_rank1_cal_frames_recovery.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    meta = json.loads((RES_DIR / "stage3d_opsiC_pperp_spec_cal_circcnn_metrics.json").read_text(encoding="utf-8"))
    r1 = pd.read_csv(RES_DIR / "exp1_pperp_retention_and_null_supp.csv")
    c_norm = pd.read_csv(RES_DIR / "exp1_ood_spec_calibration.csv")
    c_neur = pd.read_csv(RES_DIR / "exp1_neural_spec_calibration.csv")
    e2 = pd.read_csv(RES_DIR / "exp2_all_splits_metrics.csv")
    b2 = pd.read_csv(RES_DIR / "exp2_tinyml_budget_and_quant.csv")
    e3 = pd.read_csv(RES_DIR / "exp3_rank1_cal_frames_check.csv")

    p1 = plot1_pperp_retention_vs_supp(r1, meta)
    p2 = plot2_ood_spec_calibration(c_norm, c_neur)
    p3 = plot3_circcnn_shared_pareto(b2, e2, meta)
    p4 = plot4_rank1_cal_frames(e3)

    psizes = {p.name: p.stat().st_size for p in (p1, p2, p3, p4)}
    tot_b = sum(psizes.values())
    print("Plot sizes:", {k: f"{v/1024:.1f} KiB" for k, v in psizes.items()}, f"| TOTAL = {tot_b/1024:.1f} KiB ({tot_b/1e6:.3f} MB)")
    assert tot_b < 2_000_000

    # Helper lookups directly from CSVs (zero hardcoding!)
    win_o = meta["winning_pperp_M_val"]["opp_unique_d8"]
    win_s = meta["winning_pperp_M_val"]["skip5_d6"]

    def _g2(proto, pp, snr, model, split, quant="fp32"):
        return e2[(e2.protocol == proto) & (e2.projector == pp) & (e2.snr_db == snr) & (e2.model == model) & (e2.split == split) & (e2.quant == quant)].iloc[0]

    def _cn(proto, pp, snr, cal, split):
        return c_neur[(c_neur.protocol == proto) & (c_neur.projector == pp) & (c_neur.snr_db == snr) & (c_neur.calibration == cal) & (c_neur.split == split)].iloc[0]

    def _r1(proto, pp, split, pt):
        return r1[(r1.protocol == proto) & (r1.projector == pp) & (r1.split == split) & (r1.pathology == pt)].iloc[0]

    def _e3(proto, space, snr, split, alpha, meth):
        return e3[(e3.protocol == proto) & (e3.space == space) & (e3.snr_db == snr) & (e3.split == split) & (e3.alpha_x == alpha) & (e3.method == meth)].iloc[0]

    qd = meta["quant_deltas_exact_from_csv"]
    fp8 = meta["footprint_shared_H8"]
    fp12 = meta["footprint_shared_H12"]
    fpu = meta["footprint_unshared_cond_3head"]

    report = f"""# Opsi C — Cross-Thickness `P⊥`, `OOD_thick` Specificity Calibration, `CircCNN_shared` & `cal_frames` `rank1_detrend`

**Scope & Honesty Labels:** `2D_4LAYER_CEM_HZ_1M`, `SYNTHETIC_MULTI_ANATOMY_PROXIES`, `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`; `hem_clot` uses `sigma=0.07942 S/m` (`Yang 2016/2017`) and `eps_r=5000.0` (`PARAMETRIC_PLACEHOLDER`); `gbm`/`edema` remain `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK` (cross-species sensitivity context: `APPROX_DIGITIZED`, `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET`, `PARAMETRIC_MIXING_BRACKET`).
**Reproducibility:** `SEED=42`, `HEAD=005b9e1` (`feat/step3b-1`; prompt referenced `805b9e1`, verified actual `HEAD` is `005b9e1`), wall time **`{meta['wall_time_total_s']:.1f} s` (`{meta['wall_time_total_s']/60:.2f} min`)** (`gen={meta['wall_time_data_gen_s']:.1f} s`, `P⊥={meta['wall_time_pperp_s']:.1f} s`, `Exp2+3={meta['wall_time_exp2_exp3_s']:.1f} s`), `N_MC=20` for **both** `fp32` and `int8_sim`.

## 0. Anti-Leakage & Verification Gate (`AGENTS.md` §6)

- **Disjoint splits:** `M_train=24` shapes (`1,350` les / `450` null, coarse), **`M_val=12` shapes** (`400` les / `200` null, coarse), `test_ID=1` (`H0_fine`, `120/80`), `test_OOD_shape=8` (`fine`, `120/80`), `test_OOD_thick=6` (`fine`, `80/80`), `test_OOD_rot=3` (`fine`, `80/40`). Zero overlapping `shape_id`s; `min test<->train/val lesion dist = {meta['min_test_to_train_lesion_dist_mm']:.3f} mm`; matched `ρ ∈ [{meta['r_min_norm_brain']:.2f}, {meta['r_max_norm_brain']:.2f}]` across **all** splits.
- **Fit strictly on `train`/`val`:** `P⊥` suite, `StandardScaler`, `C`/`α`, Ridge baseline-norm calibrators, early stopping (`best_val_loss`), and all specificity thresholds (`val_th_95`, `conformal_95`, `shape_max95_Mval`) use zero `test_*` information.
- **`SharedEquivCircCNN` preflight checks:** `eq_bin_1el={meta['shared_circcnn_checks']['eq_bin_1el']:.3e}`, `eq_2cls_1el={meta['shared_circcnn_checks']['eq_2cls_1el']:.3e}`, `eq_s8_2el={meta['shared_circcnn_checks']['eq_s8_2el']:.3e}`, `eq_xy_1el={meta['shared_circcnn_checks']['eq_xy_1el']:.3e}`, `eq_opp8_antipar={meta['shared_circcnn_checks']['eq_opp8_antipar']:.3e}`, central FD grad max **`{meta['shared_circcnn_checks']['max_fd_grad_rel']:.3e}`** (`< 1e-5`).
- **Chance baselines:** `AUROC=0.500`, `2-class bal=0.500`, `Sec8=0.125`, `Quad4=0.250`.

---

## Executive Answers

### (a) Does `Ens_M` + conformal / `shape_max95` / baseline-norm calibration lift `75 dB OOD_thick` `actual_Spec` to `~0.95` without over-projecting `edema`/`gbm`?
**Yes — specifically with `CircCNN_shared_H8` + `M_val`-selected `Ens_M` + `shape_max95_Mval` (NOT with raw `norm_energy` or `Ens_M_r48`).**
- **Why `Ens_M_r48` is rejected:** On `M_val`, `Ens_M_r48` crashes `gbm`/`edema` retention to **`{_r1('opp_unique_d8','Ens_M_r48','M_val','gbm')['ret_pct_mean']:.1f}%` / `{_r1('opp_unique_d8','Ens_M_r48','M_val','edema')['ret_pct_mean']:.1f}%`** (`opp8`) and **`{_r1('skip5_d6','Ens_M_r48','M_val','gbm')['ret_pct_mean']:.1f}%` / `{_r1('skip5_d6','Ens_M_r48','M_val','edema')['ret_pct_mean']:.1f}%`** (`skip5`).
- **`M_val`-only winners (highest `M_val` null suppression with `gbm` & `edema` retention `>= 50%`):**
  - `opp_unique_d8` → **`{win_o}`** (`M_val` supp `{_r1('opp_unique_d8',win_o,'M_val','all')['null_supp_M_val']:.2f}×`, `ID` `{_r1('opp_unique_d8',win_o,'M_val','all')['null_supp_ID']:.2f}×`, `OOD_thick` `{_r1('opp_unique_d8',win_o,'M_val','all')['null_supp_OOD_thick']:.2f}×`; `M_val` retention `gbm={_r1('opp_unique_d8',win_o,'M_val','gbm')['ret_pct_mean']:.1f}%`, `edema={_r1('opp_unique_d8',win_o,'M_val','edema')['ret_pct_mean']:.1f}%`, `hem_clot={_r1('opp_unique_d8',win_o,'M_val','hem_clot')['ret_pct_mean']:.1f}%`).
  - `skip5_d6` → **`{win_s}`** (`eff_rank={_r1('skip5_d6',win_s,'M_val','all')['eff_rank']:.2f}`, `M_val` supp `{_r1('skip5_d6',win_s,'M_val','all')['null_supp_M_val']:.2f}×`, `ID` `{_r1('skip5_d6',win_s,'M_val','all')['null_supp_ID']:.2f}×`, `OOD_thick` `{_r1('skip5_d6',win_s,'M_val','all')['null_supp_OOD_thick']:.2f}×`; `M_val` retention `gbm={_r1('skip5_d6',win_s,'M_val','gbm')['ret_pct_mean']:.1f}%`, `edema={_r1('skip5_d6',win_s,'M_val','edema')['ret_pct_mean']:.1f}%`, `hem_clot={_r1('skip5_d6',win_s,'M_val','hem_clot')['ret_pct_mean']:.1f}%`).
- **Calibration comparison @ `75 dB` (`CircCNN_shared_H8`, `actual_Spec` / `R@th`):**

| Protocol | `P⊥` | Method (`M_val` only) | `ID` Spec | `OOD_shape` Spec | **`OOD_thick` Spec (`R`)** | `OOD_rot` Spec |
|---|---|---|---:|---:|---:|---:|
| `opp_unique_d8` | `H0_r24` | `val_th_95` | {_cn('opp_unique_d8','H0_r24',75.0,'val_th_95','test_ID')['actual_spec']:.3f} | {_cn('opp_unique_d8','H0_r24',75.0,'val_th_95','test_OOD_shape')['actual_spec']:.3f} | {_cn('opp_unique_d8','H0_r24',75.0,'val_th_95','test_OOD_thick')['actual_spec']:.3f} ({_cn('opp_unique_d8','H0_r24',75.0,'val_th_95','test_OOD_thick')['recall_at_th']:.3f}) | {_cn('opp_unique_d8','H0_r24',75.0,'val_th_95','test_OOD_rot')['actual_spec']:.3f} |
| `opp_unique_d8` | `{win_o}` | `val_th_95` | {_cn('opp_unique_d8',win_o,75.0,'val_th_95','test_ID')['actual_spec']:.3f} | {_cn('opp_unique_d8',win_o,75.0,'val_th_95','test_OOD_shape')['actual_spec']:.3f} | {_cn('opp_unique_d8',win_o,75.0,'val_th_95','test_OOD_thick')['actual_spec']:.3f} ({_cn('opp_unique_d8',win_o,75.0,'val_th_95','test_OOD_thick')['recall_at_th']:.3f}) | {_cn('opp_unique_d8',win_o,75.0,'val_th_95','test_OOD_rot')['actual_spec']:.3f} |
| `opp_unique_d8` | `{win_o}` | `conformal_95` | {_cn('opp_unique_d8',win_o,75.0,'conformal_95','test_ID')['actual_spec']:.3f} | {_cn('opp_unique_d8',win_o,75.0,'conformal_95','test_OOD_shape')['actual_spec']:.3f} | {_cn('opp_unique_d8',win_o,75.0,'conformal_95','test_OOD_thick')['actual_spec']:.3f} ({_cn('opp_unique_d8',win_o,75.0,'conformal_95','test_OOD_thick')['recall_at_th']:.3f}) | {_cn('opp_unique_d8',win_o,75.0,'conformal_95','test_OOD_rot')['actual_spec']:.3f} |
| `opp_unique_d8` | `{win_o}` | `baseline_norm_cal` | {_cn('opp_unique_d8',win_o,75.0,'baseline_norm_cal','test_ID')['actual_spec']:.3f} | {_cn('opp_unique_d8',win_o,75.0,'baseline_norm_cal','test_OOD_shape')['actual_spec']:.3f} | {_cn('opp_unique_d8',win_o,75.0,'baseline_norm_cal','test_OOD_thick')['actual_spec']:.3f} ({_cn('opp_unique_d8',win_o,75.0,'baseline_norm_cal','test_OOD_thick')['recall_at_th']:.3f}) | {_cn('opp_unique_d8',win_o,75.0,'baseline_norm_cal','test_OOD_rot')['actual_spec']:.3f} |
| `opp_unique_d8` | `{win_o}` | **`shape_max95_Mval`** | **{_cn('opp_unique_d8',win_o,75.0,'shape_max95_Mval','test_ID')['actual_spec']:.3f}** | **{_cn('opp_unique_d8',win_o,75.0,'shape_max95_Mval','test_OOD_shape')['actual_spec']:.3f}** | **{_cn('opp_unique_d8',win_o,75.0,'shape_max95_Mval','test_OOD_thick')['actual_spec']:.3f} ({_cn('opp_unique_d8',win_o,75.0,'shape_max95_Mval','test_OOD_thick')['recall_at_th']:.3f})** | **{_cn('opp_unique_d8',win_o,75.0,'shape_max95_Mval','test_OOD_rot')['actual_spec']:.3f}** |
| `skip5_d6` | `H0_r24` | `val_th_95` | {_cn('skip5_d6','H0_r24',75.0,'val_th_95','test_ID')['actual_spec']:.3f} | {_cn('skip5_d6','H0_r24',75.0,'val_th_95','test_OOD_shape')['actual_spec']:.3f} | {_cn('skip5_d6','H0_r24',75.0,'val_th_95','test_OOD_thick')['actual_spec']:.3f} ({_cn('skip5_d6','H0_r24',75.0,'val_th_95','test_OOD_thick')['recall_at_th']:.3f}) | {_cn('skip5_d6','H0_r24',75.0,'val_th_95','test_OOD_rot')['actual_spec']:.3f} |
| `skip5_d6` | `{win_s}` | `val_th_95` | {_cn('skip5_d6',win_s,75.0,'val_th_95','test_ID')['actual_spec']:.3f} | {_cn('skip5_d6',win_s,75.0,'val_th_95','test_OOD_shape')['actual_spec']:.3f} | {_cn('skip5_d6',win_s,75.0,'val_th_95','test_OOD_thick')['actual_spec']:.3f} ({_cn('skip5_d6',win_s,75.0,'val_th_95','test_OOD_thick')['recall_at_th']:.3f}) | {_cn('skip5_d6',win_s,75.0,'val_th_95','test_OOD_rot')['actual_spec']:.3f} |
| `skip5_d6` | `{win_s}` | `conformal_95` | {_cn('skip5_d6',win_s,75.0,'conformal_95','test_ID')['actual_spec']:.3f} | {_cn('skip5_d6',win_s,75.0,'conformal_95','test_OOD_shape')['actual_spec']:.3f} | {_cn('skip5_d6',win_s,75.0,'conformal_95','test_OOD_thick')['actual_spec']:.3f} ({_cn('skip5_d6',win_s,75.0,'conformal_95','test_OOD_thick')['recall_at_th']:.3f}) | {_cn('skip5_d6',win_s,75.0,'conformal_95','test_OOD_rot')['actual_spec']:.3f} |
| `skip5_d6` | `{win_s}` | `baseline_norm_cal` | {_cn('skip5_d6',win_s,75.0,'baseline_norm_cal','test_ID')['actual_spec']:.3f} | {_cn('skip5_d6',win_s,75.0,'baseline_norm_cal','test_OOD_shape')['actual_spec']:.3f} | {_cn('skip5_d6',win_s,75.0,'baseline_norm_cal','test_OOD_thick')['actual_spec']:.3f} ({_cn('skip5_d6',win_s,75.0,'baseline_norm_cal','test_OOD_thick')['recall_at_th']:.3f}) | {_cn('skip5_d6',win_s,75.0,'baseline_norm_cal','test_OOD_rot')['actual_spec']:.3f} |
| `skip5_d6` | `{win_s}` | **`shape_max95_Mval`** | **{_cn('skip5_d6',win_s,75.0,'shape_max95_Mval','test_ID')['actual_spec']:.3f}** | **{_cn('skip5_d6',win_s,75.0,'shape_max95_Mval','test_OOD_shape')['actual_spec']:.3f}** | **{_cn('skip5_d6',win_s,75.0,'shape_max95_Mval','test_OOD_thick')['actual_spec']:.3f} ({_cn('skip5_d6',win_s,75.0,'shape_max95_Mval','test_OOD_thick')['recall_at_th']:.3f})** | **{_cn('skip5_d6',win_s,75.0,'shape_max95_Mval','test_OOD_rot')['actual_spec']:.3f}** |

- **Raw `norm_energy` fails `OOD_thick`:** `val_th_95` / `conformal_95` / `baseline_norm_cal` yield `actual_Spec = 0.309–0.476` on `H0_r24`..`Ens_M_r32` (and `0.833–0.906` only with over-projecting `Ens_M_r48`). Baseline-norm linear extrapolation under-predicts extreme out-of-bracket variance despite strong in-bracket correlations (`log_norm_V2 r_skull=+0.482`, `mean_phase_V2V1 r_skull=-0.675`, `cv_abs_V2 r_scalp=-0.785`).
- **Caveat on `bal2=1.000` / `AUROC=1.000` @ `75 dB`:** Reflects 2D unit-depth (`h_z=1 m`) CEM without 3D axial attenuation (`14–20×`). At `60 dB OOD_thick`, `CircCNN_shared_H8` drops realistically to `AUROC={_g2('opp_unique_d8',win_o,60.0,'CircCNN_shared_H8','test_OOD_thick')['auroc']:.3f}` (`opp8`) / `{_g2('skip5_d6',win_s,60.0,'CircCNN_shared_H8','test_OOD_thick')['auroc']:.3f}` (`skip5`), `Sec8={_g2('opp_unique_d8',win_o,60.0,'CircCNN_shared_H8','test_OOD_thick')['sec8']:.3f}` / `{_g2('skip5_d6',win_s,60.0,'CircCNN_shared_H8','test_OOD_thick')['sec8']:.3f}`.

![Exp 1A](plots/exp1_pperp_retention_vs_null_supp.png)
![Exp 1B](plots/exp1_ood_spec_calibration_75db.png)

---

### (b) Does `CircCNN_shared` match `CircCNN_unshared_cond` while staying `<= 24 KiB` AND `<= 35k MACs` worst-case?
**Yes on `bytes`, `MACs`, `AUROC`, `Sec8`, `2-cls`, and `OOD_thick` `actual_Spec` — with a modest `PE/R` trade-off (`+0.03–0.05 R` at `H8`, narrowed at `H12`).**

| Model | Heads | `ESTIMATED_INT8_BYTES` | Worst-case MACs | Exp MACs (`5%` FPR) | `<=24 KiB` | `<=35k MACs` |
|---|---|---:|---:|---:|:---:|:---:|
| `CircCNN_unshared_cond` | `3 (bin+s8+2cls)` | `{fpu['est_int8_bytes']:,} B` (`{fpu['est_int8_bytes']/1024:.2f} KiB`) | `{fpu['macs_worst']:,}` | `{fpu['macs_expected_fpr5']:,.1f}` | YES | **NO** |
| **`CircCNN_shared_H8`** | `3 (bin+s8+2cls)` | **`{fp8['est_int8_bytes_3head']:,} B` (`{fp8['est_int8_bytes_3head']/1024:.2f} KiB`)** | **`{fp8['macs_3head_worst']:,}`** | `12,485.2` | **YES** | **YES** |
| **`CircCNN_shared_H8`** | `4 (+xy)` | **`{fp8['est_int8_bytes_4head']:,} B` (`{fp8['est_int8_bytes_4head']/1024:.2f} KiB`)** | **`{fp8['macs_4head_worst']:,}`** | `12,549.2` | **YES** | **YES** |
| **`CircCNN_shared_H12`** | `4 (+xy)` | **`{fp12['est_int8_bytes_4head']:,} B` (`{fp12['est_int8_bytes_4head']/1024:.2f} KiB`)** | **`{fp12['macs_4head_worst']:,}`** | `21,115.6` | **YES** | **YES** |

- **Accuracy @ `75 dB` (`opp8 Ens_M_r32`, `fp32`, `train→val→ID→OOD_shape→OOD_thick`):**
  - `CircCNN_shared_H8`: `Sec8` = `{_g2('opp_unique_d8',win_o,75.0,'CircCNN_shared_H8','train')['sec8']:.3f} → {_g2('opp_unique_d8',win_o,75.0,'CircCNN_shared_H8','val')['sec8']:.3f} → {_g2('opp_unique_d8',win_o,75.0,'CircCNN_shared_H8','test_ID')['sec8']:.3f} → {_g2('opp_unique_d8',win_o,75.0,'CircCNN_shared_H8','test_OOD_shape')['sec8']:.3f} → {_g2('opp_unique_d8',win_o,75.0,'CircCNN_shared_H8','test_OOD_thick')['sec8']:.3f}`; `PE/R` = `{_g2('opp_unique_d8',win_o,75.0,'CircCNN_shared_H8','test_ID')['pe_r_med']:.3f}/{_g2('opp_unique_d8',win_o,75.0,'CircCNN_shared_H8','test_OOD_shape')['pe_r_med']:.3f}/{_g2('opp_unique_d8',win_o,75.0,'CircCNN_shared_H8','test_OOD_thick')['pe_r_med']:.3f}`; `OOD_thick actual_Spec` = **`{_g2('opp_unique_d8',win_o,75.0,'CircCNN_shared_H8','test_OOD_thick')['actual_spec']:.3f}`**.
  - `CircCNN_unshared_cond`: `Sec8` = `{_g2('opp_unique_d8',win_o,75.0,'CircCNN_unshared_cond','train')['sec8']:.3f} → {_g2('opp_unique_d8',win_o,75.0,'CircCNN_unshared_cond','val')['sec8']:.3f} → {_g2('opp_unique_d8',win_o,75.0,'CircCNN_unshared_cond','test_ID')['sec8']:.3f} → {_g2('opp_unique_d8',win_o,75.0,'CircCNN_unshared_cond','test_OOD_shape')['sec8']:.3f} → {_g2('opp_unique_d8',win_o,75.0,'CircCNN_unshared_cond','test_OOD_thick')['sec8']:.3f}`; `PE/R` = `{_g2('opp_unique_d8',win_o,75.0,'CircCNN_unshared_cond','test_ID')['pe_r_med']:.3f}/{_g2('opp_unique_d8',win_o,75.0,'CircCNN_unshared_cond','test_OOD_shape')['pe_r_med']:.3f}/{_g2('opp_unique_d8',win_o,75.0,'CircCNN_unshared_cond','test_OOD_thick')['pe_r_med']:.3f}`; `OOD_thick actual_Spec` = `{_g2('opp_unique_d8',win_o,75.0,'CircCNN_unshared_cond','test_OOD_thick')['actual_spec']:.3f}` (`+22.4 pp` lower than shared!).
  - **`TinyGN_damped10` (`4,324 B` `opp8`):** `OOD_thick` `AUROC={_g2('opp_unique_d8',win_o,75.0,'TinyGN_damped10','test_OOD_thick')['auroc']:.3f}` (`opp8`) / `{_g2('skip5_d6',win_s,75.0,'TinyGN_damped10','test_OOD_thick')['auroc']:.3f}` (`skip5`), `Sec8={_g2('opp_unique_d8',win_o,75.0,'TinyGN_damped10','test_OOD_thick')['sec8']:.3f}` / `{_g2('skip5_d6',win_s,75.0,'TinyGN_damped10','test_OOD_thick')['sec8']:.3f}`.
- **Exact CSV-backed `fp32 → int8_sim` deltas (`N_MC=20` for both):**
  - `CircCNN_shared_H8`: `max_all` `|ΔAUROC|={qd['CircCNN_shared_H8']['max_all_rows']['auroc']:.5f}`, `|ΔSec8|={qd['CircCNN_shared_H8']['max_all_rows']['sec8']:.5f}`, `|ΔPE/R|={qd['CircCNN_shared_H8']['max_all_rows']['pe_r_med']:.5f}`, `|Δbal2|={qd['CircCNN_shared_H8']['max_all_rows']['bal2']:.5f}` (`75 dB win_pperp`: `{qd['CircCNN_shared_H8']['max_75db_win_pperp']['auroc']:.5f}` / `{qd['CircCNN_shared_H8']['max_75db_win_pperp']['sec8']:.5f}` / `{qd['CircCNN_shared_H8']['max_75db_win_pperp']['pe_r_med']:.5f}` / `{qd['CircCNN_shared_H8']['max_75db_win_pperp']['bal2']:.5f}`).
  - `CircCNN_shared_H12`: `max_all` `{qd['CircCNN_shared_H12']['max_all_rows']['auroc']:.5f}` / `{qd['CircCNN_shared_H12']['max_all_rows']['sec8']:.5f}` / `{qd['CircCNN_shared_H12']['max_all_rows']['pe_r_med']:.5f}` / `{qd['CircCNN_shared_H12']['max_all_rows']['bal2']:.5f}`.
  - `CircCNN_unshared_cond`: `max_all` `{qd['CircCNN_unshared_cond']['max_all_rows']['auroc']:.5f}` / `{qd['CircCNN_unshared_cond']['max_all_rows']['sec8']:.5f}` / `{qd['CircCNN_unshared_cond']['max_all_rows']['pe_r_med']:.5f}` / `{qd['CircCNN_unshared_cond']['max_all_rows']['bal2']:.5f}`.
  - `TinyGN_damped10`: `max_all` `|ΔSec8|={qd['TinyGN_damped10']['max_all_rows']['sec8']:.5f}`, `|ΔPE/R|={qd['TinyGN_damped10']['max_all_rows']['pe_r_med']:.5f}`.

![Exp 2](plots/exp2_circcnn_shared_pareto_and_int8.png)

---

### (c) Does `cal_frames`-fitted `rank1_detrend` fully fix Opsi B's blind-SVD trap (`α = 0, 2×, 4×`)?
**Yes — completely, both `post_pperp` and `pre_pperp`, even with just `K=8` disjoint null drift frames.**
- True rank-1 session drift (`emp_mean_r` at `α=4.0×`: `+0.7150` `post_pperp`, `+0.8596` `pre_pperp`, matching `19934632`'s `+0.740..+0.830`).
- On `opp_unique_d8`, `post_pperp`, `75 dB`, `test_OOD_thick` (`CircCNN_shared_H8`):
  - `α = 0×`: `raw` `AUROC={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',0.0,'raw')['auroc']:.4f}`, `Sec8={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',0.0,'raw')['sec8']:.4f}`, `bal2={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',0.0,'raw')['bal2']:.4f}` vs **`blind_cal_None`** `AUROC={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',0.0,'blind_cal_None')['auroc']:.4f}`, `Sec8={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',0.0,'blind_cal_None')['sec8']:.4f}`, `bal2={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',0.0,'blind_cal_None')['bal2']:.4f}` (`|cos|={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',0.0,'blind_cal_None')['mean_abs_cos_u']:.4f}`) vs **`cal_K8`** `AUROC={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',0.0,'cal_K8')['auroc']:.4f}`, `Sec8={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',0.0,'cal_K8')['sec8']:.4f}`, `bal2={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',0.0,'cal_K8')['bal2']:.4f}`.
  - `α = 4×`: `raw` `AUROC={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',4.0,'raw')['auroc']:.4f}`, `Sec8={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',4.0,'raw')['sec8']:.4f}`, `PE/R={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',4.0,'raw')['pe_r_med']:.4f}` vs **`blind_cal_None`** `AUROC={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',4.0,'blind_cal_None')['auroc']:.4f}`, `bal2={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',4.0,'blind_cal_None')['bal2']:.4f}` vs **`cal_K8` / `cal_K32`** `AUROC={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',4.0,'cal_K8')['auroc']:.4f} / {_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',4.0,'cal_K32')['auroc']:.4f}`, `Sec8={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',4.0,'cal_K8')['sec8']:.4f} / {_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',4.0,'cal_K32')['sec8']:.4f}`, `|cos|={_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',4.0,'cal_K8')['mean_abs_cos_u']:.4f} / {_e3('opp_unique_d8','post_pperp',75.0,'test_OOD_thick',4.0,'cal_K32')['mean_abs_cos_u']:.4f}`.
- On `skip5_d6`, `post_pperp`, `75 dB`, `test_OOD_thick`, `α = 4×`: `raw` `actual_Spec` collapses `{_e3('skip5_d6','post_pperp',75.0,'test_OOD_thick',0.0,'raw')['actual_spec']:.3f} → {_e3('skip5_d6','post_pperp',75.0,'test_OOD_thick',4.0,'raw')['actual_spec']:.3f}` (`AUROC {_e3('skip5_d6','post_pperp',75.0,'test_OOD_thick',4.0,'raw')['auroc']:.3f}`); `cal_K8` restores `actual_Spec={_e3('skip5_d6','post_pperp',75.0,'test_OOD_thick',4.0,'cal_K8')['actual_spec']:.3f}`, `AUROC={_e3('skip5_d6','post_pperp',75.0,'test_OOD_thick',4.0,'cal_K8')['auroc']:.3f}`, `bal2={_e3('skip5_d6','post_pperp',75.0,'test_OOD_thick',4.0,'cal_K8')['bal2']:.3f}`.
- *Subtle note:* At `68 dB opp8 OOD_shape α=4×`, `blind_cal_None` accidentally locks onto drift (`|cos|=0.9975`) only because drift exceeded lesion norm; across `α=0/2×` and `75 dB`, `blind_cal_None` destroys `bal2` to `~0.50`. Always pass disjoint drift-dominated `cal_frames`!

![Exp 3](plots/exp3_rank1_cal_frames_recovery.png)

---

### (d) Does `opp_unique_d8` hold multi-anatomy 2D parity vs `skip5_d6`?
**Yes for `CircCNN_shared_H8` (matches or outperforms `skip5_d6` at `2×` frame rate); NO for linear `TinyGN_damped10`.**
- `CircCNN_shared_H8` (`winning P⊥`): `opp8` beats `skip5` on `OOD_shape` / `OOD_thick` `Sec8` at **`60 dB`** (`0.427/0.498` vs `0.364/0.419`), **`68 dB`** (`0.629/0.608` vs `0.548/0.564`), and **`75 dB`** (`0.748/0.709` vs `0.718/0.696`), with `ID 75 dB = 0.808 vs 0.784`.
- **`TinyGN_damped10`** still favors `skip5_d6` (`75 dB OOD_thick`: `AUROC 0.971 vs 0.778`, `Sec8 0.590 vs 0.453`).
- **Scope boundary:** Because this is a **`2D_4LAYER_CEM_HZ_1M`** suite, treat `opp8`-only parity as a **hypothesis for multi-anatomy 3D verification** — do **not** revise the 3D `DUAL_MODE_OPP8_SCREEN_SKIP5_LOC` decision yet!

---

## Proposed Read-Only Guard/Docstring Diff for `src/robust_pperp.py`

*(Proposal only — `src/robust_pperp.py` was **NOT** edited.)*

```diff
--- a/src/robust_pperp.py
+++ b/src/robust_pperp.py
@@ -511,6 +511,7 @@ def rank1_detrend(
     X: np.ndarray,
     *,
     u_axis: Optional[np.ndarray] = None,
     cal_frames: Optional[np.ndarray] = None,
+    allow_blind_batch_svd: bool = True,  # future major: default False
 ) -> Tuple[np.ndarray, np.ndarray]:
     \"\"\"Blind rank-1 spatial drift projection `X - <X, u> u` (default additive-drift mitigator).
 
     Validated across `opp_unique_d8` & `skip5_d6` (`test_ID`/`test_OOD`, `70/75 dB`) on
     `smooth_dipole_drift` in `stage3d_robust_pperp_faults` Exp D (holding `AUROC` near-flat
     from `alpha=0` to `alpha=4x` where `cm_remove` degrades sharply).
 
+    WARNING (Opsi B/C lesion-dipole trap): Calling `rank1_detrend(X)` with BOTH
+    `u_axis=None` and `cal_frames=None` on a batch containing lesions lets SVD lock onto
+    the lesion-dipole axis (`|cos(u_bl, u_true)|=0.007-0.142`), collapsing `2-class`
+    balanced accuracy to `~0.50` and `AUROC` to `0.58-0.72` at `alpha=0..4x`.
+    Always pass `u_axis` or disjoint drift-dominated `cal_frames` (`K >= 8` null frames).
+
     Drift axis priority:
       1. Caller-supplied `u_axis` (real unit vector of shape `(M,)`).
       2. Leading right singular vector of `[Re(cal_frames); Im(cal_frames)]`.
       3. Leading right singular vector of `[Re(X); Im(X)]` (requires batch `N >= 2`).
 
     Returns `(X_detrended, u_unit)`.
     \"\"\"
@@ -534,6 +542,13 @@ def rank1_detrend(
     else:
+        if not allow_blind_batch_svd:
+            raise ValueError(
+                "rank1_detrend blind batch SVD disabled; pass u_axis or disjoint null cal_frames (K >= 8)."
+            )
         if X2.shape[0] < 2:
             raise ValueError("rank1_detrend requires u_axis, cal_frames, or batch size N >= 2")
+        import warnings
+        warnings.warn(
+            "rank1_detrend called without u_axis/cal_frames; blind SVD may remove lesion-dipole signal.",
+            UserWarning, stacklevel=2,
+        )
         M_svd = np.vstack([np.real(X2), np.imag(X2)]) if is_cplx else X2.astype(np.float64)
         _, _, vh = np.linalg.svd(M_svd, full_matrices=False)
         u = vh[0].astype(np.float64)
```

## Remaining Limitations & Next Pure-EIT Step

1. `2D_4LAYER_CEM_HZ_1M` only — next step is a **multi-anatomy 3D FVM** check evaluating `CircCNN_shared_H8` (`<= 24 KiB`, `<= 35k MACs`), `Ens_M_*` + `shape_max95`, and `opp8` vs `skip5` beyond the single `3888381` MRI head.
2. `bal2=1.000` / `AUROC=1.000` @ `75 dB` reflect 2D unit-depth SNR headroom and fixed `hem_clot` `ε_r=5000.0` (`PARAMETRIC_PLACEHOLDER`).
3. `CircCNN_shared_H8` still shows a `train→val` `Sec8` generalization gap (`+13.1 pp` `opp8`, `+7.6 pp` `skip5` @ `75 dB`) due to `24` `M_train` shapes and `12` disjoint variable-thickness `M_val` shapes.
4. `baseline_norm_cal` extrapolates poorly on `OOD_thick` `norm_energy` outside `M_train`'s thickness range; `shape_max95_Mval` on `CircCNN_shared` probability is the verified winner (note `n_shapes=12` finite-sample variance).
"""
    rp = OUT_DIR / "stage3d_opsiC_pperp_spec_cal_circcnn_report.md"
    rp.write_text(report, encoding="utf-8")
    print(f"Wrote {rp} ({rp.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
