"""Step 3: Generate 4 diagnostic plots + consolidated stage3c_real_fdeit_metrics.json.

Strictly reads JSON/CSV outputs already computed inside `eit_audit/stage3c_real_fdeit_check/results/`,
raw CSVs inside `lit_cache/extracted/19934632/` (for correlation heatmap), and
`eit_audit/stage3b_explore_pathsens3d/results/stage3b_pathsens3d_metrics.json` (read-only).
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("eit_audit/stage3c_real_fdeit_check")
PLOTS_DIR = OUT_DIR / "plots"
RES_DIR = OUT_DIR / "results"
EXT_1840 = OUT_DIR / "lit_cache/extracted/18407993"
EXT_1993 = OUT_DIR / "lit_cache/extracted/19934632/Tissues_measurements"
PATHSENS_JSON = Path("eit_audit/stage3b_explore_pathsens3d/results/stage3b_pathsens3d_metrics.json")

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "figure.facecolor": "white",
})


def plot1_18407993(d1: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    fig.suptitle(
        "Zenodo 18407993 (Breast Phantom, 104 ch, MAGNITUDE_ONLY, Pair Order Unverified)\n"
        "tdEIT vs fdEIT Contrast, CALI/Vacio Floor, L0↔L1 Cross-Level Collapse & E1/E6 Profiles",
        fontsize=10.5, fontweight="bold", y=0.98,
    )

    # Panel A: DT tdEIT vs DF fdW & DT fdC_same (L0 mean across E1/E6) + BG floors
    ax = axes[0, 0]
    labels = ["DT td\n50k", "DT td\n500k", "DT td\n1M", "DF fdW\n10→50k", "DF fdW\n10→500k", "DF fdW\n10→1M", "DT fdC\n50→500k", "DT fdC\n50→1M"]
    def avg_dt(freq, key):
        return np.mean([r[key] for r in d1["dt_analysis"] if r["level"] == "L0" and r["freq"] == freq and r["target"] in ("E1", "E6")])
    def avg_df(fp, key):
        return np.mean([r[key] for r in d1["df_analysis"] if r["level"] == "L0" and r["freq_pair"] == fp])
    def avg_dtfd(fp, key):
        return np.mean([r[key] for r in d1["dt_fd_ci_analysis"] if r["level"] == "L0" and r["freq_pair"] == fp])

    sig_vals = [
        avg_dt("50k", "shift_vs_CALI_pct"), avg_dt("500k", "shift_vs_CALI_pct"), avg_dt("1M", "shift_vs_CALI_pct"),
        avg_df("10k->50k", "fdW_pct"), avg_df("10k->500k", "fdW_pct"), avg_df("10k->1M", "fdW_pct"),
        avg_dtfd("50k->500k", "fdC_same_pct"), avg_dtfd("50k->1M", "fdC_same_pct"),
    ]
    bg_vals = [
        avg_dt("50k", "bg_CALI_vs_Vacio_pct"), avg_dt("500k", "bg_CALI_vs_Vacio_pct"), avg_dt("1M", "bg_CALI_vs_Vacio_pct"),
        avg_df("10k->50k", "bg_CALI10k_vs_Med10k_pct"), avg_df("10k->500k", "bg_CALI10k_vs_Med10k_pct"), avg_df("10k->1M", "bg_CALI10k_vs_Med10k_pct"),
        avg_dtfd("50k->500k", "bg_fdC_same_CALI_to_Vacio_pct"), avg_dtfd("50k->1M", "bg_fdC_same_CALI_to_Vacio_pct"),
    ]
    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w/2, sig_vals, w, color="#2563eb", label="Inclusion shift (L0 mean E1/E6)")
    ax.bar(x + w/2, bg_vals, w, color="#f97316", label="Empty/self background floor")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.7)
    ax.set_ylabel("Relative L2 shift (%)")
    ax.set_ylim(0, 44)
    ax.set_title("A. L0 Signal vs Empty-Tank Background Floor")
    ax.legend(loc="upper left", ncol=1)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Same-level vs Cross-level (L0<->L1) SAR collapse
    ax = axes[0, 1]
    sar_labels = ["L0 td\n50k", "L0 td\n500k", "L0 td\n1M", "L1 td\n50k", "L1 td\n500k", "L0 fdC\n50→500k", "L0 fdC\n50→1M", "L1 fdC\n50→500k"]
    def get_sar(src, lvl, fp, key):
        rows = [r[key] for r in d1[src] if r["level"] == lvl and (r.get("freq") == fp or r.get("freq_pair") == fp) and r["target"] in ("E1", "E6")]
        return float(np.mean(rows))
    sar_same = [
        get_sar("dt_analysis", "L0", "50k", "sar_same_level"),
        get_sar("dt_analysis", "L0", "500k", "sar_same_level"),
        get_sar("dt_analysis", "L0", "1M", "sar_same_level"),
        get_sar("dt_analysis", "L1", "50k", "sar_same_level"),
        get_sar("dt_analysis", "L1", "500k", "sar_same_level"),
        get_sar("dt_fd_ci_analysis", "L0", "50k->500k", "sar_fdC_same"),
        get_sar("dt_fd_ci_analysis", "L0", "50k->1M", "sar_fdC_same"),
        get_sar("dt_fd_ci_analysis", "L1", "50k->500k", "sar_fdC_same"),
    ]
    sar_xlvl = [
        get_sar("dt_analysis", "L0", "50k", "sar_cross_level_bg"),
        get_sar("dt_analysis", "L0", "500k", "sar_cross_level_bg"),
        get_sar("dt_analysis", "L0", "1M", "sar_cross_level_bg"),
        get_sar("dt_analysis", "L1", "50k", "sar_cross_level_bg"),
        get_sar("dt_analysis", "L1", "500k", "sar_cross_level_bg"),
        get_sar("dt_fd_ci_analysis", "L0", "50k->500k", "sar_fdC_cross_lvl"),
        get_sar("dt_fd_ci_analysis", "L0", "50k->1M", "sar_fdC_cross_lvl"),
        get_sar("dt_fd_ci_analysis", "L1", "50k->500k", "sar_fdC_cross_lvl"),
    ]
    x2 = np.arange(len(sar_labels))
    ax.bar(x2 - w/2, sar_same, w, color="#0d9488", label="Same-level ref / c_i")
    ax.bar(x2 + w/2, sar_xlvl, w, color="#dc2626", label="Cross-level L0↔L1 ref / c_i")
    ax.axhline(1.0, color="k", ls="--", lw=1.0, label="SAR = 1.0 (noise parity)")
    ax.set_yscale("log")
    ax.set_xticks(x2)
    ax.set_xticklabels(sar_labels, fontsize=6.7)
    ax.set_ylabel("SAR = target / background (log scale)")
    ax.set_title("B. Cross-Level L0↔L1 Generalization Collapse (L1 1M CALI excl.)")
    ax.legend(loc="upper right", fontsize=6.7)
    ax.grid(axis="y", alpha=0.3, which="both")

    # Panel C: DF L0 E1 vs E6 frequency-sweep progression (no 100 kHz!)
    ax = axes[1, 0]
    f_strs = ["10k->50k", "10k->500k", "10k->1M"]
    fx = [0, 1, 2]
    for lvl, ls in [("L0", "-"), ("L1", "--")]:
        for inc, col in [("E1", "#2563eb"), ("E6", "#16a34a")]:
            ys = [r["fdW_pct"] for r in d1["df_analysis"] if r["level"] == lvl and r["target"] == inc]
            ax.plot(fx, ys, marker="o", ls=ls, color=col, lw=1.7, label=f"{lvl} {inc} fdW")
    ax.set_xticks(fx)
    ax.set_xticklabels(["10→50 kHz\n(no 100 kHz)", "10→500 kHz", "10→1 MHz"])
    ax.set_ylabel("fdW relative L2 shift (%)")
    ax.set_title("C. DF Weighted fdEIT vs Frequency Span")
    ax.legend(ncol=2, loc="upper left")
    ax.grid(alpha=0.3)

    # Panel D: E1 vs E6 difference profiles in 104-channel space (DT L0 50kHz)
    ax = axes[1, 1]
    c_ref = np.loadtxt(EXT_1840 / "SinHeader_DT_L0/Med_50K_CALI.csv", delimiter=",")[:, 0]
    c_vac = np.loadtxt(EXT_1840 / "SinHeader_DT_L0/Med_50K_Vacio_MEASURE.csv", delimiter=",")[:, 0]
    c_e1 = np.loadtxt(EXT_1840 / "SinHeader_DT_L0/Med_50K_Carne_E1_MEASURE.csv", delimiter=",")[:, 0]
    c_e6 = np.loadtxt(EXT_1840 / "SinHeader_DT_L0/Med_50K_Carne_E6_MEASURE.csv", delimiter=",")[:, 0]
    ch = np.arange(1, 105)
    ax.plot(ch, 100.0 * (c_e1 - c_ref) / c_ref, color="#2563eb", lw=1.2, label="E1 (Read_Me: E16) vs CALI")
    ax.plot(ch, 100.0 * (c_e6 - c_ref) / c_ref, color="#16a34a", lw=1.2, label="E6 vs CALI")
    ax.plot(ch, 100.0 * (c_vac - c_ref) / c_ref, color="#6b7280", lw=1.0, ls="--", label="Vacio vs CALI (BG)")
    ax.set_xlabel("Channel index (1..104, PAIR_ORDER_UNVERIFIED)")
    ax.set_ylabel("Per-channel relative diff (%)")
    ax.set_title("D. DT L0 50 kHz Channel Profiles (cos E1 vs E6 = +0.209)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS_DIR / "exp1_18407993_tdeit_vs_fdeit.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot2_19934632_snr(d2: dict) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    fig.suptitle(
        "Zenodo 19934632 (Beef/Chicken/Pork, 104 Non-Adj Pairs, Int Mag & Int Deg Phase)\n"
        "Empirical Repeat SNR (run01 Settle Jump vs Settled run02–04), Voltage Nonlinearity & Residual Correlation",
        fontsize=10.3, fontweight="bold", y=0.98,
    )
    rows = d2["snr_linearity_rows"]
    vs = [0.2, 0.4, 1.0, 2.0]
    vlabels = ["200 mV", "400 mV", "1 V", "2 V"]
    colors = {"beef": "#b91c1c", "chicken": "#d97706", "pork": "#7c3aed"}

    # Panel A: 100 kHz SNR vs V_exc (all 4 runs vs settled runs 2-4 vs detrended)
    ax = axes[0, 0]
    for mat in ["beef", "chicken", "pork"]:
        sub = [r for r in rows if r["material"] == mat and r["freq_hz"] == 100000]
        ax.plot(range(4), [r["snr_complex_run1_4_dB"] for r in sub], marker="s", ls=":", color=colors[mat], lw=1.2, alpha=0.8, label=f"{mat} all4 (incl. r1)")
        ax.plot(range(4), [r["snr_complex_run2_4_dB"] for r in sub], marker="o", ls="-", color=colors[mat], lw=1.7, label=f"{mat} r2–4 raw")
        ax.plot(range(4), [r["snr_detrend_z_run2_4_dB"] for r in sub], marker="^", ls="--", color=colors[mat], lw=1.2, alpha=0.85)
    ax.axhline(d2["schema_flags"]["phase_quant_ceiling_dB"], color="#111827", ls="-.", lw=1.0, label="1° int-phase ceiling (46.0 dB)")
    ax.set_xticks(range(4))
    ax.set_xticklabels(vlabels)
    ax.set_ylabel("Empirical single-run complex SNR (dB)")
    ax.set_ylim(0, 54)
    ax.set_title("A. 100 kHz SNR (Dotted=all4, Solid=r2–4, Dashed=detrend)")
    ax.legend(ncol=2, fontsize=5.8, loc="center", bbox_to_anchor=(0.50, 0.31), framealpha=0.92)
    ax.grid(alpha=0.3)

    # Panel B: Voltage linearity (median |Z| normalized to 200 mV vs V_exc!)
    ax = axes[0, 1]
    ref_r = d2["ref_summary"]
    for freq, ls in [(10000, "--"), (100000, "-")]:
        r_vals = [r["median_mag"] for r in ref_r if r["freq_hz"] == freq]
        ax.plot(range(4), np.array(r_vals) / r_vals[0], marker="D", ls=ls, color="#0f172a", lw=1.8, label=f"ref {freq//1000}k")
    for mat in ["beef", "chicken", "pork"]:
        for freq, ls in [(10000, "--"), (100000, "-")]:
            m_vals = [r["median_mag"] for r in rows if r["material"] == mat and r["freq_hz"] == freq]
            ax.plot(range(4), np.array(m_vals) / m_vals[0], marker="o", ls=ls, color=colors[mat], lw=1.3, label=f"{mat} {freq//1000}k")
    ax.axhline(1.0, color="#6b7280", ls=":", lw=0.9)
    ax.set_xticks(range(4))
    ax.set_xticklabels(vlabels)
    ax.set_ylabel("Median |Z| / |Z @ 200 mV|")
    ax.set_title("B. Excitation-Voltage Nonlinearity (Flat = Ohmic |Z|)")
    ax.legend(ncol=2, fontsize=6.3, loc="upper left")
    ax.grid(alpha=0.3)

    # Panel C: Inter-channel residual correlation heatmap (100 kHz, runs 2-4 settled!)
    ax = axes[1, 0]
    blocks = []
    for mat, folder, pref in [("beef", "Beef Tissue", "beef"), ("chicken", "Chicken Tissue", "chicken"), ("pork", "Pig_Tissue", "pork")]:
        for vtag in ["200mv", "400mv", "1v", "2v"]:
            ms = []
            for r in range(2, 5):
                p = EXT_1993 / folder / f"eit_raw_{pref}_1khz_100khz_{vtag}_run0{r}.csv"
                with open(p, encoding="utf-8", errors="replace") as f:
                    arr = [float(x["Magnitud"]) for x in csv.DictReader(f) if int(x["Frecuencia"]) == 100000]
                ms.append(arr)
            M = np.array(ms)
            blocks.append(M - M.mean(axis=0, keepdims=True))
    X = np.vstack(blocks)
    C = np.corrcoef(X, rowvar=False)
    im = ax.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    cs = d2["residual_correlation"]["mag_100k_runs2_4"]
    ax.set_title(
        f"C. 100 kHz r2–4 Residual Corr (mean r={cs['mean_signed_r']:+.3f} vs white {cs['white_noise_expected_mean_abs_r']:.3f})"
    )
    ax.set_xlabel("Channel index (1..104)")
    ax.set_ylabel("Channel index (1..104)")

    # Panel D: Run-to-run median |Z| trajectory (example 1V & 2V at 100 kHz)
    ax = axes[1, 1]
    for mat, folder, pref in [("beef", "Beef Tissue", "beef"), ("chicken", "Chicken Tissue", "chicken"), ("pork", "Pig_Tissue", "pork")]:
        for vtag, ls in [("1v", "-"), ("2v", "--")]:
            meds = []
            for r in range(1, 5):
                p = EXT_1993 / folder / f"eit_raw_{pref}_1khz_100khz_{vtag}_run0{r}.csv"
                with open(p, encoding="utf-8", errors="replace") as f:
                    arr = [float(x["Magnitud"]) for x in csv.DictReader(f) if int(x["Frecuencia"]) == 100000]
                meds.append(float(np.median(arr)))
            ax.plot([1, 2, 3, 4], meds, marker="o", ls=ls, color=colors[mat], lw=1.5, label=f"{mat} {vtag}")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["run01", "run02", "run03", "run04"])
    ax.set_ylabel("Median |Z| (Ω, integer-rounded)")
    ax.set_title("D. 100 kHz Settling Jump (run01 >> run02 > run03 > run04)")
    ax.legend(ncol=2, fontsize=6.8, loc="upper right")
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS_DIR / "exp2_19934632_empirical_snr_linearity.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot3_19934632_dispersion(d2: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1))
    fig.suptitle(
        "Zenodo 19934632 — Real 10→100 kHz Dispersion & fdEIT Calibration (1 V, Mean of 4 Runs; Ref N=1)",
        fontsize=10.3, fontweight="bold", y=0.99,
    )
    freqs_k = np.arange(10, 101, 10)
    c1v = d2["curves_10_100k"]["1v"]
    styles = [("ref", "#0f172a", "D", "--"), ("beef", "#b91c1c", "o", "-"), ("chicken", "#d97706", "s", "-"), ("pork", "#7c3aed", "^", "-")]

    # Panel A: Normalized |Z(f)| / |Z(10k)|
    ax = axes[0]
    for name, col, mk, ls in styles:
        y = np.array(c1v[f"{name}_mag"])
        ax.plot(freqs_k, y / y[0], marker=mk, color=col, ls=ls, lw=1.6, label=name)
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Median |Z(f)| / |Z(10 kHz)|")
    ax.set_title("A. Normalized Magnitude (1 V)")
    ax.legend()
    ax.grid(alpha=0.3)

    # Panel B: Phase (deg, integer-quantized)
    ax = axes[1]
    for name, col, mk, ls in styles:
        ax.plot(freqs_k, c1v[f"{name}_ph"], marker=mk, color=col, ls=ls, lw=1.6, label=name)
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Median Phase (deg, 1° int)")
    ax.set_title("B. Phase Dispersion 10→100 kHz (1 V)")
    ax.legend()
    ax.grid(alpha=0.3)

    # Panel C: fdW vs fdC (same-V ref) vs x1V transfer + ref cross-V error
    ax = axes[2]
    drows = d2["dispersion_rows"]
    labels = [f"{r['material'][:3]}\n{r['voltage']}" for r in drows]
    x = np.arange(len(labels))
    w = 0.27
    ax.bar(x - w, [r["fdW_complex_mean_pct"] for r in drows], w, color="#0d9488", label="fdW (self-ref)")
    ax.bar(x, [r["fdC_complex_mean_pct"] for r in drows], w, color="#2563eb", label="fdC (same-V ref)")
    ax.bar(x + w, [r["ref_transfer_from_1v_err_pct"] for r in drows], w, color="#dc2626", alpha=0.8, label="Ref 1V c_i mismatch")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.0, rotation=45, ha="right")
    ax.set_ylabel("Relative L2 shift / error (%)")
    ax.set_ylim(0, 68)
    ax.set_title("C. fdW vs fdC & Ref Cross-V Error")
    ax.legend(fontsize=6.5, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS_DIR / "exp2_19934632_tissue_dispersion_10_100k.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot4_real_vs_sim(d1: dict, d2: dict, ps: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1))
    fig.suptitle(
        "Empirical Real Benchmarks (18407993, 19934632) vs #4B Option C G2a opp_unique_d8 Envelope\n"
        "(Apples-to-Oranges Physical Scope Noted: Non-Cranial Phantoms/Meat vs 3D Head FVM)",
        fontsize=9.9, fontweight="bold", y=0.99,
    )

    # Extract G2a envelope_4b from pathsens3d
    g2a = {r["envelope_group"]: r for r in ps["envelope_4b"] if r["geometry"] == "G2a"}
    g2b = {r["envelope_group"]: r for r in ps["envelope_4b"] if r["geometry"] == "G2b"}

    # Panel A: ADC Dynamic Range (dB)
    ax = axes[0]
    dr_labels = ["1993 ref\n(10–100k)", "1993 meat\n(100k r2–4)", "1840\n(med all)", "G2a opp8\n(3D head)", "G2b opp8\n(3D head)"]
    r1993_ref_drs = [r["adc_dr_dB"] for r in d2["ref_summary"]]
    r1993_m_drs = [r["adc_dr_dB"] for r in d2["snr_linearity_rows"] if r["freq_hz"] == 100000]
    dr_vals = [
        np.median(r1993_ref_drs), np.median(r1993_m_drs), d1["dr_summary"]["median_DR_dB_all"],
        g2a["hem_clot (all 4 clot brackets, 30mm)"]["adc_dr_100k_dB"],
        g2b["hem_clot (all 4 clot brackets, 30mm)"]["adc_dr_100k_dB"],
    ]
    cols_a = ["#94a3b8", "#7c3aed", "#2563eb", "#0d9488", "#ea580c"]
    ax.bar(range(len(dr_labels)), dr_vals, color=cols_a)
    for i, v in enumerate(dr_vals):
        ax.text(i, v + 0.6, f"{v:.1f}", ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(range(len(dr_labels)))
    ax.set_xticklabels(dr_labels, fontsize=6.9)
    ax.set_ylabel("ADC DR (dB, median or baseline)")
    ax.set_ylim(0, 38)
    ax.set_title("A. Empirical vs Simulated ADC DR")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Empirical Repeat SNR vs Required #4B Option C SNR (dB)
    ax = axes[1]
    r_all4 = [r["snr_complex_run1_4_dB"] for r in d2["snr_linearity_rows"] if r["freq_hz"] == 100000]
    r_r24 = [r["snr_complex_run2_4_dB"] for r in d2["snr_linearity_rows"] if r["freq_hz"] == 100000]
    r_det = [r["snr_detrend_z_run2_4_dB"] for r in d2["snr_linearity_rows"] if r["freq_hz"] == 100000]
    df_rep_db = -20.0 * np.log10(d1["repeats_and_self_checks"]["DF_L1_E6_1M_vs_1M_2_pct"] / 100.0)
    # G2a K=64* +10 dB conservative bounds across 30mm non-ischemic groups
    g2a_k64_lo = min(g2a[k]["con_K64_p10"] for k in g2a if "30mm" in k and "ischemic" not in k)
    g2a_k64_hi = max(g2a[k]["con_K64_p10"] for k in g2a if "30mm" in k and "ischemic" not in k)
    g2a_k1_hi = max(g2a[k]["con_snr0p_0db"] for k in g2a if "30mm" in k and "ischemic" not in k)

    snr_labels = ["1993\nall4 med", "1993\nr2–4 med", "1993 det.\nr2–4 med", "1840 DF\nE6 rep", "1° Phase\nCeiling", "G2a 30\nK=64*+10", "G2a 30\nK=1 0dB"]
    snr_vals = [np.median(r_all4), np.median(r_r24), np.median(r_det), df_rep_db, d2["schema_flags"]["phase_quant_ceiling_dB"], g2a_k64_hi, g2a_k1_hi]
    cols_b = ["#dc2626", "#f97316", "#d97706", "#2563eb", "#475569", "#0d9488", "#0f766e"]
    ax.bar(range(len(snr_labels)), snr_vals, color=cols_b)
    for i, v in enumerate(snr_vals):
        ax.text(i, v + 1.4, f"{v:.1f}", ha="center", fontsize=6.9, fontweight="bold")
    # Mark lower bound of G2a K=64*+10 range
    ax.plot([5 - 0.35, 5 + 0.35], [g2a_k64_lo, g2a_k64_lo], color="white", lw=1.8)
    ax.set_xticks(range(len(snr_labels)))
    ax.set_xticklabels(snr_labels, fontsize=6.0)
    ax.set_ylabel("SNR (dB)")
    ax.set_ylim(0, 95)
    ax.set_title("B. Real Repeatability vs Target SNR")
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Signal shift (%) vs Real Background Floor (%) — log scale!
    ax = axes[2]
    sig_labels = ["1840 td\nL0 50k", "1840 fdW\n10→50k", "1840 fdC\n50→500k", "1840 BG\nL0↔L1", "1993 fdW\n1V beef", "G2a clot\n30ctr", "G2a GBM\nWM-mat"]
    v_td = np.mean([r["shift_vs_CALI_pct"] for r in d1["dt_analysis"] if r["level"] == "L0" and r["freq"] == "50k" and r["target"] in ("E1", "E6")])
    v_fdw = np.mean([r["fdW_pct"] for r in d1["df_analysis"] if r["level"] == "L0" and r["freq_pair"] == "10k->50k"])
    v_fdc = np.mean([r["fdC_same_pct"] for r in d1["dt_fd_ci_analysis"] if r["level"] == "L0" and r["freq_pair"] == "50k->500k"])
    v_xlvl = d1["cross_level_backgrounds"]["50k"]["L0_vs_L1_Vacio_pct"]
    v_1993 = [r["fdW_complex_mean_pct"] for r in d2["dispersion_rows"] if r["material"] == "beef" and r["voltage"] == "1v"][0]
    v_g2a_clot = 100.0 * 10.0 ** (-g2a["hem_clot (all 4 clot brackets, 30mm)"]["con_snr0p_0db"] / 20.0)
    v_g2a_gbm = 100.0 * 10.0 ** (-g2a["GBM (all 6 brackets incl. WM-match, 30mm)"]["con_snr0p_0db"] / 20.0)
    pct_vals = [v_td, v_fdw, v_fdc, v_xlvl, v_1993, v_g2a_clot, v_g2a_gbm]
    cols_c = ["#2563eb", "#3b82f6", "#1d4ed8", "#dc2626", "#7c3aed", "#0d9488", "#0f766e"]
    ax.bar(range(len(sig_labels)), pct_vals, color=cols_c)
    ax.set_yscale("log")
    for i, v in enumerate(pct_vals):
        ax.text(i, v * 1.25, f"{v:.3f}%" if v < 0.1 else f"{v:.1f}%", ha="center", fontsize=6.4, fontweight="bold")
    ax.set_xticks(range(len(sig_labels)))
    ax.set_xticklabels(sig_labels, fontsize=6.3)
    ax.set_ylabel("Relative L2 shift (%, log scale)")
    ax.set_ylim(0.003, 120)
    ax.set_title("C. Contrast Scale: Phantom/Meat vs Head")
    ax.grid(axis="y", alpha=0.3, which="both")

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = PLOTS_DIR / "exp3_real_vs_sim_envelope.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    t0 = time.perf_counter()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    d1 = json.loads((RES_DIR / "18407993_details.json").read_text(encoding="utf-8"))
    d2 = json.loads((RES_DIR / "19934632_details.json").read_text(encoding="utf-8"))
    ps = json.loads(PATHSENS_JSON.read_text(encoding="utf-8"))

    p1 = plot1_18407993(d1)
    p2 = plot2_19934632_snr(d2)
    p3 = plot3_19934632_dispersion(d2)
    p4 = plot4_real_vs_sim(d1, d2, ps)

    plot_sizes = {p.name: p.stat().st_size for p in (p1, p2, p3, p4)}

    # Build single consolidated metrics JSON
    g2a = {r["envelope_group"]: r for r in ps["envelope_4b"] if r["geometry"] == "G2a"}
    g2b = {r["envelope_group"]: r for r in ps["envelope_4b"] if r["geometry"] == "G2b"}

    r100 = [r for r in d2["snr_linearity_rows"] if r["freq_hz"] == 100000]
    r10 = [r for r in d2["snr_linearity_rows"] if r["freq_hz"] == 10000]

    consolidated = {
        "stage": "STAGE3C_REAL_FDEIT_CHECK",
        "date": "2026-12-27",
        "network_downloads": 0,
        "caveat_labels": [
            "NON_CRANIAL_PHANTOMS_AND_EX_VIVO_MEAT (no skull/CSF/scalp)",
            "18407993: MAGNITUDE_ONLY (col1 is 1/1024-quantized secondary channel, r=-0.84..-0.98 vs col0, NOT phase)",
            "18407993: PAIR_ORDER_UNVERIFIED (104 rows, no pair headers; no 16x13 reshape)",
            "18407993: MISSING_100KHZ (10/50/500/1000 kHz only)",
            "18407993: SinHeader_DT_L1/Med_1M_CALI.csv corrupted 3-column sheet (col0≈Vacio, col1==E1, col2==log10(c1/c0))",
            "18407993: Read_Me2.txt names E16 while CSV filenames use E1",
            "19934632: 104 unordered non-adjacent pairs (incl. 1--16, excl. 14--16) != 208 adj_d1 or 96 opp_unique_d8",
            "19934632: INTEGER_QUANTIZED Magnitud and 1-deg Fase (phase quantization ceiling = 45.95 dB)",
            "19934632: reference_material N=1 per voltage (MD5 byte-identical across Beef/Chicken/Pig folders)",
            "19934632: run01 settling jump (15.6%-197.6% vs runs 2-4) + monotonic run02->run04 drift (-1.9% to -11.5%)",
            "19934632: TINY_N (N=48 all4, N=36 settled runs 2-4; only 3 static meat pieces)",
            "19934632: eie_beef_vs_drug run_01 == run_02 (MD5 13bd55ea)",
        ],
        "dataset_18407993": {
            "doi": d1["doi"],
            "license": d1["license"],
            "schema_flags": d1["schema_flags"],
            "dr_summary": d1["dr_summary"],
            "repeats_and_self_checks": d1["repeats_and_self_checks"],
            "cross_level_backgrounds": d1["cross_level_backgrounds"],
            "dt_analysis_summary": {
                "L0_50k_E1_E6_mean_pct": float(np.mean([r["shift_vs_CALI_pct"] for r in d1["dt_analysis"] if r["level"] == "L0" and r["freq"] == "50k" and r["target"] in ("E1", "E6")])),
                "L0_50k_bg_same_pct": float(d1["dt_analysis"][0]["bg_CALI_vs_Vacio_pct"]),
                "L0_50k_sar_same_mean": float(np.mean([r["sar_same_level"] for r in d1["dt_analysis"] if r["level"] == "L0" and r["freq"] == "50k" and r["target"] in ("E1", "E6")])),
                "L0_50k_sar_xlvl_mean": float(np.mean([r["sar_cross_level_bg"] for r in d1["dt_analysis"] if r["level"] == "L0" and r["freq"] == "50k" and r["target"] in ("E1", "E6")])),
            },
            "df_repeat_1M_pct": d1["repeats_and_self_checks"]["DF_L1_E6_1M_vs_1M_2_pct"],
            "df_repeat_1M_snr_eq_dB": float(-20.0 * np.log10(d1["repeats_and_self_checks"]["DF_L1_E6_1M_vs_1M_2_pct"] / 100.0)),
            "e1_vs_e6_separation": d1["e1_vs_e6_separation"],
        },
        "dataset_19934632": {
            "doi": d2["doi"],
            "license": d2["license"],
            "schema_flags": d2["schema_flags"],
            "snr_10k_summary": {
                "all4_complex_dB_range": [min(r["snr_complex_run1_4_dB"] for r in r10), max(r["snr_complex_run1_4_dB"] for r in r10)],
                "r24_complex_dB_range": [min(r["snr_complex_run2_4_dB"] for r in r10), max(r["snr_complex_run2_4_dB"] for r in r10)],
                "r24_detrend_z_dB_range": [min(r["snr_detrend_z_run2_4_dB"] for r in r10), max(r["snr_detrend_z_run2_4_dB"] for r in r10)],
            },
            "snr_100k_summary": {
                "all4_complex_dB_range": [min(r["snr_complex_run1_4_dB"] for r in r100), max(r["snr_complex_run1_4_dB"] for r in r100)],
                "all4_complex_dB_median": float(np.median([r["snr_complex_run1_4_dB"] for r in r100])),
                "r24_complex_dB_range": [min(r["snr_complex_run2_4_dB"] for r in r100), max(r["snr_complex_run2_4_dB"] for r in r100)],
                "r24_complex_dB_median": float(np.median([r["snr_complex_run2_4_dB"] for r in r100])),
                "r24_alpha_al_dB_range": [min(r["snr_alpha_al_run2_4_dB"] for r in r100), max(r["snr_alpha_al_run2_4_dB"] for r in r100)],
                "r24_detrend_z_dB_range": [min(r["snr_detrend_z_run2_4_dB"] for r in r100), max(r["snr_detrend_z_run2_4_dB"] for r in r100)],
                "r24_detrend_z_dB_median": float(np.median([r["snr_detrend_z_run2_4_dB"] for r in r100])),
                "r24_detrend_mag_dB_range": [min(r["snr_detrend_m_run2_4_dB"] for r in r100), max(r["snr_detrend_m_run2_4_dB"] for r in r100)],
                "drift_r2_r4_pct_range": [min(r["drift_r2_r4_pct"] for r in r100), max(r["drift_r2_r4_pct"] for r in r100)],
            },
            "residual_correlation": d2["residual_correlation"],
            "ref_cross_voltage_ci_err_pct": d2["ref_cross_voltage_ci_err_pct"],
            "classification_sanity": d2["classification_sanity"],
        },
        "target_envelope_4b_ref": {
            "G2a_opp8_adc_dr_100k_dB": g2a["hem_clot (all 4 clot brackets, 30mm)"]["adc_dr_100k_dB"],
            "G2a_opp8_30mm_K64_p10_dB_range": [
                min(g2a[k]["con_K64_p10"] for k in g2a if "30mm" in k and "ischemic" not in k),
                max(g2a[k]["con_K64_p10"] for k in g2a if "30mm" in k and "ischemic" not in k),
            ],
            "G2b_opp8_adc_dr_100k_dB": g2b["hem_clot (all 4 clot brackets, 30mm)"]["adc_dr_100k_dB"],
            "G2b_opp8_30mm_K64_p10_dB_range": [
                min(g2b[k]["con_K64_p10"] for k in g2b if "30mm" in k and "ischemic" not in k),
                max(g2b[k]["con_K64_p10"] for k in g2b if "30mm" in k and "ischemic" not in k),
            ],
        },
        "plots_bytes": plot_sizes,
        "plots_total_bytes": sum(plot_sizes.values()),
        "plot_gen_wall_s": round(time.perf_counter() - t0, 2),
    }
    (RES_DIR / "stage3c_real_fdeit_metrics.json").write_text(json.dumps(consolidated, indent=2), encoding="utf-8")
    print(f"Generated 4 plots ({sum(plot_sizes.values())/1024:.1f} KiB total): {plot_sizes}")
    print(f"Wrote {RES_DIR / 'stage3c_real_fdeit_metrics.json'} in {consolidated['plot_gen_wall_s']:.2f} s")


if __name__ == "__main__":
    main()
