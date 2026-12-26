"""Stage 2A data integrity audit, noise-floor physics check, and diagnostic plots."""

from __future__ import annotations

import json
import pathlib
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = pathlib.Path("./eit_audit/stage2a/data")
PLOT_DIR = pathlib.Path("./eit_audit/stage2a/plots")
LOG_PATH = pathlib.Path("./eit_audit/stage2a/logs/data_audit.txt")

# Stage 1B verified thresholds (relative to ||V_ref||_2, in percent)
THRESHOLDS = [
    ("liuxx012 leg CV (0.91%)", 0.91, "#2ca02c", "--"),
    ("AWGN 40 dB (1.00%)", 1.00, "#17becf", ":"),
    ("liuxx012 arm CV (2.90%)", 2.90, "#ff7f0e", "--"),
    ("AWGN 30 dB (3.16%)", 3.16, "#d62728", ":"),
    ("AWGN 20 dB (10.0%)", 10.00, "#7f7f7f", "-."),
]


def q_str(vals: np.ndarray) -> str:
    if len(vals) == 0:
        return "EMPTY"
    qs = np.percentile(vals, [0, 10, 25, 50, 75, 90, 100])
    return (
        f"min={qs[0]:.4f}%, p10={qs[1]:.4f}%, p25={qs[2]:.4f}%, "
        f"med={qs[3]:.4f}%, p75={qs[4]:.4f}%, p90={qs[5]:.4f}%, max={qs[6]:.4f}%"
    )


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    log("=" * 78)
    log("STAGE 2A DATA INTEGRITY AUDIT & NOISE-FLOOR PHYSICS CHECK")
    log("=" * 78)

    manifest = pd.read_csv(DATA_DIR / "manifest.csv")
    meta = json.loads((DATA_DIR / "generation_metadata.json").read_text())
    log(f"Manifest rows: {len(manifest)} | cols: {list(manifest.columns)}")
    log(f"Total generation time recorded: {meta['total_elapsed_s']}s")

    # 1. File-level integrity checks
    log("\n--- 1. FILE-LEVEL ARRAY INTEGRITY ---")
    rel_records = []
    for mode in ("extremity", "cranial"):
        for split in ("train", "val", "test_mesh", "test_multi"):
            p = DATA_DIR / f"{mode}_{split}.npz"
            d = np.load(p)
            V = d["V"]
            V_ref = d["V_ref"]
            V_ref_subj = d["V_ref_subj"]
            dV = d["dV"]
            y = d["label"]

            nan_inf = sum(
                int(np.sum(~np.isfinite(arr)))
                for arr in (V, V_ref, V_ref_subj, dV)
            )
            diff_err = float(np.max(np.abs((V - V_ref_subj) - dV)))
            n_norm = int(np.sum(y == 0))
            n_anom = int(np.sum(y == 1))

            # Relative signal ||dV|| / ||V_ref_subj|| in %
            rel_pct = (
                100.0
                * np.linalg.norm(dV, axis=1)
                / np.maximum(np.linalg.norm(V_ref_subj, axis=1), 1e-12)
            )
            # Also global-reference shift (matters for cranial inter-subject skull variation!)
            dv_glob = V - V_ref[None, :]
            rel_glob_pct = (
                100.0
                * np.linalg.norm(dv_glob, axis=1)
                / np.maximum(np.linalg.norm(V_ref), 1e-12)
            )

            sub_df = manifest[(manifest["mode"] == mode) & (manifest["split"] == split)].copy()
            assert len(sub_df) == len(y), f"Manifest mismatch for {mode}/{split}"
            assert np.array_equal(sub_df["label"].to_numpy(), y), f"Label mismatch for {mode}/{split}"

            anom_df = sub_df[sub_df["label"] == 1]
            min_hit1 = int(anom_df["n_el_inc"].min()) if len(anom_df) else -1
            min_hit2 = int(anom_df["n_el_inc2"].min()) if split == "test_multi" else 0
            zero_dv_anom = int(np.sum(rel_pct[y == 1] == 0.0))

            # Duplicate check on anomaly params
            key_cols = ["cx", "cy", "radius", "sigma_inc"]
            n_dupes_params = int(anom_df.duplicated(subset=key_cols).sum())
            # Exact duplicate dV check among anomalies
            anom_dv = dV[y == 1]
            _, uniq_idx = np.unique(np.round(anom_dv, 9), axis=0, return_index=True)
            n_dupes_dv = len(anom_dv) - len(uniq_idx)

            sec_counts = (
                anom_df["sector8"].value_counts().sort_index().to_dict()
                if split != "test_multi"
                else {}
            )
            sub_counts = anom_df["anomaly_type"].value_counts().to_dict()

            log(
                f"{mode:9s}/{split:10s}: shape={V.shape} {V.dtype} | size={p.stat().st_size:,} B | "
                f"nan/inf={nan_inf} | dV_err={diff_err:.2e} | N={n_norm}/A={n_anom} | "
                f"min_hit1={min_hit1}" + (f", min_hit2={min_hit2}" if split == "test_multi" else "") +
                f" | zero_dV_anom={zero_dv_anom} | dup_params={n_dupes_params} | dup_dV={n_dupes_dv}"
            )
            log(f"  subtypes={sub_counts}" + (f" | sector8={sec_counts}" if sec_counts else ""))
            log(f"  global_ref ||V-Vref_nom||/||Vref_nom|| (Normal): {q_str(rel_glob_pct[y==0])}")

            for i in range(len(y)):
                rel_records.append(
                    {
                        "mode": mode,
                        "split": split,
                        "label": int(y[i]),
                        "anomaly_type": str(sub_df.iloc[i]["anomaly_type"]),
                        "rel_pct": float(rel_pct[i]),
                        "rel_glob_pct": float(rel_glob_pct[i]),
                        "dv_l2": float(np.linalg.norm(dV[i])),
                        "vref_l2": float(np.linalg.norm(V_ref_subj[i])),
                        "r_center": float(np.hypot(sub_df.iloc[i]["cx"], sub_df.iloc[i]["cy"]))
                        if int(y[i]) == 1
                        else np.nan,
                        "radius": float(sub_df.iloc[i]["radius"]) if int(y[i]) == 1 else np.nan,
                        "contrast_ratio": float(sub_df.iloc[i]["contrast_ratio"]),
                    }
                )

    rel_df = pd.DataFrame(rel_records)

    # 2. Complex fdEIT placeholder audit
    log("\n--- 2. COMPLEX 2-FREQ PLACEHOLDER AUDIT (PARAMETRIC_PLACEHOLDER) ---")
    fd_p = DATA_DIR / "fd_sensitivity_placeholder.npz"
    fd = np.load(fd_p, allow_pickle=False)
    V_f1, V_f2, dV_fd = fd["V_f1"], fd["V_f2"], fd["dV_fd"]
    fd_y = fd["label"]
    fd_hits = fd["n_el_inc"]
    vref_f1, vref_f2 = fd["V_ref_f1"], fd["V_ref_f2"]
    fd_diff = dV_fd - (vref_f2 - vref_f1)[None, :]
    fd_rel_pct = 100.0 * np.linalg.norm(fd_diff, axis=1) / np.linalg.norm(vref_f1)
    log(
        f"fd_sensitivity_placeholder.npz [{fd['tag']}]: size={fd_p.stat().st_size:,} B | "
        f"V_f1={V_f1.shape} {V_f1.dtype} | finite={bool(np.all(np.isfinite(V_f1)) and np.all(np.isfinite(V_f2)))} | "
        f"N={int(np.sum(fd_y==0))}/A={int(np.sum(fd_y==1))} | min_hit_anom={int(fd_hits[fd_y==1].min())}"
    )
    log(
        f"  max|Im(V_f1)|={float(np.max(np.abs(V_f1.imag))):.6f}, "
        f"max|Im(dV_fd)|={float(np.max(np.abs(dV_fd.imag))):.6f}, "
        f"anom ||dV_fd-dV_ref_fd||/||Vref_f1||: {q_str(fd_rel_pct[fd_y==1])}"
    )

    # 3. Empirical skull-ring attenuation factor
    log("\n--- 3. EMPIRICAL SKULL-RING ATTENUATION FACTOR ---")
    for split in ("train", "test_mesh"):
        ext_d = np.load(DATA_DIR / f"extremity_{split}.npz")
        cran_d = np.load(DATA_DIR / f"cranial_{split}.npz")
        ext_vref = ext_d["V_ref"]
        cran_vref = cran_d["V_ref"]
        # Raw V_ref peak ratio (cranial nominal 0.010/0.107 vs extremity 0.25)
        raw_peak_ratio = float(np.max(cran_vref) / np.max(ext_vref))
        # Normalized to identical brain conductivity (0.107 S/m, scaling extremity V_ref by 0.25/0.107)
        same_bg_peak_ratio = float(np.max(cran_vref) / (np.max(ext_vref) * (0.25 / 0.107)))
        e_tum = rel_df[(rel_df["mode"] == "extremity") & (rel_df["split"] == split) & (rel_df["anomaly_type"] == "high_pos_tumor")]
        c_tum = rel_df[(rel_df["mode"] == "cranial") & (rel_df["split"] == split) & (rel_df["anomaly_type"] == "high_pos_tumor")]
        e_ede = rel_df[(rel_df["mode"] == "extremity") & (rel_df["split"] == split) & (rel_df["anomaly_type"] == "low_pos_edema")]
        c_ede = rel_df[(rel_df["mode"] == "cranial") & (rel_df["split"] == split) & (rel_df["anomaly_type"] == "low_pos_edema")]

        log(f"[{split}] V_ref max: ext={ext_vref.max():.5f}, cran={cran_vref.max():.5f}")
        log(f"  Raw V_ref peak ratio (cran/ext): {raw_peak_ratio:.2f}x | Same-bg (0.107 S/m) skull-only ratio: {same_bg_peak_ratio:.2f}x (PDF ref: 8-11x)")
        log(f"  Tumor mean ||dV||_2: ext={e_tum['dv_l2'].mean():.5f}, cran={c_tum['dv_l2'].mean():.5f} (ratio {c_tum['dv_l2'].mean()/e_tum['dv_l2'].mean():.2f}x)")
        log(
            f"  Tumor mean rel ||dV||/||Vref||: ext={e_tum['rel_pct'].mean():.3f}%, "
            f"cran={c_tum['rel_pct'].mean():.3f}% (attenuation factor: {e_tum['rel_pct'].mean()/c_tum['rel_pct'].mean():.2f}x)"
        )
        log(
            f"  Edema mean rel ||dV||/||Vref||: ext={e_ede['rel_pct'].mean():.3f}%, "
            f"cran={c_ede['rel_pct'].mean():.3f}% (attenuation factor: {e_ede['rel_pct'].mean()/c_ede['rel_pct'].mean():.2f}x)"
        )

    # 4. Exact PDF benchmark point check (sigma_brain=0.107, sigma_skull=0.010, edema=0.118 vs tumor=0.25/0.50)
    log("\n--- 4. EXACT PDF CONDUCTIVITY POINT CHECK (sigma_brain=0.107, sigma_skull=0.010) ---")
    import sys
    sys.path.insert(0, str(pathlib.Path("./eit_audit/stage2a/scripts").resolve()))
    from generate_eit_dataset import build_layer_circle, R_BRAIN
    import pyeit.eit.protocol as protocol_module
    from pyeit.eit.fem import EITForward

    proto = protocol_module.create(n_el=16, dist_exc=1, step_meas=1, parser_meas="std")
    for n_layer in (8, 10):
        m = build_layer_circle(n_el=16, n_fan=8, n_layer=n_layer, perm=1.0)
        fwd = EITForward(m, proto)
        cent = m.node[m.element].mean(axis=1)
        sk = np.hypot(cent[:, 0], cent[:, 1]) >= R_BRAIN
        p_ref = np.where(sk, 0.010, 0.107)
        v_ref = fwd.solve_eit(perm=p_ref)
        log(f"[n_layer={n_layer}]")
        for loc_name, cx, cy, rad in (
            ("deep (0.25,0), r=0.10", 0.25, 0.0, 0.10),
            ("shallow (0.52,0), r=0.10", 0.52, 0.0, 0.10),
            ("shallow (0.52,0), r=0.15", 0.52, 0.0, 0.15),
        ):
            inc = (~sk) & (np.hypot(cent[:, 0] - cx, cent[:, 1] - cy) <= rad)
            nh = int(inc.sum())
            parts = []
            for label_s, s_val in (("edema_0.118", 0.118), ("tumor_0.250", 0.250), ("tumor_0.500", 0.500)):
                p = p_ref.copy()
                p[inc] = s_val
                v = fwd.solve_eit(perm=p)
                rel = 100.0 * np.linalg.norm(v - v_ref) / np.linalg.norm(v_ref)
                parts.append(f"{label_s}={rel:.4f}%")
            log(f"  {loc_name:24s} (n_el={nh:2d}): " + " | ".join(parts))

    # 5. Noise-floor SNR distribution & fraction above thresholds
    log("\n--- 5. NOISE-FLOOR SIGNAL-TO-NOISE TABLE (ALL SPLITS, rel ||dV||/||Vref_subj|| %) ---")
    for mode in ("extremity", "cranial"):
        log(f"\n[{mode.upper()}]")
        mdf = rel_df[rel_df["mode"] == mode]
        for sub in ("normal", "neg_contrast", "low_pos_edema", "high_pos_tumor", "multi2"):
            sdf = mdf[mdf["anomaly_type"] == sub]
            if len(sdf) == 0:
                continue
            vals = sdf["rel_pct"].to_numpy()
            log(f"  {sub:15s} (n={len(vals):4d}): {q_str(vals)}")
            if sub != "normal":
                above = [
                    f">{thr:.2f}%:{100.0*np.mean(vals > thr):.1f}%"
                    for _, thr, _, _ in THRESHOLDS
                ]
                log(f"    detectable fraction: " + " | ".join(above))

    # Also summarize test_mesh specifically for Stage 2B expectations
    log("\n--- 6. TEST_MESH ONLY (n_layer=10) DETECTABLE FRACTION ---")
    tdf = rel_df[rel_df["split"] == "test_mesh"]
    for mode in ("extremity", "cranial"):
        for sub in ("neg_contrast", "low_pos_edema", "high_pos_tumor"):
            vals = tdf[(tdf["mode"] == mode) & (tdf["anomaly_type"] == sub)]["rel_pct"].to_numpy()
            if len(vals) == 0:
                continue
            above = [f">{thr:.2f}%:{100.0*np.mean(vals > thr):.1f}%" for _, thr, _, _ in THRESHOLDS]
            log(f"  {mode:9s}/{sub:14s} (n={len(vals):3d}): med={np.median(vals):.3f}% | " + " | ".join(above))

    # 7. Plots
    log("\n--- 7. GENERATING DIAGNOSTIC PLOTS ---")

    # Plot 1: mesh_and_skull_ring.png
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), dpi=150)
    for ax, split, title in (
        (axes[0], "train", "Train Mesh (n_layer=8, 289 nodes, 512 elems)"),
        (axes[1], "test_mesh", "Test Mesh (n_layer=10, 441 nodes, 800 elems)"),
    ):
        d = np.load(DATA_DIR / f"cranial_{split}.npz")
        nodes = d["mesh_nodes"]
        elems = d["mesh_elements"]
        el_pos = d["el_pos"]
        sk = d["skull_mask"].astype(float)
        ax.tripcolor(
            nodes[:, 0], nodes[:, 1], elems, sk,
            shading="flat", cmap="RdYlBu_r", vmin=-0.1, vmax=1.2,
            edgecolors="#444444", linewidth=0.25,
        )
        # Overlay electrode markers
        ax.scatter(
            nodes[el_pos, 0], nodes[el_pos, 1],
            s=42, c="black", zorder=5, label="16 electrodes",
        )
        for ei, idx_n in enumerate(el_pos):
            x, y = nodes[idx_n, 0], nodes[idx_n, 1]
            ax.text(x * 1.11, y * 1.11, f"{ei}", ha="center", va="center", fontsize=7.5)
        # Boundary circle r=0.75
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(R_BRAIN * np.cos(th), R_BRAIN * np.sin(th), "k--", lw=1.0, label=f"r_brain={R_BRAIN}")
        ax.set_aspect("equal")
        ax.set_xlim(-1.24, 1.24)
        ax.set_ylim(-1.24, 1.24)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)
        ax.set_xlabel("x (normalized)")
        ax.set_ylabel("y (normalized)")
    fig.suptitle(
        "Cranial 2-Layer Skull+Brain Proxy Meshes (Red = Skull r≥0.75, Blue = Brain; Scalp & CSF omitted)",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    p1 = PLOT_DIR / "mesh_and_skull_ring.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    log(f"  Saved {p1}")

    # Plot 2: sample_dv_profiles.png
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), dpi=150, sharex=True)
    x_idx = np.arange(208)
    for ax, mode in ((axes[0], "extremity"), (axes[1], "cranial")):
        d = np.load(DATA_DIR / f"{mode}_train.npz")
        sub_df = manifest[(manifest["mode"] == mode) & (manifest["split"] == "train")].reset_index(drop=True)
        dV = d["dV"]
        vref_norm = float(np.linalg.norm(d["V_ref"]))
        # Pick median-amplitude representative for each subtype
        picks = [
            ("normal", "Normal (dV = 0)", "#333333", "-"),
            ("low_pos_edema", "Low-pos / Edema (median sample)", "#ff7f0e", "-"),
            ("high_pos_tumor", "High-pos / Tumor (median sample)", "#d62728", "-"),
        ]
        if mode == "extremity":
            picks.append(("neg_contrast", "Neg-contrast cyst/lipoma (median)", "#1f77b4", "--"))
        for sub, lbl, col, ls in picks:
            idxs = sub_df.index[sub_df["anomaly_type"] == sub].to_numpy()
            if len(idxs) == 0:
                continue
            norms = np.linalg.norm(dV[idxs], axis=1)
            med_pos = idxs[int(np.argsort(norms)[len(norms) // 2])]
            rel_val = 100.0 * norms[int(np.argsort(norms)[len(norms) // 2])] / np.linalg.norm(d["V_ref_subj"][med_pos])
            ax.plot(x_idx, dV[med_pos], color=col, linestyle=ls, lw=1.1, label=f"{lbl} [||dV||/||Vref||={rel_val:.3f}%]")
        ax.set_ylabel("ΔV = V − V_ref_subj")
        ax.set_title(f"{mode.capitalize()} Mode (train, n_layer=8) — Representative 208-Meas ΔV Waveforms", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axes[1].set_xlabel("Adjacent Measurement Index (0..207, 16 exc × 13 meas)")
    fig.tight_layout()
    p2 = PLOT_DIR / "sample_dv_profiles.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    log(f"  Saved {p2}")

    # Plot 3: signal_vs_noise_floor.png
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=150)
    plot_groups = [
        ("Ext\nneg_contrast", rel_df[(rel_df["mode"] == "extremity") & (rel_df["anomaly_type"] == "neg_contrast")]["rel_pct"].to_numpy(), "#4c78a8"),
        ("Ext\nedema (1.1-1.5x)", rel_df[(rel_df["mode"] == "extremity") & (rel_df["anomaly_type"] == "low_pos_edema")]["rel_pct"].to_numpy(), "#f58518"),
        ("Ext\ntumor (2.3-4.7x)", rel_df[(rel_df["mode"] == "extremity") & (rel_df["anomaly_type"] == "high_pos_tumor")]["rel_pct"].to_numpy(), "#e45756"),
        ("Ext\nmulti2 (OOD)", rel_df[(rel_df["mode"] == "extremity") & (rel_df["anomaly_type"] == "multi2")]["rel_pct"].to_numpy(), "#72b7b2"),
        ("Cran\nedema (0.118-0.16)", rel_df[(rel_df["mode"] == "cranial") & (rel_df["anomaly_type"] == "low_pos_edema")]["rel_pct"].to_numpy(), "#f58518"),
        ("Cran\ntumor (0.25-0.50)", rel_df[(rel_df["mode"] == "cranial") & (rel_df["anomaly_type"] == "high_pos_tumor")]["rel_pct"].to_numpy(), "#e45756"),
        ("Cran\nmulti2 (OOD)", rel_df[(rel_df["mode"] == "cranial") & (rel_df["anomaly_type"] == "multi2")]["rel_pct"].to_numpy(), "#72b7b2"),
    ]
    data_list = [g[1] for g in plot_groups]
    labels_x = [g[0] for g in plot_groups]
    bp = ax.boxplot(data_list, tick_labels=labels_x, patch_artist=True, showfliers=True, flierprops=dict(markersize=2, alpha=0.35))
    for patch, (_, _, col) in zip(bp["boxes"], plot_groups):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.5)

    for name, thr, col, ls in THRESHOLDS:
        ax.axhline(thr, color=col, linestyle=ls, lw=1.3, label=name)

    ax.axvline(4.5, color="#888888", linestyle="-", lw=0.8, alpha=0.6)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 60.0)
    ax.set_ylabel("Relative Boundary Signal ||ΔV||₂ / ||V_ref_subj||₂ (%) [log scale]")
    ax.set_title("Anomaly Signal Strength vs Real-Human Motion & AWGN Noise Floors (Stage 2A Pre-Training Check)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=8, ncol=2, framealpha=0.92)
    fig.tight_layout()
    p3 = PLOT_DIR / "signal_vs_noise_floor.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    log(f"  Saved {p3}")

    LOG_PATH.write_text("\n".join(lines) + "\n")
    log(f"\nAudit log written to {LOG_PATH}")


if __name__ == "__main__":
    main()
