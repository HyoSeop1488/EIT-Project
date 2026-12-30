#!/usr/bin/env python3
"""Visual MRI/Anatomy-vs-EIT Comparison Demo for QUICK-EIT Multi-Area.

Renders crisp, publication-grade vector/mesh anatomical slices (ZERO coarse pixel blocks):
  - `cranial`   — True axial slice directly from UCLH `SAH262.mat` 262,368-tet 3D head mesh.
  - `thorax`    — True 512x512 CT slice + vector lung/body contours from EIDORS `adult_male.mat`.
  - `extremity` — Smooth vector anatomical limb cross-section (skin/fat, muscle, tibia/fibula).

Overlays the true lesion boundary, QUICK-EIT predicted pinpoint, and 8-sector TinyML radar.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Ellipse, Polygon, Wedge
import numpy as np
import scipy.io as sio

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset_schema import Gate0Dataset, load_gate0_dataset
from src.multimode_pipeline import MultiModeArtifacts, train_and_evaluate_mode

DEFAULT_SAH262 = Path(
    "/run/media/chise/Windows-SSD/Users/LENOVO/Documents/MATLAB/SAH262.mat"
)
DEFAULT_EIDORS_THORAX = Path(
    "/run/media/chise/Windows-SSD/Users/LENOVO/Documents/MATLAB/eidors-v3.12-ng/"
    "eidors/models/shape_library/adult_male.mat"
)

MODE_TITLES = {
    "cranial": "Mode 1: Kepala — Mesh Tetrahedral 3D Asli (UCLH SAH262, 262k Tets)",
    "extremity": "Mode 2: Ekstremitas — Irisan Anatomi Lengan / Paha / Betis",
    "thorax": "Mode 3: Toraks / Paru — Citra CT & Kontur EIDORS Adult Male",
}


def _plot_smooth_anatomy(ax: plt.Axes, ds: Gate0Dataset, z_slice_mm: float = 18.0) -> None:
    """Draw smooth, high-resolution anatomical background (zero blocky voxel pixels)."""
    if ds.mode == "cranial" and DEFAULT_SAH262.exists():
        m = sio.loadmat(DEFAULT_SAH262, squeeze_me=True)
        vtx = np.asarray(m["vtx"], dtype=np.float64)
        tri = np.asarray(m["tri"], dtype=np.int64) - 1
        ref = np.asarray(m["materials"]["ref"].item(), dtype=np.int32).reshape(-1)
        # Extract all tetrahedra whose z-interval straddles z_slice_mm (smooth native mesh!)
        zs = vtx[tri, 2]
        hit = (zs.min(axis=1) <= z_slice_mm) & (zs.max(axis=1) >= z_slice_mm)
        tri_h = tri[hit]
        ref_h = ref[hit]
        # Project each intersected tet's 3 vertices closest to z_slice_mm for crisp native faces
        z_err = np.abs(vtx[tri_h, 2] - z_slice_mm)
        order = np.argsort(z_err, axis=1)[:, :3]
        rows = np.arange(len(tri_h))[:, None]
        faces = tri_h[rows, order]
        # Color order: 1=skull, 2=brain, 3=scalp, 4=CSF
        cmap = ListedColormap(["#1E293B", "#475569", "#CBD5E1", "#38BDF8"])
        ax.set_facecolor("#090D16")
        ax.tripcolor(
            vtx[:, 0],
            vtx[:, 1],
            faces,
            facecolors=ref_h - 1,
            cmap=cmap,
            vmin=0,
            vmax=3,
            shading="flat",
            edgecolors="none",
        )
        # Draw subtle outer scalp contour & legend note
        ax.set_xlim(-92, 92)
        ax.set_ylim(-118, 118)
        ax.text(
            0.03, 0.96, "SAH262 Native Mesh (Scalp / Skull / CSF / Brain)",
            transform=ax.transAxes, fontsize=7.2, color="#E2E8F0", va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0F172A", alpha=0.78, edgecolor="none"),
        )
        return

    if ds.mode == "thorax" and DEFAULT_EIDORS_THORAX.exists():
        m = sio.loadmat(DEFAULT_EIDORS_THORAX, squeeze_me=True)
        s_mm = 160.0
        pic_img = np.asarray(m["pic"]["img"].item(), dtype=np.float32)
        pic_x = np.asarray(m["pic"]["X"].item(), dtype=np.float64) * s_mm
        pic_y = np.asarray(m["pic"]["Y"].item(), dtype=np.float64) * s_mm
        bnd = np.asarray(m["boundary"], dtype=np.float64) * s_mm
        llung = np.asarray(m["left_lung"], dtype=np.float64) * s_mm
        rlung = np.asarray(m["right_lung"], dtype=np.float64) * s_mm
        ax.set_facecolor("#090D16")
        ax.imshow(
            pic_img,
            cmap="gray",
            origin="lower",
            extent=[pic_x[0], pic_x[1], pic_y[0], pic_y[1]],
            interpolation="bilinear",
        )
        ax.plot(bnd[:, 0], bnd[:, 1], color="#38BDF8", lw=1.2, alpha=0.75)
        ax.plot(llung[:, 0], llung[:, 1], color="#22D3EE", lw=1.1, ls="--", alpha=0.8)
        ax.plot(rlung[:, 0], rlung[:, 1], color="#22D3EE", lw=1.1, ls="--", alpha=0.8)
        ax.set_xlim(pic_x[0], pic_x[1])
        ax.set_ylim(pic_y[0], pic_y[1])
        return

    # Smooth vector limb anatomy (skin/fat, muscle, tibia, fibula)
    ax.set_facecolor("#090D16")
    ax.add_patch(Ellipse((0, 0), 128, 116, facecolor="#CBD5E1", edgecolor="#94A3B8", lw=1.5))
    ax.add_patch(Ellipse((0, 0), 110, 98, facecolor="#64748B", edgecolor="#475569", lw=1.2))
    ax.add_patch(Circle((11.0, -10.0), 14.5, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=1.2))
    ax.add_patch(Circle((-18.0, -14.0), 7.5, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=1.2))
    ax.text(
        0.03, 0.96, "Anatomi Ekstremitas (Skin-Fat / Muscle / Tibia-Fibula)",
        transform=ax.transAxes, fontsize=7.2, color="#E2E8F0", va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#0F172A", alpha=0.78, edgecolor="none"),
    )
    ax.set_xlim(-76, 76)
    ax.set_ylim(-70, 70)


def render_mode_dashboard(
    ds: Gate0Dataset,
    art: MultiModeArtifacts,
    out_png: Path,
    sample_rank: int = 0,
) -> Path:
    """Render a crisp 3-panel Ground-Truth Anatomy vs QUICK-EIT comparison figure."""
    te_idx = art.test_indices
    te_pos_local = np.where(ds.label_bin[te_idx] == 1)[0]
    # Pick a clean representative positive sample (high anomaly score & close sector)
    if len(te_pos_local):
        scores = art.test_preds_int8["bin"][te_pos_local]
        pred_secs = np.argmax(art.test_preds_int8["s8"][te_pos_local], axis=1)
        true_secs = ds.sector8[te_idx[te_pos_local]]
        good = np.where(pred_secs == true_secs)[0]
        if len(good):
            best = good[int(np.argmax(scores[good]))]
            pick_local = int(te_pos_local[best])
        else:
            pick_local = int(te_pos_local[int(np.argmax(scores))])
    else:
        pick_local = 0
    g_idx = int(te_idx[pick_local])

    p_anom = float(art.test_preds_int8["bin"][pick_local])
    s8_probs = art.test_preds_int8["s8"][pick_local]
    pred_sec = int(np.argmax(s8_probs))
    true_sec = int(ds.sector8[g_idx])
    lx, ly, lz, lr = ds.lesion_xyz_r[g_idx]

    ext = ds.extent_mm if ds.extent_mm is not None else np.array([-100.0, 100.0, -100.0, 100.0])
    cx_ref = 0.5 * (ext[0] + ext[1])
    cy_ref = 0.5 * (ext[2] + ext[3])
    pred_xy = art.test_preds_int8["xy"][pick_local] * art.xy_scale_mm + np.array([cx_ref, cy_ref])
    pe_sample_mm = float(np.hypot(pred_xy[0] - lx, pred_xy[1] - ly))

    th_key = "shape_max95_Mval" if "shape_max95_Mval" in art.thresholds else "val_th_95"
    th_val = float(art.thresholds[th_key])
    status_str = "ANOMALI TERDETEKSI" if p_anom >= th_val else "NORMAL"
    status_col = "#DC2626" if p_anom >= th_val else "#059669"

    fig = plt.figure(figsize=(15.0, 5.4), dpi=200, facecolor="#F8FAFC")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.12, 1.0], wspace=0.22, left=0.045, right=0.97, top=0.83, bottom=0.10)

    fig.suptitle(
        f"QUICK-EIT Multi-Area — {MODE_TITLES.get(ds.mode, ds.mode)}",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.955,
    )
    fig.text(
        0.5,
        0.898,
        f"Unseen Test Subject #{int(ds.subject_id[g_idx])}  •  Protocol: {ds.protocol} (10+100 kHz fdEIT)  •  "
        f"TinyML: CircCNN_shared_H8 ({art.metrics['int8_bytes_est']/1024:.2f} KiB est. int8)",
        ha="center",
        fontsize=9.3,
        color="#475569",
    )

    # --- Panel 1: Crisp Native Mesh / CT Slice + Smooth Lesion & EIT Pinpoint ---
    ax1 = fig.add_subplot(gs[0, 0])
    _plot_smooth_anatomy(ax1, ds, z_slice_mm=float(lz) if ds.mode == "cranial" else 18.0)

    # Smooth true lesion circle (zero jagged grid!)
    ax1.add_patch(
        Circle((lx, ly), lr, facecolor="#EF4444", edgecolor="#FEF08A", lw=2.0, alpha=0.45, zorder=5)
    )
    ax1.scatter([lx], [ly], c="#EF4444", s=55, marker="o", edgecolors="white", linewidths=1.2, label="Ground Truth Lesi", zorder=6)
    ax1.scatter([pred_xy[0]], [pred_xy[1]], c="#38BDF8", s=135, marker="*", edgecolors="#0F172A", linewidths=0.9, label="Prediksi QUICK-EIT", zorder=7)
    ax1.plot([lx, pred_xy[0]], [ly, pred_xy[1]], color="#FACC15", ls="--", lw=1.5, zorder=6)
    ax1.set_title("1. Irisan Mesh / CT Asli vs Prediksi EIT", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
    ax1.set_xlabel("X (mm)", fontsize=8.5)
    ax1.set_ylabel("Y (mm)", fontsize=8.5)
    ax1.legend(loc="lower left", fontsize=7.6, framealpha=0.90)
    ax1.set_aspect("equal")

    # --- Panel 2: 8-Sector Probability Radar ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#FFFFFF")
    max_p = max(float(np.max(s8_probs)), 1e-6)
    for s in range(8):
        a0 = s * 45.0
        a1 = (s + 1) * 45.0
        frac = float(s8_probs[s]) / max_p
        color = "#0284C7" if s == pred_sec else "#94A3B8"
        alpha = 0.20 + 0.70 * frac
        ax2.add_patch(Wedge((0.0, 0.0), 0.88, a0, a1, facecolor=color, edgecolor="#E2E8F0", linewidth=1.2, alpha=alpha))
        mid_rad = np.deg2rad(a0 + 22.5)
        ax2.text(
            0.58 * np.cos(mid_rad),
            0.58 * np.sin(mid_rad),
            f"S{s}\n{100*s8_probs[s]:.0f}%",
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold" if s == pred_sec else "normal",
            color="#0F172A",
        )
    if true_sec >= 0:
        ax2.add_patch(
            Wedge(
                (0.0, 0.0), 0.96, true_sec * 45.0, (true_sec + 1) * 45.0,
                width=0.06, facecolor="#EF4444", edgecolor="none", alpha=0.95,
            )
        )
    for e in range(16):
        ea = e * (2 * np.pi / 16)
        ax2.scatter([1.03 * np.cos(ea)], [1.03 * np.sin(ea)], s=22, color="#334155")
    ax2.add_patch(Circle((0, 0), 0.24, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.0))
    ax2.text(0, 0, f"Pred: S{pred_sec}\nTrue: S{true_sec}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax2.set_xlim(-1.18, 1.18)
    ax2.set_ylim(-1.18, 1.18)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title("2. Radar 8-Sektor TinyML (Merah = Sektor Asli)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)

    # --- Panel 3: Triage Decision & Unseen Benchmark Card ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#FFFFFF")
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis("off")

    ax3.text(
        0.5, 0.92, status_str, ha="center", va="center", fontsize=11.5, fontweight="bold",
        color="white", bbox=dict(boxstyle="round,pad=0.45", facecolor=status_col, edgecolor="none"),
    )
    m = art.metrics
    lines = [
        ("Sampel Uji Ini (Unseen):", f"Subjek #{int(ds.subject_id[g_idx])}"),
        ("Skor Anomali (int8_sim):", f"{p_anom:.3f}  (th={th_val:.3f})"),
        ("Sektor Prediksi vs Asli:", f"S{pred_sec}  vs  S{true_sec}"),
        ("Error Posisi Sampel:", f"{pe_sample_mm:.1f} mm  (r={lr:.1f} mm)"),
        ("──────────────────────", ""),
        ("Ringkasan Test Unseen:", f"N={m['n_test_unseen']} sampel"),
        ("1. AUROC (int8_sim):", f"{m['test_auroc_int8_sim']:.3f}"),
        ("2. Recall / Spec:", f"{m['test_recall_at_cal_th']:.2f} / {m['test_spec_at_cal_th']:.2f}"),
        ("3. Sektor-8 (tepat / ±1):", f"{100*m['test_sector8_acc']:.1f}% / {100*m['test_sector8_pm1_acc']:.1f}%"),
        ("   Median Error Posisi:", f"{m['test_pe_median_mm']:.1f} mm"),
        ("   Ukuran TinyML:", f"{m['int8_bytes_est']/1024:.2f} KiB ({m['macs_est']:,} MACs)"),
    ]
    y = 0.78
    for k, v in lines:
        if v == "":
            ax3.text(0.05, y, k, fontsize=8.5, color="#CBD5E1", family="monospace")
            y -= 0.055
        else:
            ax3.text(0.05, y, k, fontsize=8.5, color="#475569", fontweight="bold" if k.startswith(("1.", "2.", "3.")) else "normal")
            ax3.text(0.95, y, v, fontsize=8.5, color="#0F172A", ha="right", fontweight="bold")
            y -= 0.068

    ax3.text(
        0.5, 0.03,
        "Scope: IN_SILICO_3D_CEM • ESTIMATED_INT8_BYTES • SIMULATED_INT8_EVAL",
        ha="center", fontsize=6.8, color="#64748B",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QUICK-EIT Multi-Area pipeline & smooth MRI-vs-EIT visual demo.")
    parser.add_argument("--mode", default="all", choices=("all", "cranial", "extremity", "thorax"))
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "eidors_pipeline" / "data")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "eidors_pipeline" / "demo_outputs")
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    modes = ("cranial", "extremity", "thorax") if args.mode == "all" else (args.mode,)
    png_dir = args.out_dir / "legacy_multimode"
    png_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Dict] = {}

    for m in modes:
        ds_path = args.data_dir / f"{m}_gate0.npz"
        ds = load_gate0_dataset(ds_path)
        art = train_and_evaluate_mode(ds, epochs=args.epochs, seed=args.seed)
        png_path = render_mode_dashboard(ds, art, png_dir / f"demo_{m}_mri_vs_eit.png")
        summary[m] = art.metrics
        mt = art.metrics
        print(
            f"[DEMO | {m:9s}] AUROC={mt['test_auroc_int8_sim']:.3f} | "
            f"Rec/Spec={mt['test_recall_at_cal_th']:.2f}/{mt['test_spec_at_cal_th']:.2f} | "
            f"Sec8={100*mt['test_sector8_acc']:.1f}% (±1: {100*mt['test_sector8_pm1_acc']:.1f}%) | "
            f"PE_med={mt['test_pe_median_mm']:.1f} mm | {mt['int8_bytes_est']/1024:.2f} KiB -> {png_path}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "multimode_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {args.out_dir / 'multimode_summary.json'}")


if __name__ == "__main__":
    main()
