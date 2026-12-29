#!/usr/bin/env python3
"""Render real 2D cross-section pathology & signal catalog directly from Gate 0 `.npz` files.

Pulls authentic rows (anatomy slice HR + exact lesion circle `(x,y,r)` from `lesion_xyz_r`
+ real 16-el positions + real `|dV_100k|/|V_ref|` % + real `10->100 kHz` phase) for ALL
6 anatomies covering the 4 modes, producing a crisp publication-grade 2x3 figure for
Doop Design Frame 10 & KTI Bab IV.
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Patch
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PIPE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = PIPE_DIR / "data" / "gate0_dual"
HR_DIR = PIPE_DIR / "data" / "anatomies_hr"
DIEL_PATH = REPO_ROOT / "configs" / "dielectric_multimode.json"
OUT_PNG = PIPE_DIR / "demo_outputs" / "gate0_pathologies_2d_samples.png"


def main() -> None:
    diel = json.loads(DIEL_PATH.read_text(encoding="utf-8"))
    palettes = {
        "cranial": ["#0f172a", "#e2e8f0", "#60a5fa", "#f59e0b", "#38bdf8"],
        "thorax":  ["#0f172a", "#fbbf24", "#93c5fd", "#60a5fa", "#ef4444", "#b91c1c"],
        "breast":  ["#0f172a", "#f59e0b", "#fde68a", "#c084fc", "#f43f5e"],
        "extremity_calf":    ["#0f172a", "#f59e0b", "#fb7185", "#f8fafc", "#be123c"],
        "extremity_thigh":   ["#0f172a", "#f59e0b", "#e11d48", "#f8fafc"],
        "extremity_forearm": ["#0f172a", "#f59e0b", "#fb7185", "#f8fafc", "#be123c"],
    }
    cases = [
        ("cranial",           "gate0_cranial_ring.npz",   "cranial",   1, "1. Cranial · Ring G2a\nhemorrhage_clotted (Resistive)"),
        ("thorax",            "gate0_thorax_ring.npz",    "thorax",    2, "2. Thorax · Ring G2a\npleural_effusion (Conductive)"),
        ("breast",            "gate0_breast_planar.npz",  "breast",    2, "3. Breast · Planar 4×4\nbreast_carcinoma (Conductive)"),
        ("extremity_calf",    "gate0_calf_ring.npz",      "extremity", 2, "4a. Calf (Betis) · Ring G2a\nhematoma_fresh (Conductive)"),
        ("extremity_thigh",   "gate0_thigh_ring.npz",     "extremity", 1, "4b. Thigh (Paha) · Ring G2a\nhematoma_clotted (Resistive)"),
        ("extremity_forearm", "gate0_forearm_planar.npz", "extremity", 3, "4c. Forearm (Lengan) · Planar 4×4\nsoft_tissue_edema (Conductive)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17.2, 10.6), dpi=200)
    print("=== REAL PER-PATHOLOGY STATS FROM GATE 0 NPZ FILES ===")
    for ax, (anat_key, fn, mode, target_pid, title_str) in zip(axes.ravel(), cases):
        d_hr = np.load(HR_DIR / f"{anat_key}_hr.npz")
        sl = d_hr["slice"].T
        xs, ys = d_hr["xs"], d_hr["ys"]
        names = list(d_hr["label_names"])
        cols = palettes[anat_key][: len(names)]
        cmap = ListedColormap(cols)
        extent = [float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1])]

        d = np.load(DATA_DIR / fn, allow_pickle=False)
        V10, V100 = d["V_10k"], d["V_100k"]
        R10, R100 = d["V_ref_10k"], d["V_ref_100k"]
        pid, sids, xyzr, el = d["pathology_id"], d["subject_id"], d["lesion_xyz_r"], d["el_xyz_mm"]

        # Pick median-contrast real row for target pathology on test_unseen (sid=4) if possible
        cand = np.where((pid == target_pid) & (sids == 4))[0]
        if len(cand) == 0:
            cand = np.where(pid == target_pid)[0]
        dv100 = V100[cand] - R100[sids[cand]]
        rel_pct = np.linalg.norm(dv100, axis=1) / np.linalg.norm(R100[sids[cand]], axis=1) * 100.0
        med_k = int(np.argmin(np.abs(rel_pct - np.median(rel_pct))))
        row = int(cand[med_k])
        lx, ly, lz, lr = xyzr[row]
        dv10_r = V10[row] - R10[sids[row]]
        dv100_r = V100[row] - R100[sids[row]]
        ph_deg = float(np.degrees(np.angle(np.vdot(dv10_r, dv100_r))))

        # Lookup pathology name & dielectric specs
        p_spec = next((v for k, v in diel["modes"][mode]["pathologies"].items() if int(v["id"]) == target_pid), {})
        p_key = next((k for k, v in diel["modes"][mode]["pathologies"].items() if int(v["id"]) == target_pid), "?")
        print(f"  {fn:28s} {p_key:22s} row#{row:3d} r={lr:4.1f}mm |dV100|={rel_pct[med_k]:6.4f}% phase={ph_deg:+6.2f}° f1={p_spec.get('f1')} f2={p_spec.get('f2')}")

        # Draw crisp HR anatomy slice
        ax.imshow(sl, origin="lower", extent=extent, cmap=cmap, vmin=0, vmax=len(names) - 1, interpolation="nearest")
        for lid in range(1, len(names)):
            if np.any(sl == lid):
                ax.contour(xs, ys, (sl == lid).astype(np.float32), levels=[0.5], colors=["#1e293b"], linewidths=0.45, alpha=0.50)

        # Draw real inserted lesion (glowing outer ring + dashed core + crosshair)
        circ_fill = Circle((lx, ly), lr, facecolor="#facc15", edgecolor="#dc2626", linewidth=2.2, alpha=0.55, zorder=5)
        circ_edge = Circle((lx, ly), lr, facecolor="none", edgecolor="#991b1b", linestyle="--", linewidth=1.6, zorder=6)
        ax.add_patch(circ_fill)
        ax.add_patch(circ_edge)
        ax.plot([lx], [ly], marker="+", color="#7f1d1d", markersize=11, markeredgewidth=2.0, zorder=7)

        # Overlay real 16 electrode XY positions
        ax.scatter(el[:, 0], el[:, 1], s=42, c="#f8fafc", edgecolors="#0f172a", linewidths=1.1, zorder=8)
        if str(d["sensor_type"]) == "ring_g2a":
            # Mark alternating rings faintly
            ax.scatter(el[0::2, 0], el[0::2, 1], s=26, c="#0b4f8c", zorder=9)
            ax.scatter(el[1::2, 0], el[1::2, 1], s=26, c="#ea580c", zorder=9)
        else:
            ax.scatter(el[:, 0], el[:, 1], s=26, c="#0e7490", zorder=9)

        ax.set_title(
            f"{title_str}\nr = {lr:.1f} mm · |ΔV₁₀₀ₖ| = {rel_pct[med_k]:.3f}% · ∠10→100k = {ph_deg:+.1f}°",
            fontsize=9.6, fontweight="bold", color="#0f172a",
        )
        ax.set_xlabel("X (mm)", fontsize=8.5)
        ax.set_ylabel("Y (mm)", fontsize=8.5)
        ax.set_aspect("equal")
        leg = [Patch(facecolor="#facc15", edgecolor="#dc2626", label=f"Lesi asli (r={lr:.1f} mm)")]
        if str(d["sensor_type"]) == "ring_g2a":
            leg += [
                Patch(facecolor="#0b4f8c", edgecolor="#0f172a", label="Ring bawah (8 el)"),
                Patch(facecolor="#ea580c", edgecolor="#0f172a", label="Ring atas (8 el)"),
            ]
        else:
            leg += [Patch(facecolor="#0e7490", edgecolor="#0f172a", label="Patch 4×4 (16 el)")]
        ax.legend(handles=leg, loc="lower right", fontsize=7.0, framealpha=0.92)

    fig.suptitle(
        "QUICK-EIT Gate 0 — Contoh Render 2D Potongan Anatomi + Lesi Penyakit Asli (Dari File .npz)",
        fontsize=14, fontweight="bold", color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f"\nSAVED -> {OUT_PNG}")


if __name__ == "__main__":
    main()
