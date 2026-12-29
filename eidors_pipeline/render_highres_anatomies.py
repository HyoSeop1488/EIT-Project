#!/usr/bin/env python3
"""Render high-resolution (native / sub-mm to 2 mm) real 3D anatomy slices & slabs.

Produces razor-sharp anatomical cross-sections (~150-221 px per axis) directly from:
  1. cranial           — UCLH SAH262.mat                  (1.0 mm, ~165x225)
  2. thorax            — Zenodo 11047831 Torso MSH        (2.0 mm, ~215x145)
  3. breast            — Zenodo 5887359 PHENOMENO MRI     (0.7 mm NATIVE, 221x197)
  4. extremity_calf    — BodyParts3D STLs                 (0.8 mm, ~160x180)
  5. extremity_thigh   — BodyParts3D STLs                 (1.0 mm, ~185x195)
  6. extremity_forearm — BodyParts3D STLs                 (0.6 mm, ~195x200)

Also saves HR belt-plane `anatomy_slice` + `xs`/`ys` to `eidors_pipeline/data/anatomies_hr/`
for crisp Gate 0 `anatomy_slice` / `mask_3d` overlays and DL (Lapis 3) inputs.
"""

from __future__ import annotations

import pathlib
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from scipy import ndimage
import scipy.io as sio
from scipy.spatial import cKDTree

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import prepare_real_anatomies as pra

OUT_HR_DIR = pathlib.Path(__file__).resolve().parent / "data" / "anatomies_hr"
OUT_PLOT = pathlib.Path(__file__).resolve().parent / "demo_outputs" / "real_anatomies_overview_hr.png"


def hr_cranial(spacing_mm: float = 1.0, z_belt: float = 18.0) -> Dict[str, np.ndarray]:
    """High-res SAH262.mat slice using exact tetrahedron centroid KDTree + hole fill."""
    m = sio.loadmat(str(pra.SAH262_PATH), squeeze_me=True)
    vtx = np.asarray(m["vtx"], dtype=np.float64)
    tri = np.asarray(m["tri"], dtype=np.int64) - 1
    ref = np.asarray(m["materials"]["ref"].item(), dtype=np.uint8).reshape(-1)
    # Keep elements near belt plane (smooth & exact)
    cents = vtx[tri].mean(axis=1)
    keep = (cents[:, 2] >= z_belt - 6.0) & (cents[:, 2] <= z_belt + 6.0)
    cents, ref = cents[keep], ref[keep]

    pad = 8.0
    xs = np.arange(cents[:, 0].min() - pad, cents[:, 0].max() + pad + 1e-6, spacing_mm)
    ys = np.arange(cents[:, 1].min() - pad, cents[:, 1].max() + pad + 1e-6, spacing_mm)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    pts = np.column_stack([XX.ravel(), YY.ravel(), np.full(XX.size, z_belt)])

    tree = cKDTree(cents)
    dists, idxs = tree.query(pts, k=1)
    sl = np.where(dists <= 3.2, ref[idxs], 0).astype(np.uint8).reshape(len(xs), len(ys))
    # Fill tiny internal pinholes inside the skull/brain with brain (2)
    filled = ndimage.binary_fill_holes(sl > 0)
    sl[filled & (sl == 0)] = 2
    # Gentle morphological mode smoothing to remove isolated 1-px tet-boundary speckles
    sl = _smooth_labels_2d(sl, radius=1)
    return {
        "slice": sl, "xs": xs, "ys": ys, "z_mm": np.float64(z_belt),
        "spacing_mm": np.float64(spacing_mm),
        "label_names": np.array(["air", "skull", "brain", "scalp", "CSF"]),
        "provenance": np.array("UCLH_SAH262_MAT_HR"),
    }


def hr_thorax(spacing_mm: float = 2.0, z_belt: float = 1235.0) -> Dict[str, np.ndarray]:
    """High-res slice directly from Torso with organs.msh (6.37M tets, 2 mm)."""
    vol, xs, ys, zs, iz = pra.parse_torso_msh_to_volume(
        pra.TORSO_MSH_PATH,
        spacing_mm=spacing_mm,
        z_min=z_belt - 4.0,
        z_max=z_belt + 4.0,
    )
    sl = vol[:, :, iz]
    # Keep only the main torso connected component (removes outer tet-centroid speckles)
    lbl_cc, n_cc = ndimage.label(sl > 0)
    if n_cc > 1:
        sizes_cc = ndimage.sum(sl > 0, lbl_cc, index=np.arange(1, n_cc + 1))
        sl = np.where(lbl_cc == (int(np.argmax(sizes_cc)) + 1), sl, 0).astype(np.uint8)
    filled = ndimage.binary_fill_holes(sl > 0)
    sl[filled & (sl == 0)] = 1
    sl = _smooth_labels_2d(sl, radius=1)
    return {
        "slice": sl, "xs": xs, "ys": ys, "z_mm": np.float64(zs[iz]),
        "spacing_mm": np.float64(spacing_mm),
        "label_names": np.array(["air", "body", "lung_left", "lung_right", "heart_wall", "blood_vessels"]),
        "provenance": np.array("ZENODO_11047831_TORSO_MSH_HR"),
    }


def hr_breast() -> Dict[str, np.ndarray]:
    """Full native resolution (0.7 x 0.7 mm, 221x197) PHENOMENO Breast MRI slice."""
    raw = sio.loadmat(str(pra.BREAST_MAT_PATH))["box_breast"]
    tum_idx = np.argwhere(raw == 64)
    iz = int(np.round(tum_idx[:, 2].mean()))
    b = raw[:, :, iz]
    sl = np.zeros(b.shape, dtype=np.uint8)
    sl[b == 108] = 1   # skin
    sl[b == -152] = 2  # adipose
    sl[b == 42] = 3    # glandular
    sl[b == 64] = 4    # real IDC tumor
    xs = (np.arange(sl.shape[0]) - sl.shape[0] / 2.0) * 0.7
    ys = (np.arange(sl.shape[1]) - sl.shape[1] / 2.0) * 0.7
    return {
        "slice": sl, "xs": xs, "ys": ys, "z_mm": np.float64((iz - raw.shape[2] / 2.0) * 0.8),
        "spacing_mm": np.float64(0.7),
        "label_names": np.array(["air", "skin", "adipose", "glandular", "tumor_real"]),
        "provenance": np.array("ZENODO_5887359_PHENOMENO_NATIVE_0.7MM"),
    }


def _hr_stl_slice(
    skin_tris: np.ndarray,
    z_belt: float,
    spacing_mm: float,
    skin_thick_mm: float,
    overlay_groups: List[Tuple[int, List[np.ndarray], int]],
    *,
    use_contour_fill_skin: bool = False,
    crop_bbox: Tuple[float, float, float, float] | None = None,
    skin_close_iters: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    hit = (skin_tris[:, :, 2].min(axis=1) <= z_belt + 3.0) & (skin_tris[:, :, 2].max(axis=1) >= z_belt - 3.0)
    skin_c = skin_tris[hit]
    pts = skin_c.reshape(-1, 3)
    if crop_bbox is not None:
        x_lo, x_hi, y_lo, y_hi = crop_bbox
    else:
        x_lo, x_hi = float(pts[:, 0].min()) - 6.0, float(pts[:, 0].max()) + 6.0
        y_lo, y_hi = float(pts[:, 1].min()) - 6.0, float(pts[:, 1].max()) + 6.0

    xs = np.arange(x_lo, x_hi + 1e-6, spacing_mm)
    ys = np.arange(y_lo, y_hi + 1e-6, spacing_mm)
    zs = np.array([z_belt], dtype=np.float64)

    if use_contour_fill_skin:
        m_skin = pra.voxelize_contour_fill_zslices(skin_c, xs, ys, zs, close_iters=skin_close_iters)[:, :, 0]
    else:
        m_skin = pra.voxelize_closed_stl_zslices(skin_c, xs, ys, zs)[:, :, 0]
        lbl, n = ndimage.label(m_skin)
        if n > 1:
            sizes = ndimage.sum(m_skin, lbl, index=np.arange(1, n + 1))
            m_skin = lbl == (int(np.argmax(sizes)) + 1)

    m_inner = ndimage.binary_erosion(m_skin, iterations=max(1, int(round(skin_thick_mm / spacing_mm))))
    sl = np.zeros(m_skin.shape, dtype=np.uint8)
    sl[m_skin] = 1
    sl[m_inner] = 2

    for lbl_id, tris_list, ci in overlay_groups:
        for tr in tris_list:
            if ci > 0:
                mm = pra.voxelize_contour_fill_zslices(tr, xs, ys, zs, close_iters=ci)[:, :, 0]
            else:
                mm = pra.voxelize_closed_stl_zslices(tr, xs, ys, zs)[:, :, 0]
            sl[mm & m_skin] = lbl_id

    return sl, xs, ys


def _smooth_labels_2d(sl: np.ndarray, radius: int = 1) -> np.ndarray:
    """Gentle median label smoothing preserving compartment boundaries."""
    return ndimage.median_filter(sl, size=2 * radius + 1).astype(np.uint8)


def hr_calf(spacing_mm: float = 0.8, z_belt: float = 280.0) -> Dict[str, np.ndarray]:
    skin_t = pra.load_binary_stl(pra.BP3D_DIR / "right_leg_skin_remesh25k.stl")
    muscles = [
        pra.load_binary_stl(pra.BP3D_DIR / fn)
        for fn in (
            "right_gastroc_medial_FMA45957.stl",
            "right_gastroc_lateral_FMA45960.stl",
            "right_soleus_FMA22558.stl",
            "right_tibialis_ant_FMA22544.stl",
        )
    ]
    bones = [
        pra.load_binary_stl(pra.BP3D_DIR / fn)
        for fn in ("right_tibia_FMA24477.stl", "right_fibula_FMA24480.stl")
    ]
    sl, xs, ys = _hr_stl_slice(skin_t, z_belt, spacing_mm, 3.5, [(4, muscles, 0), (3, bones, 0)])
    return {
        "slice": sl, "xs": xs, "ys": ys, "z_mm": np.float64(z_belt),
        "spacing_mm": np.float64(spacing_mm),
        "label_names": np.array(["air", "skin_fat", "tissue_bg", "bone_tibia_fibula", "calf_muscles"]),
        "provenance": np.array("BODYPARTS3D_RIGHT_CALF_HR"),
    }


def hr_thigh(spacing_mm: float = 1.0, z_belt: float = 610.0) -> Dict[str, np.ndarray]:
    skin_t = pra.load_binary_stl(pra.BP3D_DIR / "right_leg_skin_remesh25k.stl")
    femur = [pra.load_binary_stl(pra.BP3D_DIR / "right_femur_FMA24474.stl")]
    sl, xs, ys = _hr_stl_slice(skin_t, z_belt, spacing_mm, 5.5, [(3, femur, 0)])
    return {
        "slice": sl, "xs": xs, "ys": ys, "z_mm": np.float64(z_belt),
        "spacing_mm": np.float64(spacing_mm),
        "label_names": np.array(["air", "skin_fat", "muscle", "bone_femur"]),
        "provenance": np.array("BODYPARTS3D_RIGHT_THIGH_HR"),
    }


def hr_forearm(spacing_mm: float = 0.6, z_belt: float = 940.0) -> Dict[str, np.ndarray]:
    skin_all = pra.load_binary_stl(pra.BP3D_DIR / "full_body_skin_FMA7163.stl")
    keep = (
        (skin_all[:, :, 0].mean(axis=1) < -175.0)
        & (skin_all[:, :, 2].max(axis=1) >= z_belt - 6.0)
        & (skin_all[:, :, 2].min(axis=1) <= z_belt + 6.0)
    )
    skin_c = skin_all[keep]
    rad = pra.load_binary_stl(pra.BP3D_DIR / "right_radius_FMA23464.stl")
    uln = pra.load_binary_stl(pra.BP3D_DIR / "right_ulna_FMA23467.stl")
    br = pra.load_binary_stl(pra.BP3D_DIR / "right_brachioradialis_FMA38486.stl")
    bbox = (-285.0, -178.0, -132.0, -35.0)
    sl, xs, ys = _hr_stl_slice(
        skin_c,
        z_belt,
        spacing_mm,
        3.0,
        [(4, [br], 0), (3, [rad, uln], 0)],
        use_contour_fill_skin=True,
        crop_bbox=bbox,
        skin_close_iters=5,
    )
    return {
        "slice": sl, "xs": xs, "ys": ys, "z_mm": np.float64(z_belt),
        "spacing_mm": np.float64(spacing_mm),
        "label_names": np.array(["air", "skin_fat", "tissue_bg", "bone_radius_ulna", "brachioradialis"]),
        "provenance": np.array("BODYPARTS3D_RIGHT_FOREARM_HR"),
    }


def save_hr_plot(items: List[Tuple[str, Dict[str, np.ndarray]]]) -> pathlib.Path:
    palette = {
        "cranial": ["#0f172a", "#e5e7eb", "#60a5fa", "#f59e0b", "#38bdf8"],
        "thorax":  ["#0f172a", "#f59e0b", "#93c5fd", "#60a5fa", "#ef4444", "#b91c1c"],
        "breast":  ["#0f172a", "#f59e0b", "#fde68a", "#c084fc", "#ef4444"],
        "extremity_calf":    ["#0f172a", "#f59e0b", "#fb7185", "#f8fafc", "#be123c"],
        "extremity_thigh":   ["#0f172a", "#f59e0b", "#e11d48", "#f8fafc"],
        "extremity_forearm": ["#0f172a", "#f59e0b", "#fb7185", "#f8fafc", "#be123c"],
    }
    titles = {
        "cranial": "1. Cranial — UCLH SAH262.mat\n(Real 3D Human Head)",
        "thorax": "2. Thorax — Zenodo 11047831\n(BodyParts3D Torso + Lungs + Heart)",
        "breast": "3. Breast — Zenodo 5887359\n(PHENOMENO MRI Native 0.7 mm + Real Tumor)",
        "extremity_calf": "4a. Extremity: Calf (Betis)\n(BodyParts3D Skin + Tibia/Fibula + Muscles)",
        "extremity_thigh": "4b. Extremity: Thigh (Paha)\n(BodyParts3D Skin + Femur)",
        "extremity_forearm": "4c. Extremity: Forearm (Lengan Bawah)\n(BodyParts3D Skin + Radius/Ulna + Muscle)",
    }

    fig, axes = plt.subplots(2, 3, figsize=(17, 10.6), dpi=200)
    for ax, (key, d) in zip(axes.ravel(), items):
        sl = d["slice"].T
        xs, ys = d["xs"], d["ys"]
        names = list(d["label_names"])
        cols = palette[key][: len(names)]
        cmap = ListedColormap(cols)
        extent = [float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1])]
        ax.imshow(sl, origin="lower", extent=extent, cmap=cmap, vmin=0, vmax=len(names) - 1, interpolation="nearest")
        # Draw crisp subtle anatomical compartment contour lines
        for lid in range(1, len(names)):
            if np.any(sl == lid):
                ax.contour(
                    xs, ys, (sl == lid).astype(np.float32),
                    levels=[0.5], colors=["#1e293b"], linewidths=0.45, alpha=0.55,
                )
        ax.set_title(
            f"{titles[key]}\n{d['slice'].shape[0]}×{d['slice'].shape[1]} px @ {float(d['spacing_mm']):.1f} mm/px (z = {float(d['z_mm']):.1f} mm)",
            fontsize=9.8, fontweight="bold",
        )
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_aspect("equal")
        patches = [Patch(facecolor=cols[i], edgecolor="#334155", label=names[i]) for i in range(1, len(names))]
        ax.legend(handles=patches, loc="lower right", fontsize=7.5, framealpha=0.90)

    fig.suptitle(
        "QUICK-EIT Gate 0 — High-Resolution Real 3D Anatomical Cross-Sections (Belt Plane)",
        fontsize=14.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PLOT, dpi=200)
    plt.close(fig)
    return OUT_PLOT


def main() -> None:
    OUT_HR_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("cranial", hr_cranial),
        ("thorax", hr_thorax),
        ("breast", hr_breast),
        ("extremity_calf", hr_calf),
        ("extremity_thigh", hr_thigh),
        ("extremity_forearm", hr_forearm),
    ]
    built: List[Tuple[str, Dict[str, np.ndarray]]] = []
    for name, fn in jobs:
        t0 = time.perf_counter()
        d = fn()
        p = OUT_HR_DIR / f"{name}_hr.npz"
        np.savez_compressed(p, **d)
        u, c = np.unique(d["slice"], return_counts=True)
        print(f"  {name:18s} {d['slice'].shape[0]:3d}x{d['slice'].shape[1]:3d} @ {float(d['spacing_mm']):.1f} mm  ({time.perf_counter()-t0:4.1f}s)  labels={dict(zip(u.tolist(), c.tolist()))}")
        built.append((name, d))
    out = save_hr_plot(built)
    print(f"HR overview saved: {out}")


if __name__ == "__main__":
    main()
