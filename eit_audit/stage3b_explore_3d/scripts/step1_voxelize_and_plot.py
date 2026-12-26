#!/usr/bin/env python3
"""Step 1B: Exact tag+1 voxelization (0=air, 1..6 = mesh tags 0..5) of WWU DUNEuro 3888381,
volume verification against exact tet mesh, and ortho slice plot (exp0).
"""
import json
import os
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import binary_fill_holes
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import sys
sys.path.insert(0, os.path.dirname(__file__))
from inspect_msh import parse_gmsh_msh, MSH_PATH, OUT_DIR

# Tentative mapping (verified visually in exp0 ortho slices and radial stats):
#   mesh tag 0 -> vox 1: scalp
#   mesh tag 1 -> vox 2: skull_compacta
#   mesh tag 2 -> vox 3: skull_spongiosa
#   mesh tag 3 -> vox 4: CSF
#   mesh tag 4 -> vox 5: gray_matter (GM)
#   mesh tag 5 -> vox 6: white_matter (WM)
TAG_LABELS = {
    0: "Air",
    1: "Scalp (t0)",
    2: "Skull compacta (t1)",
    3: "Skull spongiosa (t2)",
    4: "CSF (t3)",
    5: "Gray matter (t4)",
    6: "White matter (t5)",
}
CMAP_COLORS = [
    "#111118",  # 0 air
    "#e0a98f",  # 1 scalp
    "#f2eadc",  # 2 skull compacta
    "#c9975b",  # 3 skull spongiosa
    "#3aa0d8",  # 4 CSF
    "#9c6b8e",  # 5 GM
    "#eae2ea",  # 6 WM
]


def main():
    t0 = time.time()
    version, is_binary, phys_names, nodes_xyz, tet_nodes, tet_phys_tag = parse_gmsh_msh(MSH_PATH)

    n_tet = len(tet_nodes)
    vols_mm3 = np.empty(n_tet, dtype=np.float32)
    centroids_mm = np.empty((n_tet, 3), dtype=np.float32)
    max_r = np.empty(n_tet, dtype=np.float32)
    chunk = 500_000
    for i0 in range(0, n_tet, chunk):
        i1 = min(n_tet, i0 + chunk)
        p = nodes_xyz[tet_nodes[i0:i1]]
        c = p.mean(axis=1)
        centroids_mm[i0:i1] = c
        d2 = ((p - c[:, None, :]) ** 2).sum(axis=2)
        max_r[i0:i1] = np.sqrt(d2.max(axis=1))
        a = p[:, 1] - p[:, 0]
        b = p[:, 2] - p[:, 0]
        cc = p[:, 3] - p[:, 0]
        vols_mm3[i0:i1] = np.abs(np.einsum("ij,ij->i", a, np.cross(b, cc))) / 6.0

    # Check mesh edge/volume stats
    print(f"Tet circum-like max_r percentiles (mm): p50={np.percentile(max_r,50):.2f}, p95={np.percentile(max_r,95):.2f}, p99={np.percentile(max_r,99):.2f}, max={max_r.max():.2f}")

    # Shift tags by +1 so 0 is strictly outside air
    tet_lbl = (tet_phys_tag + 1).astype(np.uint8)
    head_center = np.average(centroids_mm, axis=0, weights=vols_mm3).astype(np.float32)

    # Also compute brain center (tags 4,5 -> lbl 5,6)
    m_brain = (tet_lbl >= 5)
    brain_center = np.average(centroids_mm[m_brain], axis=0, weights=vols_mm3[m_brain]).astype(np.float32)
    print(f"Head center (mm): {head_center.round(2)} | Brain center (mm): {brain_center.round(2)}")

    bb_min = nodes_xyz.min(axis=0)
    bb_max = nodes_xyz.max(axis=0)
    spacing = 2.0
    xs = np.arange(np.floor(bb_min[0]) - 2.0, np.ceil(bb_max[0]) + 2.01, spacing, dtype=np.float32)
    ys = np.arange(np.floor(bb_min[1]) - 2.0, np.ceil(bb_max[1]) + 2.01, spacing, dtype=np.float32)
    zs = np.arange(np.floor(bb_min[2]) - 2.0, np.ceil(bb_max[2]) + 2.01, spacing, dtype=np.float32)
    nx, ny, nz = len(xs), len(ys), len(zs)
    print(f"Voxelizing at {spacing} mm -> ({nx}, {ny}, {nz}) = {nx*ny*nz:,} voxels")

    tree = cKDTree(centroids_mm)
    vol = np.zeros((nx, ny, nz), dtype=np.uint8)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    xy_flat = np.column_stack([XX.ravel(), YY.ravel()])

    # Query k=1; if dist <= 1.2 mm definitely inside nearest tet, if dist > 12.0 mm definitely air.
    # For borderline dist in (1.2, 12.0], run exact barycentric test against k=12 nearest tets!
    t1 = time.time()
    n_exact = 0
    for iz, zv in enumerate(zs):
        pts = np.column_stack([xy_flat, np.full(len(xy_flat), zv, dtype=np.float32)])
        dists, idxs = tree.query(pts, k=1, workers=2)
        lbl = np.zeros(len(pts), dtype=np.uint8)
        fast_in = dists <= 1.0
        lbl[fast_in] = tet_lbl[idxs[fast_in]]
        # Borderline: dist between 1.0 and 10.0 mm
        border = np.where((dists > 1.0) & (dists <= 10.0))[0]
        if len(border) > 0:
            bpts = pts[border]
            _, kidxs = tree.query(bpts, k=12, workers=2)
            # Vectorized barycentric test for candidate j across 12 neighbors
            p0 = nodes_xyz[tet_nodes[kidxs, 0]]  # (M,12,3)
            e1 = nodes_xyz[tet_nodes[kidxs, 1]] - p0
            e2 = nodes_xyz[tet_nodes[kidxs, 2]] - p0
            e3 = nodes_xyz[tet_nodes[kidxs, 3]] - p0
            # det = e1 . (e2 x e3)
            c23 = np.cross(e2, e3)
            det = np.einsum("mki,mki->mk", e1, c23)
            r = bpts[:, None, :] - p0
            u = np.einsum("mki,mki->mk", r, c23) / np.where(np.abs(det) > 1e-12, det, 1.0)
            c31 = np.cross(e3, e1)
            v = np.einsum("mki,mki->mk", r, c31) / np.where(np.abs(det) > 1e-12, det, 1.0)
            c12 = np.cross(e1, e2)
            w = np.einsum("mki,mki->mk", r, c12) / np.where(np.abs(det) > 1e-12, det, 1.0)
            inside = (np.abs(det) > 1e-12) & (u >= -1e-4) & (v >= -1e-4) & (w >= -1e-4) & (u + v + w <= 1.0 + 1e-4)
            any_in = inside.any(axis=1)
            first_k = np.argmax(inside, axis=1)
            hits = np.where(any_in)[0]
            lbl[border[hits]] = tet_lbl[kidxs[hits, first_k[hits]]]
            n_exact += len(hits)
        vol[:, :, iz] = lbl.reshape(nx, ny)
    print(f"Voxelized in {time.time()-t1:.1f}s (exact barycentric hits: {n_exact:,})")

    # Verify voxel volumes vs exact tet volumes
    vox_vol_cm3 = (spacing ** 3) / 1000.0
    print("\n=== EXACT VOLUME CHECK (2.0 mm voxel grid vs tet mesh) ===")
    vol_check = []
    for lbl_id in range(1, 7):
        t = lbl_id - 1
        m_t = (tet_phys_tag == t)
        mesh_cm3 = float(vols_mm3[m_t].sum(dtype=np.float64)) / 1000.0
        vox_cm3 = float((vol == lbl_id).sum()) * vox_vol_cm3
        ratio = vox_cm3 / max(mesh_cm3, 1e-6)
        vol_check.append({
            "mesh_tag": t, "vox_label": lbl_id, "name": TAG_LABELS[lbl_id],
            "mesh_cm3": round(mesh_cm3, 2), "vox_cm3": round(vox_cm3, 2), "ratio": round(ratio, 4)
        })
        print(f"  vox={lbl_id} (tag={t}) {TAG_LABELS[lbl_id]:22s}: mesh={mesh_cm3:7.1f} cm3 | vox={vox_cm3:7.1f} cm3 | ratio={ratio:.4f}")

    # Find candidate clean axial belt z-slices above eyes/orbits/sinuses!
    # Check per-z: (a) how many compartments appear, (b) outer loop closure, (c) brain cross-section area,
    # (d) whether skull forms a closed ring around CSF+brain without sinus air cavities.
    print("\n=== AXIAL Z-SLICE SCAN (for clean 16-electrode belt plane) ===")
    for zv in range(10, 105, 5):
        iz = int(np.argmin(np.abs(zs - zv)))
        sl = vol[:, :, iz]
        head_mask = (sl > 0)
        brain_mask = (sl >= 5)
        skull_mask = (sl == 2) | (sl == 3)
        csf_mask = (sl == 4)
        if not head_mask.any():
            continue
        # Check interior air holes inside filled head (sinuses/orbits/ear canals!)
        filled = binary_fill_holes(head_mask)
        n_holes = int((filled & (~head_mask)).sum())
        brain_cm2 = float(brain_mask.sum()) * (spacing ** 2) / 100.0
        skull_cm2 = float(skull_mask.sum()) * (spacing ** 2) / 100.0
        csf_cm2 = float(csf_mask.sum()) * (spacing ** 2) / 100.0
        # AP & LR spans of head
        ixs, iys = np.where(head_mask)
        dx = float(xs[ixs.max()] - xs[ixs.min()]) + spacing
        dy = float(ys[iys.max()] - ys[iys.min()]) + spacing
        print(f"  z={zs[iz]:5.1f} mm | dx={dx:5.1f} dy={dy:5.1f} mm | holes={n_holes:3d} | "
              f"skull={skull_cm2:4.1f} csf={csf_cm2:4.1f} brain={brain_cm2:5.1f} cm2")

    # Save fixed voxel cache
    cache_path = os.path.join(OUT_DIR, "results", "duneuro_6c_vox2mm.npz")
    np.savez_compressed(
        cache_path,
        vol=vol, xs=xs, ys=ys, zs=zs,
        spacing=np.float32(spacing),
        head_center=head_center,
        brain_center=brain_center,
    )
    print(f"Saved {cache_path} ({os.path.getsize(cache_path)/1e6:.3f} MB)")

    # Update msh_inspection.json with volume check
    meta_path = os.path.join(OUT_DIR, "results", "msh_inspection.json")
    with open(meta_path) as f:
        meta = json.load(f)
    meta["voxel_volume_check"] = vol_check
    meta["brain_center_mm"] = [round(float(x), 2) for x in brain_center]
    meta["label_convention"] = "vox_label = mesh_tag + 1 (0=Air)"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Generate exp0_duneuro_6c_ortho_slices.png using brain center x, y and z=50 mm (mid-cerebral preview)
    z_belt_preview = 50.0
    ix_c = int(np.argmin(np.abs(xs - brain_center[0])))
    iy_c = int(np.argmin(np.abs(ys - brain_center[1])))
    iz_c = int(np.argmin(np.abs(zs - z_belt_preview)))

    cmap = ListedColormap(CMAP_COLORS)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), dpi=150)

    # Axial (X-Y at z=z_belt_preview)
    ax = axes[0]
    im = ax.imshow(vol[:, :, iz_c].T, origin="lower", cmap=cmap, vmin=0, vmax=6,
                   extent=[xs[0], xs[-1], ys[0], ys[-1]], interpolation="nearest")
    ax.axvline(xs[ix_c], color="#ff4444", ls="--", lw=0.8, alpha=0.8)
    ax.axhline(ys[iy_c], color="#44ff44", ls="--", lw=0.8, alpha=0.8)
    ax.set_title(f"Axial (z = {zs[iz_c]:.1f} mm)")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")

    # Coronal (Y-Z at x=xs[ix_c])
    ax = axes[1]
    ax.imshow(vol[ix_c, :, :].T, origin="lower", cmap=cmap, vmin=0, vmax=6,
              extent=[ys[0], ys[-1], zs[0], zs[-1]], interpolation="nearest")
    ax.axhline(zs[iz_c], color="#ffff44", ls="--", lw=1.2, label=f"Belt z={zs[iz_c]:.0f} mm")
    ax.axvline(ys[iy_c], color="#44ff44", ls="--", lw=0.8, alpha=0.8)
    ax.set_title(f"Coronal (x = {xs[ix_c]:.1f} mm)")
    ax.set_xlabel("Y (mm)")
    ax.set_ylabel("Z (mm)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.85)

    # Sagittal (X-Z at y=ys[iy_c])
    ax = axes[2]
    ax.imshow(vol[:, iy_c, :].T, origin="lower", cmap=cmap, vmin=0, vmax=6,
              extent=[xs[0], xs[-1], zs[0], zs[-1]], interpolation="nearest")
    ax.axhline(zs[iz_c], color="#ffff44", ls="--", lw=1.2, label=f"Belt z={zs[iz_c]:.0f} mm")
    ax.axvline(xs[ix_c], color="#ff4444", ls="--", lw=0.8, alpha=0.8)
    ax.set_title(f"Sagittal (y = {ys[iy_c]:.1f} mm)")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Z (mm)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.85)

    handles = [Patch(facecolor=CMAP_COLORS[k], edgecolor="#333333", label=TAG_LABELS[k]) for k in range(1, 7)]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("WWU DUNEuro 3888381 — 6-Compartment MRI Head Mesh (2.0 mm voxel preview)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])

    out_png = os.path.join(OUT_DIR, "plots", "exp0_duneuro_6c_ortho_slices.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png} ({os.path.getsize(out_png)/1e3:.1f} KB) | total time {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
