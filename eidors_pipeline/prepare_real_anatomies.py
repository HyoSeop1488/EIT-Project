#!/usr/bin/env python3
"""Prepare standardized 3D real-anatomy volumes for all 4 QUICK-EIT modes.

100% real anatomical geometries (zero synthetic cylinders/ellipsoids):
  1. cranial           — UCLH SAH262.mat (skull, brain, scalp, CSF)
  2. thorax            — Zenodo 11047831 / BodyParts3D `Torso with organs.msh`
                         (body/muscle, left lung, right lung, heart wall, blood/vessels)
  3. breast            — Zenodo 5887359 / PHENOMENO `Breast3DMatrix.mat`
                         (skin, adipose, glandular, real IDC tumor)
  4. extremity_calf    — BodyParts3D right leg skin + tibia + fibula + calf muscles
  5. extremity_thigh   — BodyParts3D right leg skin + femur
  6. extremity_forearm — BodyParts3D cropped right arm skin + radius + ulna + brachioradialis

Outputs compact labeled 3D volumes to `eidors_pipeline/data/anatomies/<name>.npz`
(gitignored) plus a 2x3 axial overview figure for visual QA.
"""

from __future__ import annotations

import pathlib
import struct
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import scipy.io as sio
from scipy import ndimage
from scipy.spatial import cKDTree

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_DIR = pathlib.Path(__file__).resolve().parent / "raw_external"
OUT_ANAT_DIR = pathlib.Path(__file__).resolve().parent / "data" / "anatomies"
OUT_PLOT_DIR = pathlib.Path(__file__).resolve().parent / "demo_outputs"

SAH262_PATH = pathlib.Path(r"C:\Users\LENOVO\Documents\MATLAB\SAH262.mat")
TORSO_MSH_PATH = RAW_DIR / "torso_11047831_msh" / "msh" / "Torso with organs.msh"
BREAST_MAT_PATH = (
    RAW_DIR
    / "breast_5887359"
    / "PHENOMENO_Breast_phantom_model_2021-09-12_V1"
    / "Breast3DMatrix.mat"
)
BP3D_DIR = RAW_DIR / "bp3d_extremity"


def load_binary_stl(path: pathlib.Path) -> np.ndarray:
    """Load triangles `(ntri, 3, 3)` float32 from a binary STL file."""
    data = path.read_bytes()
    ntri = struct.unpack("<I", data[80:84])[0]
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    arr = np.frombuffer(data, dtype=dt, count=ntri, offset=84)
    return arr["v"].astype(np.float64)


def voxelize_closed_stl_zslices(
    tris: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
) -> np.ndarray:
    """Fill interior of a closed triangle mesh on `(len(xs), len(ys), len(zs))` grid.

    Uses exact triangle-plane intersections at each z slice followed by vectorized
    X-scanline even-odd parity. Works cleanly even on open-ended limbs as long as
    the slice z stays strictly inside the tube.
    """
    nx, ny, nz = len(xs), len(ys), len(zs)
    mask = np.zeros((nx, ny, nz), dtype=bool)
    z0_t = tris[:, :, 2].min(axis=1)
    z1_t = tris[:, :, 2].max(axis=1)

    for iz, z in enumerate(zs):
        # Slightly nudge z to avoid lying exactly on a triangle vertex plane
        zq = float(z) + 1e-4
        hit = (z0_t <= zq) & (z1_t >= zq)
        if not np.any(hit):
            continue
        t = tris[hit]  # (K, 3, 3)
        # Collect intersection segments (p0, p1) in XY for each crossed triangle
        edges = ((0, 1), (1, 2), (2, 0))
        pts_list = []
        for a, b in edges:
            za = t[:, a, 2] - zq
            zb = t[:, b, 2] - zq
            cross = (za < 0.0) != (zb < 0.0)
            pts = np.full((t.shape[0], 2), np.nan, dtype=np.float64)
            if np.any(cross):
                alpha = za[cross] / (za[cross] - zb[cross])
                pts[cross, 0] = t[cross, a, 0] + alpha * (t[cross, b, 0] - t[cross, a, 0])
                pts[cross, 1] = t[cross, a, 1] + alpha * (t[cross, b, 1] - t[cross, a, 1])
            pts_list.append(pts)
        # Each triangle crossed by zq has exactly 2 valid edge crossings
        stacked = np.stack(pts_list, axis=1)  # (K, 3, 2)
        valid = np.isfinite(stacked[:, :, 0])
        cnt = valid.sum(axis=1)
        ok = cnt == 2
        if not np.any(ok):
            continue
        st = stacked[ok]
        va = valid[ok]
        # Extract the two valid endpoints per row
        idx_first = va.argmax(axis=1)
        idx_last = 2 - va[:, ::-1].argmax(axis=1)
        rows = np.arange(st.shape[0])
        p0 = st[rows, idx_first]  # (M, 2)
        p1 = st[rows, idx_last]   # (M, 2)

        y0 = p0[:, 1]
        y1 = p1[:, 1]
        x0 = p0[:, 0]
        x1 = p1[:, 0]

        for iy, y in enumerate(ys):
            yq = float(y) + 1e-4
            cy = (y0 < yq) != (y1 < yq)
            if not np.any(cy):
                continue
            al = (yq - y0[cy]) / (y1[cy] - y0[cy])
            x_int = np.sort(x0[cy] + al * (x1[cy] - x0[cy]))
            # Odd-even fill between pairs of crossings
            if len(x_int) % 2 == 1:
                x_int = x_int[:-1]
            # Vectorized parity: voxel center x is inside iff odd number of crossings < x
            parity = np.searchsorted(x_int, xs, side="right") % 2
            mask[:, iy, iz] = parity == 1

    return mask


def keep_largest_2d_component_per_slice(mask: np.ndarray) -> np.ndarray:
    """Keep largest 2D connected component per Z slice (removes stray torso/hand bits)."""
    out = np.zeros_like(mask)
    for iz in range(mask.shape[2]):
        sl = mask[:, :, iz]
        if not np.any(sl):
            continue
        lbl, n = ndimage.label(sl)
        if n == 1:
            out[:, :, iz] = sl
            continue
        sizes = ndimage.sum(sl, lbl, index=np.arange(1, n + 1))
        best = int(np.argmax(sizes)) + 1
        out[:, :, iz] = lbl == best
    return out


def parse_torso_msh_to_volume(
    msh_path: pathlib.Path,
    spacing_mm: float = 8.0,
    z_min: float = 1130.0,
    z_max: float = 1360.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Parse Gmsh 4.1 `Torso with organs.msh` into a clean labeled 3D thorax volume.

    Labels:
      0 = air
      1 = body / thoracic muscle & soft tissue
      2 = left lung (PhysicalName 2)
      3 = right lung (PhysicalName 3)
      4 = heart wall (PhysicalName 4)
      5 = blood / great vessels (PhysicalName 5..22)
    """
    t0 = time.perf_counter()
    # Read physical entity -> simplified tissue label mapping from $Entities
    entity_to_label: Dict[int, int] = {}
    section = None
    nodes = None
    n_nodes_total = 0

    # Store element centroids/labels accumulated during streaming pass
    cent_chunks: List[np.ndarray] = []
    lbl_chunks: List[np.ndarray] = []

    def phys_to_lbl(phys_id: int) -> int:
        if phys_id == 1:
            return 1  # Body
        if phys_id == 2:
            return 2  # LungLeft
        if phys_id == 3:
            return 3  # LungRight
        if phys_id == 4:
            return 4  # HeartWall
        return 5      # Blood / vessels

    with msh_path.open("r", encoding="ascii") as f:
        while True:
            line = f.readline()
            if not line:
                break
            s = line.strip()
            if s == "$Entities":
                hdr = list(map(int, f.readline().split()))
                n_pts, n_curv, n_surf, n_vol = hdr
                for _ in range(n_pts + n_curv + n_surf):
                    f.readline()
                for _ in range(n_vol):
                    parts = f.readline().split()
                    vol_tag = int(parts[0])
                    n_phys = int(parts[7])
                    phys_id = int(parts[8]) if n_phys > 0 else 1
                    entity_to_label[vol_tag] = phys_to_lbl(phys_id)
            elif s == "$Nodes":
                hdr = list(map(int, f.readline().split()))
                n_blocks, n_nodes_total = hdr[0], hdr[1]
                nodes = np.empty((n_nodes_total + 1, 3), dtype=np.float32)
                for _ in range(n_blocks):
                    bh = list(map(int, f.readline().split()))
                    n_in_blk = bh[3]
                    ids = np.fromfile(f, dtype=np.int64, count=n_in_blk, sep=" ")
                    coords = np.fromfile(f, dtype=np.float64, count=n_in_blk * 3, sep=" ").reshape(n_in_blk, 3)
                    nodes[ids] = coords.astype(np.float32)
            elif s == "$Elements":
                hdr = list(map(int, f.readline().split()))
                n_blocks = hdr[0]
                assert nodes is not None
                for _ in range(n_blocks):
                    bh = list(map(int, f.readline().split()))
                    edim, etag, etype, n_in_blk = bh
                    if edim != 3 or etype != 4:
                        # Skip non-tetrahedral element block
                        for _ in range(n_in_blk):
                            f.readline()
                        continue
                    data = np.fromfile(f, dtype=np.int64, count=n_in_blk * 5, sep=" ").reshape(n_in_blk, 5)
                    nids = data[:, 1:5]
                    cents = (
                        nodes[nids[:, 0]]
                        + nodes[nids[:, 1]]
                        + nodes[nids[:, 2]]
                        + nodes[nids[:, 3]]
                    ) * 0.25
                    keep = (cents[:, 2] >= z_min - spacing_mm) & (cents[:, 2] <= z_max + spacing_mm)
                    if np.any(keep):
                        lbl = entity_to_label.get(etag, 1)
                        cent_chunks.append(cents[keep])
                        lbl_chunks.append(np.full(int(keep.sum()), lbl, dtype=np.uint8))
                break

    cents_all = np.concatenate(cent_chunks, axis=0)
    lbls_all = np.concatenate(lbl_chunks, axis=0)
    print(f"  [thorax] Parsed {len(cents_all):,} tets in z=[{z_min},{z_max}] mm ({time.perf_counter()-t0:.1f}s)")

    pad = spacing_mm * 1.5
    xs = np.arange(float(cents_all[:, 0].min()) - pad, float(cents_all[:, 0].max()) + pad + 1e-6, spacing_mm)
    ys = np.arange(float(cents_all[:, 1].min()) - pad, float(cents_all[:, 1].max()) + pad + 1e-6, spacing_mm)
    zs = np.arange(z_min, z_max + 1e-6, spacing_mm)

    XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()]).astype(np.float32)

    tree = cKDTree(cents_all)
    dists, idxs = tree.query(pts, k=1)
    max_d = spacing_mm * 0.90
    vol = np.where(dists <= max_d, lbls_all[idxs], 0).astype(np.uint8).reshape(len(xs), len(ys), len(zs))

    # Belt plane right through mid-lungs & heart (~1235 mm)
    iz_belt = int(np.argmin(np.abs(zs - 1235.0)))
    return vol, xs, ys, zs, iz_belt


def build_cranial(spacing_mm: float = 4.5) -> Dict[str, np.ndarray]:
    """Load UCLH SAH262.mat and voxelize into clean 4-compartment 3D head."""
    m = sio.loadmat(str(SAH262_PATH), squeeze_me=True)
    vtx = np.asarray(m["vtx"], dtype=np.float64)
    tri = np.asarray(m["tri"], dtype=np.int64) - 1
    ref = np.asarray(m["materials"]["ref"].item(), dtype=np.uint8).reshape(-1)
    # SAH262: 1=skull, 2=brain, 3=scalp, 4=CSF
    cents = vtx[tri].mean(axis=1)
    keep = (cents[:, 2] >= -50.0) & (cents[:, 2] <= 70.0)
    cents, ref = cents[keep], ref[keep]

    pad = spacing_mm * 1.5
    xs = np.arange(cents[:, 0].min() - pad, cents[:, 0].max() + pad + 1e-6, spacing_mm)
    ys = np.arange(cents[:, 1].min() - pad, cents[:, 1].max() + pad + 1e-6, spacing_mm)
    zs = np.arange(-42.0, 66.0 + 1e-6, spacing_mm)
    XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])

    tree = cKDTree(cents)
    dists, idxs = tree.query(pts, k=1)
    vol = np.where(dists <= spacing_mm * 0.95, ref[idxs], 0).astype(np.uint8).reshape(len(xs), len(ys), len(zs))
    # Fill rare 1-voxel internal pinholes inside the head with brain label (2)
    head_mask = vol > 0
    for iz in range(vol.shape[2]):
        filled = ndimage.binary_fill_holes(head_mask[:, :, iz])
        holes = filled & (~head_mask[:, :, iz])
        if np.any(holes):
            vol[holes, iz] = 2
    iz_belt = int(np.argmin(np.abs(zs - 18.0)))
    return {
        "vol": vol, "xs": xs, "ys": ys, "zs": zs, "iz_belt": np.int64(iz_belt),
        "mode": np.array("cranial"),
        "provenance": np.array("UCLH_SAH262_MAT_REAL_3D_HEAD"),
        "label_names": np.array(["air", "skull", "brain", "scalp", "CSF"]),
    }


def build_breast(downsample: int = 3) -> Dict[str, np.ndarray]:
    """Load PHENOMENO Breast3DMatrix.mat (0.7x0.7x0.8 mm) preserving real IDC tumor."""
    raw = sio.loadmat(str(BREAST_MAT_PATH))["box_breast"]
    # Downsample by taking mode-preserving stride while keeping tiny tumor intact
    b = raw[::downsample, ::downsample, ::downsample]
    # Re-map HU codes: 0=air, 108=skin, -152=adipose, 42=glandular, 64=tumor
    vol = np.zeros(b.shape, dtype=np.uint8)
    vol[b == 108] = 1
    vol[b == -152] = 2
    vol[b == 42] = 3
    vol[b == 64] = 4

    # Make sure real tumor isn't shrunk away by striding: max-pool tumor mask onto grid
    tum_hi = (raw == 64)
    tum_idx = np.argwhere(tum_hi)
    ds_idx = np.clip(tum_idx // downsample, 0, np.array(vol.shape) - 1)
    vol[ds_idx[:, 0], ds_idx[:, 1], ds_idx[:, 2]] = 4

    dx, dy, dz = 0.7 * downsample, 0.7 * downsample, 0.8 * downsample
    xs = (np.arange(vol.shape[0]) - vol.shape[0] / 2.0) * dx
    ys = (np.arange(vol.shape[1]) - vol.shape[1] / 2.0) * dy
    zs = (np.arange(vol.shape[2]) - vol.shape[2] / 2.0) * dz
    # Belt plane right through the real tumor centroid
    iz_belt = int(np.round(tum_idx[:, 2].mean() / downsample))
    return {
        "vol": vol, "xs": xs, "ys": ys, "zs": zs, "iz_belt": np.int64(iz_belt),
        "mode": np.array("breast"),
        "provenance": np.array("ZENODO_5887359_PHENOMENO_REAL_BREAST_MRI"),
        "label_names": np.array(["air", "skin", "adipose", "glandular", "tumor_real"]),
    }


def build_calf(spacing_mm: float = 3.0) -> Dict[str, np.ndarray]:
    """Build real right calf (`betis`) from BodyParts3D skin + tibia/fibula + 4 muscles."""
    skin_t = load_binary_stl(BP3D_DIR / "right_leg_skin_remesh25k.stl")
    # Crop triangle band for speed (mid-calf z=[180, 360])
    z_min, z_max = 200.0, 340.0
    keep = (skin_t[:, :, 2].max(axis=1) >= z_min - 15) & (skin_t[:, :, 2].min(axis=1) <= z_max + 15)
    skin_c = skin_t[keep]
    pts = skin_c.reshape(-1, 3)

    xs = np.arange(pts[:, 0].min() - 4, pts[:, 0].max() + 4 + 1e-6, spacing_mm)
    ys = np.arange(pts[:, 1].min() - 4, pts[:, 1].max() + 4 + 1e-6, spacing_mm)
    zs = np.arange(z_min, z_max + 1e-6, spacing_mm)

    m_skin = keep_largest_2d_component_per_slice(voxelize_closed_stl_zslices(skin_c, xs, ys, zs))
    # Outer 4 mm rim = skin/subcutaneous fat (label 1), interior = muscle bg (label 2)
    m_inner = ndimage.binary_erosion(m_skin, iterations=max(1, int(round(4.0 / spacing_mm))))
    vol = np.zeros(m_skin.shape, dtype=np.uint8)
    vol[m_skin] = 1
    vol[m_inner] = 2

    # Named muscles (label 4)
    for fn in (
        "right_gastroc_medial_FMA45957.stl",
        "right_gastroc_lateral_FMA45960.stl",
        "right_soleus_FMA22558.stl",
        "right_tibialis_ant_FMA22544.stl",
    ):
        mm = voxelize_closed_stl_zslices(load_binary_stl(BP3D_DIR / fn), xs, ys, zs)
        vol[mm & m_skin] = 4

    # Bones: tibia + fibula (label 3)
    for fn in ("right_tibia_FMA24477.stl", "right_fibula_FMA24480.stl"):
        mb = voxelize_closed_stl_zslices(load_binary_stl(BP3D_DIR / fn), xs, ys, zs)
        vol[mb & m_skin] = 3

    iz_belt = int(np.argmin(np.abs(zs - 280.0)))
    return {
        "vol": vol, "xs": xs, "ys": ys, "zs": zs, "iz_belt": np.int64(iz_belt),
        "mode": np.array("extremity"),
        "provenance": np.array("BODYPARTS3D_RIGHT_CALF_REAL_ANATOMY"),
        "label_names": np.array(["air", "skin_fat", "tissue_bg", "bone_tibia_fibula", "calf_muscles"]),
    }


def build_thigh(spacing_mm: float = 4.0) -> Dict[str, np.ndarray]:
    """Build real right thigh (`paha`) from BodyParts3D skin + femur."""
    skin_t = load_binary_stl(BP3D_DIR / "right_leg_skin_remesh25k.stl")
    z_min, z_max = 520.0, 700.0
    keep = (skin_t[:, :, 2].max(axis=1) >= z_min - 15) & (skin_t[:, :, 2].min(axis=1) <= z_max + 15)
    skin_c = skin_t[keep]
    pts = skin_c.reshape(-1, 3)

    xs = np.arange(pts[:, 0].min() - 5, pts[:, 0].max() + 5 + 1e-6, spacing_mm)
    ys = np.arange(pts[:, 1].min() - 5, pts[:, 1].max() + 5 + 1e-6, spacing_mm)
    zs = np.arange(z_min, z_max + 1e-6, spacing_mm)

    m_skin = keep_largest_2d_component_per_slice(voxelize_closed_stl_zslices(skin_c, xs, ys, zs))
    m_inner = ndimage.binary_erosion(m_skin, iterations=max(1, int(round(6.0 / spacing_mm))))
    vol = np.zeros(m_skin.shape, dtype=np.uint8)
    vol[m_skin] = 1
    vol[m_inner] = 2

    m_fem = voxelize_closed_stl_zslices(load_binary_stl(BP3D_DIR / "right_femur_FMA24474.stl"), xs, ys, zs)
    vol[m_fem & m_skin] = 3

    iz_belt = int(np.argmin(np.abs(zs - 610.0)))
    return {
        "vol": vol, "xs": xs, "ys": ys, "zs": zs, "iz_belt": np.int64(iz_belt),
        "mode": np.array("extremity"),
        "provenance": np.array("BODYPARTS3D_RIGHT_THIGH_REAL_ANATOMY"),
        "label_names": np.array(["air", "skin_fat", "muscle", "bone_femur"]),
    }


def voxelize_contour_fill_zslices(
    tris: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    close_iters: int = 2,
) -> np.ndarray:
    """Rasterize triangle-plane intersection segments per Z slice, close & fill holes.

    Immune to double-walled/shell meshes like `BodyParts3D` `FMA7163.stl` where
    even-odd ray parity toggles across inner & outer skin walls.
    """
    nx, ny, nz = len(xs), len(ys), len(zs)
    mask = np.zeros((nx, ny, nz), dtype=bool)
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    x0_g, y0_g = float(xs[0]), float(ys[0])
    z0_t = tris[:, :, 2].min(axis=1)
    z1_t = tris[:, :, 2].max(axis=1)

    for iz, z in enumerate(zs):
        zq = float(z) + 1e-4
        hit = (z0_t <= zq) & (z1_t >= zq)
        if not np.any(hit):
            continue
        t = tris[hit]
        sl = np.zeros((nx, ny), dtype=bool)
        # Collect intersection points along crossed triangle edges
        for a, b in ((0, 1), (1, 2), (2, 0)):
            za = t[:, a, 2] - zq
            zb = t[:, b, 2] - zq
            cross = (za < 0.0) != (zb < 0.0)
            if not np.any(cross):
                continue
            alpha = za[cross] / (za[cross] - zb[cross])
            px = t[cross, a, 0] + alpha * (t[cross, b, 0] - t[cross, a, 0])
            py = t[cross, a, 1] + alpha * (t[cross, b, 1] - t[cross, a, 1])
            ix = np.rint((px - x0_g) / dx).astype(np.int64)
            iy = np.rint((py - y0_g) / dy).astype(np.int64)
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            sl[ix[ok], iy[ok]] = True
        if not np.any(sl):
            continue
        if close_iters > 0:
            struct8 = np.ones((3, 3), dtype=bool)
            sl = ndimage.binary_dilation(sl, structure=struct8, iterations=close_iters)
            sl = ndimage.binary_fill_holes(sl)
            sl = ndimage.binary_erosion(sl, structure=struct8, iterations=close_iters)
        else:
            sl = ndimage.binary_fill_holes(sl)
        # Keep largest connected component on this slice
        lbl, n = ndimage.label(sl)
        if n > 1:
            sizes = ndimage.sum(sl, lbl, index=np.arange(1, n + 1))
            sl = lbl == (int(np.argmax(sizes)) + 1)
        mask[:, :, iz] = sl
    return mask


def build_forearm(spacing_mm: float = 2.5) -> Dict[str, np.ndarray]:
    """Build real right forearm (`lengan bawah`) from FMA7163 skin + radius/ulna + brachioradialis."""
    rad_t = load_binary_stl(BP3D_DIR / "right_radius_FMA23464.stl")
    uln_t = load_binary_stl(BP3D_DIR / "right_ulna_FMA23467.stl")
    br_t = load_binary_stl(BP3D_DIR / "right_brachioradialis_FMA38486.stl")
    skin_all = load_binary_stl(BP3D_DIR / "full_body_skin_FMA7163.stl")

    # Right arm sits cleanly separated at X < -180 mm around z=[860, 1020]
    z_min, z_max = 860.0, 1020.0
    keep = (
        (skin_all[:, :, 0].mean(axis=1) < -175.0)
        & (skin_all[:, :, 2].max(axis=1) >= z_min - 15)
        & (skin_all[:, :, 2].min(axis=1) <= z_max + 15)
    )
    skin_c = skin_all[keep]
    arm_pts = np.concatenate([rad_t.reshape(-1, 3), uln_t.reshape(-1, 3), br_t.reshape(-1, 3)], axis=0)
    arm_pts = arm_pts[(arm_pts[:, 2] >= z_min) & (arm_pts[:, 2] <= z_max)]

    x_lo = min(float(skin_c[:, :, 0].min()), float(arm_pts[:, 0].min())) - 5.0
    x_hi = max(float(skin_c[:, :, 0].max()), float(arm_pts[:, 0].max())) + 5.0
    y_lo = min(float(skin_c[:, :, 1].min()), float(arm_pts[:, 1].min())) - 5.0
    y_hi = max(float(skin_c[:, :, 1].max()), float(arm_pts[:, 1].max())) + 5.0

    xs = np.arange(x_lo, x_hi + 1e-6, spacing_mm)
    ys = np.arange(y_lo, y_hi + 1e-6, spacing_mm)
    zs = np.arange(z_min, z_max + 1e-6, spacing_mm)

    m_skin = voxelize_contour_fill_zslices(skin_c, xs, ys, zs, close_iters=2)
    m_inner = ndimage.binary_erosion(m_skin, iterations=max(1, int(round(3.5 / spacing_mm))))
    vol = np.zeros(m_skin.shape, dtype=np.uint8)
    vol[m_skin] = 1
    vol[m_inner] = 2

    m_br = voxelize_contour_fill_zslices(br_t, xs, ys, zs, close_iters=1)
    vol[m_br & m_skin] = 4

    for bt in (rad_t, uln_t):
        mb = voxelize_contour_fill_zslices(bt, xs, ys, zs, close_iters=1)
        vol[mb & m_skin] = 3

    iz_belt = int(np.argmin(np.abs(zs - 940.0)))
    return {
        "vol": vol, "xs": xs, "ys": ys, "zs": zs, "iz_belt": np.int64(iz_belt),
        "mode": np.array("extremity"),
        "provenance": np.array("BODYPARTS3D_RIGHT_FOREARM_REAL_ANATOMY"),
        "label_names": np.array(["air", "skin_fat", "tissue_bg", "bone_radius_ulna", "brachioradialis"]),
    }


def save_overview_plot(items: List[Tuple[str, Dict[str, np.ndarray]]]) -> pathlib.Path:
    OUT_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), dpi=160)
    palette = {
        "cranial": ["#111827", "#e5e7eb", "#60a5fa", "#f59e0b", "#38bdf8"],
        "thorax":  ["#111827", "#f59e0b", "#93c5fd", "#60a5fa", "#ef4444", "#dc2626"],
        "breast":  ["#111827", "#f59e0b", "#fde68a", "#c084fc", "#ef4444"],
        "extremity_calf":    ["#111827", "#f59e0b", "#fb7185", "#f3f4f6", "#be123c"],
        "extremity_thigh":   ["#111827", "#f59e0b", "#e11d48", "#f3f4f6"],
        "extremity_forearm": ["#111827", "#f59e0b", "#fb7185", "#f3f4f6", "#be123c"],
    }
    titles = {
        "cranial": "1. Cranial — UCLH SAH262.mat\n(Real 3D Human Head)",
        "thorax": "2. Thorax — Zenodo 11047831\n(BodyParts3D Torso + Lungs + Heart)",
        "breast": "3. Breast — Zenodo 5887359\n(PHENOMENO MRI + Real IDC Tumor)",
        "extremity_calf": "4a. Extremity: Calf (Betis)\n(BodyParts3D Skin + Tibia/Fibula + Muscles)",
        "extremity_thigh": "4b. Extremity: Thigh (Paha)\n(BodyParts3D Skin + Femur)",
        "extremity_forearm": "4c. Extremity: Forearm (Lengan Bawah)\n(BodyParts3D Skin + Radius/Ulna + Muscle)",
    }

    for ax, (key, d) in zip(axes.ravel(), items):
        vol = d["vol"]
        xs, ys, zs = d["xs"], d["ys"], d["zs"]
        iz = int(d["iz_belt"])
        sl = vol[:, :, iz].T  # (ny, nx)
        names = list(d["label_names"])
        cols = palette[key][: len(names)]
        cmap = ListedColormap(cols)
        extent = [float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1])]
        ax.imshow(sl, origin="lower", extent=extent, cmap=cmap, vmin=0, vmax=len(names) - 1, interpolation="nearest")
        ax.set_title(f"{titles[key]}\nz = {zs[iz]:.1f} mm | shape={vol.shape}", fontsize=10, fontweight="bold")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        patches = [Patch(facecolor=cols[i], edgecolor="#374151", label=names[i]) for i in range(1, len(names))]
        ax.legend(handles=patches, loc="lower right", fontsize=7.5, framealpha=0.88)

    fig.suptitle("QUICK-EIT Gate 0 — 100% Real 3D Anatomical Cross-Sections (Belt Plane)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = OUT_PLOT_DIR / "real_anatomies_overview.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    OUT_ANAT_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        ("cranial", build_cranial),
        ("thorax", lambda: (lambda t: {
            "vol": t[0], "xs": t[1], "ys": t[2], "zs": t[3], "iz_belt": np.int64(t[4]),
            "mode": np.array("thorax"),
            "provenance": np.array("ZENODO_11047831_BODYPARTS3D_TORSO_MSH"),
            "label_names": np.array(["air", "body", "lung_left", "lung_right", "heart_wall", "blood_vessels"]),
        })(parse_torso_msh_to_volume(TORSO_MSH_PATH, spacing_mm=8.0))),
        ("breast", build_breast),
        ("extremity_calf", build_calf),
        ("extremity_thigh", build_thigh),
        ("extremity_forearm", build_forearm),
    ]

    built: List[Tuple[str, Dict[str, np.ndarray]]] = []
    for name, fn in builders:
        t0 = time.perf_counter()
        print(f"Building {name} ...")
        d = fn()
        out_p = OUT_ANAT_DIR / f"{name}.npz"
        np.savez_compressed(out_p, **d)
        vol = d["vol"]
        u, c = np.unique(vol, return_counts=True)
        dist = ", ".join(f"{int(k)}:{int(v)}" for k, v in zip(u, c))
        print(f"  -> {out_p.name} shape={vol.shape} ({out_p.stat().st_size/1024:.1f} KB, {time.perf_counter()-t0:.1f}s) labels=[{dist}]")
        built.append((name, d))

    plot_p = save_overview_plot(built)
    print(f"Overview saved: {plot_p}")


if __name__ == "__main__":
    main()
