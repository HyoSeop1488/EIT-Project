"""Reproducible Stage 2A synthetic 16-electrode circular EIT dataset generator.

Generates balanced Normal vs Anomaly datasets for:
  1. `extremity`: homogeneous soft-tissue proxy (sigma_bg = 0.25 S/m;
     ASSUMED_SOFT_TISSUE_HOMOGENEOUS_PROXY).
  2. `cranial`: 2-layer skull+brain proxy (r_brain = 0.75; omitting scalp and CSF).
     Skull sigma_skull randomized in [0.0043, 0.018] S/m (midpoint 0.010),
     brain sigma_brain randomized in [0.09, 0.12] S/m (nominal 0.107).
     Edema [0.118, 0.160] S/m and tumor [0.250, 0.500] S/m follow project PDF.
  3. `fd_sensitivity_placeholder.npz`: 200-frame complex 2-frequency smoke test
     explicitly tagged PARAMETRIC_PLACEHOLDER (NOT clinical dielectric values).

Uses pyEIT 1.2.4 with a NumPy 2.x-compatible MeshCircle subclass (no site-packages edits).
Does NOT execute or redistribute paulopinheiro's files.
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyeit.eit.protocol as protocol_module
from pyeit.eit.fem import EITForward
from pyeit.mesh import PyEITMesh
from pyeit.mesh.mesh_circle import MeshCircle

OUT_DIR = pathlib.Path("./eit_audit/stage2a/data")
LOG_PATH = pathlib.Path("./eit_audit/stage2a/logs/generation_log.txt")

N_EL = 16
TRAIN_N_LAYER = 8
TEST_N_LAYER = 10
N_FAN = 8
SEED = 42

# Geometry constants
R_BRAIN = 0.75  # Normalized radius of brain/skull boundary (2-layer cranial proxy)
R_MIN_CENTER = 0.12  # Avoid ambiguous angular sector near origin
R_BOUND_MARGIN_EXT = 0.05
R_BOUND_MARGIN_CRAN = 0.04
R_INC_MIN = 0.04
R_INC_MAX = 0.15

# Physical scaling notes (geometric only; solver runs on unit disk r=1.0)
FOREARM_RADIUS_MM = 50.0
HEAD_RADIUS_MM = 90.0

# Extremity conductivity (ASSUMED_SOFT_TISSUE_HOMOGENEOUS_PROXY)
EXT_SIGMA_BG = 0.25

# Cranial conductivity (project PDF baseline ranges)
CRAN_SKULL_NOM = 0.010
CRAN_SKULL_RANGE = (0.0043, 0.018)
CRAN_BRAIN_NOM = 0.107
CRAN_BRAIN_RANGE = (0.090, 0.120)
CRAN_EDEMA_RANGE = (0.118, 0.160)
CRAN_TUMOR_RANGE = (0.250, 0.500)


class CompatibleMeshCircle(MeshCircle):
    """Subclass avoiding removed NumPy 2.x alias `np.int` without editing site-packages."""

    def _get_electrodes(self) -> np.ndarray:
        el_start = self.index_per_layer[self.n_layer - 1]
        el_len = self.pts_per_layer[self.n_layer]
        n = np.linspace(
            el_start, el_start + el_len, num=self.n_el, endpoint=False, dtype=int
        )
        n = n[::-1]
        n = np.roll(n, 1)
        return n


def build_layer_circle(
    n_el: int = N_EL,
    n_fan: int = N_FAN,
    n_layer: int = TRAIN_N_LAYER,
    perm: np.ndarray | complex | float | None = None,
) -> PyEITMesh:
    model = CompatibleMeshCircle(n_fan=n_fan, n_layer=n_layer, n_el=n_el)
    pts, tri, el_pos = model.create()
    if perm is None:
        return PyEITMesh(element=tri, node=pts, el_pos=el_pos)
    return PyEITMesh(element=tri, node=pts, el_pos=el_pos, perm=perm)


def angle_to_sector8(cx: float, cy: float) -> int:
    deg = float(np.mod(np.degrees(np.arctan2(cy, cx)), 360.0))
    return int(np.floor(deg / 45.0)) % 8


def sector_angle_rad(sector: int, rng: np.random.Generator) -> float:
    lo = sector * 45.0
    hi = (sector + 1) * 45.0
    return float(np.radians(rng.uniform(lo, hi)))


def sample_single_inclusion(
    rng: np.random.Generator,
    centroids: np.ndarray,
    eligible_mask: np.ndarray,
    r_max_outer: float,
    sector: int,
    max_tries: int = 500,
) -> Tuple[float, float, float, np.ndarray, int]:
    """Sample a circle inside sector hitting >= 1 eligible mesh element centroid."""
    for attempt in range(1, max_tries + 1):
        rad = float(rng.uniform(R_INC_MIN, R_INC_MAX))
        r_hi = r_max_outer - rad
        if r_hi <= R_MIN_CENTER:
            continue
        # Area-balanced radial sampling within [R_MIN_CENTER, r_hi]
        u = float(rng.uniform(0.0, 1.0))
        r_c = float(np.sqrt(R_MIN_CENTER**2 + u * (r_hi**2 - R_MIN_CENTER**2)))
        th = sector_angle_rad(sector, rng)
        cx = r_c * float(np.cos(th))
        cy = r_c * float(np.sin(th))
        hit = eligible_mask & (
            np.hypot(centroids[:, 0] - cx, centroids[:, 1] - cy) <= rad
        )
        n_hit = int(np.sum(hit))
        if n_hit >= 1:
            return cx, cy, rad, hit, attempt - 1
    raise RuntimeError(f"Failed to hit >=1 element in sector {sector} after {max_tries} tries.")


def sample_inclusion_conductivity(
    mode: str, subtype: str, sigma_bg: float, rng: np.random.Generator
) -> float:
    if mode == "extremity":
        if subtype == "low_pos_edema":
            return float(sigma_bg * rng.uniform(1.10, 1.50))
        if subtype == "high_pos_tumor":
            return float(sigma_bg * rng.uniform(2.30, 4.70))
        if subtype == "neg_contrast":
            return float(sigma_bg * rng.uniform(0.50, 0.80))
    elif mode == "cranial":
        if subtype == "low_pos_edema":
            lo = max(CRAN_EDEMA_RANGE[0], sigma_bg * 1.05)
            hi = CRAN_EDEMA_RANGE[1]
            return float(rng.uniform(lo, hi))
        if subtype == "high_pos_tumor":
            return float(rng.uniform(CRAN_TUMOR_RANGE[0], CRAN_TUMOR_RANGE[1]))
    raise ValueError(f"Unsupported mode={mode!r}, subtype={subtype!r}")


def balanced_sector_list(n: int, rng: np.random.Generator) -> List[int]:
    base = np.tile(np.arange(8, dtype=int), n // 8)
    rem = n % 8
    if rem > 0:
        extra = rng.choice(8, size=rem, replace=False)
        secs = np.concatenate([base, extra])
    else:
        secs = base
    rng.shuffle(secs)
    return secs.tolist()


def balanced_subtype_list(mode: str, n: int, rng: np.random.Generator) -> List[str]:
    if mode == "extremity":
        choices = ["low_pos_edema", "high_pos_tumor", "neg_contrast"]
    else:
        choices = ["low_pos_edema", "high_pos_tumor"]
    reps = n // len(choices)
    items = choices * reps
    rem = n % len(choices)
    if rem > 0:
        items.extend(rng.choice(choices, size=rem, replace=False).tolist())
    rng.shuffle(items)
    return items


def generate_split(
    mode: str,
    split_name: str,
    n_layer: int,
    n_normal: int,
    n_single: int,
    n_multi2: int,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], pd.DataFrame, Dict[str, object]]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    mesh = build_layer_circle(n_el=N_EL, n_fan=N_FAN, n_layer=n_layer, perm=1.0)
    proto = protocol_module.create(n_el=N_EL, dist_exc=1, step_meas=1, parser_meas="std")
    fwd = EITForward(mesh, proto)

    centroids = mesh.node[mesh.element].mean(axis=1)
    rc = np.hypot(centroids[:, 0], centroids[:, 1])

    if mode == "extremity":
        skull_mask = np.zeros(mesh.n_elems, dtype=bool)
        eligible_mask = np.ones(mesh.n_elems, dtype=bool)
        r_max_outer = 1.0 - R_BOUND_MARGIN_EXT
        perm_nom = np.full(mesh.n_elems, EXT_SIGMA_BG, dtype=np.float64)
    elif mode == "cranial":
        skull_mask = rc >= R_BRAIN
        eligible_mask = ~skull_mask
        r_max_outer = R_BRAIN - R_BOUND_MARGIN_CRAN
        perm_nom = np.where(skull_mask, CRAN_SKULL_NOM, CRAN_BRAIN_NOM).astype(np.float64)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    v_ref_nominal = fwd.solve_eit(perm=perm_nom).astype(np.float32)

    # Pre-cache reference solve when background is constant (extremity)
    v_ref_ext_cache = v_ref_nominal.copy() if mode == "extremity" else None

    total = n_normal + n_single + n_multi2
    V = np.zeros((total, 208), dtype=np.float32)
    V_ref_subj = np.zeros((total, 208), dtype=np.float32)
    labels = np.zeros(total, dtype=np.int8)

    rows: List[Dict[str, object]] = []
    resamples_total = 0

    def draw_subject_bg() -> Tuple[float, float, np.ndarray, np.ndarray]:
        if mode == "extremity":
            s_bg = EXT_SIGMA_BG
            s_sk = np.nan
            p_bg = np.full(mesh.n_elems, s_bg, dtype=np.float64)
            return s_bg, s_sk, p_bg, v_ref_ext_cache.copy()
        s_bg = float(rng.uniform(CRAN_BRAIN_RANGE[0], CRAN_BRAIN_RANGE[1]))
        s_sk = float(rng.uniform(CRAN_SKULL_RANGE[0], CRAN_SKULL_RANGE[1]))
        p_bg = np.where(skull_mask, s_sk, s_bg).astype(np.float64)
        v_rs = fwd.solve_eit(perm=p_bg).astype(np.float32)
        return s_bg, s_sk, p_bg, v_rs

    idx = 0

    # 1. Normal frames
    for _ in range(n_normal):
        s_bg, s_sk, _, v_rs = draw_subject_bg()
        V[idx] = v_rs
        V_ref_subj[idx] = v_rs
        labels[idx] = 0
        rows.append(
            {
                "sample_idx": idx,
                "mode": mode,
                "split": split_name,
                "label": 0,
                "anomaly_type": "normal",
                "cx": np.nan,
                "cy": np.nan,
                "radius": np.nan,
                "cx2": np.nan,
                "cy2": np.nan,
                "radius2": np.nan,
                "sector8": -1,
                "quadrant4": -1,
                "sigma_inc": np.nan,
                "sigma_inc2": np.nan,
                "sigma_bg": s_bg,
                "sigma_skull": s_sk,
                "contrast_ratio": 1.0,
                "mesh_layer": n_layer,
                "n_el_inc": 0,
                "n_el_inc2": 0,
                "resamples": 0,
            }
        )
        idx += 1

    # 2. Single-inclusion Anomaly frames
    sectors = balanced_sector_list(n_single, rng)
    subtypes = balanced_subtype_list(mode, n_single, rng)
    for k in range(n_single):
        sec = sectors[k]
        sub = subtypes[k]
        s_bg, s_sk, p_bg, v_rs = draw_subject_bg()
        cx, cy, rad, hit, n_re = sample_single_inclusion(
            rng, centroids, eligible_mask, r_max_outer, sec
        )
        resamples_total += n_re
        s_inc = sample_inclusion_conductivity(mode, sub, s_bg, rng)
        perm = p_bg.copy()
        perm[hit] = s_inc
        v_cur = fwd.solve_eit(perm=perm).astype(np.float32)

        sec_actual = angle_to_sector8(cx, cy)
        V[idx] = v_cur
        V_ref_subj[idx] = v_rs
        labels[idx] = 1
        rows.append(
            {
                "sample_idx": idx,
                "mode": mode,
                "split": split_name,
                "label": 1,
                "anomaly_type": sub,
                "cx": cx,
                "cy": cy,
                "radius": rad,
                "cx2": np.nan,
                "cy2": np.nan,
                "radius2": np.nan,
                "sector8": sec_actual,
                "quadrant4": sec_actual // 2,
                "sigma_inc": s_inc,
                "sigma_inc2": np.nan,
                "sigma_bg": s_bg,
                "sigma_skull": s_sk,
                "contrast_ratio": s_inc / s_bg,
                "mesh_layer": n_layer,
                "n_el_inc": int(np.sum(hit)),
                "n_el_inc2": 0,
                "resamples": n_re,
            }
        )
        idx += 1

    # 3. Multi-inclusion (2 inclusions) OOD stress-test frames
    for _ in range(n_multi2):
        s_bg, s_sk, p_bg, v_rs = draw_subject_bg()
        sec1 = int(rng.integers(0, 8))
        cx1, cy1, rad1, hit1, n_re1 = sample_single_inclusion(
            rng, centroids, eligible_mask, r_max_outer, sec1
        )
        # Sample 2nd non-overlapping inclusion
        n_re2 = 0
        for attempt in range(1, 501):
            sec2 = int(rng.integers(0, 8))
            cx2, cy2, rad2, hit2, r_tmp = sample_single_inclusion(
                rng, centroids, eligible_mask, r_max_outer, sec2
            )
            n_re2 += r_tmp + 1
            if np.hypot(cx2 - cx1, cy2 - cy1) >= rad1 + rad2 + 0.05 and not np.any(hit1 & hit2):
                n_re2 -= 1
                break
        else:
            raise RuntimeError("Failed to place non-overlapping 2nd inclusion.")
        resamples_total += n_re1 + n_re2

        sub_pool = (
            ["low_pos_edema", "high_pos_tumor", "neg_contrast"]
            if mode == "extremity"
            else ["low_pos_edema", "high_pos_tumor"]
        )
        sub1 = str(rng.choice(sub_pool))
        sub2 = str(rng.choice(sub_pool))
        s_inc1 = sample_inclusion_conductivity(mode, sub1, s_bg, rng)
        s_inc2 = sample_inclusion_conductivity(mode, sub2, s_bg, rng)

        perm = p_bg.copy()
        perm[hit1] = s_inc1
        perm[hit2] = s_inc2
        v_cur = fwd.solve_eit(perm=perm).astype(np.float32)

        sec1_actual = angle_to_sector8(cx1, cy1)
        V[idx] = v_cur
        V_ref_subj[idx] = v_rs
        labels[idx] = 1
        rows.append(
            {
                "sample_idx": idx,
                "mode": mode,
                "split": split_name,
                "label": 1,
                "anomaly_type": "multi2",
                "cx": cx1,
                "cy": cy1,
                "radius": rad1,
                "cx2": cx2,
                "cy2": cy2,
                "radius2": rad2,
                "sector8": sec1_actual,
                "quadrant4": sec1_actual // 2,
                "sigma_inc": s_inc1,
                "sigma_inc2": s_inc2,
                "sigma_bg": s_bg,
                "sigma_skull": s_sk,
                "contrast_ratio": max(s_inc1 / s_bg, s_inc2 / s_bg),
                "mesh_layer": n_layer,
                "n_el_inc": int(np.sum(hit1)),
                "n_el_inc2": int(np.sum(hit2)),
                "resamples": n_re1 + n_re2,
            }
        )
        idx += 1

    # Shuffle deterministically while keeping sample_idx aligned
    order = rng.permutation(total)
    V = V[order]
    V_ref_subj = V_ref_subj[order]
    labels = labels[order]
    dV = (V - V_ref_subj).astype(np.float32)
    df = pd.DataFrame(rows).iloc[order].reset_index(drop=True)
    df["sample_idx"] = np.arange(total, dtype=int)

    elapsed = time.perf_counter() - t0
    stats = {
        "mode": mode,
        "split": split_name,
        "n_layer": n_layer,
        "n_nodes": int(mesh.n_nodes),
        "n_elems": int(mesh.n_elems),
        "n_skull_elems": int(np.sum(skull_mask)),
        "total": total,
        "n_normal": n_normal,
        "n_single": n_single,
        "n_multi2": n_multi2,
        "resamples_total": resamples_total,
        "elapsed_s": round(elapsed, 2),
        "seed": seed,
    }
    arrays = {
        "V": V,
        "V_ref": v_ref_nominal,
        "V_ref_subj": V_ref_subj,
        "dV": dV,
        "label": labels,
        "mesh_nodes": mesh.node.astype(np.float32),
        "mesh_elements": mesh.element.astype(np.int32),
        "el_pos": mesh.el_pos.astype(np.int32),
        "skull_mask": skull_mask,
    }
    return arrays, df, stats


def generate_fd_placeholder(seed: int = 999) -> Dict[str, object]:
    """Generate 200-frame PARAMETRIC_PLACEHOLDER 2-frequency complex fdEIT smoke dataset."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Complex-initialized PyEITMesh (verified required in Step 1!)
    bg_f1 = 1.0 + 0.05j
    bg_f2 = 1.05 + 0.15j
    mesh_c = build_layer_circle(
        n_el=N_EL, n_fan=N_FAN, n_layer=TEST_N_LAYER, perm=bg_f1
    )
    proto = protocol_module.create(n_el=N_EL, dist_exc=1, step_meas=1, parser_meas="std")
    fwd_c = EITForward(mesh_c, proto)

    # Ensure mesh.dtype is complex128
    mesh_c.perm = np.full(mesh_c.n_elems, bg_f1, dtype=np.complex128)
    fwd_c = EITForward(mesh_c, proto)

    centroids = mesh_c.node[mesh_c.element].mean(axis=1)
    eligible = np.ones(mesh_c.n_elems, dtype=bool)
    r_max_outer = 1.0 - R_BOUND_MARGIN_EXT

    p_ref_f1 = np.full(mesh_c.n_elems, bg_f1, dtype=np.complex128)
    p_ref_f2 = np.full(mesh_c.n_elems, bg_f2, dtype=np.complex128)
    v_ref_f1 = fwd_c.solve_eit(perm=p_ref_f1).astype(np.complex64)
    v_ref_f2 = fwd_c.solve_eit(perm=p_ref_f2).astype(np.complex64)

    n_norm, n_anom = 100, 100
    total = n_norm + n_anom
    V_f1 = np.zeros((total, 208), dtype=np.complex64)
    V_f2 = np.zeros((total, 208), dtype=np.complex64)
    labels = np.zeros(total, dtype=np.int8)
    sectors_out = np.full(total, -1, dtype=np.int8)
    n_el_hits = np.zeros(total, dtype=np.int32)

    for i in range(n_norm):
        V_f1[i] = v_ref_f1
        V_f2[i] = v_ref_f2
        labels[i] = 0

    secs = balanced_sector_list(n_anom, rng)
    for k in range(n_anom):
        i = n_norm + k
        cx, cy, rad, hit, _ = sample_single_inclusion(
            rng, centroids, eligible, r_max_outer, secs[k]
        )
        # PARAMETRIC_PLACEHOLDER dispersive shifts (NOT literature-verified tissue values!)
        inc_f1 = complex(rng.uniform(1.5, 2.5), rng.uniform(0.08, 0.20))
        inc_f2 = complex(inc_f1.real * rng.uniform(1.10, 1.30), inc_f1.imag * rng.uniform(1.50, 2.50))
        p1 = p_ref_f1.copy()
        p2 = p_ref_f2.copy()
        p1[hit] = inc_f1
        p2[hit] = inc_f2
        V_f1[i] = fwd_c.solve_eit(perm=p1).astype(np.complex64)
        V_f2[i] = fwd_c.solve_eit(perm=p2).astype(np.complex64)
        labels[i] = 1
        sectors_out[i] = angle_to_sector8(cx, cy)
        n_el_hits[i] = int(np.sum(hit))

    order = rng.permutation(total)
    V_f1 = V_f1[order]
    V_f2 = V_f2[order]
    labels = labels[order]
    sectors_out = sectors_out[order]
    n_el_hits = n_el_hits[order]
    dV_fd = (V_f2 - V_f1).astype(np.complex64)

    out_path = OUT_DIR / "fd_sensitivity_placeholder.npz"
    np.savez_compressed(
        out_path,
        V_f1=V_f1,
        V_f2=V_f2,
        V_ref_f1=v_ref_f1,
        V_ref_f2=v_ref_f2,
        dV_fd=dV_fd,
        label=labels,
        sector8=sectors_out,
        n_el_inc=n_el_hits,
        tag=np.array("PARAMETRIC_PLACEHOLDER"),
        note=np.array(
            "Abstract 2-frequency complex sensitivity smoke test ONLY; NOT clinical dielectric constants."
        ),
    )
    elapsed = time.perf_counter() - t0
    return {
        "file": out_path.name,
        "tag": "PARAMETRIC_PLACEHOLDER",
        "n_layer": TEST_N_LAYER,
        "total": total,
        "n_normal": n_norm,
        "n_anomaly": n_anom,
        "elapsed_s": round(elapsed, 2),
        "bytes": int(out_path.stat().st_size),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    split_specs = [
        # (split_name, n_layer, n_normal, n_single, n_multi2, seed_offset)
        ("train", TRAIN_N_LAYER, 1000, 1000, 0, 100),
        ("val", TRAIN_N_LAYER, 300, 300, 0, 200),
        ("test_mesh", TEST_N_LAYER, 400, 400, 0, 300),
        ("test_multi", TEST_N_LAYER, 0, 0, 200, 400),
    ]

    all_dfs: List[pd.DataFrame] = []
    summary_stats: List[Dict[str, object]] = []
    lines: List[str] = [
        "Stage 2A Synthetic EIT Dataset Generation Log",
        f"SEED={SEED} | N_EL={N_EL} | TRAIN_N_LAYER={TRAIN_N_LAYER} | TEST_N_LAYER={TEST_N_LAYER}",
        f"R_BRAIN={R_BRAIN} | R_INC=[{R_INC_MIN}, {R_INC_MAX}] "
        f"(forearm R={FOREARM_RADIUS_MM:.0f}mm -> diam {2*R_INC_MIN*FOREARM_RADIUS_MM:.1f}-{2*R_INC_MAX*FOREARM_RADIUS_MM:.1f}mm; "
        f"head R={HEAD_RADIUS_MM:.0f}mm -> diam {2*R_INC_MIN*HEAD_RADIUS_MM:.1f}-{2*R_INC_MAX*HEAD_RADIUS_MM:.1f}mm)",
        "",
    ]

    for m_idx, mode in enumerate(("extremity", "cranial")):
        for split_name, n_layer, n_norm, n_single, n_multi2, s_off in split_specs:
            split_seed = SEED + m_idx * 1000 + s_off
            msg_start = f"Generating {mode}/{split_name} (n_layer={n_layer}, norm={n_norm}, single={n_single}, multi2={n_multi2}, seed={split_seed})..."
            print(msg_start, flush=True)
            arrays, df, st = generate_split(
                mode=mode,
                split_name=split_name,
                n_layer=n_layer,
                n_normal=n_norm,
                n_single=n_single,
                n_multi2=n_multi2,
                seed=split_seed,
            )
            out_npz = OUT_DIR / f"{mode}_{split_name}.npz"
            np.savez_compressed(out_npz, **arrays)
            st["file"] = out_npz.name
            st["bytes"] = int(out_npz.stat().st_size)
            summary_stats.append(st)
            all_dfs.append(df)
            done_line = (
                f"  -> Saved {out_npz.name} ({st['bytes']:,} B) in {st['elapsed_s']}s | "
                f"resamples={st['resamples_total']} | elems={st['n_elems']} (skull={st['n_skull_elems']})"
            )
            print(done_line, flush=True)
            lines.append(msg_start)
            lines.append(done_line)

    manifest_df = pd.concat(all_dfs, ignore_index=True)
    manifest_path = OUT_DIR / "manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    lines.append(
        f"\nSaved manifest.csv: {len(manifest_df)} rows, {manifest_path.stat().st_size:,} B"
    )

    print("Generating fd_sensitivity_placeholder.npz (PARAMETRIC_PLACEHOLDER)...", flush=True)
    fd_st = generate_fd_placeholder(seed=SEED + 9000)
    fd_line = (
        f"  -> Saved {fd_st['file']} ({fd_st['bytes']:,} B) in {fd_st['elapsed_s']}s "
        f"[{fd_st['tag']}]"
    )
    print(fd_line, flush=True)
    lines.append(fd_line)

    total_elapsed = round(time.perf_counter() - t_all, 2)
    meta_out = {
        "seed": SEED,
        "train_n_layer": TRAIN_N_LAYER,
        "test_n_layer": TEST_N_LAYER,
        "r_brain": R_BRAIN,
        "r_inc_range": [R_INC_MIN, R_INC_MAX],
        "extremity_sigma_bg_tag": "ASSUMED_SOFT_TISSUE_HOMOGENEOUS_PROXY",
        "extremity_sigma_bg": EXT_SIGMA_BG,
        "cranial_model": "2-layer skull+brain proxy (scalp and CSF omitted)",
        "cranial_skull_nominal": CRAN_SKULL_NOM,
        "cranial_skull_range": list(CRAN_SKULL_RANGE),
        "cranial_brain_nominal": CRAN_BRAIN_NOM,
        "cranial_brain_range": list(CRAN_BRAIN_RANGE),
        "cranial_edema_range": list(CRAN_EDEMA_RANGE),
        "cranial_tumor_range": list(CRAN_TUMOR_RANGE),
        "splits": summary_stats,
        "fd_placeholder": fd_st,
        "total_elapsed_s": total_elapsed,
    }
    meta_path = OUT_DIR / "generation_metadata.json"
    meta_path.write_text(json.dumps(meta_out, indent=2))
    lines.append(f"\nTotal generation time: {total_elapsed}s")
    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"DONE! Total elapsed: {total_elapsed}s", flush=True)


if __name__ == "__main__":
    main()
