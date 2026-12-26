"""pyEIT 1.2.4 simulation helpers (NumPy 2.x compatible, PEM model, zero site-packages edits).

NOTE: pyeit 1.2.4 supports Point Electrode Model (PEM) only — no contact impedance (CEM).
Complex conductivity is supported ONLY when PyEITMesh is initialized with a complex128 perm array.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import pyeit.eit.protocol as protocol_module
from pyeit.eit.fem import EITForward
from pyeit.mesh import PyEITMesh
from pyeit.mesh.mesh_circle import MeshCircle


class CompatibleMeshCircle(MeshCircle):
    """MeshCircle subclass avoiding NumPy 2.x removed alias `np.int`."""

    def _get_electrodes(self) -> np.ndarray:
        el_start = self.index_per_layer[self.n_layer - 1]
        el_len = self.pts_per_layer[self.n_layer]
        n = np.linspace(
            el_start, el_start + el_len, num=self.n_el, endpoint=False, dtype=int
        )
        n = n[::-1]
        n = np.roll(n, 1)
        return n


def build_protocol(
    n_el: int = 16,
    dist_exc: int = 1,
    step_meas: int = 1,
    parser_meas: str = "std",
):
    """Create standard adjacent measurement protocol (16x13 = 208 channels for defaults)."""
    return protocol_module.create(
        n_el=n_el, dist_exc=dist_exc, step_meas=step_meas, parser_meas=parser_meas
    )


def build_mesh(
    n_el: int = 16,
    n_layer: int = 8,
    perm_init: np.ndarray | complex | float | None = None,
    n_fan: int = 8,
) -> PyEITMesh:
    """Build a 2D circular PyEITMesh with NumPy 2.x compatibility.

    To solve complex conductivity, `perm_init` MUST be complex (e.g., complex128 array or 1.0+0j)
    so PyEITMesh initializes with complex128 dtype instead of silently dropping `.imag`.
    """
    model = CompatibleMeshCircle(n_fan=n_fan, n_layer=n_layer, n_el=n_el)
    pts, tri, el_pos = model.create()
    if perm_init is None:
        return PyEITMesh(element=tri, node=pts, el_pos=el_pos)
    if np.isscalar(perm_init):
        dtype = np.complex128 if np.iscomplexobj(perm_init) else np.float64
        perm_arr = np.full(tri.shape[0], perm_init, dtype=dtype)
    else:
        perm_arr = np.asarray(perm_init)
    return PyEITMesh(element=tri, node=pts, el_pos=el_pos, perm=perm_arr)


def solve_frame(fwd: EITForward, perm: np.ndarray) -> np.ndarray:
    """Solve one forward EIT frame, guarding against silent complex-to-real truncation."""
    perm_arr = np.asarray(perm)
    mesh_is_complex = np.iscomplexobj(fwd.mesh.perm)
    if np.iscomplexobj(perm_arr) and not mesh_is_complex:
        raise TypeError(
            "Complex `perm` passed to a real-initialized PyEITMesh; pyeit 1.2.4 silently drops "
            "imaginary parts! Rebuild mesh via build_mesh(..., perm_init=1.0+0j)."
        )
    if np.iscomplexobj(perm_arr):
        return np.asarray(fwd.solve_eit(perm=perm_arr.astype(np.complex128)), dtype=np.complex128)
    return np.asarray(fwd.solve_eit(perm=perm_arr.astype(np.float64)), dtype=np.float64)


def apply_electrode_rotation(
    node_base: np.ndarray,
    el_pos: np.ndarray,
    angles_deg: float | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Return a copy of `node_base` with electrode nodes rotated by `angles_deg`.

    Accepts either a scalar (uniform rigid rotation of all electrodes) or a length-`n_el`
    array (independent per-electrode angular jitter).
    """
    node = np.array(node_base, dtype=np.float64, copy=True)
    el_idx = np.asarray(el_pos, dtype=int)
    if np.isscalar(angles_deg):
        deg_arr = np.full(len(el_idx), float(angles_deg), dtype=np.float64)
    else:
        deg_arr = np.asarray(angles_deg, dtype=np.float64)
        if deg_arr.shape != (len(el_idx),):
            raise ValueError(f"Expected {len(el_idx)} angles, got shape {deg_arr.shape}")
    for i, idx in enumerate(el_idx):
        th = np.deg2rad(deg_arr[i])
        c, s = np.cos(th), np.sin(th)
        x, y = node[idx, 0], node[idx, 1]
        node[idx, 0] = c * x - s * y
        node[idx, 1] = s * x + c * y
    return node


def angle_to_sector8(cx: float, cy: float) -> int:
    deg = float(np.mod(np.degrees(np.arctan2(cy, cx)), 360.0))
    return int(np.floor(deg / 45.0)) % 8


def _sample_single_inclusion(
    rng: np.random.Generator,
    centroids: np.ndarray,
    eligible_mask: np.ndarray,
    r_min_center: float,
    r_max_outer: float,
    r_inc_range: Tuple[float, float],
    sector: int,
    max_tries: int = 500,
) -> Tuple[float, float, float, np.ndarray, int]:
    """Sample a circular inclusion inside `sector` hitting >= 1 eligible mesh element."""
    r_lo_inc, r_hi_inc = r_inc_range
    for attempt in range(1, max_tries + 1):
        rad = float(rng.uniform(r_lo_inc, r_hi_inc))
        r_hi = r_max_outer - rad
        if r_hi <= r_min_center:
            continue
        u = float(rng.uniform(0.0, 1.0))
        r_c = float(np.sqrt(r_min_center**2 + u * (r_hi**2 - r_min_center**2)))
        th = float(np.radians(rng.uniform(sector * 45.0, (sector + 1) * 45.0)))
        cx, cy = r_c * float(np.cos(th)), r_c * float(np.sin(th))
        hit = eligible_mask & (np.hypot(centroids[:, 0] - cx, centroids[:, 1] - cy) <= rad)
        if int(np.sum(hit)) >= 1:
            return cx, cy, rad, hit, attempt - 1
    raise RuntimeError(f"Failed to hit >=1 element in sector {sector} after {max_tries} tries.")


def _balanced_sectors(n: int, rng: np.random.Generator) -> List[int]:
    base = np.tile(np.arange(8, dtype=int), n // 8)
    rem = n % 8
    secs = np.concatenate([base, rng.choice(8, size=rem, replace=False)]) if rem else base
    rng.shuffle(secs)
    return secs.tolist()


def _balanced_subtypes(mode: str, n: int, rng: np.random.Generator) -> List[str]:
    choices = ["low_pos_edema", "high_pos_tumor", "neg_contrast"] if mode == "extremity" else ["low_pos_edema", "high_pos_tumor"]
    items = choices * (n // len(choices))
    rem = n % len(choices)
    if rem:
        items.extend(rng.choice(choices, size=rem, replace=False).tolist())
    rng.shuffle(items)
    return items


def generate_mode_dataset(
    config: Dict[str, Any],
    mode: str,
    split: str,
    seed: int,
    dielectric_cfg: Dict[str, Any] | None = None,
) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    """Generate one split matching Stage 2A schema with mandatory `n_el_inc >= 1` guard."""
    p_cfg = config["protocol"]
    m_cfg = config["mesh"]
    sp_cfg = config["splits"][split]

    n_el = int(p_cfg["n_el"])
    n_layer = int(sp_cfg["n_layer"])
    n_normal = int(sp_cfg["n_normal"])
    n_single = int(sp_cfg["n_single"])
    n_multi2 = int(sp_cfg["n_multi2"])
    r_brain = float(m_cfg["r_brain"])
    r_min_center = float(m_cfg["r_min_center"])
    r_inc_range = (float(m_cfg["r_inc_range"][0]), float(m_cfg["r_inc_range"][1]))

    # Defaults match verified Stage 2A assumptions (or read from dielectric_cfg)
    ext_bg = 0.25
    cran_skull_nom, cran_skull_rng = 0.010, (0.0043, 0.018)
    cran_brain_nom, cran_brain_rng = 0.107, (0.090, 0.120)
    cran_edema_rng, cran_tumor_rng = (0.118, 0.160), (0.250, 0.500)
    if dielectric_cfg is not None:
        a = dielectric_cfg["assumptions_currently_used_in_stage2a"]
        ext_bg = float(a["extremity_soft_tissue_proxy_S_m"])
        cr = a["cranial_stage2a_ranges_S_m"]
        cran_skull_nom = float(cr["sigma_skull_nominal"])
        cran_skull_rng = tuple(float(v) for v in cr["sigma_skull_range"])
        cran_brain_nom = float(cr["sigma_brain_nominal"])
        cran_brain_rng = tuple(float(v) for v in cr["sigma_brain_range"])
        cran_edema_rng = tuple(float(v) for v in cr["vasogenic_edema_range"])
        cran_tumor_rng = tuple(float(v) for v in cr["glioblastoma_range"])

    rng = np.random.default_rng(seed)
    mesh = build_mesh(n_el=n_el, n_layer=n_layer, perm_init=1.0, n_fan=int(m_cfg["n_fan"]))
    proto = build_protocol(
        n_el=n_el,
        dist_exc=int(p_cfg["dist_exc"]),
        step_meas=int(p_cfg["step_meas"]),
        parser_meas=str(p_cfg["parser_meas"]),
    )
    fwd = EITForward(mesh, proto)
    n_meas = int(p_cfg["n_meas"])

    centroids = mesh.node[mesh.element].mean(axis=1)
    rc = np.hypot(centroids[:, 0], centroids[:, 1])

    if mode == "extremity":
        skull_mask = np.zeros(mesh.n_elems, dtype=bool)
        eligible = np.ones(mesh.n_elems, dtype=bool)
        r_max_outer = 1.0 - float(m_cfg["r_bound_margin_ext"])
        perm_nom = np.full(mesh.n_elems, ext_bg, dtype=np.float64)
    elif mode == "cranial":
        skull_mask = rc >= r_brain
        eligible = ~skull_mask
        r_max_outer = r_brain - float(m_cfg["r_bound_margin_cran"])
        perm_nom = np.where(skull_mask, cran_skull_nom, cran_brain_nom).astype(np.float64)
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    v_ref_nom = solve_frame(fwd, perm_nom).astype(np.float32)
    total = n_normal + n_single + n_multi2
    V = np.zeros((total, n_meas), dtype=np.float32)
    V_ref_subj = np.zeros((total, n_meas), dtype=np.float32)
    labels = np.zeros(total, dtype=np.int8)
    rows: List[Dict[str, Any]] = []

    def draw_bg():
        if mode == "extremity":
            p_bg = np.full(mesh.n_elems, ext_bg, dtype=np.float64)
            return ext_bg, np.nan, p_bg, v_ref_nom.copy()
        s_bg = float(rng.uniform(*cran_brain_rng))
        s_sk = float(rng.uniform(*cran_skull_rng))
        p_bg = np.where(skull_mask, s_sk, s_bg).astype(np.float64)
        return s_bg, s_sk, p_bg, solve_frame(fwd, p_bg).astype(np.float32)

    def sample_inc_sigma(subtype: str, s_bg: float) -> float:
        if mode == "extremity":
            if subtype == "low_pos_edema":
                return float(s_bg * rng.uniform(1.10, 1.50))
            if subtype == "high_pos_tumor":
                return float(s_bg * rng.uniform(2.30, 4.70))
            return float(s_bg * rng.uniform(0.50, 0.80))
        if subtype == "low_pos_edema":
            return float(rng.uniform(max(cran_edema_rng[0], s_bg * 1.05), cran_edema_rng[1]))
        return float(rng.uniform(*cran_tumor_rng))

    idx = 0
    for _ in range(n_normal):
        s_bg, s_sk, _, v_rs = draw_bg()
        V[idx] = v_rs
        V_ref_subj[idx] = v_rs
        labels[idx] = 0
        rows.append({
            "sample_idx": idx, "mode": mode, "split": split, "label": 0, "anomaly_type": "normal",
            "cx": np.nan, "cy": np.nan, "radius": np.nan, "sector8": -1, "quadrant4": -1,
            "sigma_inc": np.nan, "sigma_bg": s_bg, "sigma_skull": s_sk, "contrast_ratio": 1.0,
            "mesh_layer": n_layer, "n_el_inc": 0,
        })
        idx += 1

    sectors = _balanced_sectors(n_single, rng)
    subtypes = _balanced_subtypes(mode, n_single, rng)
    for k in range(n_single):
        s_bg, s_sk, p_bg, v_rs = draw_bg()
        cx, cy, rad, hit, _ = _sample_single_inclusion(
            rng, centroids, eligible, r_min_center, r_max_outer, r_inc_range, sectors[k]
        )
        s_inc = sample_inc_sigma(subtypes[k], s_bg)
        perm = p_bg.copy()
        perm[hit] = s_inc
        V[idx] = solve_frame(fwd, perm).astype(np.float32)
        V_ref_subj[idx] = v_rs
        labels[idx] = 1
        sec = angle_to_sector8(cx, cy)
        rows.append({
            "sample_idx": idx, "mode": mode, "split": split, "label": 1, "anomaly_type": subtypes[k],
            "cx": cx, "cy": cy, "radius": rad, "sector8": sec, "quadrant4": sec // 2,
            "sigma_inc": s_inc, "sigma_bg": s_bg, "sigma_skull": s_sk, "contrast_ratio": s_inc / s_bg,
            "mesh_layer": n_layer, "n_el_inc": int(np.sum(hit)),
        })
        idx += 1

    sub_pool = ["low_pos_edema", "high_pos_tumor", "neg_contrast"] if mode == "extremity" else ["low_pos_edema", "high_pos_tumor"]
    for _ in range(n_multi2):
        s_bg, s_sk, p_bg, v_rs = draw_bg()
        cx1, cy1, rad1, hit1, _ = _sample_single_inclusion(
            rng, centroids, eligible, r_min_center, r_max_outer, r_inc_range, int(rng.integers(0, 8))
        )
        for _try in range(500):
            cx2, cy2, rad2, hit2, _ = _sample_single_inclusion(
                rng, centroids, eligible, r_min_center, r_max_outer, r_inc_range, int(rng.integers(0, 8))
            )
            if np.hypot(cx2 - cx1, cy2 - cy1) >= rad1 + rad2 + 0.05 and not np.any(hit1 & hit2):
                break
        else:
            raise RuntimeError("Failed to place non-overlapping 2nd inclusion.")
        s_inc1 = sample_inc_sigma(str(rng.choice(sub_pool)), s_bg)
        s_inc2 = sample_inc_sigma(str(rng.choice(sub_pool)), s_bg)
        perm = p_bg.copy()
        perm[hit1] = s_inc1
        perm[hit2] = s_inc2
        V[idx] = solve_frame(fwd, perm).astype(np.float32)
        V_ref_subj[idx] = v_rs
        labels[idx] = 1
        sec = angle_to_sector8(cx1, cy1)
        rows.append({
            "sample_idx": idx, "mode": mode, "split": split, "label": 1, "anomaly_type": "multi2",
            "cx": cx1, "cy": cy1, "radius": rad1, "sector8": sec, "quadrant4": sec // 2,
            "sigma_inc": s_inc1, "sigma_bg": s_bg, "sigma_skull": s_sk,
            "contrast_ratio": max(s_inc1 / s_bg, s_inc2 / s_bg),
            "mesh_layer": n_layer, "n_el_inc": int(np.sum(hit1)),
        })
        idx += 1

    order = rng.permutation(total)
    V, V_ref_subj, labels = V[order], V_ref_subj[order], labels[order]
    dV = (V - V_ref_subj).astype(np.float32)
    df = pd.DataFrame(rows).iloc[order].reset_index(drop=True)
    df["sample_idx"] = np.arange(total, dtype=int)

    arrays = {
        "V": V,
        "V_ref": v_ref_nom,
        "V_ref_subj": V_ref_subj,
        "dV": dV,
        "label": labels,
        "mesh_nodes": mesh.node.astype(np.float32),
        "mesh_elements": mesh.element.astype(np.int32),
        "el_pos": mesh.el_pos.astype(np.int32),
        "skull_mask": skull_mask,
    }
    return arrays, df
