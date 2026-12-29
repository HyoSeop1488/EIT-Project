"""2D Complete Electrode Model (CEM) FEM solvers (real float64 & complex128) and layered head meshes.

PHYSICAL SCOPE: 2D unit-depth slice (`h_z = 1.0 m` default) — NOT a 3D head volume.
Time-harmonic convention matches Gabriel (1996c) Eq. (4):
    eps*(omega)  = eps_r - j * sigma / (omega * eps0)
    gamma(omega) = sigma(omega) + j * omega * eps0 * eps_r(omega)
    z_l(omega)   = r_l + j * x_l(omega)   (capacitive skin-electrode interface has x_l < 0)

Complex saddle-point stiffness matrix `K` is symmetric (`K == K.T`, NOT Hermitian), preserving
exact complex electromagnetic reciprocity: U(inj=(a,b), meas=(c,d)) == U(inj=(c,d), meas=(a,b)).

NOTE ON REGION TAGS: By default `CEMMesh.tri_region` uses `0=brain, 1=csf, 2=skull, 3=scalp`
(matching `stage3b_explore_cem/`). When interfacing with air-inclusive 3D labels such as
WWU DUNEuro `3888381` (where raw `tag=0` is scalp colliding with air `0`), pass `tag_offset=1`
or call `shift_tags_for_air(tags, offset=1)` so air `0` never collides with scalp/brain.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from src.protocols import build_protocol_pairs

EPS0 = 8.8541878128e-12
N_EL_DEFAULT = 16

# Reference single-range conductivities (PARAMETRIC_4LAYER_SINGLE_RANGE_LITERATURE_APPROX, ~50 kHz)
SIGMA_EXT = 0.25
SIGMA_SCALP = 0.33
SIGMA_SKULL = 0.010
SIGMA_CSF = 1.79
SIGMA_BRAIN = 0.107
SIGMA_EDEMA = 0.135
SIGMA_TUMOR = 0.375

DEFAULT_HEAD_RADII_THICK: Tuple[float, float, float] = (0.72, 0.76, 0.85)
DEFAULT_HEAD_RADII_THIN: Tuple[float, float, float] = (0.79, 0.83, 0.92)


@dataclass
class CEMMesh:
    """2D triangular mesh with multi-edge finite boundary electrodes."""

    node: np.ndarray                 # (N_nodes, 2) physical coordinates [m]
    element: np.ndarray              # (N_tri, 3) CCW node indices
    el_edges: List[np.ndarray]       # len L; each (n_edges_l, 2) boundary edge node pairs
    el_edge_len: List[np.ndarray]    # len L; each (n_edges_l,) physical edge length [m]
    el_angles_rad: np.ndarray        # (L,) nominal center angle [rad]
    el_total_len: np.ndarray         # (L,) total physical arc length |e_l| [m]
    tri_area: np.ndarray             # (N_tri,) triangle areas [m^2]
    tri_centroid: np.ndarray         # (N_tri, 2) triangle centroids [m]
    tri_region: np.ndarray           # (N_tri,) integer region tag
    region_names: Dict[int, str]
    grad_b: np.ndarray               # (N_tri, 3) d(phi_i)/dx
    grad_c: np.ndarray               # (N_tri, 3) d(phi_i)/dy
    a: float                         # semi-major axis [m]
    b: float                         # semi-minor axis [m]
    n_el: int

    @property
    def n_nodes(self) -> int:
        return int(self.node.shape[0])

    @property
    def n_tri(self) -> int:
        return int(self.element.shape[0])

    @property
    def r_norm_centroid(self) -> np.ndarray:
        return np.sqrt((self.tri_centroid[:, 0] / self.a) ** 2 + (self.tri_centroid[:, 1] / self.b) ** 2)


def shift_tags_for_air(tags: np.ndarray, offset: int = 1) -> np.ndarray:
    """Shift tissue region tags by `+offset` so `0` remains strictly reserved for background air.

    Prevents the verified WWU DUNEuro `3888381` collision where raw `tag=0` (scalp) equals air `0`.
    """
    return np.asarray(tags, dtype=np.int32) + int(offset)


def admittivity(sigma: np.ndarray | float, eps_r: np.ndarray | float, freq_hz: float):
    """Return complex admittivity `gamma = sigma + j * omega * eps0 * eps_r` [S/m]."""
    w = 2.0 * np.pi * float(freq_hz)
    return np.asarray(sigma, dtype=np.float64) + 1j * w * EPS0 * np.asarray(eps_r, dtype=np.float64)


def _compute_tri_geometry(
    node: np.ndarray,
    element: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ensure CCW orientation and compute area, centroid, and P1 basis gradients."""
    elem = element.copy()
    p0 = node[elem[:, 0]]
    p1 = node[elem[:, 1]]
    p2 = node[elem[:, 2]]
    twice_area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    flip = twice_area < 0.0
    if np.any(flip):
        tmp = elem[flip, 1].copy()
        elem[flip, 1] = elem[flip, 2]
        elem[flip, 2] = tmp
        p0 = node[elem[:, 0]]
        p1 = node[elem[:, 1]]
        p2 = node[elem[:, 2]]
        twice_area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    if np.any(twice_area <= 0.0):
        raise ValueError(f"Degenerate or inverted triangle detected: min twice_area={twice_area.min()}")
    area = 0.5 * twice_area
    centroid = (p0 + p1 + p2) / 3.0
    b_coef = np.stack([p1[:, 1] - p2[:, 1], p2[:, 1] - p0[:, 1], p0[:, 1] - p1[:, 1]], axis=1)
    c_coef = np.stack([p2[:, 0] - p1[:, 0], p0[:, 0] - p2[:, 0], p1[:, 0] - p0[:, 0]], axis=1)
    return elem, area, centroid, b_coef / twice_area[:, None], c_coef / twice_area[:, None]


def _stitch_rings(
    idx_in: np.ndarray,
    idx_out: np.ndarray,
    theta_in: np.ndarray,
    theta_out: np.ndarray,
) -> np.ndarray:
    """Connect two closed concentric angle-ordered rings with valid CCW triangles."""
    n_in = len(idx_in)
    n_out = len(idx_out)
    if n_in == n_out:
        tris = []
        for i in range(n_in):
            in0 = int(idx_in[i])
            in1 = int(idx_in[(i + 1) % n_in])
            out0 = int(idx_out[i])
            out1 = int(idx_out[(i + 1) % n_out])
            tris.append((in0, out0, out1))
            tris.append((in0, out1, in1))
        return np.asarray(tris, dtype=np.int64)

    t_in = np.concatenate([theta_in, [theta_in[0] + 2.0 * np.pi]])
    t_out = np.concatenate([theta_out, [theta_out[0] + 2.0 * np.pi]])
    p_in = np.concatenate([idx_in, [idx_in[0]]])
    p_out = np.concatenate([idx_out, [idx_out[0]]])
    i, j = 0, 0
    tris = []
    while i < n_in or j < n_out:
        if i == n_in:
            tris.append((int(p_in[i]), int(p_out[j]), int(p_out[j + 1])))
            j += 1
        elif j == n_out:
            tris.append((int(p_in[i]), int(p_out[j]), int(p_in[i + 1])))
            i += 1
        elif t_in[i + 1] <= t_out[j + 1]:
            tris.append((int(p_in[i]), int(p_out[j]), int(p_in[i + 1])))
            i += 1
        else:
            tris.append((int(p_in[i]), int(p_out[j]), int(p_out[j + 1])))
            j += 1
    return np.asarray(tris, dtype=np.int64)


def _electrode_angle_grid(
    n_el: int,
    n_per_period: int,
    edges_per_el: int,
    el_coverage_frac: float | None = None,
) -> Tuple[np.ndarray, List[List[int]]]:
    period = 2.0 * np.pi / n_el
    n_gap = n_per_period - edges_per_el
    if n_gap < 1 or edges_per_el < 1:
        raise ValueError(f"Invalid edges_per_el={edges_per_el}, n_per_period={n_per_period}")

    if el_coverage_frac is None:
        n_total = n_el * n_per_period
        dtheta = 2.0 * np.pi / n_total
        offset = -0.5 * edges_per_el * dtheta
        angles_unw = offset + np.arange(n_total) * dtheta
        el_edge_pos = [[l * n_per_period + k for k in range(edges_per_el)] for l in range(n_el)]
        return angles_unw, el_edge_pos

    w_ang = period * float(el_coverage_frac)
    if not (0.0 < w_ang < period * 0.95):
        raise ValueError(f"el_coverage_frac={el_coverage_frac} out of valid range")
    gap_ang = period - w_ang
    angles_list: List[float] = []
    el_edge_pos = []
    for l in range(n_el):
        c = l * period
        el_start = c - 0.5 * w_ang
        base = len(angles_list)
        for k in range(edges_per_el):
            angles_list.append(el_start + k * (w_ang / edges_per_el))
        el_edge_pos.append([base + k for k in range(edges_per_el)])
        gap_start = c + 0.5 * w_ang
        for k in range(n_gap):
            angles_list.append(gap_start + k * (gap_ang / n_gap))
    return np.asarray(angles_list, dtype=np.float64), el_edge_pos


def build_layered_cem_mesh(
    radii_norm: Sequence[float],
    region_for_ring: Sequence[int] | None = None,
    region_names: Dict[int, str] | None = None,
    a: float = 0.095,
    b: float = 0.081,
    n_el: int = N_EL_DEFAULT,
    n_per_period: int = 8,
    edges_per_el: int = 2,
    el_coverage_frac: float | None = None,
    inner_growth: int = 16,
    outer_uniform_from: float = 0.60,
) -> CEMMesh:
    """Build a boundary-exact concentric 2D circular/elliptical CEM mesh."""
    r_arr = np.asarray(radii_norm, dtype=np.float64)
    if r_arr[-1] != 1.0 or np.any(np.diff(r_arr) <= 0.0) or r_arr[0] <= 0.0:
        raise ValueError("radii_norm must be strictly increasing in (0, 1] ending at 1.0")
    if region_for_ring is None:
        reg_rings = [0] * len(r_arr)
    else:
        if len(region_for_ring) != len(r_arr):
            raise ValueError("region_for_ring length must match radii_norm")
        reg_rings = [int(x) for x in region_for_ring]
    reg_names = dict(region_names) if region_names is not None else {0: "bg"}

    theta_bnd_unw, el_edge_pos = _electrode_angle_grid(
        n_el=n_el,
        n_per_period=n_per_period,
        edges_per_el=edges_per_el,
        el_coverage_frac=el_coverage_frac,
    )
    n_bnd = len(theta_bnd_unw)
    th0 = theta_bnd_unw[0]
    theta_bnd_rel = theta_bnd_unw - th0

    nodes_list: List[np.ndarray] = [np.array([[0.0, 0.0]], dtype=np.float64)]
    ring_idx_list: List[np.ndarray] = []
    ring_theta_list: List[np.ndarray] = []
    cur = 1

    n_rings = len(r_arr)
    for k, rk in enumerate(r_arr):
        if rk >= outer_uniform_from or k == n_rings - 1:
            cnt = n_bnd
            th_rel = theta_bnd_rel.copy()
        else:
            target = max(8, int(round(n_bnd * (rk / outer_uniform_from) / inner_growth)) * inner_growth)
            cnt = min(n_bnd, max(8, target))
            th_rel = np.linspace(0.0, 2.0 * np.pi, num=cnt, endpoint=False)
        th_abs = th_rel + th0
        nodes_list.append(np.stack([a * rk * np.cos(th_abs), b * rk * np.sin(th_abs)], axis=1))
        ring_idx_list.append(np.arange(cur, cur + cnt, dtype=np.int64))
        ring_theta_list.append(th_rel)
        cur += cnt

    node = np.vstack(nodes_list)
    tris_list: List[np.ndarray] = []
    reg_list: List[np.ndarray] = []
    idx0 = ring_idx_list[0]
    n0 = len(idx0)
    t_center = np.array([(0, int(idx0[i]), int(idx0[(i + 1) % n0])) for i in range(n0)], dtype=np.int64)
    tris_list.append(t_center)
    reg_list.append(np.full(len(t_center), reg_rings[0], dtype=np.int32))
    for k in range(1, n_rings):
        t_k = _stitch_rings(ring_idx_list[k - 1], ring_idx_list[k], ring_theta_list[k - 1], ring_theta_list[k])
        tris_list.append(t_k)
        reg_list.append(np.full(len(t_k), reg_rings[k], dtype=np.int32))

    element, tri_area, tri_centroid, grad_b, grad_c = _compute_tri_geometry(node, np.vstack(tris_list))
    tri_region = np.concatenate(reg_list)

    bnd_idx = ring_idx_list[-1]
    el_edges: List[np.ndarray] = []
    el_edge_len: List[np.ndarray] = []
    el_total_len = np.zeros(n_el, dtype=np.float64)
    el_angles_rad = np.linspace(0.0, 2.0 * np.pi, num=n_el, endpoint=False)
    for l in range(n_el):
        edges = np.array(
            [[int(bnd_idx[p]), int(bnd_idx[(p + 1) % n_bnd])] for p in el_edge_pos[l]],
            dtype=np.int64,
        )
        lens = np.linalg.norm(node[edges[:, 1]] - node[edges[:, 0]], axis=1)
        el_edges.append(edges)
        el_edge_len.append(lens)
        el_total_len[l] = float(np.sum(lens))

    return CEMMesh(
        node=node,
        element=element,
        el_edges=el_edges,
        el_edge_len=el_edge_len,
        el_angles_rad=el_angles_rad,
        el_total_len=el_total_len,
        tri_area=tri_area,
        tri_centroid=tri_centroid,
        tri_region=tri_region,
        region_names=reg_names,
        grad_b=grad_b,
        grad_c=grad_c,
        a=float(a),
        b=float(b),
        n_el=int(n_el),
    )


def make_head_radii(
    r_brain: float = 0.72,
    r_csf: float = 0.76,
    r_skull: float = 0.85,
    n_brain_rings: int = 8,
    n_csf_rings: int = 2,
    n_skull_rings: int = 3,
    n_scalp_rings: int = 3,
    tag_offset: int = 0,
) -> Tuple[List[float], List[int], Dict[int, str]]:
    """Build concentric normalized radii for 4-layer head (`brain`, `csf`, `skull`, `scalp`).

    Pass `tag_offset=1` to reserve tag `0` strictly for air when mixing with air-tagged meshes.
    """
    r_b = list(np.linspace(r_brain / n_brain_rings, r_brain, n_brain_rings))
    r_c = list(np.linspace(r_brain, r_csf, n_csf_rings + 1)[1:])
    r_sk = list(np.linspace(r_csf, r_skull, n_skull_rings + 1)[1:])
    r_sc = list(np.linspace(r_skull, 1.0, n_scalp_rings + 1)[1:])
    radii = r_b + r_c + r_sk + r_sc
    o = int(tag_offset)
    regions = ([o + 0] * len(r_b)) + ([o + 1] * len(r_c)) + ([o + 2] * len(r_sk)) + ([o + 3] * len(r_sc))
    names = {o + 0: "brain", o + 1: "csf", o + 2: "skull", o + 3: "scalp"}
    return radii, regions, names


def make_uniform_radii(n_rings: int = 12, tag_offset: int = 0) -> Tuple[List[float], List[int], Dict[int, str]]:
    radii = list(np.linspace(1.0 / n_rings, 1.0, n_rings))
    o = int(tag_offset)
    return radii, [o] * len(radii), {o: "bg"}


def build_head_mesh(
    a: float = 0.095,
    b: float = 0.081,
    n_per_period: int = 8,
    edges_per_el: int = 2,
    fine: bool = False,
    r_brain: float = 0.72,
    r_csf: float = 0.76,
    r_skull: float = 0.85,
    tag_offset: int = 0,
    n_el: int = N_EL_DEFAULT,
) -> CEMMesh:
    """Build 4-layer elliptical head CEM mesh (thick default or thin `0.79/0.83/0.92`)."""
    if not fine:
        radii, regs, names = make_head_radii(
            r_brain=r_brain,
            r_csf=r_csf,
            r_skull=r_skull,
            n_brain_rings=7,
            n_csf_rings=1,
            n_skull_rings=2,
            n_scalp_rings=2,
            tag_offset=tag_offset,
        )
        return build_layered_cem_mesh(
            radii,
            regs,
            names,
            a=a,
            b=b,
            n_el=n_el,
            n_per_period=n_per_period,
            edges_per_el=edges_per_el,
            inner_growth=16,
            outer_uniform_from=0.58,
        )
    radii, regs, names = make_head_radii(
        r_brain=r_brain,
        r_csf=r_csf,
        r_skull=r_skull,
        n_brain_rings=9,
        n_csf_rings=2,
        n_skull_rings=3,
        n_scalp_rings=3,
        tag_offset=tag_offset,
    )
    return build_layered_cem_mesh(
        radii,
        regs,
        names,
        a=a,
        b=b,
        n_el=n_el,
        n_per_period=n_per_period + 2,
        edges_per_el=edges_per_el,
        el_coverage_frac=edges_per_el / n_per_period,
        inner_growth=16,
        outer_uniform_from=0.55,
    )


def build_jittered_head_mesh(
    delta_angles_rad: np.ndarray,
    a: float = 0.095,
    b: float = 0.081,
    n_per_period: int = 8,
    edges_per_el: int = 2,
    fine: bool = False,
    r_brain: float = 0.72,
    r_csf: float = 0.76,
    r_skull: float = 0.85,
    tag_offset: int = 0,
    n_el: int = N_EL_DEFAULT,
) -> CEMMesh:
    """Build 4-layer elliptical CEM head mesh with per-electrode center-angle jitter.

    Matches `build_head_mesh(..., fine=fine)` to machine precision at zero jitter.
    """
    d_ang = np.asarray(delta_angles_rad, dtype=np.float64)
    if d_ang.shape != (n_el,):
        raise ValueError(f"Expected delta_angles_rad shape ({n_el},), got {d_ang.shape}")
    period = 2.0 * np.pi / n_el
    eff_npp = n_per_period + 2 if fine else n_per_period
    el_coverage_frac = edges_per_el / n_per_period
    w_ang = period * el_coverage_frac
    n_gap = eff_npp - edges_per_el
    if n_gap < 1 or edges_per_el < 1:
        raise ValueError(f"Invalid edges_per_el={edges_per_el}, eff_npp={eff_npp}")

    el_centers = np.array([l * period + d_ang[l] for l in range(n_el)], dtype=np.float64)
    angles_list: List[float] = []
    el_edge_pos: List[List[int]] = []
    for l in range(n_el):
        c_cur = el_centers[l]
        c_nxt = el_centers[(l + 1) % n_el] + (2.0 * np.pi if l == n_el - 1 else 0.0)
        el_start = c_cur - 0.5 * w_ang
        el_end = c_cur + 0.5 * w_ang
        gap = (c_nxt - 0.5 * w_ang) - el_end
        if gap <= 1e-4:
            raise ValueError(f"Electrode overlap/pinch between e{l} and e{(l + 1) % n_el}: gap={gap:.4e}")
        base = len(angles_list)
        for k in range(edges_per_el):
            angles_list.append(el_start + k * (w_ang / edges_per_el))
        el_edge_pos.append([base + k for k in range(edges_per_el)])
        for k in range(n_gap):
            angles_list.append(el_end + k * (gap / n_gap))

    theta_bnd_unw = np.asarray(angles_list, dtype=np.float64)
    if np.any(np.diff(theta_bnd_unw) <= 0.0) or (theta_bnd_unw[0] + 2.0 * np.pi <= theta_bnd_unw[-1]):
        raise ValueError("Boundary angles are not strictly increasing")
    n_bnd = len(theta_bnd_unw)
    th0 = theta_bnd_unw[0]
    theta_bnd_rel = theta_bnd_unw - th0

    if not fine:
        radii, reg_rings, reg_names = make_head_radii(
            r_brain=r_brain,
            r_csf=r_csf,
            r_skull=r_skull,
            n_brain_rings=7,
            n_csf_rings=1,
            n_skull_rings=2,
            n_scalp_rings=2,
            tag_offset=tag_offset,
        )
        outer_uniform_from = 0.58
    else:
        radii, reg_rings, reg_names = make_head_radii(
            r_brain=r_brain,
            r_csf=r_csf,
            r_skull=r_skull,
            n_brain_rings=9,
            n_csf_rings=2,
            n_skull_rings=3,
            n_scalp_rings=3,
            tag_offset=tag_offset,
        )
        outer_uniform_from = 0.55

    r_arr = np.asarray(radii, dtype=np.float64)
    inner_growth = 16
    nodes_list: List[np.ndarray] = [np.array([[0.0, 0.0]], dtype=np.float64)]
    ring_idx_list: List[np.ndarray] = []
    ring_theta_list: List[np.ndarray] = []
    cur = 1
    for k, rk in enumerate(r_arr):
        if rk >= outer_uniform_from or k == len(r_arr) - 1:
            cnt = n_bnd
            th_rel = theta_bnd_rel.copy()
        else:
            target = max(8, int(round(n_bnd * (rk / outer_uniform_from) / inner_growth)) * inner_growth)
            cnt = min(n_bnd, max(8, target))
            th_rel = np.linspace(0.0, 2.0 * np.pi, num=cnt, endpoint=False)
        th_abs = th_rel + th0
        nodes_list.append(np.stack([a * rk * np.cos(th_abs), b * rk * np.sin(th_abs)], axis=1))
        ring_idx_list.append(np.arange(cur, cur + cnt, dtype=np.int64))
        ring_theta_list.append(th_rel)
        cur += cnt

    node = np.vstack(nodes_list)
    tris_list: List[np.ndarray] = []
    reg_list: List[np.ndarray] = []
    idx0 = ring_idx_list[0]
    n0 = len(idx0)
    t_center = np.array([(0, int(idx0[i]), int(idx0[(i + 1) % n0])) for i in range(n0)], dtype=np.int64)
    tris_list.append(t_center)
    reg_list.append(np.full(len(t_center), reg_rings[0], dtype=np.int32))
    for k in range(1, len(r_arr)):
        t_k = _stitch_rings(ring_idx_list[k - 1], ring_idx_list[k], ring_theta_list[k - 1], ring_theta_list[k])
        tris_list.append(t_k)
        reg_list.append(np.full(len(t_k), reg_rings[k], dtype=np.int32))

    element, tri_area, tri_centroid, grad_b, grad_c = _compute_tri_geometry(node, np.vstack(tris_list))
    tri_region = np.concatenate(reg_list)

    bnd_idx = ring_idx_list[-1]
    el_edges: List[np.ndarray] = []
    el_edge_len: List[np.ndarray] = []
    el_total_len = np.zeros(n_el, dtype=np.float64)
    for l in range(n_el):
        edges = np.array(
            [[int(bnd_idx[p]), int(bnd_idx[(p + 1) % n_bnd])] for p in el_edge_pos[l]],
            dtype=np.int64,
        )
        lens = np.linalg.norm(node[edges[:, 1]] - node[edges[:, 0]], axis=1)
        el_edges.append(edges)
        el_edge_len.append(lens)
        el_total_len[l] = float(np.sum(lens))

    return CEMMesh(
        node=node,
        element=element,
        el_edges=el_edges,
        el_edge_len=el_edge_len,
        el_angles_rad=el_centers,
        el_total_len=el_total_len,
        tri_area=tri_area,
        tri_centroid=tri_centroid,
        tri_region=tri_region,
        region_names=reg_names,
        grad_b=grad_b,
        grad_c=grad_c,
        a=float(a),
        b=float(b),
        n_el=int(n_el),
    )


def build_disk_mesh(
    radius: float = 0.060,
    n_rings: int = 12,
    n_per_period: int = 8,
    edges_per_el: int = 2,
    el_coverage_frac: float | None = None,
    n_el: int = N_EL_DEFAULT,
    tag_offset: int = 0,
) -> CEMMesh:
    radii, regs, names = make_uniform_radii(n_rings=n_rings, tag_offset=tag_offset)
    return build_layered_cem_mesh(
        radii,
        regs,
        names,
        a=radius,
        b=radius,
        n_el=n_el,
        n_per_period=n_per_period,
        edges_per_el=edges_per_el,
        el_coverage_frac=el_coverage_frac,
        inner_growth=16,
        outer_uniform_from=0.55,
    )


def _region_id_by_name(mesh: CEMMesh, name: str) -> int:
    for rid, rname in mesh.region_names.items():
        if rname == name:
            return int(rid)
    raise KeyError(f"Region {name!r} not found in mesh.region_names={mesh.region_names}")


def head_conductivity(
    mesh: CEMMesh,
    mode: str = "4layer",
    sigma_scalp: float = SIGMA_SCALP,
    sigma_skull: float = SIGMA_SKULL,
    sigma_csf: float = SIGMA_CSF,
    sigma_brain: float = SIGMA_BRAIN,
) -> np.ndarray:
    """Assign background real conductivity by named region (`2layer`, `3layer`, `4layer`, `hom`)."""
    r = mesh.tri_region
    sig = np.full(mesh.n_tri, sigma_brain, dtype=np.float64)
    if mode == "hom":
        return sig
    id_csf = _region_id_by_name(mesh, "csf")
    id_skull = _region_id_by_name(mesh, "skull")
    id_scalp = _region_id_by_name(mesh, "scalp")
    if mode == "2layer":
        sig[r == id_csf] = sigma_brain
        sig[r == id_skull] = sigma_skull
        sig[r == id_scalp] = sigma_skull
        return sig
    if mode == "3layer":
        sig[r == id_csf] = sigma_csf
        sig[r == id_skull] = sigma_skull
        sig[r == id_scalp] = sigma_skull
        return sig
    if mode == "4layer":
        sig[r == id_csf] = sigma_csf
        sig[r == id_skull] = sigma_skull
        sig[r == id_scalp] = sigma_scalp
        return sig
    raise ValueError(f"Unknown head mode: {mode!r}")


def head_admittivity(
    mesh: CEMMesh,
    bg_dict: Dict[str, Tuple[float, float]],
    freq_hz: float,
    skull_override: float | None = None,
) -> np.ndarray:
    """Assign complex admittivity `gamma` from `{region_name: (sigma, eps_r)}` map."""
    r = mesh.tri_region
    sig = np.empty(mesh.n_tri, dtype=np.float64)
    er = np.empty(mesh.n_tri, dtype=np.float64)
    for rid, name in mesh.region_names.items():
        if name not in bg_dict:
            raise KeyError(f"Missing dielectric entry for region {name!r}")
        s_val, e_val = bg_dict[name]
        if name == "skull" and skull_override is not None:
            s_val = skull_override
        m = r == int(rid)
        sig[m] = float(s_val)
        er[m] = float(e_val)
    return admittivity(sig, er, freq_hz)


def add_inclusion(
    sigma_base: np.ndarray,
    mesh: CEMMesh,
    cx: float,
    cy: float,
    r_inc: float,
    sigma_inc: float,
    region_mask: int | None = None,
) -> np.ndarray:
    """Return copy of `sigma_base` with circular inclusion at `(cx, cy)` radius `r_inc` [m]."""
    sig = sigma_base.copy()
    d2 = (mesh.tri_centroid[:, 0] - cx) ** 2 + (mesh.tri_centroid[:, 1] - cy) ** 2
    mask = d2 <= r_inc * r_inc
    if region_mask is not None:
        mask &= mesh.tri_region == int(region_mask)
    sig[mask] = sigma_inc
    return sig


def add_complex_inclusion(
    gamma_base: np.ndarray,
    mesh: CEMMesh,
    cx: float,
    cy: float,
    r_inc: float,
    sigma_inc: float,
    eps_r_inc: float,
    freq_hz: float,
    region_mask: int | None = None,
) -> np.ndarray:
    """Return copy of `gamma_base` with complex circular inclusion at `(cx, cy)`."""
    gam = gamma_base.copy()
    d2 = (mesh.tri_centroid[:, 0] - cx) ** 2 + (mesh.tri_centroid[:, 1] - cy) ** 2
    mask = d2 <= r_inc * r_inc
    if region_mask is not None:
        mask &= mesh.tri_region == int(region_mask)
    gam[mask] = admittivity(sigma_inc, eps_r_inc, freq_hz)
    return gam


def _precompute_boundary_pattern(mesh: CEMMesh) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    N = mesh.n_nodes
    br: List[int] = []
    bc: List[int] = []
    bv_unit: List[float] = []
    b_el_idx: List[int] = []
    for l in range(mesh.n_el):
        u_l = N + l
        for (i_n, j_n), h in zip(mesh.el_edges[l], mesh.el_edge_len[l]):
            i_n = int(i_n)
            j_n = int(j_n)
            h = float(h)
            c_diag = h / 3.0
            c_off = h / 6.0
            br.extend([i_n, j_n, i_n, j_n])
            bc.extend([i_n, j_n, j_n, i_n])
            bv_unit.extend([c_diag, c_diag, c_off, c_off])
            b_el_idx.extend([l, l, l, l])
            c_ne = -0.5 * h
            br.extend([i_n, j_n, u_l, u_l])
            bc.extend([u_l, u_l, i_n, j_n])
            bv_unit.extend([c_ne, c_ne, c_ne, c_ne])
            b_el_idx.extend([l, l, l, l])
        br.append(u_l)
        bc.append(u_l)
        bv_unit.append(float(mesh.el_total_len[l]))
        b_el_idx.append(l)
    return (
        np.asarray(br, dtype=np.int64),
        np.asarray(bc, dtype=np.int64),
        np.asarray(bv_unit, dtype=np.float64),
        np.asarray(b_el_idx, dtype=np.int64),
    )


class CEMForward:
    """Real float64 saddle-point 2D CEM forward + exact adjoint Jacobian solver (`h_z=1.0 m` slice)."""

    def __init__(self, mesh: CEMMesh, h_z: float = 1.0):
        if h_z <= 0.0:
            raise ValueError(f"h_z must be > 0, got {h_z}")
        self.mesh = mesh
        self.h_z = float(h_z)
        self.N = mesh.n_nodes
        self.L = mesh.n_el
        self.dim = self.N + self.L + 1

        elem = mesh.element
        area = mesh.tri_area
        gb = mesh.grad_b
        gc = mesh.grad_c
        ke_unit = (self.h_z * area[:, None, None]) * (
            gb[:, :, None] * gb[:, None, :] + gc[:, :, None] * gc[:, None, :]
        )
        self._tri_rows = np.broadcast_to(elem[:, :, None], (mesh.n_tri, 3, 3)).reshape(-1)
        self._tri_cols = np.broadcast_to(elem[:, None, :], (mesh.n_tri, 3, 3)).reshape(-1)
        self._ke_unit_flat = ke_unit.reshape(mesh.n_tri, 9)

        br, bc, bv_unit, b_el = _precompute_boundary_pattern(mesh)
        self._bnd_r = br
        self._bnd_c = bc
        self._bnd_v_unit = self.h_z * bv_unit
        self._bnd_el = b_el

        g_idx = self.dim - 1
        u_idx = np.arange(self.N, self.N + self.L, dtype=np.int64)
        self._gauge_r = np.concatenate([u_idx, np.full(self.L, g_idx, dtype=np.int64)])
        self._gauge_c = np.concatenate([np.full(self.L, g_idx, dtype=np.int64), u_idx])
        self._gauge_v = np.ones(2 * self.L, dtype=np.float64)

        self._all_r = np.concatenate([self._tri_rows, self._bnd_r, self._gauge_r])
        self._all_c = np.concatenate([self._tri_cols, self._bnd_c, self._gauge_c])

        rhs = np.zeros((self.dim, self.L), dtype=np.float64)
        rhs[self.N : self.N + self.L, :] = np.eye(self.L, dtype=np.float64) - 1.0 / self.L
        self._rhs_basis = rhs

    def assemble(self, sigma: np.ndarray, z_el: np.ndarray | float) -> sparse.csc_matrix:
        sig = np.asarray(sigma, dtype=np.float64)
        if sig.shape != (self.mesh.n_tri,):
            raise ValueError(f"sigma shape {sig.shape} != ({self.mesh.n_tri},)")
        if np.any(sig <= 0.0):
            raise ValueError("sigma must be strictly positive")
        if np.isscalar(z_el):
            z = np.full(self.L, float(z_el), dtype=np.float64)
        else:
            z = np.asarray(z_el, dtype=np.float64)
            if z.shape != (self.L,):
                raise ValueError(f"z_el shape {z.shape} != ({self.L},)")
        if np.any(z <= 0.0):
            raise ValueError("z_el must be strictly positive")

        int_vals = (self._ke_unit_flat * sig[:, None]).reshape(-1)
        bnd_vals = self._bnd_v_unit * (1.0 / z)[self._bnd_el]
        vals = np.concatenate([int_vals, bnd_vals, self._gauge_v])
        return sparse.csc_matrix((vals, (self._all_r, self._all_c)), shape=(self.dim, self.dim))

    def solve_basis(self, sigma: np.ndarray, z_el: np.ndarray | float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sol = splu(self.assemble(sigma, z_el)).solve(self._rhs_basis)
        return sol[: self.N, :], sol[self.N : self.N + self.L, :], sol[self.dim - 1, :]

    def solve_bipolar(
        self,
        sigma: np.ndarray,
        z_el: np.ndarray | float,
        a: int,
        b: int,
        current: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        rhs = np.zeros(self.dim, dtype=np.float64)
        rhs[self.N + a] = current
        rhs[self.N + b] = -current
        sol = splu(self.assemble(sigma, z_el)).solve(rhs)
        return sol[: self.N], sol[self.N : self.N + self.L], float(sol[self.dim - 1])

    def compute_jacobian(self, phi_basis: np.ndarray, pairs: np.ndarray) -> np.ndarray:
        """Exact adjoint Jacobian `J[ch, k] = d(U_{c,d}^{(a,b)}) / d(sigma_k)`."""
        phi_tri = phi_basis[self.mesh.element]
        gx = np.einsum("ti,til->tl", self.mesh.grad_b, phi_tri)
        gy = np.einsum("ti,til->tl", self.mesh.grad_c, phi_tri)
        a, b, c, d = pairs[:, 0], pairs[:, 1], pairs[:, 2], pairs[:, 3]
        ex_gx = (gx[:, a] - gx[:, b]).T
        ex_gy = (gy[:, a] - gy[:, b]).T
        ms_gx = (gx[:, c] - gx[:, d]).T
        ms_gy = (gy[:, c] - gy[:, d]).T
        return -(ex_gx * ms_gx + ex_gy * ms_gy) * (self.h_z * self.mesh.tri_area[None, :])


class ComplexCEMForward:
    """Non-Hermitian symmetric complex128 2D CEM solver (`h_z=1.0 m` slice; supports complex `z_l(omega)`)."""

    def __init__(self, mesh: CEMMesh, h_z: float = 1.0):
        if h_z <= 0.0:
            raise ValueError(f"h_z must be > 0, got {h_z}")
        self.mesh = mesh
        self.h_z = float(h_z)
        self.N = mesh.n_nodes
        self.L = mesh.n_el
        self.dim = self.N + self.L + 1

        elem = mesh.element
        area = mesh.tri_area
        gb = mesh.grad_b
        gc = mesh.grad_c
        ke_unit = (self.h_z * area[:, None, None]) * (
            gb[:, :, None] * gb[:, None, :] + gc[:, :, None] * gc[:, None, :]
        )
        self._tri_rows = np.broadcast_to(elem[:, :, None], (mesh.n_tri, 3, 3)).reshape(-1)
        self._tri_cols = np.broadcast_to(elem[:, None, :], (mesh.n_tri, 3, 3)).reshape(-1)
        self._ke_unit_flat = ke_unit.reshape(mesh.n_tri, 9)

        br, bc, bv_unit, b_el = _precompute_boundary_pattern(mesh)
        self._bnd_r = br
        self._bnd_c = bc
        self._bnd_v_unit = self.h_z * bv_unit
        self._bnd_el = b_el

        g_idx = self.dim - 1
        u_idx = np.arange(self.N, self.N + self.L, dtype=np.int64)
        self._gauge_r = np.concatenate([u_idx, np.full(self.L, g_idx, dtype=np.int64)])
        self._gauge_c = np.concatenate([np.full(self.L, g_idx, dtype=np.int64), u_idx])
        self._gauge_v = np.ones(2 * self.L, dtype=np.complex128)

        self._all_r = np.concatenate([self._tri_rows, self._bnd_r, self._gauge_r])
        self._all_c = np.concatenate([self._tri_cols, self._bnd_c, self._gauge_c])

        rhs = np.zeros((self.dim, self.L), dtype=np.complex128)
        rhs[self.N : self.N + self.L, :] = np.eye(self.L, dtype=np.complex128) - 1.0 / self.L
        self._rhs_basis = rhs

    def assemble(self, gamma: np.ndarray, z_el: np.ndarray | complex | float) -> sparse.csc_matrix:
        g = np.asarray(gamma, dtype=np.complex128)
        if g.shape != (self.mesh.n_tri,):
            raise ValueError(f"gamma shape {g.shape} != ({self.mesh.n_tri},)")
        if np.any(np.real(g) <= 0.0):
            raise ValueError("Re(gamma) must be strictly positive")
        if np.isscalar(z_el):
            z = np.full(self.L, complex(z_el), dtype=np.complex128)
        else:
            z = np.asarray(z_el, dtype=np.complex128)
            if z.shape != (self.L,):
                raise ValueError(f"z_el shape {z.shape} != ({self.L},)")
        if np.any(np.real(z) <= 0.0):
            raise ValueError("Re(z_el) must be strictly positive")

        int_vals = (self._ke_unit_flat * g[:, None]).reshape(-1)
        bnd_vals = self._bnd_v_unit * (1.0 / z)[self._bnd_el]
        vals = np.concatenate([int_vals, bnd_vals, self._gauge_v])
        return sparse.csc_matrix((vals, (self._all_r, self._all_c)), shape=(self.dim, self.dim))

    def solve_basis(
        self,
        gamma: np.ndarray,
        z_el: np.ndarray | complex | float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sol = splu(self.assemble(gamma, z_el)).solve(self._rhs_basis)
        return sol[: self.N, :], sol[self.N : self.N + self.L, :], sol[self.dim - 1, :]

    def solve_bipolar(
        self,
        gamma: np.ndarray,
        z_el: np.ndarray | complex | float,
        a: int,
        b: int,
        current: complex = 1.0 + 0.0j,
    ) -> Tuple[np.ndarray, np.ndarray, complex]:
        rhs = np.zeros(self.dim, dtype=np.complex128)
        rhs[self.N + a] = current
        rhs[self.N + b] = -current
        sol = splu(self.assemble(gamma, z_el)).solve(rhs)
        return sol[: self.N], sol[self.N : self.N + self.L], complex(sol[self.dim - 1])

    def compute_jacobian(self, phi_basis: np.ndarray, pairs: np.ndarray) -> np.ndarray:
        """Exact holomorphic complex adjoint Jacobian `d(U_{c,d}^{(a,b)}) / d(gamma_k)` (NO conjugation)."""
        phi_tri = phi_basis[self.mesh.element]
        gx = np.einsum("ti,til->tl", self.mesh.grad_b, phi_tri)
        gy = np.einsum("ti,til->tl", self.mesh.grad_c, phi_tri)
        a, b, c, d = pairs[:, 0], pairs[:, 1], pairs[:, 2], pairs[:, 3]
        ex_gx = (gx[:, a] - gx[:, b]).T
        ex_gy = (gy[:, a] - gy[:, b]).T
        ms_gx = (gx[:, c] - gx[:, d]).T
        ms_gy = (gy[:, c] - gy[:, d]).T
        return -(ex_gx * ms_gx + ex_gy * ms_gy) * (self.h_z * self.mesh.tri_area[None, :])


def check_jacobian_fd4(
    fwd: CEMForward | ComplexCEMForward,
    cond: np.ndarray,
    z_el: np.ndarray | complex | float,
    pairs: np.ndarray,
    elem_indices: Sequence[int],
    eps_rel: float = 1e-3,
) -> Dict[str, float]:
    """Compare exact adjoint Jacobian columns against 4th-order central finite differences.

    Uses `eps_rel=1e-3` by default to avoid float64 cancellation behind skull+CSF barriers.
    """
    phi_b, _, _ = fwd.solve_basis(cond, z_el)
    J_adj = fwd.compute_jacobian(phi_b, pairs)
    max_rel = 0.0
    max_abs = 0.0
    for tk in elem_indices:
        t = int(tk)
        h = eps_rel * float(np.real(cond[t]))

        def _eval(delta: float) -> np.ndarray:
            cp = cond.copy()
            cp[t] = cp[t] + delta
            _, Up, _ = fwd.solve_basis(cp, z_el)
            return extract_voltages(Up, pairs)

        fd_col = (-_eval(2.0 * h) + 8.0 * _eval(h) - 8.0 * _eval(-h) + _eval(-2.0 * h)) / (12.0 * h)
        ad_col = J_adj[:, t]
        max_abs = max(max_abs, float(np.max(np.abs(fd_col - ad_col))))
        denom = max(float(np.linalg.norm(fd_col)), 1e-18)
        max_rel = max(max_rel, float(np.linalg.norm(fd_col - ad_col) / denom))
    return {"max_rel_err": max_rel, "max_abs_err": max_abs, "eps_rel": float(eps_rel)}


def build_cem_protocols(n_el: int = N_EL_DEFAULT) -> Dict[str, np.ndarray]:
    """Return canonical excitation-relative `(M, 4)` protocol tables via `src.protocols`."""
    return {
        "adj_d1": build_protocol_pairs("adj_d1", n_el=n_el, rel_order=True),
        "skip3_d4": build_protocol_pairs("skip3_d4", n_el=n_el, rel_order=True),
        "skip5_d6": build_protocol_pairs("skip5_d6", n_el=n_el, rel_order=True),
        "opp_unique": build_protocol_pairs("opp_unique_d8", n_el=n_el, rel_order=True),
        "hybrid_full": build_protocol_pairs("hybrid_full", n_el=n_el, rel_order=True),
    }


def extract_voltages(U_basis: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Compute bipolar differential voltages `U_{meas_c} - U_{meas_d}` for excitation `(ex_a, ex_b)`."""
    a, b, c, d = pairs[:, 0], pairs[:, 1], pairs[:, 2], pairs[:, 3]
    return (U_basis[c, a] - U_basis[c, b]) - (U_basis[d, a] - U_basis[d, b])


def touching_electrode_mask(pairs: np.ndarray, bad_els: Sequence[int]) -> np.ndarray:
    """Boolean mask `(M,)` True for valid channels NOT touching any electrode in `bad_els`."""
    bad = {int(e) for e in bad_els}
    valid = np.ones(len(pairs), dtype=bool)
    for k, (a, b, c, d) in enumerate(pairs):
        if int(a) in bad or int(b) in bad or int(c) in bad or int(d) in bad:
            valid[k] = False
    return valid


def angle_to_sector8(cx: float, cy: float) -> int:
    deg = float(np.mod(np.degrees(np.arctan2(cy, cx)), 360.0))
    return int(np.floor(deg / 45.0)) % 8


def angular_err_deg(pred_xy: np.ndarray, true_xy: np.ndarray) -> np.ndarray:
    a_p = np.arctan2(pred_xy[:, 1], pred_xy[:, 0])
    a_t = np.arctan2(true_xy[:, 1], true_xy[:, 0])
    return np.degrees(np.abs(np.angle(np.exp(1j * (a_p - a_t)))))
