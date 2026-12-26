"""Exact 2D Complete Electrode Model (CEM) FEM Solver & Layered Anatomical Mesh Generator.

Self-contained scipy.sparse + NumPy implementation for Stage 3B-Explore-CEM.
Does NOT modify any repository core files.

Exact weak form on 2D unit-depth domain Omega (L = 16 finite boundary electrodes e_l):
    int_Omega sigma grad(u).grad(v) dx
      + sum_{l=1}^L (1 / z_l) int_{e_l} (u - U_l)(v - V_l) ds
      = sum_{l=1}^L I_l V_l

Subject to zero-sum electrode potential gauge sum_{l=1}^L U_l = 0 (exact symmetric
Lagrange-multiplier saddle-point system of size (N_nodes + L + 1)).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pyeit.eit.protocol as protocol_mod
from scipy import sparse
from scipy.sparse.linalg import splu

N_EL_DEFAULT = 16

# Reference conductivities (PARAMETRIC_4LAYER_SINGLE_RANGE_LITERATURE_APPROX, ~50 kHz)
SIGMA_EXT = 0.25
SIGMA_SCALP = 0.33      # Gabriel 1996 / Horesh 2006 muscle-scalp approximation
SIGMA_SKULL = 0.010     # Stage 2A/2B baseline
SIGMA_CSF = 1.79        # Baumann 1997
SIGMA_BRAIN = 0.107     # Stage 2A/2B baseline
SIGMA_EDEMA = 0.135     # midpoint of Stage 2A [0.118, 0.160]
SIGMA_TUMOR = 0.375     # midpoint of Stage 2A [0.250, 0.500]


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
    tri_region: np.ndarray           # (N_tri,) optional integer region tag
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


def _compute_tri_geometry(node: np.ndarray, element: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
    # For P1 hat functions: d(phi_i)/dx = b_i / (2*A), d(phi_i)/dy = c_i / (2*A)
    b_coef = np.stack([p1[:, 1] - p2[:, 1], p2[:, 1] - p0[:, 1], p0[:, 1] - p1[:, 1]], axis=1)
    c_coef = np.stack([p2[:, 0] - p1[:, 0], p0[:, 0] - p2[:, 0], p1[:, 0] - p0[:, 0]], axis=1)
    grad_b = b_coef / twice_area[:, None]
    grad_c = c_coef / twice_area[:, None]
    return elem, area, centroid, grad_b, grad_c


def _stitch_rings(
    idx_in: np.ndarray,
    idx_out: np.ndarray,
    theta_in: np.ndarray,
    theta_out: np.ndarray,
) -> np.ndarray:
    """Connect two closed concentric angle-ordered rings with valid CCW triangles.

    Both theta_in and theta_out must be strictly increasing in [0, 2*pi).
    Uses monotone angular-merge triangulation so arbitrary node-count ratios are valid.
    """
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

    # Periodic angular merge from 0 to 2*pi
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
    """Build strictly increasing angles in [0, 2*pi) with exact electrode edge indices.

    If `el_coverage_frac` is None, uses uniform angular spacing around the circle
    (electrode spans `edges_per_el / n_per_period` of each 2*pi/n_el period).
    If `el_coverage_frac` is provided (e.g., for PEM convergence width sweeps),
    each period places `edges_per_el` edges spanning exactly `el_coverage_frac`
    centered at `2*pi*l/n_el`, with the remaining gap subdivided uniformly.
    """
    period = 2.0 * np.pi / n_el
    n_gap = n_per_period - edges_per_el
    if n_gap < 1 or edges_per_el < 1:
        raise ValueError(f"Invalid edges_per_el={edges_per_el}, n_per_period={n_per_period}")

    if el_coverage_frac is None:
        # Center each electrode exactly at angle l * period:
        # If edges_per_el is even, a node lies at l * period; if odd, edge midpoint lies at l * period.
        n_total = n_el * n_per_period
        dtheta = 2.0 * np.pi / n_total
        offset = -0.5 * edges_per_el * dtheta
        angles = np.mod(offset + np.arange(n_total) * dtheta, 2.0 * np.pi)
        # Keep unwrapped increasing order starting from electrode 0's start edge
        angles_unw = offset + np.arange(n_total) * dtheta
        el_edge_pos: List[List[int]] = []
        for l in range(n_el):
            base = l * n_per_period
            el_edge_pos.append([base + k for k in range(edges_per_el)])
        return angles_unw, el_edge_pos

    # Non-uniform custom electrode width centered at l * period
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
    """Build a boundary-exact concentric 2D circular/elliptical CEM mesh.

    Parameters
    ----------
    radii_norm:
        Strictly increasing normalized radii ending at 1.0 (e.g. [0.12, 0.24, ..., 0.72, 0.76, 0.85, 1.0]).
    region_for_ring:
        Optional integer region ID for each ring `0..len(radii_norm)-1` (ring 0 is center disk).
    region_names:
        Optional mapping from region ID to readable name.
    a, b:
        Physical ellipse semi-axes [m]. Circle if a == b.
    """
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
    # Shift all angles to canonical strictly increasing frame starting at theta_bnd_unw[0]
    th0 = theta_bnd_unw[0]
    theta_bnd_rel = theta_bnd_unw - th0

    nodes_list: List[np.ndarray] = [np.array([[0.0, 0.0]], dtype=np.float64)]
    ring_idx_list: List[np.ndarray] = []
    ring_theta_list: List[np.ndarray] = []
    cur = 1

    # Decide node counts per ring
    n_rings = len(r_arr)
    ring_counts: List[int] = []
    for k, rk in enumerate(r_arr):
        if rk >= outer_uniform_from or k == n_rings - 1:
            cnt = n_bnd
        else:
            # Roughly equilateral scaling relative to boundary count
            target = max(8, int(round(n_bnd * (rk / outer_uniform_from) / inner_growth)) * inner_growth)
            # Also ensure at least 8 + 8*k for inner smoothness
            cnt = min(n_bnd, max(8, target))
        ring_counts.append(cnt)

    for k, (rk, cnt) in enumerate(zip(r_arr, ring_counts)):
        if cnt == n_bnd and el_coverage_frac is not None and k >= n_rings - 2:
            th_rel = theta_bnd_rel.copy()
        elif cnt == n_bnd:
            th_rel = theta_bnd_rel.copy()
        else:
            # Smoothly staggered or uniform angles relative to th0
            th_rel = np.linspace(0.0, 2.0 * np.pi, num=cnt, endpoint=False)
        th_abs = th_rel + th0
        pts = np.stack([a * rk * np.cos(th_abs), b * rk * np.sin(th_abs)], axis=1)
        nodes_list.append(pts)
        ring_idx_list.append(np.arange(cur, cur + cnt, dtype=np.int64))
        ring_theta_list.append(th_rel)
        cur += cnt

    node = np.vstack(nodes_list)

    tris_list: List[np.ndarray] = []
    reg_list: List[np.ndarray] = []
    # Center fan (ring 0)
    idx0 = ring_idx_list[0]
    n0 = len(idx0)
    t_center = np.array([(0, int(idx0[i]), int(idx0[(i + 1) % n0])) for i in range(n0)], dtype=np.int64)
    tris_list.append(t_center)
    reg_list.append(np.full(len(t_center), reg_rings[0], dtype=np.int32))

    # Subsequent rings
    for k in range(1, n_rings):
        t_k = _stitch_rings(ring_idx_list[k - 1], ring_idx_list[k], ring_theta_list[k - 1], ring_theta_list[k])
        tris_list.append(t_k)
        reg_list.append(np.full(len(t_k), reg_rings[k], dtype=np.int32))

    element = np.vstack(tris_list)
    tri_region = np.concatenate(reg_list)
    element, tri_area, tri_centroid, grad_b, grad_c = _compute_tri_geometry(node, element)

    # Extract boundary electrodes
    bnd_idx = ring_idx_list[-1]
    el_edges: List[np.ndarray] = []
    el_edge_len: List[np.ndarray] = []
    el_total_len = np.zeros(n_el, dtype=np.float64)
    el_angles_rad = np.linspace(0.0, 2.0 * np.pi, num=n_el, endpoint=False)
    for l in range(n_el):
        pos_list = el_edge_pos[l]
        edges = np.array(
            [[int(bnd_idx[p]), int(bnd_idx[(p + 1) % n_bnd])] for p in pos_list],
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
) -> Tuple[List[float], List[int], Dict[int, str]]:
    """Build concentric normalized radii for 4-layer anatomical head:
    0: brain (<= r_brain), 1: csf (r_brain..r_csf), 2: skull (r_csf..r_skull), 3: scalp (r_skull..1.0).
    """
    r_b = list(np.linspace(r_brain / n_brain_rings, r_brain, n_brain_rings))
    r_c = list(np.linspace(r_brain, r_csf, n_csf_rings + 1)[1:])
    r_sk = list(np.linspace(r_csf, r_skull, n_skull_rings + 1)[1:])
    r_sc = list(np.linspace(r_skull, 1.0, n_scalp_rings + 1)[1:])
    radii = r_b + r_c + r_sk + r_sc
    regions = ([0] * len(r_b)) + ([1] * len(r_c)) + ([2] * len(r_sk)) + ([3] * len(r_sc))
    names = {0: "brain", 1: "csf", 2: "skull", 3: "scalp"}
    return radii, regions, names


def make_uniform_radii(n_rings: int = 12) -> Tuple[List[float], List[int], Dict[int, str]]:
    radii = list(np.linspace(1.0 / n_rings, 1.0, n_rings))
    return radii, [0] * len(radii), {0: "bg"}


def build_head_mesh(
    a: float = 0.095,
    b: float = 0.081,
    n_per_period: int = 8,
    edges_per_el: int = 2,
    fine: bool = False,
    r_brain: float = 0.72,
    r_csf: float = 0.76,
    r_skull: float = 0.85,
) -> CEMMesh:
    if not fine:
        radii, regs, names = make_head_radii(
            r_brain=r_brain, r_csf=r_csf, r_skull=r_skull,
            n_brain_rings=7, n_csf_rings=1, n_skull_rings=2, n_scalp_rings=2,
        )
        return build_layered_cem_mesh(
            radii, regs, names, a=a, b=b,
            n_el=16, n_per_period=n_per_period, edges_per_el=edges_per_el,
            inner_growth=16, outer_uniform_from=0.58,
        )
    radii, regs, names = make_head_radii(
        r_brain=r_brain, r_csf=r_csf, r_skull=r_skull,
        n_brain_rings=9, n_csf_rings=2, n_skull_rings=3, n_scalp_rings=3,
    )
    return build_layered_cem_mesh(
        radii, regs, names, a=a, b=b,
        n_el=16, n_per_period=n_per_period + 2, edges_per_el=edges_per_el,
        el_coverage_frac=edges_per_el / n_per_period,
        inner_growth=16, outer_uniform_from=0.55,
    )


def build_disk_mesh(
    radius: float = 0.060,
    n_rings: int = 12,
    n_per_period: int = 8,
    edges_per_el: int = 2,
    el_coverage_frac: float | None = None,
) -> CEMMesh:
    radii, regs, names = make_uniform_radii(n_rings=n_rings)
    return build_layered_cem_mesh(
        radii, regs, names, a=radius, b=radius,
        n_el=16, n_per_period=n_per_period, edges_per_el=edges_per_el,
        el_coverage_frac=el_coverage_frac,
        inner_growth=16, outer_uniform_from=0.55,
    )


def head_conductivity(
    mesh: CEMMesh,
    mode: str = "4layer",
    sigma_scalp: float = SIGMA_SCALP,
    sigma_skull: float = SIGMA_SKULL,
    sigma_csf: float = SIGMA_CSF,
    sigma_brain: float = SIGMA_BRAIN,
) -> np.ndarray:
    """Assign background conductivity by region tag (2layer, 3layer, 4layer, or hom)."""
    r = mesh.tri_region
    sig = np.full(mesh.n_tri, sigma_brain, dtype=np.float64)
    if mode == "hom":
        return sig
    if mode == "2layer":
        # Brain + CSF merged into brain; skull + scalp merged into outer skull shell (legacy Stage 2A/2B style)
        sig[r == 1] = sigma_brain
        sig[r == 2] = sigma_skull
        sig[r == 3] = sigma_skull
        return sig
    if mode == "3layer":
        # Brain + CSF + Skull (scalp merged with skull -> outer insulating shell, matching Stage 3B-Explore-Physics)
        sig[r == 1] = sigma_csf
        sig[r == 2] = sigma_skull
        sig[r == 3] = sigma_skull
        return sig
    if mode == "4layer":
        sig[r == 1] = sigma_csf
        sig[r == 2] = sigma_skull
        sig[r == 3] = sigma_scalp
        return sig
    raise ValueError(f"Unknown head mode: {mode}")


def add_inclusion(
    sigma_base: np.ndarray,
    mesh: CEMMesh,
    cx: float,
    cy: float,
    r_inc: float,
    sigma_inc: float,
    region_mask: int | None = None,
) -> np.ndarray:
    """Return copy of sigma_base with circular inclusion at (cx, cy) radius r_inc [m]."""
    sig = sigma_base.copy()
    d2 = (mesh.tri_centroid[:, 0] - cx) ** 2 + (mesh.tri_centroid[:, 1] - cy) ** 2
    mask = d2 <= r_inc * r_inc
    if region_mask is not None:
        mask &= (mesh.tri_region == region_mask)
    sig[mask] = sigma_inc
    return sig


class CEMForward:
    """Precomputed sparsity-pattern exact 2D CEM forward + adjoint Jacobian solver."""

    def __init__(self, mesh: CEMMesh):
        self.mesh = mesh
        self.N = mesh.n_nodes
        self.L = mesh.n_el
        self.dim = self.N + self.L + 1  # [u_0..u_{N-1}, U_0..U_{L-1}, mu]

        # Precompute local unit-conductivity stiffness matrices (9 entries per triangle)
        elem = mesh.element
        area = mesh.tri_area
        gb = mesh.grad_b
        gc = mesh.grad_c
        # ke_unit[t, i, j] = area[t] * (gb[t, i]*gb[t, j] + gc[t, i]*gc[t, j])
        ke_unit = area[:, None, None] * (
            gb[:, :, None] * gb[:, None, :] + gc[:, :, None] * gc[:, None, :]
        )
        rows = np.broadcast_to(elem[:, :, None], (mesh.n_tri, 3, 3)).reshape(-1)
        cols = np.broadcast_to(elem[:, None, :], (mesh.n_tri, 3, 3)).reshape(-1)
        self._tri_rows = rows
        self._tri_cols = cols
        self._ke_unit_flat = ke_unit.reshape(mesh.n_tri, 9)

        # Precompute Lagrange gauge entries sum_{l=0}^{L-1} U_l = 0
        g_idx = self.dim - 1
        u_idx = np.arange(self.N, self.N + self.L, dtype=np.int64)
        self._gauge_r = np.concatenate([u_idx, np.full(self.L, g_idx, dtype=np.int64)])
        self._gauge_c = np.concatenate([np.full(self.L, g_idx, dtype=np.int64), u_idx])
        self._gauge_v = np.ones(2 * self.L, dtype=np.float64)

        # Precompute canonical zero-sum current basis RHS: I_basis[:, l] = e_l - 1/L
        rhs = np.zeros((self.dim, self.L), dtype=np.float64)
        rhs[self.N:self.N + self.L, :] = np.eye(self.L, dtype=np.float64) - 1.0 / self.L
        self._rhs_basis = rhs

    def assemble(self, sigma: np.ndarray, z_el: np.ndarray | float) -> sparse.csc_matrix:
        """Assemble exact symmetric saddle-point CEM stiffness matrix K."""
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

        # Electrode Robin boundary terms
        br: List[int] = []
        bc: List[int] = []
        bv: List[float] = []
        for l in range(self.L):
            inv_z = 1.0 / z[l]
            u_l = self.N + l
            edges = self.mesh.el_edges[l]
            lens = self.mesh.el_edge_len[l]
            for (i_n, j_n), h in zip(edges, lens):
                i_n = int(i_n)
                j_n = int(j_n)
                h = float(h)
                # Node-node integral: (1/z_l) * [h/3, h/6; h/6, h/3]
                c_diag = inv_z * h / 3.0
                c_off = inv_z * h / 6.0
                br.extend([i_n, j_n, i_n, j_n])
                bc.extend([i_n, j_n, j_n, i_n])
                bv.extend([c_diag, c_diag, c_off, c_off])
                # Node-electrode coupling: -(1/z_l) * h/2
                c_ne = -inv_z * h * 0.5
                br.extend([i_n, j_n, u_l, u_l])
                bc.extend([u_l, u_l, i_n, j_n])
                bv.extend([c_ne, c_ne, c_ne, c_ne])
            # Electrode diagonal: +|e_l| / z_l
            br.append(u_l)
            bc.append(u_l)
            bv.append(inv_z * float(self.mesh.el_total_len[l]))

        rows = np.concatenate([self._tri_rows, np.asarray(br, dtype=np.int64), self._gauge_r])
        cols = np.concatenate([self._tri_cols, np.asarray(bc, dtype=np.int64), self._gauge_c])
        vals = np.concatenate([int_vals, np.asarray(bv, dtype=np.float64), self._gauge_v])
        return sparse.csc_matrix((vals, (rows, cols)), shape=(self.dim, self.dim))

    def solve_basis(self, sigma: np.ndarray, z_el: np.ndarray | float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Factorize K once and solve the L=16 zero-sum basis columns.

        Returns
        -------
        phi_basis : (N_nodes, L) interior nodal potentials for I = e_l - 1/L
        U_basis   : (L, L) electrode potentials, U_basis[meas_el, src_el]
        mu_basis  : (L,) Lagrange multipliers
        """
        K = self.assemble(sigma, z_el)
        lu = splu(K)
        sol = lu.solve(self._rhs_basis)
        phi_basis = sol[:self.N, :]
        U_basis = sol[self.N:self.N + self.L, :]
        mu_basis = sol[self.dim - 1, :]
        return phi_basis, U_basis, mu_basis

    def solve_bipolar(
        self,
        sigma: np.ndarray,
        z_el: np.ndarray | float,
        a: int,
        b: int,
        current: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Direct single-RHS solve for bipolar injection I_a=+I, I_b=-I (for verification)."""
        K = self.assemble(sigma, z_el)
        rhs = np.zeros(self.dim, dtype=np.float64)
        rhs[self.N + a] = current
        rhs[self.N + b] = -current
        sol = splu(K).solve(rhs)
        return sol[:self.N], sol[self.N:self.N + self.L], float(sol[self.dim - 1])

    def compute_jacobian(
        self,
        phi_basis: np.ndarray,
        pairs: np.ndarray,
    ) -> np.ndarray:
        """Exact adjoint CEM Jacobian J[ch, k] = d(U_{c,d}^{(a,b)}) / d(sigma_k).

        Parameters
        ----------
        phi_basis : (N_nodes, L) from solve_basis()
        pairs     : (M, 4) int array with columns [ex_a, ex_b, meas_c, meas_d]
        """
        elem = self.mesh.element
        # Interior potential gradient on each triangle for every basis column l:
        # gx[t, l] = sum_{i=0..2} grad_b[t, i] * phi_basis[elem[t, i], l]
        phi_tri = phi_basis[elem]  # (n_tri, 3, L)
        gx = np.einsum("ti,til->tl", self.mesh.grad_b, phi_tri)  # (n_tri, L)
        gy = np.einsum("ti,til->tl", self.mesh.grad_c, phi_tri)  # (n_tri, L)

        a = pairs[:, 0]
        b = pairs[:, 1]
        c = pairs[:, 2]
        d = pairs[:, 3]

        ex_gx = (gx[:, a] - gx[:, b]).T  # (M, n_tri)
        ex_gy = (gy[:, a] - gy[:, b]).T
        ms_gx = (gx[:, c] - gx[:, d]).T
        ms_gy = (gy[:, c] - gy[:, d]).T

        J = -(ex_gx * ms_gx + ex_gy * ms_gy) * self.mesh.tri_area[None, :]
        return J


def _canonical_rel_pairs_from_dist(n_el: int, dist_exc: int, step_meas: int = 1, unique_opp: bool = False) -> Tuple[np.ndarray, int, int]:
    """Build (M, 4) [ex_a, ex_b, meas_c, meas_d] in canonical excitation-relative (m - ex_a) % n_el order."""
    p = protocol_mod.create(n_el=n_el, dist_exc=dist_exc, step_meas=step_meas, parser_meas="std")
    ex = p.ex_mat
    meas = p.meas_mat
    n_exc = ex.shape[0]
    if unique_opp and dist_exc == n_el // 2:
        # Keep only first half (0..7) -> 8 unique anti-parallel excitations
        keep_exc = n_exc // 2
    else:
        keep_exc = n_exc

    rows: List[Tuple[int, int, int, int]] = []
    n_meas_out = 0
    for i in range(keep_exc):
        a, b = int(ex[i, 0]), int(ex[i, 1])
        m_i = meas[i]  # (n_meas, 2)
        if unique_opp and dist_exc == n_el // 2:
            # Drop pairs duplicate with later rows? Standard opp_unique keeps 8 exc * 12 meas = 96
            pass
        # Sort by relative offset (meas_c - a) % n_el
        rel = [(int(c) - a) % n_el for c, d in m_i]
        order = np.argsort(rel)
        m_sorted = m_i[order]
        n_meas_out = len(m_sorted)
        for c, d in m_sorted:
            rows.append((a, b, int(c), int(d)))
    return np.asarray(rows, dtype=np.int64), keep_exc, n_meas_out


def build_cem_protocols(n_el: int = N_EL_DEFAULT) -> Dict[str, np.ndarray]:
    """Return canonical excitation-relative (M, 4) channel tables [ex_a, ex_b, meas_c, meas_d]."""
    adj, _, _ = _canonical_rel_pairs_from_dist(n_el, dist_exc=1, step_meas=1)
    s3, _, _ = _canonical_rel_pairs_from_dist(n_el, dist_exc=4, step_meas=1)
    s5, _, _ = _canonical_rel_pairs_from_dist(n_el, dist_exc=6, step_meas=1)
    opp, _, _ = _canonical_rel_pairs_from_dist(n_el, dist_exc=8, step_meas=1, unique_opp=True)
    # Remove exact reciprocal duplicate pairs in opp_unique?
    # Note: 8 unique excitations * 12 non-current meas = 96 (includes reciprocal pairs (a,b;c,d) and (c,d;a,b)).
    # Also compute truly unique unordered measurements if helpful, keeping opp_unique = 96 (standard 8x12).
    hyb = np.vstack([adj, s3])
    return {
        "adj_d1": adj,          # 16 x 13 = 208
        "skip3_d4": s3,         # 16 x 12 = 192
        "skip5_d6": s5,         # 16 x 12 = 192
        "opp_unique": opp,      # 8 x 12  = 96
        "hybrid_full": hyb,     # 208 + 192 = 400
    }


def extract_voltages(U_basis: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Compute bipolar differential voltages U_{meas_c} - U_{meas_d} for excitation (ex_a, ex_b).

    U_basis has shape (L, L) where U_basis[meas_el, src_el] is electrode potential for I = e_{src} - 1/L.
    """
    a, b, c, d = pairs[:, 0], pairs[:, 1], pairs[:, 2], pairs[:, 3]
    return (U_basis[c, a] - U_basis[c, b]) - (U_basis[d, a] - U_basis[d, b])


def touching_electrode_mask(pairs: np.ndarray, bad_els: Sequence[int]) -> np.ndarray:
    """Boolean mask (M,) True for valid channels NOT touching any electrode in `bad_els`."""
    bad = set(int(e) for e in bad_els)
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
    diff = np.abs(np.angle(np.exp(1j * (a_p - a_t))))
    return np.degrees(diff)
