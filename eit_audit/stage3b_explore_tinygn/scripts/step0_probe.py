"""Step 0: Verify helpers, thin-scalp mesh compartments, CEM electrode jitter, and timings."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
LOG_DIR = EXP_DIR / "logs"
CEM_SCRIPTS = EXP_DIR.parent / "stage3b_explore_cem" / "scripts"
ML_SCRIPTS = EXP_DIR.parent / "stage3b_explore_ml" / "scripts"

sys.path.insert(0, str(CEM_SCRIPTS))
sys.path.insert(0, str(ML_SCRIPTS))

from cem_fem import (
    CEMForward,
    CEMMesh,
    _compute_tri_geometry,
    _stitch_rings,
    build_cem_protocols,
    build_head_mesh,
    extract_voltages,
    head_conductivity,
)
from numpy_circcnn import (
    TinyCircular1DCNN,
    compute_circcnn_footprint,
    verify_gradients,
)


def build_jittered_head_mesh(
    delta_angles_rad: np.ndarray,
    a: float = 0.095,
    b: float = 0.081,
    n_per_period: int = 8,
    edges_per_el: int = 2,
    r_brain: float = 0.72,
    r_csf: float = 0.76,
    r_skull: float = 0.85,
    n_brain_rings: int = 7,
    n_csf_rings: int = 1,
    n_skull_rings: int = 2,
    n_scalp_rings: int = 2,
    n_el: int = 16,
) -> CEMMesh:
    """Build 4-layer elliptical CEM head mesh with per-electrode center-angle jitter.

    Each electrode's 2-edge arc keeps constant angular width `edges_per_el * 2*pi/(n_el*n_per_period)`
    around its perturbed center `l * period + delta_angles_rad[l]`, and the gap edges between
    consecutive electrodes are subdivided uniformly so node ordering stays strictly monotone.
    All outer layers sharing `n_bnd` nodes inherit the exact same angle grid to avoid skewed
    inter-layer triangles (zero negative-area triangles guaranteed).
    """
    d_ang = np.asarray(delta_angles_rad, dtype=np.float64)
    assert d_ang.shape == (n_el,)
    period = 2.0 * np.pi / n_el
    dtheta_nom = 2.0 * np.pi / (n_el * n_per_period)
    w_ang = edges_per_el * dtheta_nom
    n_gap = n_per_period - edges_per_el
    assert n_gap >= 1

    # Compute exact arc start/end per electrode in unwrapped angle coordinates
    angles_list: List[float] = []
    el_edge_pos: List[List[int]] = []
    el_centers = np.array([l * period + d_ang[l] for l in range(n_el)], dtype=np.float64)
    for l in range(n_el):
        c_cur = el_centers[l]
        c_nxt = el_centers[(l + 1) % n_el] + (2.0 * np.pi if l == n_el - 1 else 0.0)
        el_start = c_cur - 0.5 * w_ang
        el_end = c_cur + 0.5 * w_ang
        nxt_start = c_nxt - 0.5 * w_ang
        gap = nxt_start - el_end
        if gap <= 0.1 * dtheta_nom:
            raise ValueError(f"Electrode overlap/pinch between e{l} and e{(l+1)%n_el}: gap={gap:.4e}")
        base = len(angles_list)
        for k in range(edges_per_el):
            angles_list.append(el_start + k * (w_ang / edges_per_el))
        el_edge_pos.append([base + k for k in range(edges_per_el)])
        for k in range(n_gap):
            angles_list.append(el_end + k * (gap / n_gap))

    theta_bnd_unw = np.asarray(angles_list, dtype=np.float64)
    if np.any(np.diff(theta_bnd_unw) <= 0.0) or (theta_bnd_unw[0] + 2.0 * np.pi <= theta_bnd_unw[-1]):
        raise ValueError("Boundary angles are not strictly increasing!")
    n_bnd = len(theta_bnd_unw)
    th0 = theta_bnd_unw[0]
    theta_bnd_rel = theta_bnd_unw - th0

    r_b = list(np.linspace(r_brain / n_brain_rings, r_brain, n_brain_rings))
    r_c = list(np.linspace(r_brain, r_csf, n_csf_rings + 1)[1:])
    r_sk = list(np.linspace(r_csf, r_skull, n_skull_rings + 1)[1:])
    r_sc = list(np.linspace(r_skull, 1.0, n_scalp_rings + 1)[1:])
    r_arr = np.asarray(r_b + r_c + r_sk + r_sc, dtype=np.float64)
    reg_rings = ([0] * len(r_b)) + ([1] * len(r_c)) + ([2] * len(r_sk)) + ([3] * len(r_sc))
    reg_names = {0: "brain", 1: "csf", 2: "skull", 3: "scalp"}

    outer_uniform_from = 0.58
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
        pts = np.stack([a * rk * np.cos(th_abs), b * rk * np.sin(th_abs)], axis=1)
        nodes_list.append(pts)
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

    element = np.vstack(tris_list)
    tri_region = np.concatenate(reg_list)
    element, tri_area, tri_centroid, grad_b, grad_c = _compute_tri_geometry(node, element)

    bnd_idx = ring_idx_list[-1]
    el_edges: List[np.ndarray] = []
    el_edge_len: List[np.ndarray] = []
    el_total_len = np.zeros(n_el, dtype=np.float64)
    for l in range(n_el):
        edges = np.array([[int(bnd_idx[p]), int(bnd_idx[(p + 1) % n_bnd])] for p in el_edge_pos[l]], dtype=np.int64)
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


def describe_mesh(name: str, m: CEMMesh, log) -> None:
    reg_counts = {m.region_names[k]: int(np.sum(m.tri_region == k)) for k in sorted(m.region_names)}
    ang = np.mod(np.degrees(np.arctan2(m.tri_centroid[:, 1], m.tri_centroid[:, 0])), 360.0)
    sec = (np.floor(ang / 45.0).astype(int)) % 8
    csf_mask = m.tri_region == 1
    csf_sec = [int(np.sum(csf_mask & (sec == s))) for s in range(8)]
    skull_sec = [int(np.sum((m.tri_region == 2) & (sec == s))) for s in range(8)]
    scalp_sec = [int(np.sum((m.tri_region == 3) & (sec == s))) for s in range(8)]
    log(
        f"  {name}: nodes={m.n_nodes}, tri={m.n_tri}, regions={reg_counts}, "
        f"min_area={m.tri_area.min():.3e} m^2, el_len=[{m.el_total_len.min()*1e3:.2f}, {m.el_total_len.max()*1e3:.2f}] mm"
    )
    log(f"    CSF per 8-sector:   {csf_sec} (min={min(csf_sec)})")
    log(f"    Skull per 8-sector: {skull_sec} (min={min(skull_sec)})")
    log(f"    Scalp per 8-sector: {scalp_sec} (min={min(scalp_sec)})")


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []

    def log(msg: str) -> None:
        print(msg)
        lines.append(msg)

    log("=== STAGE 3B-EXPLORE-TINYGN STEP 0 PROBE ===")
    # 1. Verify helpers & CircCNN gradients/footprints
    grad_rel = verify_gradients()
    log(f"TinyCircular1DCNN gradient check PASSED: max_rel_err={grad_rel:.3e}")
    for label, c_in in [("skip5_d6", 12), ("adj_d1", 13), ("hybrid_full", 25)]:
        fp = compute_circcnn_footprint(C_in=c_in, H1=12, H2=12, Hh=12, k=3, L=16)
        log(f"  CircCNN_tiny({label}, C={c_in}, H=12,12,12): {fp}")
    for label, c_in in [("skip5_d6", 12), ("hybrid_full", 25)]:
        fp8 = compute_circcnn_footprint(C_in=c_in, H1=8, H2=8, Hh=8, k=3, L=16)
        log(f"  CircCNN_nano({label}, C={c_in}, H=8,8,8):    {fp8}")

    # Verify protocol shapes & hybrid_full ordering
    protos = build_cem_protocols(16)
    for pn, p in protos.items():
        exc_u = np.unique(p[:, :2], axis=0)
        log(f"  protocol {pn:12s}: shape={p.shape}, unique_exc={len(exc_u)}, ex0={p[0].tolist()}")
    # Confirm adj_d1 is (16, 13, 4) and skip3_d4 is (16, 12, 4) with identical excitation order
    adj_ex = protos["adj_d1"].reshape(16, 13, 4)[:, 0, :2]
    s3_ex = protos["skip3_d4"].reshape(16, 12, 4)[:, 0, :2]
    s5_ex = protos["skip5_d6"].reshape(16, 12, 4)[:, 0, :2]
    log(f"  adj_ex == s3_ex: {np.array_equal(adj_ex, s3_ex)}, adj_ex == s5_ex: {np.array_equal(adj_ex, s5_ex)}")

    # 2. Build thick and thin scalp head meshes & check compartments
    log("\n--- Mesh Verification ---")
    thick_c = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=False, r_brain=0.72, r_csf=0.76, r_skull=0.85)
    thick_f = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=True, r_brain=0.72, r_csf=0.76, r_skull=0.85)
    thin_c = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=False, r_brain=0.79, r_csf=0.83, r_skull=0.92)
    thin_f = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=True, r_brain=0.79, r_csf=0.83, r_skull=0.92)
    describe_mesh("thick_coarse (0.72/0.76/0.85/1.00)", thick_c, log)
    describe_mesh("thick_fine   (0.72/0.76/0.85/1.00)", thick_f, log)
    describe_mesh("thin_coarse  (0.79/0.83/0.92/1.00)", thin_c, log)
    describe_mesh("thin_fine    (0.79/0.83/0.92/1.00)", thin_f, log)

    # Physical thicknesses (semi-minor b=81mm to semi-major a=95mm)
    for tag, (rb, rc, rs) in [("thick", (0.72, 0.76, 0.85)), ("thin", (0.79, 0.83, 0.92))]:
        log(
            f"  {tag} thickness [mm] (b=81..a=95): "
            f"scalp=[{(1-rs)*81:.2f}, {(1-rs)*95:.2f}], "
            f"skull=[{(rs-rc)*81:.2f}, {(rs-rc)*95:.2f}], "
            f"csf=[{(rc-rb)*81:.2f}, {(rc-rb)*95:.2f}]"
        )

    # 3. Verify zero-jitter parity & jitter reciprocity + non-degeneracy
    log("\n--- Jitter Mesh Verification ---")
    rng = np.random.default_rng(42)
    m_zero = build_jittered_head_mesh(np.zeros(16))
    fwd_ref = CEMForward(thick_c)
    fwd_z = CEMForward(m_zero)
    s_bg = head_conductivity(thick_c, "4layer")
    z_het = np.linspace(0.005, 0.25, 16)
    _, U_ref, _ = fwd_ref.solve_basis(s_bg, z_het)
    _, U_z, _ = fwd_z.solve_basis(s_bg, z_het)
    log(f"  Zero-jitter vs build_head_mesh max|U_diff| = {np.max(np.abs(U_ref - U_z)):.3e}")

    for j_deg in [0.25, 0.50]:
        d_ang = np.radians(rng.uniform(-j_deg, j_deg, size=16))
        mj = build_jittered_head_mesh(d_ang)
        fwd_j = CEMForward(mj)
        sj = head_conductivity(mj, "4layer")
        # Add inclusion inside brain to ensure full heterogeneity
        d2 = (mj.tri_centroid[:, 0] - 0.03) ** 2 + (mj.tri_centroid[:, 1] - 0.02) ** 2
        sj[(d2 <= 0.012**2) & (mj.tri_region == 0)] = 0.375
        _, Uj, _ = fwd_j.solve_basis(sj, z_het)
        # Check exact reciprocity on all skip5_d6 and adj_d1 pairs
        pairs = protos["skip5_d6"]
        rev = pairs[:, [2, 3, 0, 1]]
        vf = extract_voltages(Uj, pairs)
        vr = extract_voltages(Uj, rev)
        rec_abs = float(np.max(np.abs(vf - vr)))
        rec_rel = float(rec_abs / np.max(np.abs(vf)))
        log(
            f"  jitter=±{j_deg:.2f}°: min_area={mj.tri_area.min():.3e}, "
            f"el_len=[{mj.el_total_len.min()*1e3:.2f}, {mj.el_total_len.max()*1e3:.2f}] mm, "
            f"reciprocity abs={rec_abs:.3e}, rel={rec_rel:.3e}"
        )
        assert rec_rel < 1e-12

    # 4. Timing probe
    log("\n--- Timing Probe ---")
    for name, m in [("thick_coarse", thick_c), ("thick_fine", thick_f), ("thin_coarse", thin_c), ("thin_fine", thin_f)]:
        fwd = CEMForward(m)
        s = head_conductivity(m, "4layer")
        # warmup
        fwd.solve_basis(s, 0.01)
        t0 = time.perf_counter()
        n_rep = 20
        for _ in range(n_rep):
            phi, U, _ = fwd.solve_basis(s, 0.01)
        dt = (time.perf_counter() - t0) / n_rep
        tj = time.perf_counter()
        _ = fwd.compute_jacobian(phi, protos["hybrid_full"])
        dt_j = time.perf_counter() - tj
        log(f"  {name:14s}: solve={dt*1e3:.2f} ms, jac_hyb={dt_j*1e3:.2f} ms")
    est_c = 800 * 0.010
    est_f = 300 * 0.029
    log(f"  Estimated 800 coarse + 300 fine solves: ~{est_c + est_f:.1f} s per head thickness")

    (LOG_DIR / "step0_probe.txt").write_text("\n".join(lines) + "\n")
    log(f"\nSaved {LOG_DIR / 'step0_probe.txt'}")


if __name__ == "__main__":
    main()
