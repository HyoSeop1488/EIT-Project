"""Step 0: Verify 2D Complete Electrode Model (CEM) FEM invariants and timing."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
ROOT = EXP_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(ROOT))

from cem_fem import (
    CEMForward,
    SIGMA_BRAIN,
    SIGMA_CSF,
    SIGMA_SCALP,
    SIGMA_SKULL,
    add_inclusion,
    build_cem_protocols,
    build_disk_mesh,
    build_head_mesh,
    extract_voltages,
    head_conductivity,
)
from src.sim_pyeit import build_mesh, build_protocol, solve_frame
from pyeit.eit.fem import EITForward


def solve_pem_same_mesh(mesh, sigma, el_nodes, pairs):
    """Exact P1 Point Electrode Model (PEM) on the exact same triangular mesh as CEM."""
    fwd = CEMForward(mesh)
    # Interior stiffness matrix A_int only (no Robin boundary terms)
    int_vals = (fwd._ke_unit_flat * sigma[:, None]).reshape(-1)
    from scipy import sparse
    A = sparse.csc_matrix((int_vals, (fwd._tri_rows, fwd._tri_cols)), shape=(mesh.n_nodes, mesh.n_nodes))
    # Pin node 0 (center node, far from boundary) via row/col elimination for numerical stability
    ref = 0
    keep = np.arange(mesh.n_nodes) != ref
    A_red = A[keep][:, keep].tocsc()
    lu = splu(A_red)
    el_red = np.array([e - 1 if e > ref else e for e in el_nodes], dtype=np.int64)
    rhs = np.zeros((mesh.n_nodes - 1, len(el_nodes)), dtype=np.float64)
    for l, r_idx in enumerate(el_red):
        rhs[r_idx, l] = 1.0
    sol_red = lu.solve(rhs)
    U_basis = sol_red[el_red, :]  # (L, L)
    # Subtract column mean (zero-sum gauge)
    U_basis = U_basis - U_basis.mean(axis=0, keepdims=True)
    return extract_voltages(U_basis, pairs)


def main() -> None:
    lines = []
    def log(msg: str) -> None:
        print(msg)
        lines.append(msg)

    log("=== Stage 3B-Explore-CEM: Step 0 Verification ===")
    rng = np.random.default_rng(42)

    protos = build_cem_protocols(16)
    for name, p in protos.items():
        log(f"Protocol {name:12s}: shape={p.shape}, unique_exc={len(np.unique(p[:, :2], axis=0))}")

    # 1. Build 4-layer elliptical head meshes (coarse & fine) + extremity disk
    head_c = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=False)
    head_f = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=True)
    ext_m = build_disk_mesh(radius=0.060, n_rings=12, n_per_period=8, edges_per_el=2)

    for tag, m in [("head_coarse", head_c), ("head_fine", head_f), ("ext_disk", ext_m)]:
        reg_counts = {m.region_names[k]: int(np.sum(m.tri_region == k)) for k in sorted(m.region_names)}
        log(
            f"Mesh {tag:12s}: nodes={m.n_nodes:4d}, tri={m.n_tri:4d}, a={m.a:.3f}m, b={m.b:.3f}m, "
            f"el_len=[{m.el_total_len.min()*1e3:.2f}, {m.el_total_len.max()*1e3:.2f}] mm, "
            f"regions={reg_counts}"
        )

    # Check thickness per layer on minor/major axis
    log(
        "Head layer radii (r_norm): brain <= 0.72, CSF (0.72, 0.76], skull (0.76, 0.85], scalp (0.85, 1.00]"
    )
    log(
        f"  Approx physical thickness (r_eff=0.090m): CSF={0.04*90:.2f} mm, skull={0.09*90:.2f} mm, scalp={0.15*90:.2f} mm"
    )
    log(
        f"  At a=0.095m/b=0.081m: CSF=({0.04*95:.2f}/{0.04*81:.2f}) mm, "
        f"skull=({0.09*95:.2f}/{0.09*81:.2f}) mm, scalp=({0.15*95:.2f}/{0.15*81:.2f}) mm"
    )

    # 2. Matrix symmetry, current conservation, zero-sum gauge, and exact reciprocity
    fwd_hc = CEMForward(head_c)
    sig_4 = head_conductivity(head_c, "4layer")
    # Add asymmetric inclusion to break symmetry
    sig_het = add_inclusion(sig_4, head_c, cx=0.025, cy=-0.018, r_inc=0.014, sigma_inc=0.375, region_mask=0)
    # Strongly non-uniform contact impedances per electrode (spanning 50x!)
    z_nonunif = 0.005 * np.exp(rng.uniform(0.0, np.log(50.0), size=16))

    K = fwd_hc.assemble(sig_het, z_nonunif)
    sym_err = float(np.max(np.abs((K - K.T).data))) if (K - K.T).nnz > 0 else 0.0
    phi_b, U_b, mu_b = fwd_hc.solve_basis(sig_het, z_nonunif)

    # Check direct bipolar solve parity + gauge + current conservation
    a0, b0 = 2, 6
    phi_dir, U_dir, mu_dir = fwd_hc.solve_bipolar(sig_het, z_nonunif, a0, b0, current=1.0)
    U_from_basis = U_b[:, a0] - U_b[:, b0]
    basis_parity = float(np.max(np.abs(U_dir - U_from_basis)))
    gauge_err = float(np.max(np.abs(U_b.sum(axis=0))))
    mu_err = float(np.max(np.abs(mu_b)))

    # Verify discrete current conservation: sum_l (1/z_l) * int_{e_l} (U_l - u) ds = I_l
    I_check = np.zeros(16)
    for l in range(16):
        inv_z = 1.0 / z_nonunif[l]
        acc = 0.0
        for (i_n, j_n), h in zip(head_c.el_edges[l], head_c.el_edge_len[l]):
            u_avg = 0.5 * (phi_dir[i_n] + phi_dir[j_n])
            acc += inv_z * h * (U_dir[l] - u_avg)
        I_check[l] = acc
    I_target = np.zeros(16)
    I_target[a0] = 1.0
    I_target[b0] = -1.0
    cons_err = float(np.max(np.abs(I_check - I_target)))
    sum_I_err = float(np.abs(I_check.sum()))

    # Verify exact electromagnetic reciprocity across ALL channel pairs of hybrid_full (heterogeneous sigma + non-uniform z_l!)
    pairs_hyb = protos["hybrid_full"]
    v_fwd = extract_voltages(U_b, pairs_hyb)
    pairs_rec = pairs_hyb[:, [2, 3, 0, 1]]  # swap (ex_a, ex_b) <-> (meas_c, meas_d)
    v_rec = extract_voltages(U_b, pairs_rec)
    rec_abs_err = float(np.max(np.abs(v_fwd - v_rec)))
    rec_rel_err = float(rec_abs_err / np.max(np.abs(v_fwd)))

    log("\n--- Mathematical Invariants (4-layer elliptical + inclusion + 50x non-uniform z_l) ---")
    log(f"Matrix symmetry max|K - K^T|           : {sym_err:.3e}")
    log(f"Basis vs direct bipolar max|dU|        : {basis_parity:.3e}")
    log(f"Zero-sum gauge max|sum U_l|            : {gauge_err:.3e}")
    log(f"Lagrange multiplier max|mu|            : {mu_err:.3e}")
    log(f"Electrode current recovery max|I-I_hat|: {cons_err:.3e}")
    log(f"Current conservation |sum I_hat|       : {sum_I_err:.3e}")
    log(f"Exact reciprocity max|V - V_rec|       : {rec_abs_err:.3e} (rel {rec_rel_err:.3e})")
    assert sym_err < 1e-11
    assert basis_parity < 1e-12
    assert gauge_err < 1e-12
    assert cons_err < 1e-11
    assert sum_I_err < 1e-12
    assert rec_rel_err < 1e-12

    # 3. PEM limiting convergence (shrink electrode arc width at z_l = 1e-7 on unit disk)
    log("\n--- PEM Limiting Convergence (unit disk R=1.0, z_l=1e-7, uniform sigma=1.0) ---")
    pem_conv = []
    cov_fracs = [0.50, 0.25, 0.125, 0.06, 0.025, 0.01]
    pairs_adj = protos["adj_d1"]
    for cf in cov_fracs:
        m = build_disk_mesh(radius=1.0, n_rings=12, n_per_period=8, edges_per_el=2, el_coverage_frac=cf)
        sig_u = np.ones(m.n_tri, dtype=np.float64)
        fwd_m = CEMForward(m)
        _, U_cem, _ = fwd_m.solve_basis(sig_u, 1e-7)
        v_cem = extract_voltages(U_cem, pairs_adj)
        # Center node of each 2-edge electrode is shared node between edge 0 and edge 1
        el_centers = np.array([int(m.el_edges[l][0, 1]) for l in range(16)], dtype=np.int64)
        v_pem = solve_pem_same_mesh(m, sig_u, el_centers, pairs_adj)
        rel = float(np.linalg.norm(v_cem - v_pem) / np.linalg.norm(v_pem))
        w_deg = cf * 22.5
        pem_conv.append({"coverage_frac": cf, "width_deg": w_deg, "rel_err_vs_pem": rel})
        log(f"  coverage={cf:5.3f} (width={w_deg:5.2f} deg): ||U_CEM - V_PEM||/||V_PEM|| = {rel:.6f}")

    # Also cross-check against pyEIT 1.2.4 PEM on unit disk (different mesh, sanity scale check)
    py_mesh = build_mesh(n_el=16, n_layer=12, perm_init=1.0, n_fan=8)
    py_proto = build_protocol(n_el=16, dist_exc=1, step_meas=1, parser_meas="std")
    py_fwd = EITForward(py_mesh, py_proto)
    v_pyeit = solve_frame(py_fwd, np.ones(py_mesh.element.shape[0]))
    m_small = build_disk_mesh(radius=1.0, n_rings=12, n_per_period=8, edges_per_el=2, el_coverage_frac=0.01)
    _, U_small, _ = CEMForward(m_small).solve_basis(np.ones(m_small.n_tri), 1e-7)
    v_cem_small = extract_voltages(U_small, pairs_adj)
    norm_ratio = float(np.linalg.norm(v_cem_small) / np.linalg.norm(v_pyeit))
    log(f"  Cross-check norm ratio vs pyEIT 1.2.4 PEM (n_layer=12): {norm_ratio:.4f} (min/max CEM={v_cem_small.min():.4f}/{v_cem_small.max():.4f}, pyEIT={v_pyeit.min():.4f}/{v_pyeit.max():.4f})")

    # 4. Exact adjoint CEM Jacobian vs finite differences
    # Note: Behind the 100:1 skull+CSF barrier, standard 2-point FD at eps=1e-6 suffers
    # float64 cancellation (~3e-5). Using 4th-order central FD at eps=1e-3 removes both
    # truncation O(h^4) and cancellation noise.
    log("\n--- Adjoint CEM Jacobian vs 4th-Order Central FD (head_coarse, 4-layer, non-uniform z_l) ---")
    J_adj = fwd_hc.compute_jacobian(phi_b, pairs_hyb)
    test_tris = []
    for reg in [0, 1, 2, 3]:
        idxs = np.where(head_c.tri_region == reg)[0]
        pick = idxs[np.linspace(0, len(idxs) - 1, 3, dtype=int)]
        test_tris.extend(int(x) for x in pick)
    eps_rel = 1e-3
    max_rel_jac = 0.0
    max_abs_jac = 0.0
    for tk in test_tris:
        h = eps_rel * sig_het[tk]
        def eval_s(delta: float) -> np.ndarray:
            sp = sig_het.copy()
            sp[tk] += delta
            _, Up, _ = fwd_hc.solve_basis(sp, z_nonunif)
            return extract_voltages(Up, pairs_hyb)
        fd_col = (-eval_s(2.0 * h) + 8.0 * eval_s(h) - 8.0 * eval_s(-h) + eval_s(-2.0 * h)) / (12.0 * h)
        ad_col = J_adj[:, tk]
        abs_e = float(np.max(np.abs(fd_col - ad_col)))
        rel_e = float(np.linalg.norm(fd_col - ad_col) / max(np.linalg.norm(fd_col), 1e-18))
        max_abs_jac = max(max_abs_jac, abs_e)
        max_rel_jac = max(max_rel_jac, rel_e)
        log(f"  tri={tk:4d} ({head_c.region_names[int(head_c.tri_region[tk])]:5s}): rel_err={rel_e:.3e}, max_abs={abs_e:.3e}")
    log(f"  Overall max rel err across 12 triangles (400 ch, 4th-order FD eps_rel={eps_rel:.0e}): {max_rel_jac:.3e}")
    assert max_rel_jac < 1e-7

    # Also verify 4th-order central FD on homogeneous ext_disk (no barrier)
    fwd_ext = CEMForward(ext_m)
    sig_ext = np.full(ext_m.n_tri, 0.25)
    phi_ext, _, _ = fwd_ext.solve_basis(sig_ext, 0.01)
    J_ext = fwd_ext.compute_jacobian(phi_ext, pairs_hyb)
    max_rel_ext = 0.0
    for tk in [0, ext_m.n_tri // 2, ext_m.n_tri - 1]:
        h = 1e-3 * sig_ext[tk]
        def eval_ext(delta: float) -> np.ndarray:
            sp = sig_ext.copy()
            sp[tk] += delta
            _, Up, _ = fwd_ext.solve_basis(sp, 0.01)
            return extract_voltages(Up, pairs_hyb)
        fd_col = (-eval_ext(2.0 * h) + 8.0 * eval_ext(h) - 8.0 * eval_ext(-h) + eval_ext(-2.0 * h)) / (12.0 * h)
        rel_e = float(np.linalg.norm(fd_col - J_ext[:, tk]) / np.linalg.norm(fd_col))
        max_rel_ext = max(max_rel_ext, rel_e)
    log(f"  ext_disk 4th-order FD (eps_rel=1e-3) max rel err: {max_rel_ext:.3e}")
    assert max_rel_ext < 1e-7

    # 5. Timing benchmark (single-LU multi-protocol solve)
    log("\n--- Timing Benchmark (single-LU multi-protocol CEM: all 5 protocols) ---")
    timings = {}
    for tag, m, sig in [
        ("ext_disk", ext_m, np.full(ext_m.n_tri, 0.25)),
        ("head_coarse", head_c, sig_4),
        ("head_fine", head_f, head_conductivity(head_f, "4layer")),
    ]:
        fwd = CEMForward(m)
        # Warm-up
        phi_t, U_t, _ = fwd.solve_basis(sig, 0.01)
        n_rep = 20 if tag != "head_fine" else 10
        t0 = time.perf_counter()
        for _ in range(n_rep):
            phi_t, U_t, _ = fwd.solve_basis(sig, 0.01)
            for p in protos.values():
                _ = extract_voltages(U_t, p)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
        timings[tag] = dt_ms
        log(f"  {tag:12s} (dim={fwd.dim:4d}, tri={m.n_tri:4d}): {dt_ms:.2f} ms / solve (all 5 protocols)")

    out = {
        "invariants": {
            "matrix_symmetry_max_abs": sym_err,
            "basis_vs_direct_bipolar_max_abs": basis_parity,
            "zero_sum_gauge_max_abs": gauge_err,
            "lagrange_mu_max_abs": mu_err,
            "current_recovery_max_abs": cons_err,
            "current_sum_abs": sum_I_err,
            "reciprocity_max_abs": rec_abs_err,
            "reciprocity_max_rel": rec_rel_err,
            "jacobian_fd_max_rel_err": max_rel_jac,
            "jacobian_fd_max_abs_err": max_abs_jac,
            "jacobian_ext_fd_max_rel_err": max_rel_ext,
        },
        "pem_convergence": pem_conv,
        "pyeit_norm_ratio": norm_ratio,
        "timings_ms": timings,
    }
    (EXP_DIR / "results" / "step0_verification.json").write_text(json.dumps(out, indent=2))
    (EXP_DIR / "logs" / "step0_cem_verify.txt").write_text("\n".join(lines) + "\n")
    log(f"\nSaved: {EXP_DIR / 'logs' / 'step0_cem_verify.txt'}")


if __name__ == "__main__":
    main()
