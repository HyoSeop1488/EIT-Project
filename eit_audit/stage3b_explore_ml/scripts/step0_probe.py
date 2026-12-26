"""Step 0 (final): Env probe, F2 parity, canonical excitation-relative ordering, 32x symmetry, timing."""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import numpy as np
from pyeit.eit.fem import EITForward
from pyeit.mesh import PyEITMesh

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.features import extract_f2_hankel_svd
from src.sim_pyeit import build_mesh, solve_frame
from common_ml import (
    LOG_DIR,
    R_BRAIN,
    SIGMA_BRAIN_NOM,
    SIGMA_SKULL_NOM,
    build_protocols,
    build_symmetry_group,
    extract_f2_adapted,
    solve_multi_protocol,
    transform_xy_by_op,
)


def build_rel_order(proto) -> np.ndarray:
    """Return index array (16, C) reordering `std` flat vector into excitation-relative order.

    In each excitation row i with ex_mat[i] = [a, b], orders measurement pairs [n, m] by
    relative angular offset d_m = (m - a) % 16 ascending (matches pyEIT's [m+1, m] direction!).
    """
    ex = proto.ex_mat
    meas = proto.meas_mat
    n_exc, n_meas, _ = meas.shape
    order_2d = np.empty((n_exc, n_meas), dtype=np.int32)
    for i in range(n_exc):
        a = int(ex[i, 0])
        offsets = [((int(meas[i, j, 1]) - a) % 16, j) for j in range(n_meas)]
        offsets.sort(key=lambda t: t[0])
        for c_new, (_, j_old) in enumerate(offsets):
            order_2d[i, c_new] = i * n_meas + j_old
    return order_2d


def main() -> None:
    lines = []
    def log(s: str) -> None:
        print(s)
        lines.append(s)

    log("=== STEP 0: ENVIRONMENT & API PROBE ===")
    log(f"Python: {sys.version.splitlines()[0]}")
    for pkg in ["numpy", "scipy", "pandas", "matplotlib", "sklearn", "pyeit", "torch"]:
        try:
            m = importlib.import_module(pkg)
            log(f"  {pkg}: {getattr(m, '__version__', 'installed')}")
        except Exception as e:
            log(f"  {pkg}: MISSING ({type(e).__name__})")

    protocols = build_protocols(16)
    for name, plist in protocols.items():
        shapes = [(p.ex_mat.shape, p.meas_mat.shape) for p in plist]
        n_tot = sum(p.n_meas_tot for p in plist)
        log(f"Protocol {name}: total_ch={n_tot}, sub_shapes={shapes}")

    mesh8 = build_mesh(n_el=16, n_layer=8, perm_init=1.0, n_fan=8)
    fwd_adj8 = EITForward(mesh8, protocols["adj_d1"][0])
    c8 = mesh8.node[mesh8.element].mean(axis=1)
    hit = np.hypot(c8[:, 0] - 0.31, c8[:, 1] - 0.17) <= 0.13
    perm8 = np.where(np.hypot(c8[:, 0], c8[:, 1]) >= R_BRAIN, SIGMA_SKULL_NOM, SIGMA_BRAIN_NOM).astype(np.float64)
    perm8[hit] = 0.38

    v_fast = solve_multi_protocol(fwd_adj8, perm8, protocols)
    max_lu_err = 0.0
    for name, plist in protocols.items():
        parts = [solve_frame(EITForward(mesh8, p), perm8) for p in plist]
        v_ref = np.concatenate(parts)
        err = float(np.max(np.abs(v_fast[name] - v_ref)))
        max_lu_err = max(max_lu_err, err)
        log(f"  Single-LU parity [{name}]: max_abs_err = {err:.3e}")
    assert max_lu_err < 1e-12

    perm_bg = np.where(np.hypot(c8[:, 0], c8[:, 1]) >= R_BRAIN, SIGMA_SKULL_NOM, SIGMA_BRAIN_NOM).astype(np.float64)
    v_bg = solve_multi_protocol(fwd_adj8, perm_bg, protocols)
    x_adj = ((v_fast["adj_d1"] - v_bg["adj_d1"]) / np.linalg.norm(v_bg["adj_d1"]))[None, :]
    f2_orig = extract_f2_hankel_svd(x_adj)
    f2_adap = extract_f2_adapted(x_adj, "adj_d1")
    f2_err = float(np.max(np.abs(f2_orig - f2_adap)))
    log(f"  F2_hankel_svd parity (adapted vs src/features.py on adj_d1): max_err = {f2_err:.3e}")
    assert f2_err < 1e-14

    log("\n=== EXACT 32x SYMMETRY PERMUTATION VERIFICATION (TRANSFORMED-MESH EXACT) ===")
    cx0, cy0, rad0 = 0.37, 0.19, 0.11
    p_orig = np.full(mesh8.n_elems, 0.25, dtype=np.float64)
    p_orig[np.hypot(c8[:, 0] - cx0, c8[:, 1] - cy0) <= rad0] = 0.90
    v_orig_all = solve_multi_protocol(fwd_adj8, p_orig, protocols)

    for pname in ["adj_d1", "skip3_d4", "hybrid_full"]:
        sym = build_symmetry_group(mesh8, protocols[pname])
        if pname == "adj_d1":
            log(f"Electrode angles (deg): {np.round(sym['el_ang_deg'], 2).tolist()}")
            log(f"Step e0->e1: {sym['step_deg']} deg ({'CCW' if sym['step_sign']>0 else 'CW'})")
            log("Note: n_fan=8 mesh has 8-fold exact triangle symmetry; odd k*22.5 deg flips diagonal split.")

        v_orig = v_orig_all[pname]
        max_err_rot = 0.0
        max_err_flip = 0.0
        neg_counts = set()
        for op in sym["ops"]:
            nx, ny = transform_xy_by_op(mesh8.node[:, 0], mesh8.node[:, 1], op)
            nodes_t = np.column_stack([nx, ny])
            elems_t = mesh8.element[:, [0, 2, 1]] if op["flip"] else mesh8.element.copy()
            el_pos_t = np.array([mesh8.el_pos[op["map_el"](e)] for e in range(16)], dtype=int)
            mesh_t = PyEITMesh(element=elems_t, node=nodes_t, el_pos=el_pos_t, perm=p_orig.copy())
            fwd_t = EITForward(mesh_t, protocols["adj_d1"][0])
            v_solve_t = solve_multi_protocol(fwd_t, p_orig, {pname: protocols[pname]})[pname]
            v_perm_t = v_orig[op["perm_idx"]] * op["sign_vec"]
            err = float(np.max(np.abs(v_solve_t - v_perm_t)))
            neg_counts.add(int(np.sum(op["sign_vec"] < 0)))
            if op["flip"] == 0:
                max_err_rot = max(max_err_rot, err)
            else:
                max_err_flip = max(max_err_flip, err)
        log(f"  [{pname}] 16 shifts max_err={max_err_rot:.3e} | 16 flips max_err={max_err_flip:.3e} | neg_sign_counts={sorted(neg_counts)}")
        assert max_err_rot < 1e-12 and max_err_flip < 1e-12

    log("\n=== CRITICAL FINDING: `std` ORDER vs EXCITATION-RELATIVE ORDER FOR CIRCULAR-1D-CNN ===")
    log("  pyEIT `parser_meas='std'` (and even 'rotate_meas') sorts meas pairs per row by")
    log("  global electrode index e0..e15, causing wrap-around column jumps across rows!")
    log("  Reordering each row by relative offset (m - ex_a) % 16 makes ALL 16 rotations")
    log("  become a pure np.roll(X_rel, -k, axis=0) with ZERO column permutation/sign flips!")
    for pname in ["adj_d1", "skip3_d4"]:
        p = protocols[pname][0]
        rel = build_rel_order(p)
        sym = build_symmetry_group(mesh8, protocols[pname])
        v_rel = v_orig_all[pname][rel]  # (16, C)
        max_roll_err = 0.0
        for op in sym["ops"]:
            if op["flip"] != 0:
                continue
            v_perm_rel = (v_orig_all[pname][op["perm_idx"]] * op["sign_vec"])[rel]
            v_roll = np.roll(v_rel, shift=-op["k_ccw"], axis=0)
            max_roll_err = max(max_roll_err, float(np.max(np.abs(v_perm_rel - v_roll))))
        # Verify exact flip+180 relation on relative matrix
        op_f8 = [o for o in sym["ops"] if o["flip"] == 1 and o["k_ccw"] == 8][0]
        v_f8_rel = (v_orig_all[pname][op_f8["perm_idx"]] * op_f8["sign_vec"])[rel]
        # Check exact channel reversal relationship: row i -> (4 - i) % 16 (adj) or similar, cols reversed
        log(f"  [{pname}] rel-order exact np.roll equivariance across all 16 rotations: max_err={max_roll_err:.3e}")
        assert max_roll_err < 1e-14
        # Find row0 mapping on flip+180
        log(f"  [{pname}] rel-order row 0 under flip+180 matches rel row {int(np.argmin(np.max(np.abs(v_rel[:, ::-1] - v_f8_rel[0]), axis=1)))} (col-reversed), min_err={float(np.min(np.max(np.abs(v_rel[:, ::-1] - v_f8_rel[0]), axis=1))):.3e}")

    log("\n=== TIMING PROBE (single-LU: adj_d1 + skip3_d4 + hybrid_full) ===")
    for nl in [8, 10]:
        m = build_mesh(n_el=16, n_layer=nl, perm_init=1.0, n_fan=8)
        fa = EITForward(m, protocols["adj_d1"][0])
        p = np.full(m.n_elems, 0.25, dtype=np.float64)
        solve_multi_protocol(fa, p, protocols)
        n_rep = 20
        t0 = time.perf_counter()
        for _ in range(n_rep):
            solve_multi_protocol(fa, p, protocols)
        dt = (time.perf_counter() - t0) / n_rep
        log(f"  n_layer={nl}: nodes={m.n_nodes}, elems={m.n_elems}, solve_all3={dt*1000:.2f} ms/sample")

    log("\n=== DATASET BUDGET PLAN (single-LU shared across all 3 protocols) ===")
    log("  Per mode (extremity & cranial 2-layer):")
    log("    train (n_layer=8): 400 normal + 800 single = 1200 samples")
    log("    val   (n_layer=8): 120 normal + 240 single =  360 samples")
    log("    test  (n_layer=10): 200 normal + 400 single = 600 samples")
    log("    multi (n_layer=10):   0 normal + 160 multi2 = 160 samples")
    log("  Total samples: 2 * 2320 = 4640 -> ~26 s total forward generation!")

    out_path = LOG_DIR / "step0_probe.txt"
    out_path.write_text("\n".join(lines) + "\n")
    log(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
