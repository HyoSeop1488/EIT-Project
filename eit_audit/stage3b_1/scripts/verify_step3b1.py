"""Step 3B-1 comprehensive verification suite (zero writes to frozen archives).

Outputs:
  - eit_audit/stage3b_1/logs/verify_step3b1.txt
  - eit_audit/stage3b_1/results/verify_step3b1.json
  - eit_audit/stage3b_1/results/smoke_parity/smoke_summary.json
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from pyeit.eit.fem import EITForward

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.cem_2d import (
    CEMForward,
    ComplexCEMForward,
    add_complex_inclusion,
    add_inclusion,
    admittivity,
    build_cem_protocols,
    build_head_mesh,
    build_jittered_head_mesh,
    check_jacobian_fd4,
    extract_voltages,
    head_admittivity,
    head_conductivity,
    shift_tags_for_air,
    touching_electrode_mask,
)
from src.features import (
    EXTRACTORS,
    align_alpha_complex,
    build_fd_complex_features,
    calibrate_ci_complex,
    extract_f_abs,
    normalize_global_l2,
    rescale_alpha_real,
)
from src.protocols import (
    build_axis_flip_maps_rel,
    build_excitation_protocol,
    build_flip180_perm,
    build_protocol_pairs,
    build_rel_order_index,
    extract_protocol_voltages_from_basis,
    from_rel_order,
    reshape_protocol_blocks,
    to_rel_order,
)
from src.real_val import (
    BLOCK_SAMPLES,
    N_ELEC,
    extract_block_features,
    fit_circle_ls,
    make_contiguous_seq_splits,
    make_strided_block_splits,
    parse_labels_csv,
)
from src.sim_pyeit import apply_electrode_rotation, build_mesh, build_protocol, solve_frame
from src.tinygn import (
    SECTOR_PAIRS_CCW16,
    SECTOR_PAIRS_CW16,
    TinyCircular1DCNN,
    build_gn_projector,
    build_polar_grid_projector_from_mesh,
    build_weighted_tikh_svd,
    compress_projector_svd,
    compute_circcnn_footprint,
    eval_direct_int8_sim,
    eval_svd_int8_sim,
    gcv_and_lcurve,
    verify_circcnn_gradients,
)

AUDIT_DIR = REPO_ROOT / "eit_audit" / "stage3b_1"
LOG_PATH = AUDIT_DIR / "logs" / "verify_step3b1.txt"
RESULTS_PATH = AUDIT_DIR / "results" / "verify_step3b1.json"
SMOKE_OUT = AUDIT_DIR / "results" / "smoke_parity"

FROZEN_PREFIXES = (
    "eit_audit/stage1a/",
    "eit_audit/stage1a_broad/",
    "eit_audit/stage1b/",
    "eit_audit/stage1c_ext/",
    "eit_audit/stage2a/",
    "eit_audit/stage2b/",
    "eit_audit/stage3a/",
    "eit_audit/stage3b_explore_",
)
PROTECTED_FILES = (
    "README.md",
    "AGENTS.md",
    "notebooks/colab_runner.ipynb",
    ".gitignore",
    "requirements-colab.txt",
)


def main() -> None:
    t0_all = time.perf_counter()
    lines: List[str] = []
    checks: Dict[str, Any] = {}

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    log("=== STEP 3B-1 VERIFICATION SUITE ===")
    log(f"Python: {sys.version.split()[0]}")

    # ------------------------------------------------------------------
    # 1. Stage 3A Regression / Parity (read-only over stage3a/)
    # ------------------------------------------------------------------
    log("\n[1/7] Stage 3A Regression & Parity")
    t1 = time.perf_counter()
    proto_adj = build_protocol(n_el=16, dist_exc=1, step_meas=1, parser_meas="std")
    mesh_r = build_mesh(n_el=16, n_layer=4, perm_init=1.0)
    fwd_r = EITForward(mesh_r, proto_adj)
    v0 = solve_frame(fwd_r, np.ones(mesh_r.n_elems))
    assert v0.shape == (208,) and np.all(np.isfinite(v0))

    raised_guard = False
    try:
        solve_frame(fwd_r, np.full(mesh_r.n_elems, 1.0 + 0.1j))
    except TypeError:
        raised_guard = True
    assert raised_guard

    mesh_c = build_mesh(n_el=16, n_layer=4, perm_init=1.0 + 0.1j)
    fwd_c = EITForward(mesh_c, proto_adj)
    pc = np.full(mesh_c.n_elems, 1.0 + 0.1j, dtype=np.complex128)
    pc[:3] = 2.0 + 0.5j
    vc = solve_frame(fwd_c, pc)
    assert np.iscomplexobj(vc) and float(np.max(np.abs(vc.imag))) > 0.0
    nrot = apply_electrode_rotation(mesh_r.node, mesh_r.el_pos, 1.5)
    assert not np.allclose(nrot[mesh_r.el_pos], mesh_r.node[mesh_r.el_pos])

    z0 = np.zeros((2, 208), dtype=np.float64)
    xr = np.random.default_rng(42).normal(0.0, 0.01, size=(5, 208))
    exp_dims = {"F0_norm": 3, "F1_dv_norm": 208, "F2_hankel_svd": 32, "F3_hybrid": 240}
    assert tuple(EXTRACTORS.keys()) == tuple(exp_dims.keys())
    for fname, ed in exp_dims.items():
        fz = EXTRACTORS[fname](z0)
        fr = EXTRACTORS[fname](xr)
        assert fz.shape == (2, ed) and np.all(np.isfinite(fz))
        assert fr.shape == (5, ed) and np.all(np.isfinite(fr))
    fd_x = build_fd_complex_features(np.full((3, 208), 1.0 + 0.05j), np.full((3, 208), 1.05 + 0.15j))
    assert fd_x.shape == (3, 416) and np.all(np.isfinite(fd_x)) and float(np.max(np.abs(fd_x[:, 208:]))) > 0.0

    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "labels.csv"
        lp.write_text("500,300\n550,350\n600,400\nUnknown Circles:,0\n", encoding="utf-8")
        xy, skipped = parse_labels_csv(lp)
        assert xy.shape == (3, 2) and skipped == 1
    mock_blk = np.full((N_ELEC, BLOCK_SAMPLES), 2000.0, dtype=np.float64)
    mock_blk[:, ::2] += 10.0
    freqs = np.fft.rfftfreq(BLOCK_SAMPLES, d=1.0 / 128.0)
    bmask = (freqs >= 9.75) & (freqs <= 10.25)
    rms, dft, sat = extract_block_features(mock_blk, bmask)
    assert rms.shape == (16,) and dft.shape == (16,) and float(sat.sum()) == 0.0
    th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    cx, cy, rm, _ = fit_circle_ls(np.column_stack([100 + 50 * np.cos(th), 200 + 50 * np.sin(th)]))
    assert abs(cx - 100) < 1e-6 and abs(cy - 200) < 1e-6 and abs(rm - 50) < 1e-6
    assert len(make_strided_block_splits(100, 5, 10)) == 5 and len(make_contiguous_seq_splits(100, 5)) == 5

    nb = json.loads((REPO_ROOT / "notebooks" / "colab_runner.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code_cells:
        cleaned = "\n".join(
            ln for ln in "".join(c["source"]).splitlines() if not ln.lstrip().startswith(("!", "%"))
        )
        ast.parse(cleaned)

    SMOKE_OUT.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "src.train_eval",
        "--config", "configs/baseline_mvp.json",
        "--data-dir", "./eit_audit/stage2a/data",
        "--out-dir", "./eit_audit/stage3b_1/results/smoke_parity",
        "--mode", "both", "--device", "auto", "--smoke",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    smoke_json = json.loads((SMOKE_OUT / "smoke_summary.json").read_text(encoding="utf-8"))
    canon_df = pd.read_csv(REPO_ROOT / "eit_audit/stage3a/results/stage2b_reconciliation.csv")
    parity_rows = []
    max_diff = 0.0
    for r in smoke_json["results"]:
        ref = canon_df[(canon_df["mode"] == r["mode"]) & (canon_df["task"] == r["task"])].iloc[0]
        d40 = abs(float(r["int8_40dB"]) - float(ref["int8_40dB"]))
        d30 = abs(float(r["int8_30dB"]) - float(ref["int8_30dB"]))
        max_diff = max(max_diff, d40, d30)
        parity_rows.append({
            "mode": r["mode"], "task": r["task"], "metric": r["metric"],
            "smoke_40dB": float(r["int8_40dB"]), "canon_40dB": float(ref["int8_40dB"]), "diff_40dB": d40,
            "smoke_30dB": float(r["int8_30dB"]), "canon_30dB": float(ref["int8_30dB"]), "diff_30dB": d30,
            "flash_int8_bytes": int(r["flash_int8_bytes"]), "macs": int(r["macs"]),
        })
    assert max_diff <= 1e-5, f"Stage 3A parity drift: {max_diff}"
    checks["stage3a_parity"] = {
        "status": "PASS",
        "max_abs_diff": max_diff,
        "rows": parity_rows,
        "sim_pyeit_complex_guard": raised_guard,
        "notebook_code_cells_parsed": len(code_cells),
        "elapsed_s": round(time.perf_counter() - t1, 3),
    }
    log(f"  PASS: max |diff| vs Stage 2B/3A canonical = {max_diff:.2e} (<= 1e-5), {len(code_cells)} nb cells parsed")
    for line in proc.stdout.strip().splitlines():
        log(f"    {line}")

    # ------------------------------------------------------------------
    # 2. Dielectric JSON Schema Audit
    # ------------------------------------------------------------------
    log("\n[2/7] Dielectric JSON Schema Audit")
    t2 = time.perf_counter()
    dp_new = json.loads((REPO_ROOT / "configs" / "dielectric_params.json").read_text(encoding="utf-8"))
    prop = json.loads(
        (REPO_ROOT / "eit_audit/stage3b_explore_fdeit/results/proposed_dielectric_params_verified.json").read_text(
            encoding="utf-8"
        )
    )
    head_raw = subprocess.check_output(
        ["git", "show", "HEAD:configs/dielectric_params.json"], cwd=REPO_ROOT, text=True
    )
    dp_head = json.loads(head_raw)

    assert dp_new["verified_pdf_single_range_10_100kHz"] == dp_head["verified_pdf_single_range_10_100kHz"]
    assert dp_new["assumptions_currently_used_in_stage2a"] == dp_head["assumptions_currently_used_in_stage2a"]

    df_slot = dp_new["dual_frequency_slots_for_phase3b"]
    assert df_slot["f1_hz"] == 10000 and df_slot["f2_hz"] == 100000
    assert df_slot["physical_constants"] == prop["physical_constants"]
    assert df_slot["contact_impedance_anchor_yang2017"] == prop["contact_impedance_reference_human_head"]
    assert df_slot["sensitivity_extras_cole_cole"]["cole_cole_raw_params"] == prop["cole_cole_raw_params"]
    assert df_slot["sensitivity_extras_cole_cole"]["evaluated_10_50_100kHz_table"] == prop["evaluated_10_50_100kHz_table"]

    new_t = df_slot["tissues"]
    prop_t = prop["tissues"]
    assert list(new_t.keys()) == list(prop_t.keys()) and len(new_t) == 12
    for tname, pv in prop_t.items():
        nv = new_t[tname]
        assert nv["status"] == pv["verification_status"]
        for fld, fval in pv.items():
            if tname == "hemorrhage" and fld == "clotted_blood_yang2016":
                for subk, subv in fval.items():
                    assert nv[fld][subk] == subv, f"Mismatch {tname}.{fld}.{subk}"
                assert nv[fld]["eps_r_status"] == "PARAMETRIC_PLACEHOLDER"
            else:
                assert nv[fld] == fval, f"Mismatch {tname}.{fld}"

    assert new_t["vasogenic_edema"]["verification_status"] == "PARAMETRIC_PATHOLOGY_BRACKET"
    assert new_t["vasogenic_edema"]["doi_or_db"] == "NEEDS_MANUAL_CITATION_CHECK"
    assert new_t["glioblastoma"]["verification_status"] == "PARAMETRIC_PATHOLOGY_BRACKET"
    assert new_t["glioblastoma"]["doi_or_db"] == "NEEDS_MANUAL_CITATION_CHECK"
    assert new_t["hemorrhage"]["clotted_blood_yang2016"]["eps_r_f1"] == 5000.0
    assert new_t["hemorrhage"]["clotted_blood_yang2016"]["eps_r_f2"] == 5000.0
    assert "PARAMETRIC_PLACEHOLDER" in new_t["hemorrhage"]["clotted_blood_yang2016"]["source"]
    assert "muscle" in new_t["scalp"]["proxy_note"].lower()

    status_counts = dict(sorted(Counter(v["verification_status"] for v in new_t.values()).items()))
    assert dp_new["promotion_metadata"]["status_counts"] == status_counts
    checks["dielectric_schema"] = {
        "status": "PASS",
        "single_range_identical_to_head": True,
        "stage2a_assumptions_identical_to_head": True,
        "core_tissue_count": len(new_t),
        "status_counts": status_counts,
        "cole_cole_raw_count": len(df_slot["sensitivity_extras_cole_cole"]["cole_cole_raw_params"]),
        "elapsed_s": round(time.perf_counter() - t2, 3),
    }
    log(
        f"  PASS: single-range & Stage2A intact vs HEAD; 12 core slots match proposal verbatim; "
        f"counts={status_counts}; 11 raw Cole-Cole entries"
    )

    # ------------------------------------------------------------------
    # 3. Protocols, rel-order, flip+180 & axis-flip tests
    # ------------------------------------------------------------------
    log("\n[3/7] Protocols, rel-order & Symmetry Maps")
    t3 = time.perf_counter()
    expected_m = {
        "adj_d1": 208,
        "skip1_d2": 192,
        "skip2_d3": 192,
        "skip3_d4": 192,
        "skip5_d6": 192,
        "opp_unique_d8": 96,
        "hybrid_budget": 200,
        "hybrid_full": 400,
    }
    proto_counts: Dict[str, int] = {}
    for pname, exp_m in expected_m.items():
        plist = build_excitation_protocol(pname, 16)
        pairs = build_protocol_pairs(pname, 16, rel_order=True)
        assert pairs.shape == (exp_m, 4), f"{pname}: {pairs.shape}"
        m_sum = sum(int(p.n_exc * (p.meas_mat.shape[1] if p.meas_mat.ndim == 3 else p.n_meas)) for p in plist)
        assert m_sum == exp_m
        proto_counts[pname] = int(len(pairs))

    # Zero antiparallel duplicates in opp_unique_d8
    opp_pairs = build_protocol_pairs("opp_unique_d8", 16, rel_order=True)
    opp_ex = {(int(a), int(b)) for a, b in opp_pairs[:, :2]}
    assert len(opp_ex) == 8
    for a, b in opp_ex:
        assert (b, a) not in opp_ex, f"Antiparallel dup found: {(a, b)}"

    # Round-trip & exact cyclic rotation np.roll check on pyeit mesh
    m_py = build_mesh(n_el=16, n_layer=8, perm_init=1.0, n_fan=8)
    c_py = m_py.node[m_py.element].mean(axis=1)
    p_bg_py = np.full(m_py.n_elems, 0.25)
    p_a_py = p_bg_py.copy()
    p_a_py[np.hypot(c_py[:, 0] - 0.40, c_py[:, 1] - 0.15) <= 0.12] = 0.75
    # Verify exact electrode step direction on pyeit MeshCircle (CW: -22.5 deg/step)
    el_xy = m_py.node[m_py.el_pos]
    el_ang = np.degrees(np.arctan2(el_xy[:, 1], el_xy[:, 0]))
    step_deg = float(np.round((el_ang[1] - el_ang[0] + 540.0) % 360.0 - 180.0))
    th_rot = np.deg2rad(step_deg)
    rx = np.cos(th_rot) * 0.40 - np.sin(th_rot) * 0.15
    ry = np.sin(th_rot) * 0.40 + np.cos(th_rot) * 0.15
    p_r_py = p_bg_py.copy()
    p_r_py[np.hypot(c_py[:, 0] - rx, c_py[:, 1] - ry) <= 0.12] = 0.75
    # Physical reflection across y-axis: (x, y) -> (-x, y)
    p_f_py = p_bg_py.copy()
    p_f_py[np.hypot(c_py[:, 0] + 0.40, c_py[:, 1] - 0.15) <= 0.12] = 0.75

    max_rt_err = 0.0
    max_roll_err = 0.0
    max_inv_err = 0.0
    max_f180_phys_err = 0.0
    for pname in ("adj_d1", "skip3_d4", "skip5_d6"):
        p_obj = build_excitation_protocol(pname, 16)[0]
        fwd_p = EITForward(m_py, p_obj)
        va = solve_frame(fwd_p, p_a_py) - solve_frame(fwd_p, p_bg_py)
        vr = solve_frame(fwd_p, p_r_py) - solve_frame(fwd_p, p_bg_py)
        vf = solve_frame(fwd_p, p_f_py) - solve_frame(fwd_p, p_bg_py)

        # Also check extract_protocol_voltages_from_basis matches shape
        ord_2d = build_rel_order_index(p_obj.ex_mat, p_obj.meas_mat, 16)
        va_rel = to_rel_order(va, ord_2d)
        vr_rel = to_rel_order(vr, ord_2d)
        max_rt_err = max(max_rt_err, float(np.max(np.abs(from_rel_order(va_rel, ord_2d) - va))))
        # Wait: exact n_fan=8 mesh has 8-fold symmetry (45 deg = 2 steps)! Test 2-step rotation too
        max_roll_1 = float(np.max(np.abs(np.roll(va_rel, shift=1, axis=0) - vr_rel)))
        if max_roll_1 > 1e-10:
            # Verify exact 45-deg (2-step) symmetry for n_fan=8
            th2 = np.deg2rad(2.0 * step_deg)
            rx2 = np.cos(th2) * 0.40 - np.sin(th2) * 0.15
            ry2 = np.sin(th2) * 0.40 + np.cos(th2) * 0.15
            p_r2 = p_bg_py.copy()
            p_r2[np.hypot(c_py[:, 0] - rx2, c_py[:, 1] - ry2) <= 0.12] = 0.75
            vr2 = solve_frame(fwd_p, p_r2) - solve_frame(fwd_p, p_bg_py)
            vr2_rel = to_rel_order(vr2, ord_2d)
            max_roll_err = max(max_roll_err, float(np.max(np.abs(np.roll(va_rel, shift=2, axis=0) - vr2_rel))))
        else:
            max_roll_err = max(max_roll_err, max_roll_1)

        # flip+180 involution (std + rel) + physical match
        for rel_flag in (False, True):
            pi, sv = build_flip180_perm(pname, 16, rel_order=rel_flag)
            x_in = va_rel.reshape(-1) if rel_flag else va
            x1 = x_in[pi] * sv
            x2 = x1[pi] * sv
            max_inv_err = max(max_inv_err, float(np.max(np.abs(x2 - x_in))))
            if not rel_flag:
                max_f180_phys_err = max(max_f180_phys_err, float(np.max(np.abs(x1 - vf))))

    # hybrid_full flip+180 involution
    pi_h, sv_h = build_flip180_perm("hybrid_full", 16, rel_order=False)
    xh = np.random.default_rng(7).normal(size=400)
    assert float(np.max(np.abs((xh[pi_h] * sv_h)[pi_h] * sv_h - xh))) == 0.0

    # Axis-flip rel-order verification on exact node-reflected CEM 4-layer elliptical head
    # (avoids discrete triangle-rasterization mismatch while testing exact algebraic symmetry)
    import copy
    from src.cem_2d import _compute_tri_geometry

    m_hc = build_head_mesh(fine=False)
    fwd_hc = CEMForward(m_hc)
    s_hc = head_conductivity(m_hc, "4layer")
    cem_protos = build_cem_protocols(16)
    s_hc_a = add_inclusion(s_hc, m_hc, 0.030, 0.018, 0.012, 0.375, region_mask=0)
    _, U_hc_ref, _ = fwd_hc.solve_basis(s_hc, 0.01)
    _, U_hc_a, _ = fwd_hc.solve_basis(s_hc_a, 0.01)
    reflected_basis = {}
    for axis, el_fn in (("mx", lambda l: (-l) % 16), ("my", lambda l: (8 - l) % 16)):
        m_ref = copy.deepcopy(m_hc)
        if axis == "mx":
            m_ref.node[:, 1] *= -1.0
        else:
            m_ref.node[:, 0] *= -1.0
        m_ref.element, m_ref.tri_area, m_ref.tri_centroid, m_ref.grad_b, m_ref.grad_c = _compute_tri_geometry(
            m_ref.node, m_ref.element
        )
        m_ref.el_edges = [m_hc.el_edges[el_fn(l)] for l in range(16)]
        m_ref.el_edge_len = [m_hc.el_edge_len[el_fn(l)] for l in range(16)]
        m_ref.el_total_len = np.array([m_hc.el_total_len[el_fn(l)] for l in range(16)], dtype=np.float64)
        fwd_ref = CEMForward(m_ref)
        _, U_rr, _ = fwd_ref.solve_basis(s_hc, 0.01)
        _, U_ra, _ = fwd_ref.solve_basis(s_hc_a, 0.01)
        reflected_basis[axis] = (U_rr, U_ra)

    axis_flip_errs = {}
    for pname in ("skip5_d6", "hybrid_full"):
        pr = cem_protos[pname]
        va_c = extract_voltages(U_hc_a, pr) - extract_voltages(U_hc_ref, pr)
        vmx_c = extract_voltages(reflected_basis["mx"][1], pr) - extract_voltages(reflected_basis["mx"][0], pr)
        vmy_c = extract_voltages(reflected_basis["my"][1], pr) - extract_voltages(reflected_basis["my"][0], pr)
        va_t = reshape_protocol_blocks(va_c, pname, 16)[0]
        vmx_t = reshape_protocol_blocks(vmx_c, pname, 16)[0]
        vmy_t = reshape_protocol_blocks(vmy_c, pname, 16)[0]
        (ix, sx), (iy, sy) = build_axis_flip_maps_rel(pname, 16)
        ex_err = float(np.max(np.abs(va_t.reshape(-1)[ix] * sx - vmx_t)))
        ey_err = float(np.max(np.abs(va_t.reshape(-1)[iy] * sy - vmy_t)))
        ex_inv = float(np.max(np.abs((va_t.reshape(-1)[ix] * sx).reshape(-1)[ix] * sx - va_t)))
        ey_inv = float(np.max(np.abs((va_t.reshape(-1)[iy] * sy).reshape(-1)[iy] * sy - va_t)))
        assert ex_err < 1e-12 and ey_err < 1e-12 and ex_inv == 0.0 and ey_inv == 0.0
        axis_flip_errs[pname] = {"mx_err": ex_err, "my_err": ey_err, "mx_inv": ex_inv, "my_inv": ey_inv}

    assert max_rt_err == 0.0 and max_inv_err == 0.0 and max_roll_err < 1e-12 and max_f180_phys_err < 1e-12
    # Check extract_protocol_voltages_from_basis helper works cleanly
    e_dummy = np.random.default_rng(1).normal(size=(16, 16))
    v_eb = extract_protocol_voltages_from_basis(e_dummy, build_excitation_protocol("skip5_d6", 16)[0])
    assert v_eb.shape == (192,)
    checks["protocols"] = {
        "status": "PASS",
        "channel_counts": proto_counts,
        "opp_unique_antiparallel_dups": 0,
        "rel_order_roundtrip_err": max_rt_err,
        "rel_order_45deg_roll_err": max_roll_err,
        "flip180_involution_err": max_inv_err,
        "flip180_physical_err": max_f180_phys_err,
        "axis_flip_cem_errs": axis_flip_errs,
        "elapsed_s": round(time.perf_counter() - t3, 3),
    }
    log(
        f"  PASS: counts={proto_counts}, opp_dups=0, rt={max_rt_err:.1e}, "
        f"roll45={max_roll_err:.2e}, flip180_inv={max_inv_err:.1e}, flip180_phys={max_f180_phys_err:.2e}"
    )

    # ------------------------------------------------------------------
    # 4. 2D CEM Real & complex128 Invariants
    # ------------------------------------------------------------------
    log("\n[4/7] 2D CEM Real & complex128 Invariants")
    t4 = time.perf_counter()
    rng = np.random.default_rng(42)
    z_real_het = 0.005 * np.exp(rng.uniform(0.0, np.log(50.0), size=16))
    z_cplx_het = np.linspace(0.008, 0.080, 16) - 1j * np.linspace(0.002, 0.060, 16)
    s_het = add_inclusion(s_hc, m_hc, 0.025, -0.018, 0.014, 0.375, region_mask=0)
    pairs_hyb = cem_protos["hybrid_full"]

    # Real solver invariants
    K_r = fwd_hc.assemble(s_het, z_real_het)
    sym_r = float(np.max(np.abs((K_r - K_r.T).data))) if (K_r - K_r.T).nnz else 0.0
    phi_r, U_r, mu_r = fwd_hc.solve_basis(s_het, z_real_het)
    gauge_r = float(np.max(np.abs(U_r.sum(axis=0))))
    mu_r_max = float(np.max(np.abs(mu_r)))
    phi_dir_r, U_dir_r, _ = fwd_hc.solve_bipolar(s_het, z_real_het, 2, 6, current=1.0)
    bip_r = float(np.max(np.abs(U_dir_r - (U_r[:, 2] - U_r[:, 6]))))
    I_chk = np.zeros(16)
    for l in range(16):
        acc = 0.0
        for (i_n, j_n), h in zip(m_hc.el_edges[l], m_hc.el_edge_len[l]):
            acc += (1.0 / z_real_het[l]) * h * (U_dir_r[l] - 0.5 * (phi_dir_r[i_n] + phi_dir_r[j_n]))
        I_chk[l] = acc
    I_tgt = np.zeros(16); I_tgt[2] = 1.0; I_tgt[6] = -1.0
    cons_r = float(np.max(np.abs(I_chk - I_tgt)))
    vf_r = extract_voltages(U_r, pairs_hyb)
    vr_r = extract_voltages(U_r, pairs_hyb[:, [2, 3, 0, 1]])
    rec_r = float(np.max(np.abs(vf_r - vr_r)) / np.max(np.abs(vf_r)))

    # Real adjoint Jacobian vs 4th-order FD (12 triangles across 4 compartments)
    test_tris = []
    for reg in (0, 1, 2, 3):
        idxs = np.where(m_hc.tri_region == reg)[0]
        test_tris.extend(int(x) for x in idxs[np.linspace(0, len(idxs) - 1, 3, dtype=int)])
    jac_r = check_jacobian_fd4(fwd_hc, s_het, z_real_het, pairs_hyb, test_tris, eps_rel=1e-3)

    # Complex solver invariants
    fwd_cc = ComplexCEMForward(m_hc)
    K_cr = fwd_cc.assemble(s_hc + 0j, z_real_het + 0j)
    sym_c = float(np.max(np.abs((K_cr - K_cr.T).data))) if (K_cr - K_cr.T).nnz else 0.0
    _, U_cr, _ = fwd_cc.solve_basis(s_hc + 0j, z_real_het + 0j)
    real_parity = float(np.max(np.abs(extract_voltages(fwd_hc.solve_basis(s_hc, z_real_het)[1], pairs_hyb) - extract_voltages(U_cr, pairs_hyb))) / np.max(np.abs(U_cr)))
    imag_leak = float(np.max(np.abs(np.imag(U_cr))) / np.max(np.abs(U_cr)))

    bg_100k = {
        "brain": (new_t["white_matter"]["sigma_f2"], new_t["white_matter"]["eps_r_f2"]),
        "csf": (new_t["csf"]["sigma_f2"], new_t["csf"]["eps_r_f2"]),
        "skull": (new_t["compact_skull"]["sigma_f2"], new_t["compact_skull"]["eps_r_f2"]),
        "scalp": (new_t["scalp"]["sigma_f2"], new_t["scalp"]["eps_r_f2"]),
    }
    gam_100k = add_complex_inclusion(
        head_admittivity(m_hc, bg_100k, 1e5), m_hc, 0.025, -0.015, 0.016, 0.375, 5000.0, 1e5, region_mask=0
    )
    _, U_c, mu_c = fwd_cc.solve_basis(gam_100k, z_cplx_het)
    gauge_c = float(np.max(np.abs(U_c.sum(axis=0))))
    _, U_dir_c, _ = fwd_cc.solve_bipolar(gam_100k, z_cplx_het, 2, 8)
    bip_c = float(np.max(np.abs(U_dir_c - (U_c[:, 2] - U_c[:, 8]))) / np.max(np.abs(U_c[:, 2] - U_c[:, 8])))
    vf_c = extract_voltages(U_c, pairs_hyb)
    vr_c = extract_voltages(U_c, pairs_hyb[:, [2, 3, 0, 1]])
    rec_c = float(np.max(np.abs(vf_c - vr_c)) / np.max(np.abs(vf_c)))
    jac_c = check_jacobian_fd4(fwd_cc, gam_100k, z_cplx_het, pairs_hyb, test_tris[:4], eps_rel=1e-3)

    # Zero-jitter parity (thick coarse & thin fine) + tag_offset=1 air-safe check
    m_z0_c = build_jittered_head_mesh(np.zeros(16), fine=False)
    _, U_z0_c, _ = CEMForward(m_z0_c).solve_basis(head_conductivity(m_z0_c, "4layer"), z_real_het)
    jit0_c = float(np.max(np.abs(U_z0_c - fwd_hc.solve_basis(s_hc, z_real_het)[1])) / np.max(np.abs(U_z0_c)))

    m_thin_f = build_head_mesh(fine=True, r_brain=0.79, r_csf=0.83, r_skull=0.92)
    m_thin_z0 = build_jittered_head_mesh(np.zeros(16), fine=True, r_brain=0.79, r_csf=0.83, r_skull=0.92)
    _, U_tf, _ = CEMForward(m_thin_f).solve_basis(head_conductivity(m_thin_f, "4layer"), 0.01)
    _, U_tz0, _ = CEMForward(m_thin_z0).solve_basis(head_conductivity(m_thin_z0, "4layer"), 0.01)
    jit0_tf = float(np.max(np.abs(U_tf - U_tz0)) / np.max(np.abs(U_tf)))

    m_off1 = build_head_mesh(fine=False, tag_offset=1)
    assert 0 not in set(m_off1.region_names.keys()) and int(m_off1.tri_region.min()) == 1
    assert np.array_equal(shift_tags_for_air(m_hc.tri_region, 1), m_off1.tri_region)
    _, U_off1, _ = CEMForward(m_off1).solve_basis(head_conductivity(m_off1, "4layer"), z_real_het)
    tag_off_err = float(np.max(np.abs(U_off1 - fwd_hc.solve_basis(s_hc, z_real_het)[1])))

    mask_e0 = touching_electrode_mask(cem_protos["skip5_d6"], [0])
    n_kept_e0 = int(np.sum(mask_e0))
    assert n_kept_e0 < len(mask_e0)

    assert sym_r < 1e-11 and sym_c < 1e-11
    assert gauge_r < 1e-12 and gauge_c < 1e-12 and mu_r_max < 1e-12
    assert cons_r < 1e-11 and bip_r < 1e-12 and bip_c < 1e-12
    assert rec_r < 1e-12 and rec_c < 1e-12
    assert real_parity < 1e-13 and imag_leak == 0.0
    assert jac_r["max_rel_err"] < 1e-7 and jac_c["max_rel_err"] < 1e-7
    assert jit0_c < 1e-12 and jit0_tf < 1e-12 and tag_off_err == 0.0

    checks["cem_2d"] = {
        "status": "PASS",
        "real_sym_err": sym_r,
        "real_gauge_err": gauge_r,
        "real_mu_max": mu_r_max,
        "real_current_cons_err": cons_r,
        "real_bipolar_err": bip_r,
        "real_reciprocity_rel": rec_r,
        "real_jac_fd4_max_rel": jac_r["max_rel_err"],
        "cplx_sym_err": sym_c,
        "cplx_real_parity_rel": real_parity,
        "cplx_imag_leak": imag_leak,
        "cplx_gauge_err": gauge_c,
        "cplx_bipolar_rel": bip_c,
        "cplx_reciprocity_rel": rec_c,
        "cplx_jac_fd4_max_rel": jac_c["max_rel_err"],
        "jit0_thick_coarse_rel": jit0_c,
        "jit0_thin_fine_rel": jit0_tf,
        "tag_offset1_err": tag_off_err,
        "skip5_mask_e0_kept": n_kept_e0,
        "elapsed_s": round(time.perf_counter() - t4, 3),
    }
    log(
        f"  PASS: real(sym={sym_r:.1e}, rec={rec_r:.2e}, cons={cons_r:.2e}, J_fd4={jac_r['max_rel_err']:.2e}) | "
        f"cplx(real_par={real_parity:.2e}, imag_leak={imag_leak:.1e}, rec={rec_c:.2e}, J_fd4={jac_c['max_rel_err']:.2e}) | "
        f"jit0=({jit0_c:.2e},{jit0_tf:.2e}), tag_off1={tag_off_err:.1e}, skip5_mask_e0={n_kept_e0}/192"
    )

    # ------------------------------------------------------------------
    # 5. Frontend / fdEIT Calibration Tests
    # ------------------------------------------------------------------
    log("\n[5/7] Frontend & fdEIT Calibration Tests")
    t5 = time.perf_counter()
    x_neg = np.array([[1.0, -2.0, 3.0]])
    assert np.array_equal(extract_f_abs(x_neg), extract_f_abs(-x_neg))

    # Global L2 norm
    vr_1d = np.array([3.0, 4.0])
    assert np.allclose(normalize_global_l2(vr_1d * 1.1, vr_1d), np.array([0.06, 0.08]))

    # +3.0% jump recovered by rescale_alpha_real
    v_ref_r = vf_r.copy()
    v_jump = v_ref_r * 1.03
    res_j, alpha_j = rescale_alpha_real(v_jump, v_ref_r, normalize=True)
    jump_res_pct = 100.0 * float(np.linalg.norm(res_j))
    assert abs(float(alpha_j) - 1.03) < 1e-13 and jump_res_pct < 1e-12

    # Complex alpha alignment (+155.7 deg phase + 1.03x gain)
    phase_f = np.exp(1j * np.deg2rad(155.7))
    res_ac, alpha_c = align_alpha_complex(vf_c * 1.03 * phase_f, vf_c, normalize=True)
    ac_res_pct = 100.0 * float(np.linalg.norm(res_ac))
    assert ac_res_pct < 1e-12 and abs(np.rad2deg(np.angle(alpha_c)) - 155.7) < 1e-11

    # Nolte-inspired per-channel c_i calibration (+155.7 deg + 0.55..2.84x gain spread)
    bg_10k = {
        "brain": (new_t["white_matter"]["sigma_f1"], new_t["white_matter"]["eps_r_f1"]),
        "csf": (new_t["csf"]["sigma_f1"], new_t["csf"]["eps_r_f1"]),
        "skull": (new_t["compact_skull"]["sigma_f1"], new_t["compact_skull"]["eps_r_f1"]),
        "scalp": (new_t["scalp"]["sigma_f1"], new_t["scalp"]["eps_r_f1"]),
    }
    z_y10 = 0.042 - 0.043j
    z_y100 = 0.0096 - 0.0026j
    g1_h = head_admittivity(m_hc, bg_10k, 1e4)
    g2_h = head_admittivity(m_hc, bg_100k, 1e5)
    g1_t = add_complex_inclusion(g1_h, m_hc, 0.45 * m_hc.a, 0.0, 0.010, new_t["glioblastoma"]["sigma_f1"], new_t["glioblastoma"]["eps_r_f1"], 1e4, region_mask=0)
    g2_t = add_complex_inclusion(g2_h, m_hc, 0.45 * m_hc.a, 0.0, 0.010, new_t["glioblastoma"]["sigma_f2"], new_t["glioblastoma"]["eps_r_f2"], 1e5, region_mask=0)
    _, U1_h, _ = fwd_cc.solve_basis(g1_h, z_y10)
    _, U2_h, _ = fwd_cc.solve_basis(g2_h, z_y100)
    _, U1_t, _ = fwd_cc.solve_basis(g1_t, z_y10)
    _, U2_t, _ = fwd_cc.solve_basis(g2_t, z_y100)

    ci_stats = {}
    rng_g = np.random.default_rng(42)
    for pname in ("skip5_d6", "hybrid_full"):
        pr = cem_protos[pname]
        v1h = extract_voltages(U1_h, pr)
        v2h = extract_voltages(U2_h, pr)
        v1t = extract_voltages(U1_t, pr)
        v2t = extract_voltages(U2_t, pr)
        gain = np.exp(rng_g.uniform(np.log(0.55), np.log(2.84), size=len(v2h))) * phase_f
        v2h_m = v2h * gain
        v2t_m = v2t * gain
        raw_err_pct = 100.0 * float(np.linalg.norm(v2h_m - v1h) / np.linalg.norm(v2h_m))
        cal_n = calibrate_ci_complex(v1h, v2h_m, v1h, v2h_m)
        cal_t = calibrate_ci_complex(v1t, v2t_m, v1h, v2h_m)
        norm_res_pct = 100.0 * float(np.linalg.norm(cal_n["ddv_fd_c_norm"]))
        tum_sig_pct = 100.0 * float(np.linalg.norm(cal_t["ddv_fd_c_norm"]))
        assert norm_res_pct < 1e-12 and tum_sig_pct > 0.01
        ci_stats[pname] = {
            "raw_mismatch_pct": raw_err_pct,
            "cal_normal_residual_pct": norm_res_pct,
            "cal_tumor20mm_pct": tum_sig_pct,
        }

    checks["calibration"] = {
        "status": "PASS",
        "jump_alpha_recovered": float(alpha_j),
        "jump_residual_pct": jump_res_pct,
        "complex_alpha_deg": float(np.rad2deg(np.angle(alpha_c))),
        "complex_alpha_residual_pct": ac_res_pct,
        "ci_nolte_profile": ci_stats,
        "elapsed_s": round(time.perf_counter() - t5, 3),
    }
    log(
        f"  PASS: jump +3% -> alpha={float(alpha_j):.15f}, res={jump_res_pct:.2e}% | "
        f"alpha_c deg={float(np.rad2deg(np.angle(alpha_c))):.4f}, res={ac_res_pct:.2e}% | "
        f"c_i skip5 normal={ci_stats['skip5_d6']['cal_normal_residual_pct']:.2e}% (raw={ci_stats['skip5_d6']['raw_mismatch_pct']:.2f}%, t20={ci_stats['skip5_d6']['cal_tumor20mm_pct']:.4f}%)"
    )

    # ------------------------------------------------------------------
    # 6. TinyGN & CircCNN_tiny Smoke Tests
    # ------------------------------------------------------------------
    log("\n[6/7] TinyGN & CircCNN_tiny Smoke Tests")
    t6 = time.perf_counter()
    roi_mask = m_hc.tri_region == 0
    J_s5 = fwd_hc.compute_jacobian(phi_r, cem_protos["skip5_d6"])[:, roi_mask]
    J_hf = fwd_hc.compute_jacobian(phi_r, cem_protos["hybrid_full"])[:, roi_mask]

    # Verify unclipped lambda_rel=50 and 200 succeed & differ from 0.5
    R_05 = build_gn_projector(J_s5, lam_rel=0.5, p=0.0)
    R_50 = build_gn_projector(J_s5, lam_rel=50.0, p=0.5)
    R_200 = build_gn_projector(J_hf, lam_rel=200.0, p=0.0)
    assert np.all(np.isfinite(R_50)) and np.all(np.isfinite(R_200))
    assert not np.allclose(R_05, build_gn_projector(J_s5, lam_rel=50.0, p=0.0))

    U_sv, sv, Vt_sv, _, tr_m = build_weighted_tikh_svd(J_s5, p=0.0)
    dv_mock = np.random.default_rng(11).normal(0.0, 1e-3, size=(8, 192))
    gcv_l, lc_l = gcv_and_lcurve(U_sv, sv, tr_m, dv_mock, np.logspace(-1, 4, 21))
    assert np.isfinite(gcv_l) and gcv_l > 0 and np.isfinite(lc_l) and lc_l > 0

    # Polar grid + SVD + int8 byte parity against exp2b_tinygn_pareto.csv
    P96, xy96 = build_polar_grid_projector_from_mesh(m_hc, roi_mask, r_brain=0.72, n_r=6, n_th=16)
    P48, xy48 = build_polar_grid_projector_from_mesh(m_hc, roi_mask, r_brain=0.72, n_r=3, n_th=16)
    assert float(np.max(np.abs(P96.sum(axis=1) - 1.0))) < 1e-13
    assert float(np.max(np.abs(P48.sum(axis=1) - 1.0))) < 1e-13

    R96 = P96 @ R_50
    U96, V96 = compress_projector_svd(R96, rank=12)
    pr96, ms96, info96 = eval_svd_int8_sim(U96, V96, dv_mock, xy96, th=0.3)
    assert pr96.shape == (8, 2) and np.all(np.isfinite(pr96))
    pr_d96, _, info_d96 = eval_direct_int8_sim(R96, dv_mock, xy96, th=0.3)
    assert pr_d96.shape == (8, 2) and np.all(np.isfinite(pr_d96))

    R48 = P48 @ R_200
    U48, V48 = compress_projector_svd(R48, rank=8)
    dv_hf = np.random.default_rng(12).normal(0.0, 1e-3, size=(8, 400))
    pr48, ms48, info48 = eval_svd_int8_sim(U48, V48, dv_hf, xy48, th=0.3)
    assert pr48.shape == (8, 2) and np.all(np.isfinite(pr48))

    fp_c12 = compute_circcnn_footprint(C_in=12, H1=12, H2=12, Hh=12, k=3, L=16)
    fp_c25 = compute_circcnn_footprint(C_in=25, H1=12, H2=12, Hh=12, k=3, L=16)
    comb_s5 = info96["total_bytes"] + fp_c12["est_int8_bytes"]
    comb_hf = info48["total_bytes"] + fp_c25["est_int8_bytes"]
    assert info96["total_bytes"] == 4324 and fp_c12["est_int8_bytes"] == 1464 and comb_s5 == 5788 <= 24576
    assert info48["total_bytes"] == 4036 and fp_c25["est_int8_bytes"] == 1932 and comb_hf == 5968 <= 24576
    assert info96["macs"] + fp_c12["macs_binary"] == 17580
    assert info48["macs"] + fp_c25["macs_binary"] == 25196

    # Grad check + shift equivariance + int8 sim inference
    grad_rel = verify_circcnn_gradients()
    assert grad_rel < 1e-5
    net_cw = TinyCircular1DCNN(C_in=12, task="sector8", H1=6, H2=6, Hh=6, sector_pair_indices=SECTOR_PAIRS_CW16, seed=9)
    net_ccw = TinyCircular1DCNN(C_in=12, task="sector8", H1=6, H2=6, Hh=6, sector_pair_indices=SECTOR_PAIRS_CCW16, seed=9)
    xr_cnn = np.random.default_rng(1).normal(size=(2, 16, 12))
    eq_cw = float(np.max(np.abs(net_cw.forward_cache(np.roll(xr_cnn, -2, axis=1))[0] - np.roll(net_cw.forward_cache(xr_cnn)[0], +1, axis=1))))
    eq_ccw = float(np.max(np.abs(net_ccw.forward_cache(np.roll(xr_cnn, +2, axis=1))[0] - np.roll(net_ccw.forward_cache(xr_cnn)[0], +1, axis=1))))
    assert eq_cw < 1e-13 and eq_ccw < 1e-13

    net_bin = TinyCircular1DCNN(C_in=12, task="binary", H1=12, H2=12, Hh=12, seed=42)
    q_bin = net_bin.quantize_int8()
    pb_fp = net_bin.predict_proba(xr_cnn)
    pb_q = net_bin.predict_proba_int8_sim(xr_cnn, q_bin)
    inv_bin = float(np.max(np.abs(net_bin.predict_proba(np.roll(xr_cnn, 5, axis=1)) - pb_fp)))
    assert pb_fp.shape == (2,) and pb_q.shape == (2,) and np.all((pb_q >= 0) & (pb_q <= 1)) and inv_bin < 1e-13

    checks["tinygn_circcnn"] = {
        "status": "PASS",
        "byte_scope": "ESTIMATED_INT8_BYTES",
        "eval_scope": "SIMULATED_INT8_EVAL",
        "timing_scope": "DESKTOP_CPU_TIMING_ONLY",
        "skip5_grid96_k12_bytes": int(info96["total_bytes"]),
        "skip5_circcnn_bytes": int(fp_c12["est_int8_bytes"]),
        "skip5_combined_bytes": int(comb_s5),
        "skip5_combined_macs": int(info96["macs"] + fp_c12["macs_binary"]),
        "hybrid_grid48_k8_bytes": int(info48["total_bytes"]),
        "hybrid_circcnn_bytes": int(fp_c25["est_int8_bytes"]),
        "hybrid_combined_bytes": int(comb_hf),
        "hybrid_combined_macs": int(info48["macs"] + fp_c25["macs_binary"]),
        "circcnn_grad_check_max_rel": float(grad_rel),
        "circcnn_eq45_cw_err": eq_cw,
        "circcnn_eq45_ccw_err": eq_ccw,
        "circcnn_bin_shift_inv_err": inv_bin,
        "gcv_lam_mock": gcv_l,
        "lcurve_lam_mock": lc_l,
        "direct96_bytes": int(info_d96["total_bytes"]),
        "elapsed_s": round(time.perf_counter() - t6, 3),
    }
    log(
        f"  PASS: grad={grad_rel:.2e}, eq45(cw={eq_cw:.1e}, ccw={eq_ccw:.1e}), "
        f"skip5={comb_s5} B (17,580 MACs), hybrid={comb_hf} B (25,196 MACs) [ESTIMATED_INT8_BYTES]"
    )

    # ------------------------------------------------------------------
    # 7. Hygiene & Frozen-Archive Safety Scan
    # ------------------------------------------------------------------
    log("\n[7/7] Hygiene & Frozen-Archive Safety Scan")
    t7 = time.perf_counter()
    scan_files = (
        sorted((REPO_ROOT / "src").glob("*.py"))
        + [REPO_ROOT / "configs" / "dielectric_params.json", REPO_ROOT / "configs" / "baseline_mvp.json"]
        + sorted((AUDIT_DIR / "scripts").glob("*.py"))
        + [SMOKE_OUT / "smoke_summary.json"]
    )
    literal_pats = [
        "/home/",
        "file://",
        ".oleafly",
        "credentials.json",
        "kaggle.json",
        "KAGGLE_API_TOKEN",
        "KAGGLE_KEY",
        "ghp_",
        "AIza",
    ]
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    phone_re = re.compile(r"(?<!\d)(?:\+\d{1,3}[\s-]?)?\(?\d{3}\)?[\s-]\d{3}[\s-]\d{4}(?!\d)")
    hits: List[str] = []
    self_path = Path(__file__).resolve()
    for p in scan_files:
        if p.resolve() == self_path:
            continue
        txt = p.read_text(encoding="utf-8")
        rel = str(p.relative_to(REPO_ROOT).as_posix())
        for pat in literal_pats:
            if pat in txt:
                hits.append(f"{rel}: literal {pat!r}")
        for m in email_re.findall(txt):
            hits.append(f"{rel}: email-like {m!r}")
        for m in phone_re.findall(txt):
            hits.append(f"{rel}: phone-like {m!r}")

    gs = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True)
    frozen_edits = []
    protected_edits = []
    for ln in gs.splitlines():
        if not ln.strip():
            continue
        fpath = ln[3:].strip()
        if any(fpath.startswith(pref) for pref in FROZEN_PREFIXES):
            frozen_edits.append(fpath)
        if fpath in PROTECTED_FILES:
            protected_edits.append(fpath)

    assert not hits, f"Hygiene hits: {hits}"
    assert not frozen_edits, f"Frozen archive edits detected: {frozen_edits}"
    assert not protected_edits, f"Protected file edits detected: {protected_edits}"

    checks["hygiene"] = {
        "status": "PASS",
        "files_scanned": len(scan_files) - 1,
        "hits": hits,
        "frozen_edits": frozen_edits,
        "protected_edits": protected_edits,
        "elapsed_s": round(time.perf_counter() - t7, 3),
    }
    log(
        f"  PASS: {len(scan_files) - 1} files scanned, 0 hygiene hits, "
        f"0 frozen-archive edits, 0 protected-file edits"
    )

    total_s = round(time.perf_counter() - t0_all, 3)
    payload = {
        "suite": "step3b_1_verification",
        "overall_status": "ALL_PASS",
        "total_elapsed_s": total_s,
        "checks": checks,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log(f"\nALL 7 CHECK GROUPS PASSED in {total_s:.2f} s")
    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
