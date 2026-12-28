"""Step 0 preflight, API probe, timing benchmark, signal check & cyclic equivariance verification.

PHYSICAL SCOPE: 2D_4LAYER_CEM_HZ_1M (NOT 3D). Read-only reuse of src/ modules.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.cem_2d import (
    CEMMesh,
    ComplexCEMForward,
    _compute_tri_geometry,
    _electrode_angle_grid,
    _stitch_rings,
    add_complex_inclusion,
    admittivity,
    build_head_mesh,
    extract_voltages,
    head_admittivity,
)
from src.protocols import (
    build_channel_perm_from_pairs,
    build_protocol_pairs,
    build_rel_order_index,
    extract_protocol_voltages_from_basis,
)
from src.tinygn import TinyCircular1DCNN, verify_circcnn_gradients

OUT_DIR = Path(__file__).resolve().parents[1]
DIEL_PATH = ROOT / "configs" / "dielectric_params.json"


def load_diel_10_100() -> dict:
    d = json.loads(DIEL_PATH.read_text(encoding="utf-8"))
    t = d["dual_frequency_slots_for_phase3b"]["tissues"]
    cz = d["dual_frequency_slots_for_phase3b"]["contact_impedance_anchor_yang2017"]
    z1 = complex(cz["areal_z_10kHz_ohm_m2_est"][0], cz["areal_z_10kHz_ohm_m2_est"][1])
    z2 = complex(cz["areal_z_100kHz_ohm_m2_est"][0], cz["areal_z_100kHz_ohm_m2_est"][1])
    return {
        "f1": float(d["dual_frequency_slots_for_phase3b"]["f1_hz"]),
        "f2": float(d["dual_frequency_slots_for_phase3b"]["f2_hz"]),
        "z1": z1,
        "z2": z2,
        "bg1": {
            "scalp": (t["scalp"]["sigma_f1"], t["scalp"]["eps_r_f1"]),
            "skull": (t["compact_skull"]["sigma_f1"], t["compact_skull"]["eps_r_f1"]),
            "csf": (t["csf"]["sigma_f1"], t["csf"]["eps_r_f1"]),
            "brain": (t["white_matter"]["sigma_f1"], t["white_matter"]["eps_r_f1"]),
        },
        "bg2": {
            "scalp": (t["scalp"]["sigma_f2"], t["scalp"]["eps_r_f2"]),
            "skull": (t["compact_skull"]["sigma_f2"], t["compact_skull"]["eps_r_f2"]),
            "csf": (t["csf"]["sigma_f2"], t["csf"]["eps_r_f2"]),
            "brain": (t["white_matter"]["sigma_f2"], t["white_matter"]["eps_r_f2"]),
        },
        "gm1": (t["gray_matter"]["sigma_f1"], t["gray_matter"]["eps_r_f1"]),
        "gm2": (t["gray_matter"]["sigma_f2"], t["gray_matter"]["eps_r_f2"]),
        "hem_clot": (
            (t["hemorrhage"]["clotted_blood_yang2016"]["sigma_f1"], t["hemorrhage"]["clotted_blood_yang2016"]["eps_r_f1"]),
            (t["hemorrhage"]["clotted_blood_yang2016"]["sigma_f2"], t["hemorrhage"]["clotted_blood_yang2016"]["eps_r_f2"]),
        ),
        "hem_fresh": (
            (t["hemorrhage"]["fresh_blood_gabriel"]["sigma_f1"], t["hemorrhage"]["fresh_blood_gabriel"]["eps_r_f1"]),
            (t["hemorrhage"]["fresh_blood_gabriel"]["sigma_f2"], t["hemorrhage"]["fresh_blood_gabriel"]["eps_r_f2"]),
        ),
        "gbm": (
            (t["glioblastoma"]["sigma_f1"], t["glioblastoma"]["eps_r_f1"]),
            (t["glioblastoma"]["sigma_f2"], t["glioblastoma"]["eps_r_f2"]),
        ),
        "edema": (
            (t["vasogenic_edema"]["sigma_f1"], t["vasogenic_edema"]["eps_r_f1"]),
            (t["vasogenic_edema"]["sigma_f2"], t["vasogenic_edema"]["eps_r_f2"]),
        ),
    }


def check_protocol_order_and_equivariance():
    lines = []
    # Check rel_order=False vs rel_order=True mapping for opp_unique_d8 and skip5_d6
    for pname in ("opp_unique_d8", "skip5_d6"):
        p_rel = build_protocol_pairs(pname, n_el=16, rel_order=True)
        p_std = build_protocol_pairs(pname, n_el=16, rel_order=False)
        # Verify they represent identical unordered sets of rows
        s_rel = set(map(tuple, p_rel.tolist()))
        s_std = set(map(tuple, p_std.tolist()))
        assert s_rel == s_std, f"Row mismatch for {pname}"
        # Cyclic +1 electrode shift permutation check in rel-order
        pi_shift, sv_shift = build_channel_perm_from_pairs(p_rel, lambda e: (e + 1) % 16)
        rng = np.random.default_rng(0)
        v = rng.normal(size=len(p_rel)) + 1j * rng.normal(size=len(p_rel))
        v_shifted_exact = sv_shift * v[pi_shift]
        if pname == "skip5_d6":
            v2d = v.reshape(16, 12)
            # e -> e+1 shifts original excitation i to i+1, so new[i+1] == old[i] => roll(-1)? Check!
            # v_shifted_exact[k] = sv[k] * v[pi[k]], where row k is (a,b,c,d) and row pi[k] is (a+1,b+1,c+1,d+1)
            # So v_shifted_exact[i] == old[i+1] == roll(v2d, -1, axis=0)[i]!
            v_roll = np.roll(v2d, shift=-1, axis=0).reshape(-1)
            err = float(np.max(np.abs(v_shifted_exact - v_roll)))
            lines.append(f"EQUIV_{pname}: rel_vs_std=MATCH, shift(+1)_vs_roll(-1)_max_err={err:.3e}")
            assert err < 1e-12
        else:
            # opp_unique_d8: (8, 12) -> expand to (16, 12) matching full dist_exc=8 rel-order:
            # antiparallel (a+8, b+8) negates polarity AND swaps the two 6-ch measurement halves.
            v2d = v.reshape(8, 12)
            v16 = np.concatenate([v2d, -np.roll(v2d, shift=6, axis=1)], axis=0)
            v16_roll = np.roll(v16, shift=-1, axis=0)[:8].reshape(-1)
            err = float(np.max(np.abs(v_shifted_exact - v16_roll)))
            lines.append(f"EQUIV_{pname}: rel_vs_std=MATCH, expand16_shift(+1)_vs_roll(-1)_max_err={err:.3e}")
            assert err < 1e-12
    # Check TinyCircular1DCNN equivariance with CCW sector pairs & shift_sign=+1
    net_bin = TinyCircular1DCNN(C_in=24, task="binary", H1=8, H2=8, Hh=8, k=3, seed=7)
    net_s8 = TinyCircular1DCNN(C_in=24, task="sector8", H1=8, H2=8, Hh=8, k=3, seed=7)
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4, 16, 24))
    X_r1 = np.roll(X, shift=1, axis=1)
    X_r2 = np.roll(X, shift=2, axis=1)
    p_b0 = net_bin.predict_proba(X)
    p_b1 = net_bin.predict_proba(X_r1)
    e_b = float(np.max(np.abs(p_b0 - p_b1)))
    p_s0 = net_s8.predict_proba(X)
    p_s2 = net_s8.predict_proba(X_r2)
    e_s = float(np.max(np.abs(np.roll(p_s0, shift=1, axis=1) - p_s2)))
    lines.append(f"EQUIV_TinyCircCNN_bin_shift1={e_b:.3e}, sector8_shift2={e_s:.3e}")
    assert e_b < 1e-12 and e_s < 1e-12
    # Also check rel_order=True vs False for CEM voltage consistency
    mesh = build_head_mesh(fine=False)
    fwd = ComplexCEMForward(mesh)
    d = load_diel_10_100()
    gam1 = head_admittivity(mesh, d["bg1"], d["f1"])
    _, U1, _ = fwd.solve_basis(gam1, d["z1"])
    for pname in ("opp_unique_d8", "skip5_d6"):
        p_rel = build_protocol_pairs(pname, 16, rel_order=True)
        p_std = build_protocol_pairs(pname, 16, rel_order=False)
        vr = extract_voltages(U1, p_rel)
        vs = extract_voltages(U1, p_std)
        # Reorder vs into rel-order using build_rel_order_index
        ex = p_std.reshape(-1, 12, 4)[:, 0, :2]
        ms = p_std.reshape(-1, 12, 4)[:, :, 2:]
        ord_2d = build_rel_order_index(ex, ms, n_el=16)
        vs_reord = vs[ord_2d.reshape(-1)]
        err = float(np.max(np.abs(vr - vs_reord)))
        lines.append(f"ORDER_CEM_{pname}: vr_vs_vs_reord_max_err={err:.3e}")
        assert err < 1e-14
    return lines


def main():
    (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    lines = ["=== STEP 0 PROBE: stage3d_multi_anatomy_bias_audit ==="]
    lines.append("SCOPE: 2D_4LAYER_CEM_HZ_1M (NOT 3D)")
    lines.append(f"CPU count: {os.cpu_count()}")

    d = load_diel_10_100()
    lines.append(f"Loaded dielectric_params.json: f1={d['f1']} Hz, f2={d['f2']} Hz, z1={d['z1']}, z2={d['z2']}")

    # 1. Protocol & equivariance check
    lines.extend(check_protocol_order_and_equivariance())

    # 2. Existing TinyCircular1DCNN gradient check
    g_err = verify_circcnn_gradients()
    lines.append(f"TinyCircular1DCNN FD grad max_rel_err={g_err:.3e}")
    assert g_err < 1e-5

    # 3. CEM mesh & solver invariants + timing probe
    mesh_c = build_head_mesh(fine=False)
    mesh_f = build_head_mesh(fine=True)
    lines.append(f"Mesh coarse: nodes={mesh_c.n_nodes}, tris={mesh_c.n_tri}")
    lines.append(f"Mesh fine:   nodes={mesh_f.n_nodes}, tris={mesh_f.n_tri}")

    fwd_c = ComplexCEMForward(mesh_c)
    fwd_f = ComplexCEMForward(mesh_f)
    gam1 = head_admittivity(mesh_c, d["bg1"], d["f1"])
    gam2 = head_admittivity(mesh_c, d["bg2"], d["f2"])
    A1 = fwd_c.assemble(gam1, d["z1"])
    sym_err = float(sparse.linalg.norm(A1 - A1.T))
    lines.append(f"Complex CEM symmetry ||A - A^T||_F = {sym_err:.3e}")
    assert sym_err == 0.0

    # Time 10 dual-freq solves on coarse mesh + 2 on fine mesh
    p_opp = build_protocol_pairs("opp_unique_d8", 16, rel_order=True)
    p_s5 = build_protocol_pairs("skip5_d6", 16, rel_order=True)

    t0 = time.perf_counter()
    for _ in range(10):
        phi1, U1, _ = fwd_c.solve_basis(gam1, d["z1"])
        phi2, U2, _ = fwd_c.solve_basis(gam2, d["z2"])
        _ = extract_voltages(U1, p_opp)
        _ = extract_voltages(U2, p_s5)
    dt_c = (time.perf_counter() - t0) / 10.0

    t0 = time.perf_counter()
    for _ in range(3):
        _, U1f, _ = fwd_f.solve_basis(head_admittivity(mesh_f, d["bg1"], d["f1"]), d["z1"])
        _, U2f, _ = fwd_f.solve_basis(head_admittivity(mesh_f, d["bg2"], d["f2"]), d["z2"])
    dt_f = (time.perf_counter() - t0) / 3.0

    lines.append(f"Coarse dual-freq exact solve: {dt_c*1e3:.2f} ms/sample")
    lines.append(f"Fine   dual-freq exact solve: {dt_f*1e3:.2f} ms/sample")

    # Reciprocity check on both protocols
    for pname, pairs in (("opp_unique_d8", p_opp), ("skip5_d6", p_s5)):
        v_fwd = extract_voltages(U1, pairs)
        pairs_sw = pairs[:, [2, 3, 0, 1]]
        v_rev = extract_voltages(U1, pairs_sw)
        rec = float(np.max(np.abs(v_fwd - v_rev)) / np.max(np.abs(v_fwd)))
        lines.append(f"Reciprocity {pname} @ 10 kHz: {rec:.3e}")
        assert rec < 1e-12

    # Signal magnitude probe on H0 coarse mesh (15mm & 10mm & 20mm lesions, r/R_brain = 0.25, 0.55)
    v1_ref_opp = extract_voltages(U1, p_opp)
    v2_ref_opp = extract_voltages(U2, p_opp)
    c_opp = v2_ref_opp / v1_ref_opp
    v1_ref_s5 = extract_voltages(U1, p_s5)
    v2_ref_s5 = extract_voltages(U2, p_s5)
    c_s5 = v2_ref_s5 / v1_ref_s5
    id_brain = 0
    lines.append("--- Signal Probe (H0 2D 4-layer CEM h_z=1.0m, yang_z, fdC_sub %) ---")
    lines.append(f"ADC DR (|v2| max/min): opp8={20*np.log10(np.max(np.abs(v2_ref_opp))/np.min(np.abs(v2_ref_opp))):.2f} dB, "
                 f"skip5={20*np.log10(np.max(np.abs(v2_ref_s5))/np.min(np.abs(v2_ref_s5))):.2f} dB")
    for p_name, (s1e1, s2e2) in [("hem_clot", d["hem_clot"]), ("hem_fresh", d["hem_fresh"]), ("gbm", d["gbm"]), ("edema", d["edema"])]:
        for r_mm in (10.0, 15.0):
            for frac in (0.25, 0.55):
                cx = frac * 0.72 * mesh_c.a
                cy = 0.0
                g1p = add_complex_inclusion(gam1, mesh_c, cx, cy, r_mm * 1e-3, s1e1[0], s1e1[1], d["f1"], id_brain)
                g2p = add_complex_inclusion(gam2, mesh_c, cx, cy, r_mm * 1e-3, s2e2[0], s2e2[1], d["f2"], id_brain)
                _, U1p, _ = fwd_c.solve_basis(g1p, d["z1"])
                _, U2p, _ = fwd_c.solve_basis(g2p, d["z2"])
                ddv_o = extract_voltages(U2p, p_opp) - c_opp * extract_voltages(U1p, p_opp)
                ddv_s = extract_voltages(U2p, p_s5) - c_s5 * extract_voltages(U1p, p_s5)
                ro = float(np.linalg.norm(ddv_o) / np.linalg.norm(v2_ref_opp))
                rs = float(np.linalg.norm(ddv_s) / np.linalg.norm(v2_ref_s5))
                lines.append(f"  {p_name:9s} r={r_mm:4.1f}mm frac={frac:.2f}: opp8={ro*100:.4f}% ({-20*np.log10(ro):.1f} dB) | skip5={rs*100:.4f}% ({-20*np.log10(rs):.1f} dB)")

    # Projected wall time for exact nonlinear 2D CEM generation (parallel over 4-8 workers OR single core)
    n_tr, n_va, n_te_c, n_te_f = 2000, 500, 0, 520  # 2 regimes * (2000+500) + tests
    est_seq_s = (2 * (n_tr + n_va)) * dt_c + n_te_f * dt_f
    lines.append(f"Projected EXACT NL 2D CEM wall time (1 core): 2*(2000+500) coarse + 520 fine = {est_seq_s:.1f} s ({est_seq_s/60:.2f} min)")
    lines.append(f"Projected EXACT NL 2D CEM wall time (4 workers): ~{est_seq_s/3.0:.1f} s (~{est_seq_s/180:.2f} min)")

    # Check exact MW-Born vs nonlinear timing/accuracy on coarse mesh (optional note)
    phi1, U1, _ = fwd_c.solve_basis(gam1, d["z1"])
    J1_o = fwd_c.compute_jacobian(phi1, p_opp)
    lines.append(f"Adjoint Jacobian J1_opp shape={J1_o.shape}")

    text = "\n".join(lines) + "\n"
    (OUT_DIR / "logs" / "step0_plan.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
