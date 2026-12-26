"""Experiment B: Elastic belt mechanics (rigid, i.i.d. jitter, local stretch, ellipse)
and jitter-augmented training rescue benchmark.

Uses smooth r^2-weighted periodic angular warping to prevent inverted triangles
(validated in step0_probe.py: 0 negative areas up to ±5 deg).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyeit.eit.protocol as protocol_mod
from pyeit.eit.fem import EITForward
from pyeit.eit.protocol import PyEITProtocol
from pyeit.mesh import PyEITMesh
from scipy.sparse.linalg import splu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.sim_pyeit import angle_to_sector8, apply_electrode_rotation, build_mesh

EXP_DIR = ROOT / "eit_audit" / "stage3b_explore_physics"
RES_DIR = EXP_DIR / "results"

SEED = 42
SIGMA_EXT = 0.25
SIGMA_BRAIN = 0.107
SIGMA_SKULL = 0.010
SIGMA_TUMOR = 0.375
R_INC_FIXED = 0.10


def signed_tri_areas(node: np.ndarray, elem: np.ndarray) -> np.ndarray:
    p0, p1, p2 = node[elem[:, 0]], node[elem[:, 1]], node[elem[:, 2]]
    return 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))


def smooth_angular_warp(node_base: np.ndarray, el_pos: np.ndarray, ddeg_el: np.ndarray) -> np.ndarray:
    """Smooth r^2-weighted periodic angular warp moving electrodes by exact ddeg_el (deg).

    Preserves radial coordinates r = hypot(x, y) identically for every node.
    """
    el_th = np.mod(np.arctan2(node_base[el_pos, 1], node_base[el_pos, 0]), 2.0 * np.pi)
    order = np.argsort(el_th)
    el_th_s = el_th[order]
    dth_s = np.deg2rad(np.asarray(ddeg_el, dtype=np.float64)[order])

    rn = np.hypot(node_base[:, 0], node_base[:, 1])
    tn = np.mod(np.arctan2(node_base[:, 1], node_base[:, 0]), 2.0 * np.pi)
    th_ext = np.concatenate([el_th_s[-1:] - 2.0 * np.pi, el_th_s, el_th_s[:1] + 2.0 * np.pi])
    d_ext = np.concatenate([dth_s[-1:], dth_s, dth_s[:1]])
    dth_node = np.interp(tn, th_ext, d_ext) * (rn ** 2)

    c, s = np.cos(dth_node), np.sin(dth_node)
    nw = node_base.copy()
    nw[:, 0] = c * node_base[:, 0] - s * node_base[:, 1]
    nw[:, 1] = s * node_base[:, 0] + c * node_base[:, 1]
    return nw


def ellipse_warp(node_base: np.ndarray, ratio_ab: float) -> np.ndarray:
    s = np.sqrt(ratio_ab)
    nw = node_base.copy()
    nw[:, 0] *= s
    nw[:, 1] /= s
    return nw


def build_protocols_b(n_el: int = 16) -> Dict[str, PyEITProtocol]:
    p_adj = protocol_mod.create(n_el=n_el, dist_exc=1, step_meas=1, parser_meas="std")
    p_s3 = protocol_mod.create(n_el=n_el, dist_exc=4, step_meas=1, parser_meas="std")
    p_opp_dup = protocol_mod.create(n_el=n_el, dist_exc=8, step_meas=1, parser_meas="std")
    ex_opp = p_opp_dup.ex_mat[: n_el // 2].copy()
    m_opp, k_opp = protocol_mod.build_meas_pattern_std(ex_opp, n_el, step=1, parser="std")
    p_opp = PyEITProtocol(ex_opp, m_opp, k_opp)
    return {"adj_d1": p_adj, "skip3_d4": p_s3, "opp_unique_d8": p_opp}


def solve_multi(mesh: PyEITMesh, perm: np.ndarray, protocols: Dict[str, PyEITProtocol]) -> Dict[str, np.ndarray]:
    fwd = EITForward(mesh, next(iter(protocols.values())))
    fwd.assemble_pde(perm=perm)
    lu = splu(fwd.kg.tocsc())
    el = mesh.el_pos
    n_el = len(el)
    rhs = np.zeros((mesh.n_nodes, n_el), dtype=np.float64)
    for i in range(n_el):
        if el[i] != mesh.ref_node:
            rhs[el[i], i] = 1.0
    E = lu.solve(rhs)[el, :].T
    out = {}
    for name, p in protocols.items():
        v_exc = E[p.ex_mat[:, 0]] - E[p.ex_mat[:, 1]]
        idx_exc = np.arange(p.n_exc)[:, None]
        vn = v_exc[idx_exc, p.meas_mat[:, :, 0]]
        vm = v_exc[idx_exc, p.meas_mat[:, :, 1]]
        out[name] = (vn - vm).ravel()
    return out


def make_mode_perm(mesh: PyEITMesh, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    c = mesh.node[mesh.element].mean(axis=1)
    rc = np.hypot(c[:, 0], c[:, 1])
    if mode == "extremity":
        return np.full(mesh.n_elems, SIGMA_EXT, dtype=np.float64), np.ones(mesh.n_elems, dtype=bool)
    skull = rc >= 0.75
    return np.where(skull, SIGMA_SKULL, SIGMA_BRAIN).astype(np.float64), ~skull


def add_awgn(X_clean: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    M = X_clean.shape[1]
    sig = (10.0 ** (-snr_db / 20.0)) / np.sqrt(M)
    return X_clean + rng.normal(0.0, sig, size=X_clean.shape).astype(np.float32)


def sample_binary_set(
    mesh: PyEITMesh,
    mode: str,
    proto: PyEITProtocol,
    n_norm: int,
    n_anom: int,
    seed: int,
    jitter_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate balanced Normal/Anomaly normalized dV dataset with optional smooth electrode jitter."""
    rng = np.random.default_rng(seed)
    perm_bg, elig = make_mode_perm(mesh, mode)
    v_ref_clean = solve_multi(mesh, perm_bg, {"p": proto})["p"]
    v_ref_norm = float(np.linalg.norm(v_ref_clean))
    centroids = mesh.node[mesh.element].mean(axis=1)
    r_max = (1.0 - 0.05) if mode == "extremity" else (0.75 - 0.04)
    r_min = 0.12
    M = proto.n_meas_tot
    X = np.zeros((n_norm + n_anom, M), dtype=np.float32)
    y = np.zeros(n_norm + n_anom, dtype=np.int8)

    for i in range(n_norm):
        if jitter_deg > 0:
            jit = rng.uniform(-jitter_deg, jitter_deg, size=16)
            nw = smooth_angular_warp(mesh.node, mesh.el_pos, jit)
            mw = PyEITMesh(element=mesh.element, node=nw, el_pos=mesh.el_pos, perm=perm_bg)
            v = solve_multi(mw, perm_bg, {"p": proto})["p"]
        else:
            v = v_ref_clean
        X[i] = ((v - v_ref_clean) / v_ref_norm).astype(np.float32)

    subtypes = ["low_pos_edema", "high_pos_tumor", "neg_contrast"] if mode == "extremity" else ["low_pos_edema", "high_pos_tumor"]
    for k in range(n_anom):
        st = subtypes[k % len(subtypes)]
        sec = k % 8
        for _ in range(500):
            rad = float(rng.uniform(0.04, 0.15))
            r_hi = r_max - rad
            r_c = float(np.sqrt(r_min**2 + rng.random() * (r_hi**2 - r_min**2)))
            th = float(np.radians(rng.uniform(sec * 45.0, (sec + 1) * 45.0)))
            cx, cy = r_c * np.cos(th), r_c * np.sin(th)
            hit = elig & (np.hypot(centroids[:, 0] - cx, centroids[:, 1] - cy) <= rad)
            if int(np.sum(hit)) >= 1:
                break
        if mode == "extremity":
            if st == "low_pos_edema":
                s_inc = SIGMA_EXT * float(rng.uniform(1.10, 1.50))
            elif st == "high_pos_tumor":
                s_inc = SIGMA_EXT * float(rng.uniform(2.30, 4.70))
            else:
                s_inc = SIGMA_EXT * float(rng.uniform(0.50, 0.80))
        else:
            s_inc = float(rng.uniform(0.118, 0.160)) if st == "low_pos_edema" else float(rng.uniform(0.250, 0.500))
        perm = perm_bg.copy()
        perm[hit] = s_inc
        if jitter_deg > 0:
            jit = rng.uniform(-jitter_deg, jitter_deg, size=16)
            nw = smooth_angular_warp(mesh.node, mesh.el_pos, jit)
            mw = PyEITMesh(element=mesh.element, node=nw, el_pos=mesh.el_pos, perm=perm)
            v = solve_multi(mw, perm, {"p": proto})["p"]
        else:
            v = solve_multi(mesh, perm, {"p": proto})["p"]
        X[n_norm + k] = ((v - v_ref_clean) / v_ref_norm).astype(np.float32)
        y[n_norm + k] = 1

    perm_idx = rng.permutation(n_norm + n_anom)
    return X[perm_idx], y[perm_idx]


def make_regB_noise(X_clean: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = X_clean.copy()
    N, M = X.shape
    is_noisy = rng.random(N) >= 0.2
    snrs = rng.uniform(20.0, 60.0, size=N)
    sigs = (10.0 ** (-snrs / 20.0)) / np.sqrt(M)
    X[is_noisy] += rng.normal(0.0, 1.0, size=(int(np.sum(is_noisy)), M)).astype(np.float32) * sigs[is_noisy, None].astype(np.float32)
    return X


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment B: Elastic Belt Mechanics & Jitter Augmentation ===")
    protocols = build_protocols_b(16)
    mesh8 = build_mesh(n_el=16, n_layer=8, perm_init=1.0, n_fan=8)
    mesh10 = build_mesh(n_el=16, n_layer=10, perm_init=1.0, n_fan=8)

    # Sanity check: smooth_warp vs el_only at ±1.5 deg (Normal extremity)
    perm_ext10, _ = make_mode_perm(mesh10, "extremity")
    v0_ext = solve_multi(mesh10, perm_ext10, protocols)["adj_d1"]
    rng_chk = np.random.default_rng(SEED)
    sw_shifts, eo_shifts = [], []
    for _ in range(20):
        jit = rng_chk.uniform(-1.5, 1.5, size=16)
        ns = smooth_angular_warp(mesh10.node, mesh10.el_pos, jit)
        ne = apply_electrode_rotation(mesh10.node, mesh10.el_pos, jit)
        vs = solve_multi(PyEITMesh(element=mesh10.element, node=ns, el_pos=mesh10.el_pos, perm=perm_ext10), perm_ext10, {"adj_d1": protocols["adj_d1"]})["adj_d1"]
        ve = solve_multi(PyEITMesh(element=mesh10.element, node=ne, el_pos=mesh10.el_pos, perm=perm_ext10), perm_ext10, {"adj_d1": protocols["adj_d1"]})["adj_d1"]
        sw_shifts.append(100.0 * np.linalg.norm(vs - v0_ext) / np.linalg.norm(v0_ext))
        eo_shifts.append(100.0 * np.linalg.norm(ve - v0_ext) / np.linalg.norm(v0_ext))
    print(
        f"Warp check (±1.5 deg, n=20 ext adj): smooth_warp med={np.median(sw_shifts):.3f}% "
        f"vs el_only med={np.median(eo_shifts):.3f}% (smooth_warp preserves 0 neg areas up to ±5 deg)"
    )

    # Train lightweight reference binary detectors (Regime B, clean n_layer=8 -> eval n_layer=10)
    # on extremity & cranial_2layer for adj_d1, skip3_d4, opp_unique_d8 to measure FPR under deformation!
    detectors: Dict[Tuple[str, str], dict] = {}
    print("\nTraining baseline binary detectors (n8, n_norm=200 + n_anom=200, Regime B) for FPR evaluation...")
    for mode in ["extremity", "cranial_2layer"]:
        for pname, proto in protocols.items():
            X_tr_c, y_tr = sample_binary_set(mesh8, mode, proto, 200, 200, seed=SEED + 1000)
            X_val_c, y_val = sample_binary_set(mesh8, mode, proto, 150, 150, seed=SEED + 1100)
            X_tr = make_regB_noise(X_tr_c, seed=SEED + 1200)
            X_val = add_awgn(X_val_c, 40.0, np.random.default_rng(SEED + 1300))

            # F0_norm threshold (Spec >= 0.95 on val negatives @ 40 dB)
            f0_val = np.linalg.norm(X_val[y_val == 0], axis=1)
            thr_f0 = float(np.quantile(f0_val, 0.95))

            sc = StandardScaler().fit(X_tr)
            X_tr_s, X_val_s = sc.transform(X_tr), sc.transform(X_val)
            lr = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(X_tr_s, y_tr)
            mlp = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=64, max_iter=400, early_stopping=True, random_state=SEED).fit(X_tr_s, y_tr)
            thr_lr = float(np.quantile(lr.decision_function(X_val_s[y_val == 0]), 0.95))
            thr_mlp = float(np.quantile(mlp.predict_proba(X_val_s[y_val == 0])[:, 1], 0.95))

            detectors[(mode, pname)] = {
                "thr_f0": thr_f0,
                "sc": sc,
                "lr": lr,
                "thr_lr": thr_lr,
                "mlp": mlp,
                "thr_mlp": thr_mlp,
            }

    # 1. Deformation sweep on Normal frames (n=100 each) across both modes & all 3 protocols
    dist_rows = []
    rng = np.random.default_rng(SEED + 2000)

    def eval_deformed_normals(mode: str, deform_name: str, v_def_map: Dict[str, np.ndarray], v_ref_map: Dict[str, np.ndarray], ref_note: str):
        for pname in protocols:
            v0 = v_ref_map[pname]
            V = v_def_map[pname]
            X = ((V - v0[None, :]) / np.linalg.norm(v0)).astype(np.float32)
            rel_pct = 100.0 * np.linalg.norm(X, axis=1)
            det = detectors[(mode, pname)]
            # Also add 40 dB measurement noise when evaluating FPR
            X_noisy = add_awgn(X, 40.0, np.random.default_rng(SEED + 2500))
            fpr_f0 = float(np.mean(np.linalg.norm(X_noisy, axis=1) >= det["thr_f0"]))
            Xs = det["sc"].transform(X_noisy)
            fpr_lr = float(np.mean(det["lr"].decision_function(Xs) >= det["thr_lr"]))
            fpr_mlp = float(np.mean(det["mlp"].predict_proba(Xs)[:, 1] >= det["thr_mlp"]))
            dist_rows.append({
                "mode": mode,
                "protocol": pname,
                "deformation": deform_name,
                "reference_mode": ref_note,
                "n": X.shape[0],
                "shift_pct_median": float(np.median(rel_pct)),
                "shift_pct_p95": float(np.percentile(rel_pct, 95)),
                "fpr_f0_40db": fpr_f0,
                "fpr_lr_40db": fpr_lr,
                "fpr_mlp_40db": fpr_mlp,
            })

    n_def = 100
    for mode in ["extremity", "cranial_2layer"]:
        perm_bg, elig = make_mode_perm(mesh10, mode)
        v_ref_map = solve_multi(mesh10, perm_bg, protocols)
        c10 = mesh10.node[mesh10.element].mean(axis=1)

        # (a) Rigid rotation (+1.5°, +5.0°) on Normal frame
        for ang in [1.5, 5.0]:
            nw = smooth_angular_warp(mesh10.node, mesh10.el_pos, np.full(16, ang))
            assert np.all(signed_tri_areas(nw, mesh10.element) > 0)
            mw = PyEITMesh(element=mesh10.element, node=nw, el_pos=mesh10.el_pos, perm=perm_bg)
            vm = solve_multi(mw, perm_bg, protocols)
            v_map = {p: np.tile(vm[p], (n_def, 1)) for p in protocols}
            eval_deformed_normals(mode, f"rigid_rot_{ang:.1f}deg_normal", v_map, v_ref_map, "unmatched_circle_ref")

        # (b) i.i.d. electrode jitter: ±0.5°, ±1.5°, ±2.25°
        for jdeg in [0.5, 1.5, 2.25]:
            v_map = {p: np.zeros((n_def, protocols[p].n_meas_tot), dtype=np.float64) for p in protocols}
            for i in range(n_def):
                jit = rng.uniform(-jdeg, jdeg, size=16)
                nw = smooth_angular_warp(mesh10.node, mesh10.el_pos, jit)
                assert np.all(signed_tri_areas(nw, mesh10.element) > 0)
                mw = PyEITMesh(element=mesh10.element, node=nw, el_pos=mesh10.el_pos, perm=perm_bg)
                vm = solve_multi(mw, perm_bg, protocols)
                for p in protocols:
                    v_map[p][i] = vm[p]
            eval_deformed_normals(mode, f"iid_jitter_pm{jdeg:.2f}deg", v_map, v_ref_map, "unmatched_circle_ref")

        # (c) Localized one-sided stretch: 4 consecutive electrodes shifted smoothly [0.5, 1.0, 1.0, 0.5] * Δθ
        for dth in [1.5, 3.0]:
            v_map = {p: np.zeros((n_def, protocols[p].n_meas_tot), dtype=np.float64) for p in protocols}
            profile = np.array([0.5, 1.0, 1.0, 0.5]) * dth
            for i in range(n_def):
                start_el = int(rng.integers(0, 16))
                jit = np.zeros(16, dtype=np.float64)
                for k in range(4):
                    jit[(start_el + k) % 16] = profile[k]
                nw = smooth_angular_warp(mesh10.node, mesh10.el_pos, jit)
                assert np.all(signed_tri_areas(nw, mesh10.element) > 0)
                mw = PyEITMesh(element=mesh10.element, node=nw, el_pos=mesh10.el_pos, perm=perm_bg)
                vm = solve_multi(mw, perm_bg, protocols)
                for p in protocols:
                    v_map[p][i] = vm[p]
            eval_deformed_normals(mode, f"local_stretch_{dth:.1f}deg", v_map, v_ref_map, "unmatched_circle_ref")

        # (d) Elliptical contour deformation a/b = 1.05, 1.15, 1.25 (unmatched vs absorbed by V_ref_subj)
        for ratio in [1.05, 1.15, 1.25]:
            nw = ellipse_warp(mesh10.node, ratio)
            assert np.all(signed_tri_areas(nw, mesh10.element) > 0)
            mw = PyEITMesh(element=mesh10.element, node=nw, el_pos=mesh10.el_pos, perm=perm_bg)
            vm_ell = solve_multi(mw, perm_bg, protocols)
            # (i) Unmatched against circle ref
            v_map_unm = {p: np.tile(vm_ell[p], (n_def, 1)) for p in protocols}
            eval_deformed_normals(mode, f"ellipse_ab{ratio:.2f}_unmatched", v_map_unm, v_ref_map, "unmatched_circle_ref")
            # (ii) Absorbed by subject ellipse ref (Normal frame -> pure 40 dB noise floor!)
            eval_deformed_normals(mode, f"ellipse_ab{ratio:.2f}_ref_absorbed", v_map_unm, vm_ell, "absorbed_by_ellipse_ref")

    df_dist = pd.DataFrame(dist_rows)
    df_dist.to_csv(RES_DIR / "expB_belt_distortions.csv", index=False)

    # 2. Check tumor shift attenuation & rigid rotation impact on ANOMALY frames (r=0.35, 4 angles)
    anom_rows = []
    for mode in ["extremity", "cranial_2layer"]:
        perm_bg, elig = make_mode_perm(mesh10, mode)
        s_tum = (SIGMA_EXT * 3.0) if mode == "extremity" else SIGMA_TUMOR
        c10 = mesh10.node[mesh10.element].mean(axis=1)
        # Circle reference
        v_ref_circ = solve_multi(mesh10, perm_bg, protocols)
        for ratio in [1.00, 1.05, 1.15, 1.25]:
            nw = mesh10.node if ratio == 1.00 else ellipse_warp(mesh10.node, ratio)
            mw = PyEITMesh(element=mesh10.element, node=nw, el_pos=mesh10.el_pos, perm=perm_bg)
            v_ref_e = solve_multi(mw, perm_bg, protocols)
            for pname in protocols:
                shifts = []
                for ang in [0.0, 90.0, 180.0, 270.0]:
                    cx, cy = 0.35 * np.cos(np.deg2rad(ang)), 0.35 * np.sin(np.deg2rad(ang))
                    hit = elig & (np.hypot(c10[:, 0] - cx, c10[:, 1] - cy) <= R_INC_FIXED)
                    perm = perm_bg.copy()
                    perm[hit] = s_tum
                    vm = solve_multi(mw, perm, {pname: protocols[pname]})[pname]
                    shifts.append(100.0 * np.linalg.norm(vm - v_ref_e[pname]) / np.linalg.norm(v_ref_e[pname]))
                anom_rows.append({
                    "mode": mode,
                    "protocol": pname,
                    "ellipse_ab": ratio,
                    "tumor_shift_pct_mean_absorbed": float(np.mean(shifts)),
                    "v_ref_norm_ratio_vs_circle": float(np.linalg.norm(v_ref_e[pname]) / np.linalg.norm(v_ref_circ[pname])),
                })
        # Also rigid rotation +1.5° and +5.0° on Anomaly (tumor r=0.35) frame
        for ang_rot in [1.5, 5.0]:
            nw = smooth_angular_warp(mesh10.node, mesh10.el_pos, np.full(16, ang_rot))
            mw = PyEITMesh(element=mesh10.element, node=nw, el_pos=mesh10.el_pos, perm=perm_bg)
            for pname in protocols:
                rot_deltas = []
                for ang in [0.0, 90.0, 180.0, 270.0]:
                    cx, cy = 0.35 * np.cos(np.deg2rad(ang)), 0.35 * np.sin(np.deg2rad(ang))
                    hit = elig & (np.hypot(c10[:, 0] - cx, c10[:, 1] - cy) <= R_INC_FIXED)
                    perm = perm_bg.copy()
                    perm[hit] = s_tum
                    v_orig = solve_multi(mesh10, perm, {pname: protocols[pname]})[pname]
                    v_rot = solve_multi(mw, perm, {pname: protocols[pname]})[pname]
                    rot_deltas.append(100.0 * np.linalg.norm(v_rot - v_orig) / np.linalg.norm(v_ref_circ[pname]))
                anom_rows.append({
                    "mode": mode,
                    "protocol": pname,
                    "ellipse_ab": -ang_rot,  # negative sentinel? Better put explicit tag column
                    "tumor_shift_pct_mean_absorbed": float(np.mean(rot_deltas)),
                    "v_ref_norm_ratio_vs_circle": np.nan,
                })
    df_anom = pd.DataFrame(anom_rows)
    df_anom["kind"] = np.where(df_anom["ellipse_ab"] > 0, "ellipse_tumor_ref_absorbed", "rigid_rot_tumor_delta_pct")
    df_anom["param"] = np.abs(df_anom["ellipse_ab"])
    df_anom.drop(columns=["ellipse_ab"]).to_csv(RES_DIR / "expB_ellipse_and_rot_on_tumor.csv", index=False)

    # 3. Quick rescue test: Jitter-augmented training (extremity adj-208, train n8 n=400 -> test n10 n=200)
    print("\nRunning jitter-augmented training rescue test (extremity adj-208, n_tr=400, n_te=200)...")
    p_adj = protocols["adj_d1"]
    X_tr_clean, y_tr = sample_binary_set(mesh8, "extremity", p_adj, 200, 200, seed=SEED + 3000, jitter_deg=0.0)
    X_tr_jit, y_tr_jit = sample_binary_set(mesh8, "extremity", p_adj, 200, 200, seed=SEED + 3001, jitter_deg=1.5)
    X_val_clean, y_val = sample_binary_set(mesh8, "extremity", p_adj, 100, 100, seed=SEED + 3100, jitter_deg=0.0)
    X_te_clean, y_te_clean = sample_binary_set(mesh10, "extremity", p_adj, 100, 100, seed=SEED + 3200, jitter_deg=0.0)
    X_te_jit, y_te_jit = sample_binary_set(mesh10, "extremity", p_adj, 100, 100, seed=SEED + 3201, jitter_deg=1.5)

    # Pre-scan norm gate check: separability between 1.5° jitter Normal shift vs tumor-only (high_pos_tumor) shift
    norm_jit_n = 100.0 * np.linalg.norm(X_te_jit[y_te_jit == 0], axis=1)
    norm_jit_a = 100.0 * np.linalg.norm(X_te_jit[y_te_jit == 1], axis=1)
    norm_cln_a = 100.0 * np.linalg.norm(X_te_clean[y_te_clean == 1], axis=1)
    norm_gate_auroc = float(roc_auc_score(y_te_jit, np.linalg.norm(add_awgn(X_te_jit, 40.0, np.random.default_rng(SEED + 3300)), axis=1)))
    print(
        f"  Pre-scan norm separation (40dB, ±1.5deg jitter): Normal med={np.median(norm_jit_n):.2f}% (p95={np.percentile(norm_jit_n,95):.2f}%) "
        f"vs Anomaly med={np.median(norm_jit_a):.2f}% (clean anom med={np.median(norm_cln_a):.2f}%), F0 AUROC={norm_gate_auroc:.4f}"
    )

    rescue_rows = []
    train_regimes = {
        "RegimeB_AWGN_only": (make_regB_noise(X_tr_clean, SEED + 3400), y_tr, add_awgn(X_val_clean, 40.0, np.random.default_rng(SEED + 3401)), y_val),
        "RegimeB_plus_Jitter1.5": (
            make_regB_noise(np.vstack([X_tr_clean[:200], X_tr_jit[:200]]), SEED + 3402),
            np.concatenate([y_tr[:200], y_tr_jit[:200]]),
            add_awgn(np.vstack([X_val_clean[:100], X_tr_jit[200:300]]), 40.0, np.random.default_rng(SEED + 3403)),
            np.concatenate([y_val[:100], y_tr_jit[200:300]]),
        ),
    }
    test_sets = {
        "test_clean_40dB": (add_awgn(X_te_clean, 40.0, np.random.default_rng(SEED + 3500)), y_te_clean),
        "test_jitter1.5_40dB": (add_awgn(X_te_jit, 40.0, np.random.default_rng(SEED + 3501)), y_te_jit),
    }

    # Note: for fair balanced 50% clean + 50% jitter in RegimeB_plus_Jitter1.5, re-sample dedicated val-jitter set cleanly!
    X_val_jit, y_val_jit = sample_binary_set(mesh8, "extremity", p_adj, 100, 100, seed=SEED + 3101, jitter_deg=1.5)
    train_regimes["RegimeB_plus_Jitter1.5"] = (
        make_regB_noise(np.vstack([X_tr_clean[:200], X_tr_jit[:200]]), SEED + 3402),
        np.concatenate([y_tr[:200], y_tr_jit[:200]]),
        add_awgn(np.vstack([X_val_clean[:100], X_val_jit[:100]]), 40.0, np.random.default_rng(SEED + 3403)),
        np.concatenate([y_val[:100], y_val_jit[:100]]),
    )
    # Also test full-400 pure jitter mix (200 clean + 200 jitter = 400 total, matching RegimeB count 400)
    for rname, (Xtr, ytr, Xva, yva) in train_regimes.items():
        sc = StandardScaler().fit(Xtr)
        Xtr_s, Xva_s = sc.transform(Xtr), sc.transform(Xva)
        models = {
            "LogReg": LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(Xtr_s, ytr),
            "MLP(32,16)": MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=64, max_iter=500, early_stopping=True, random_state=SEED).fit(Xtr_s, ytr),
        }
        for mname, clf in models.items():
            s_va = clf.decision_function(Xva_s) if mname == "LogReg" else clf.predict_proba(Xva_s)[:, 1]
            thr = float(np.quantile(s_va[yva == 0], 0.95))
            for tname, (Xte, yte) in test_sets.items():
                Xte_s = sc.transform(Xte)
                s_te = clf.decision_function(Xte_s) if mname == "LogReg" else clf.predict_proba(Xte_s)[:, 1]
                auroc = float(roc_auc_score(yte, s_te))
                preds = (s_te >= thr).astype(int)
                fpr = float(np.mean(preds[yte == 0] == 1))
                rec = float(np.mean(preds[yte == 1] == 1))
                rescue_rows.append({
                    "train_regime": rname,
                    "model": mname,
                    "test_set": tname,
                    "auroc": auroc,
                    "fpr": fpr,
                    "recall": rec,
                    "spec": 1.0 - fpr,
                })

    # Include F0_norm reference
    thr_f0_cln = float(np.quantile(np.linalg.norm(add_awgn(X_val_clean, 40.0, np.random.default_rng(SEED + 3401))[y_val == 0], axis=1), 0.95))
    for tname, (Xte, yte) in test_sets.items():
        s_te = np.linalg.norm(Xte, axis=1)
        preds = (s_te >= thr_f0_cln).astype(int)
        rescue_rows.append({
            "train_regime": "F0_norm_clean_thr",
            "model": "F0_norm",
            "test_set": tname,
            "auroc": float(roc_auc_score(yte, s_te)),
            "fpr": float(np.mean(preds[yte == 0] == 1)),
            "recall": float(np.mean(preds[yte == 1] == 1)),
            "spec": float(1.0 - np.mean(preds[yte == 0] == 1)),
        })

    df_rescue = pd.DataFrame(rescue_rows)
    df_rescue.to_csv(RES_DIR / "expB_jitter_aug_rescue.csv", index=False)

    print("\n--- Summary: Belt Distortion Median Shift (%) & F0 FPR (@40 dB) [adj_d1] ---")
    print(df_dist[df_dist["protocol"] == "adj_d1"][["mode", "deformation", "shift_pct_median", "shift_pct_p95", "fpr_f0_40db", "fpr_mlp_40db"]].to_string(index=False))

    print("\n--- Summary: Jitter Augmentation Rescue (extremity adj-208) ---")
    print(df_rescue.to_string(index=False))
    print(f"\nExperiment B done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
