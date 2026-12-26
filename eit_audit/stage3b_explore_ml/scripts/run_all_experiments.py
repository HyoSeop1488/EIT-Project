"""Stage 3B-Explore-ML: Master runner for Experiments 1, 2, and 3 (CPU, read-only over repo core).

Saves compact CSVs, JSON summary, and logs into eit_audit/stage3b_explore_ml/.
Does NOT save any large .npz dumps.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from pyeit.eit.fem import EITForward
from scipy.sparse.linalg import splu
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common_ml import (
    LOG_DIR,
    R_BRAIN,
    RES_DIR,
    SEED,
    SIGMA_BRAIN_NOM,
    SIGMA_EXT,
    SIGMA_SKULL_NOM,
    add_awgn,
    add_regime_b_noise,
    build_protocols,
    build_symmetry_group,
    compute_loc_metrics,
    extract_f2_adapted,
    extract_proto_svd_cheap,
    generate_multi_proto_split,
    solve_multi_protocol,
    transform_xy_by_op,
)
from numpy_circcnn import TinyCircular1DCNN, verify_gradients


def build_rel_order(proto) -> np.ndarray:
    """Reorder pyEIT `std` flat vector into excitation-relative (16, C) order."""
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


def compute_exact_adjoint_jacobian(
    fwd_adj: EITForward,
    perm_nom: np.ndarray,
    protocols: Dict[str, tuple],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute exact normalized Jacobian J = d(V / ||v_ref||_2)/d(sigma_e) via adjoint method."""
    mesh = fwd_adj.mesh
    nodes = mesh.node
    elems = mesh.element
    el = mesh.el_pos
    n_el = len(el)
    n_elems = elems.shape[0]

    # Precompute constant linear-triangle gradients and areas
    x0, y0 = nodes[elems[:, 0], 0], nodes[elems[:, 0], 1]
    x1, y1 = nodes[elems[:, 1], 0], nodes[elems[:, 1], 1]
    x2, y2 = nodes[elems[:, 2], 0], nodes[elems[:, 2], 1]
    det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    area = 0.5 * np.abs(det)
    # shape function grads: (3, n_elems)
    bx = np.stack([y1 - y2, y2 - y0, y0 - y1], axis=0) / det[None, :]
    by = np.stack([x2 - x1, x0 - x2, x1 - x0], axis=0) / det[None, :]

    fwd_adj.assemble_pde(perm=perm_nom)
    lu = splu(fwd_adj.kg.tocsc())
    rhs = np.zeros((mesh.n_nodes, n_el), dtype=np.float64)
    for i in range(n_el):
        if el[i] != mesh.ref_node:
            rhs[el[i], i] = 1.0
    phi = lu.solve(rhs)  # (n_nodes, n_el)
    E = phi[el, :].T

    # Nodal gradients for each basis electrode potential: gx, gy shape (n_el, n_elems)
    gx = np.einsum("kn,ek->en", bx, phi[elems].transpose(0, 2, 1)) if False else np.empty((n_el, n_elems))
    gy = np.empty((n_el, n_elems))
    for i in range(n_el):
        ui = phi[elems, i]  # (n_elems, 3)
        gx[i] = np.sum(ui * bx.T, axis=1)
        gy[i] = np.sum(ui * by.T, axis=1)

    J_out: Dict[str, np.ndarray] = {}
    vref_out: Dict[str, np.ndarray] = {}
    for name, plist in protocols.items():
        j_parts = []
        v_parts = []
        for p in plist:
            ex = p.ex_mat
            meas = p.meas_mat
            n_exc, n_meas, _ = meas.shape
            rows_j = np.empty((n_exc * n_meas, n_elems), dtype=np.float64)
            rows_v = np.empty(n_exc * n_meas, dtype=np.float64)
            k = 0
            for i in range(n_exc):
                a, b = int(ex[i, 0]), int(ex[i, 1])
                gxe = gx[a] - gx[b]
                gye = gy[a] - gy[b]
                for j in range(n_meas):
                    n, m = int(meas[i, j, 0]), int(meas[i, j, 1])
                    gxm = gx[n] - gx[m]
                    gym = gy[n] - gy[m]
                    rows_j[k] = -area * (gxe * gxm + gye * gym)
                    rows_v[k] = (E[a, n] - E[b, n]) - (E[a, m] - E[b, m])
                    k += 1
            j_parts.append(rows_j)
            v_parts.append(rows_v)
        v_nom = np.concatenate(v_parts)
        J_full = np.vstack(j_parts) / np.linalg.norm(v_nom)
        J_out[name] = J_full
        vref_out[name] = v_nom
    return J_out, vref_out


def verify_jacobian_fd(fwd_adj, perm_nom, protocols, J_dict, vref_dict) -> float:
    """Verify exact adjoint Jacobian against central finite differences on 3 elements."""
    rng = np.random.default_rng(99)
    elems_test = rng.choice(len(perm_nom), size=3, replace=False)
    eps = 1e-6
    max_rel = 0.0
    for e in elems_test:
        pp = perm_nom.copy(); pp[e] += eps
        pm = perm_nom.copy(); pm[e] -= eps
        vp = solve_multi_protocol(fwd_adj, pp, protocols)
        vm = solve_multi_protocol(fwd_adj, pm, protocols)
        for name in protocols:
            num = (vp[name] - vm[name]) / (2.0 * eps * np.linalg.norm(vref_dict[name]))
            ana = J_dict[name][:, e]
            rel = float(np.linalg.norm(ana - num) / max(np.linalg.norm(num), 1e-12))
            max_rel = max(max_rel, rel)
    assert max_rel < 1e-6, f"Adjoint Jacobian FD check failed: {max_rel:.3e}"
    return max_rel


def gn_centroid_predict(
    X: np.ndarray,
    R: np.ndarray,
    centroids: np.ndarray,
    elig_mask: np.ndarray,
    mode: str,
    thr_frac: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray]:
    """One-step linearized Tikhonov back-projection -> thresholded |dsigma| centroid."""
    ds = (X @ R.T)  # (N, n_elems)
    c_e = centroids[elig_mask]
    ds_e = ds[:, elig_mask]
    if mode == "cranial":
        # Check both positive-only? Use abs for fair polarity handling or clip>0!
        # Let caller pass mode='cranial_pos' or 'abs'
        score = np.abs(ds_e)
    else:
        score = np.abs(ds_e)
    mx = np.max(score, axis=1, keepdims=True)
    mx = np.where(mx > 1e-15, mx, 1.0)
    w = np.where(score >= thr_frac * mx, score, 0.0)
    wsum = np.sum(w, axis=1)
    safe = wsum > 1e-15
    xp = np.zeros(X.shape[0], dtype=np.float64)
    yp = np.zeros(X.shape[0], dtype=np.float64)
    xp[safe] = (w[safe] @ c_e[:, 0]) / wsum[safe]
    yp[safe] = (w[safe] @ c_e[:, 1]) / wsum[safe]
    return xp, yp


def norm_dv(V: np.ndarray, V_ref: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(V_ref, axis=1, keepdims=True)
    return (V - V_ref) / np.where(norms > 1e-15, norms, 1.0)


def unit_dv(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n > 1e-15, n, 1.0)


def eval_dir_angles(pred_cs: np.ndarray, x_true: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    th_p = np.degrees(np.arctan2(pred_cs[:, 1], pred_cs[:, 0]))
    th_t = np.degrees(np.arctan2(y_true, x_true))
    ang_err = np.abs((th_p - th_t + 180.0) % 360.0 - 180.0)
    s_p = (np.floor(np.mod(th_p, 360.0) / 45.0).astype(int)) % 8
    s_t = (np.floor(np.mod(th_t, 360.0) / 45.0).astype(int)) % 8
    return {
        "ang_med": float(np.median(ang_err)),
        "ang_p90": float(np.quantile(ang_err, 0.90)),
        "s8_acc": float(np.mean(s_p == s_t)),
    }


def main() -> None:
    t_start = time.perf_counter()
    log_lines: List[str] = []

    def log(s: str) -> None:
        print(s, flush=True)
        log_lines.append(s)

    log("=== STAGE 3B-EXPLORE-ML START ===")
    grad_rel = verify_gradients()
    log(f"TinyCircular1DCNN finite-diff gradient check PASSED: max_rel_err = {grad_rel:.3e}")

    protocols = build_protocols(16)
    rel_orders = {
        "adj_d1": build_rel_order(protocols["adj_d1"][0]),
        "skip3_d4": build_rel_order(protocols["skip3_d4"][0]),
    }

    # --- DATASET GENERATION (single-LU shared across adj_d1, skip3_d4, hybrid_full) ---
    t_gen = time.perf_counter()
    data: Dict[str, Dict[str, dict]] = {}
    for mode, sd in [("extremity", 42), ("cranial", 142)]:
        data[mode] = {
            "train": generate_multi_proto_split(mode, 8, 400, 800, 0, sd + 1, protocols),
            "val": generate_multi_proto_split(mode, 8, 120, 240, 0, sd + 2, protocols),
            "test": generate_multi_proto_split(mode, 10, 200, 400, 0, sd + 3, protocols),
            "multi": generate_multi_proto_split(mode, 10, 0, 0, 160, sd + 4, protocols),
        }
    dt_gen = time.perf_counter() - t_gen
    log(f"Generated 4,640 multi-protocol samples (2 modes x 4 splits) in {dt_gen:.2f} s")

    # Precompute noisy views deterministically (SEED=42)
    rng_n = np.random.default_rng(SEED)
    X_views: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for mode in ("extremity", "cranial"):
        X_views[mode] = {}
        # Share the exact same standardized Gaussian noise draw per (split, snr) across protocols?
        # Each protocol has its own ||V_ref||_2 and channel count M, so draw fresh AWGN per protocol
        # matching Stage 2A/2B convention.
        for sp in ("train", "val", "test", "multi"):
            X_views[mode][sp] = {}
            d = data[mode][sp]
            for pn in ("adj_d1", "skip3_d4", "hybrid_full"):
                V = d["V"][pn].astype(np.float64)
                Vr = d["V_ref"][pn].astype(np.float64)
                if sp == "train":
                    Vn_rb = add_regime_b_noise(V, Vr, rng_n, clean_frac=0.20)
                    X_views[mode][sp][f"{pn}_rb"] = norm_dv(Vn_rb, Vr)
                elif sp == "val":
                    X_views[mode][sp][f"{pn}_40"] = norm_dv(add_awgn(V, Vr, 40.0, rng_n), Vr)
                    X_views[mode][sp][f"{pn}_30"] = norm_dv(add_awgn(V, Vr, 30.0, rng_n), Vr)
                else:
                    X_views[mode][sp][f"{pn}_40"] = norm_dv(add_awgn(V, Vr, 40.0, rng_n), Vr)
                    X_views[mode][sp][f"{pn}_30"] = norm_dv(add_awgn(V, Vr, 30.0, rng_n), Vr)

    # Precompute exact symmetry groups on mesh8 & mesh10 for adj_d1 and skip3_d4
    mesh8 = data["extremity"]["train"]["mesh"]
    mesh10 = data["extremity"]["test"]["mesh"]
    sym8 = {pn: build_symmetry_group(mesh8, protocols[pn]) for pn in ("adj_d1", "skip3_d4")}
    sym10 = {pn: build_symmetry_group(mesh10, protocols[pn]) for pn in ("adj_d1", "skip3_d4")}

    # Sector pairs aligned with CCW sectors s=0..7 when electrodes step CW (-22.5 deg/step)
    # s=0: [0,45) contains e0(0 deg), e15(22.5 deg); s=1: [45,90) contains e14, e13; ...
    sector_pairs = np.array([[(16 - 2 * s) % 16, (15 - 2 * s) % 16] for s in range(8)], dtype=np.int32)
    # Quick exact 45-deg shift equivariance check on TinyCircular1DCNN
    test_net = TinyCircular1DCNN(C_in=12, task="sector8", H1=6, H2=6, Hh=6, sector_pair_indices=sector_pairs, seed=9)
    xr = np.random.default_rng(1).normal(size=(1, 16, 12))
    lg0, _ = test_net.forward_cache(xr)
    lg1, _ = test_net.forward_cache(np.roll(xr, shift=-2, axis=1))
    eq_err = float(np.max(np.abs(lg1 - np.roll(lg0, shift=+1, axis=1))))
    log(f"TinyCircular1DCNN exact 45-deg shift equivariance check: max_err = {eq_err:.3e}")
    assert eq_err < 1e-13

    # =========================================================================
    # EXPERIMENT 1: DECOMPOSING THE PE/R ≈ 0.26–0.29 RADIAL BOTTLENECK
    # =========================================================================
    t_e1 = time.perf_counter()
    log("\n=== EXPERIMENT 1: RADIAL ERROR BOTTLENECK (PE/R) ===")
    exp1_rows = []
    exp1_dir_rows = []
    exp1_scatter_cache = {}  # save predictions for cranial skip3_d4 40dB plot

    for mode in ("extremity", "cranial"):
        d_tr, d_va, d_te = data[mode]["train"], data[mode]["val"], data[mode]["test"]
        m_tr = d_tr["y"] == 1
        m_va = d_va["y"] == 1
        m_te = d_te["y"] == 1
        R_norm = 0.75 if mode == "cranial" else 1.0

        xy_tr = np.column_stack([d_tr["cx"][m_tr], d_tr["cy"][m_tr]])
        xy_va = np.column_stack([d_va["cx"][m_va], d_va["cy"][m_va]])
        xy_te = np.column_stack([d_te["cx"][m_te], d_te["cy"][m_te]])
        r_tr = np.hypot(xy_tr[:, 0], xy_tr[:, 1])
        cs_tr = xy_tr / np.maximum(r_tr[:, None], 1e-12)

        # Precompute exact adjoint Jacobian on n_layer=8 nominal mesh for this mode
        fwd8 = EITForward(d_tr["mesh"], protocols["adj_d1"][0])
        c8 = d_tr["centroids"]
        if mode == "extremity":
            perm_nom = np.full(d_tr["mesh"].n_elems, SIGMA_EXT, dtype=np.float64)
            elig8 = np.ones(d_tr["mesh"].n_elems, dtype=bool)
        else:
            perm_nom = np.where(d_tr["skull_mask"], SIGMA_SKULL_NOM, SIGMA_BRAIN_NOM).astype(np.float64)
            elig8 = ~d_tr["skull_mask"]
        J_dict, vref_dict = compute_exact_adjoint_jacobian(fwd8, perm_nom, protocols)
        if mode == "cranial":
            jac_err = verify_jacobian_fd(fwd8, perm_nom, protocols, J_dict, vref_dict)
            log(f"  Adjoint Jacobian FD check (cranial n8): max_rel_err = {jac_err:.3e}")

        # Area weights / restrict J to eligible elements for reconstruction inside ROI
        J_elig_base = {pn: J_dict[pn][:, elig8] for pn in protocols}

        for pn in ("adj_d1", "skip3_d4", "hybrid_full"):
            Xtr_full = X_views[mode]["train"][f"{pn}_rb"][m_tr]
            Xva40 = X_views[mode]["val"][f"{pn}_40"][m_va]
            Xva30 = X_views[mode]["val"][f"{pn}_30"][m_va]
            Xte40 = X_views[mode]["test"][f"{pn}_40"][m_te]
            Xte30 = X_views[mode]["test"][f"{pn}_30"][m_te]

            # Helper to tune Ridge alpha on val 40dB PE/R
            def fit_best_ridge(Ftr, Fva, Fte_dict, name):
                best_a, best_pe = 1.0, 1e9
                best_m = None
                sc = StandardScaler().fit(Ftr)
                Ztr, Zva = sc.transform(Ftr), sc.transform(Fva)
                for a in (0.1, 1.0, 10.0, 100.0, 1000.0):
                    reg = Ridge(alpha=a).fit(Ztr, xy_tr)
                    pr = reg.predict(Zva)
                    pe = float(np.median(np.hypot(pr[:, 0] - xy_va[:, 0], pr[:, 1] - xy_va[:, 1]) / R_norm))
                    if pe < best_pe:
                        best_pe, best_a, best_m = pe, a, reg
                for snr, Fte in Fte_dict.items():
                    pr = best_m.predict(sc.transform(Fte))
                    met = compute_loc_metrics(pr[:, 0], pr[:, 1], xy_te[:, 0], xy_te[:, 1], R_norm)
                    exp1_rows.append({"mode": mode, "protocol": pn, "snr_db": snr, "method": name, "param": f"a={best_a}", "ms_per_frame": float("nan"), **met})
                    if mode == "cranial" and pn == "skip3_d4" and snr == 40:
                        exp1_scatter_cache[name] = (xy_te.copy(), pr.copy())

            # 1. Ridge(ΔV_norm)
            fit_best_ridge(Xtr_full, Xva40, {40: Xte40, 30: Xte30}, "Ridge_xy")

            # 1b. Ridge_dir(cos theta, sin theta)
            sc_d = StandardScaler().fit(Xtr_full)
            best_ad, best_ang, best_md = 1.0, 999.0, None
            for a in (1.0, 10.0, 100.0, 1000.0):
                rg = Ridge(alpha=a).fit(sc_d.transform(Xtr_full), cs_tr)
                dm = eval_dir_angles(rg.predict(sc_d.transform(Xva40)), xy_va[:, 0], xy_va[:, 1])
                if dm["ang_med"] < best_ang:
                    best_ang, best_ad, best_md = dm["ang_med"], a, rg
            for snr, Fte in [(40, Xte40), (30, Xte30)]:
                dm = eval_dir_angles(best_md.predict(sc_d.transform(Fte)), xy_te[:, 0], xy_te[:, 1])
                exp1_dir_rows.append({"mode": mode, "protocol": pn, "snr_db": snr, "method": "Ridge_dir_cs", "param": f"a={best_ad}", **dm})

            # 2. Ridge(unit ΔV = ΔV / ||ΔV||)
            fit_best_ridge(unit_dv(Xtr_full), unit_dv(Xva40), {40: unit_dv(Xte40), 30: unit_dv(Xte30)}, "Ridge_unit_dV")

            # 3. MLP(64,32) on ΔV_norm (direct xy + separate direction head)
            sc_m = StandardScaler().fit(Xtr_full)
            Ztr_m = sc_m.transform(Xtr_full)
            mlp_xy = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=64, max_iter=500, early_stopping=True, n_iter_no_change=20, random_state=SEED).fit(Ztr_m, xy_tr)
            for snr, Fte in [(40, Xte40), (30, Xte30)]:
                pr = mlp_xy.predict(sc_m.transform(Fte))
                met = compute_loc_metrics(pr[:, 0], pr[:, 1], xy_te[:, 0], xy_te[:, 1], R_norm)
                exp1_rows.append({"mode": mode, "protocol": pn, "snr_db": snr, "method": "MLP64_32_xy", "param": "a=1e-3", "ms_per_frame": float("nan"), **met})
                if mode == "cranial" and pn == "skip3_d4" and snr == 40:
                    exp1_scatter_cache["MLP64_32_xy"] = (xy_te.copy(), pr.copy())

            mlp_dir = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=64, max_iter=500, early_stopping=True, n_iter_no_change=20, random_state=SEED).fit(Ztr_m, cs_tr)
            for snr, Fte in [(40, Xte40), (30, Xte30)]:
                dm = eval_dir_angles(mlp_dir.predict(sc_m.transform(Fte)), xy_te[:, 0], xy_te[:, 1])
                exp1_dir_rows.append({"mode": mode, "protocol": pn, "snr_db": snr, "method": "MLP64_32_dir_cs", "param": "a=1e-3", **dm})

            # 4. RBF-Nystroem Ridge (n_components=300)
            best_n, best_pe_n, best_cfg_n = None, 1e9, ""
            for gam in (1.0 / (4.0 * Xtr_full.shape[1]), 1.0 / Xtr_full.shape[1], 3.0 / Xtr_full.shape[1]):
                nys = Nystroem(kernel="rbf", gamma=gam, n_components=300, random_state=SEED).fit(Ztr_m)
                Phi_tr = nys.transform(Ztr_m)
                Phi_va = nys.transform(sc_m.transform(Xva40))
                for a in (0.1, 1.0, 10.0, 100.0):
                    rg = Ridge(alpha=a).fit(Phi_tr, xy_tr)
                    pr = rg.predict(Phi_va)
                    pe = float(np.median(np.hypot(pr[:, 0] - xy_va[:, 0], pr[:, 1] - xy_va[:, 1]) / R_norm))
                    if pe < best_pe_n:
                        best_pe_n = pe
                        best_n = (nys, rg)
                        best_cfg_n = f"g={gam:.4f},a={a}"
            for snr, Fte in [(40, Xte40), (30, Xte30)]:
                pr = best_n[1].predict(best_n[0].transform(sc_m.transform(Fte)))
                met = compute_loc_metrics(pr[:, 0], pr[:, 1], xy_te[:, 0], xy_te[:, 1], R_norm)
                exp1_rows.append({"mode": mode, "protocol": pn, "snr_db": snr, "method": "RBF_Nystroem300", "param": best_cfg_n, "ms_per_frame": float("nan"), **met})

            # 5. Signed + Unsigned concat: [dV, |dV|] and [dV, dV^2]
            Ftr_abs = np.hstack([Xtr_full, np.abs(Xtr_full)])
            Fva_abs = np.hstack([Xva40, np.abs(Xva40)])
            fit_best_ridge(Ftr_abs, Fva_abs, {40: np.hstack([Xte40, np.abs(Xte40)]), 30: np.hstack([Xte30, np.abs(Xte30)])}, "Ridge_signed_abs")

            sc_a = StandardScaler().fit(Ftr_abs)
            mlp_abs = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=64, max_iter=500, early_stopping=True, n_iter_no_change=20, random_state=SEED).fit(sc_a.transform(Ftr_abs), xy_tr)
            for snr, Fte in [(40, np.hstack([Xte40, np.abs(Xte40)])), (30, np.hstack([Xte30, np.abs(Xte30)]))]:
                pr = mlp_abs.predict(sc_a.transform(Fte))
                met = compute_loc_metrics(pr[:, 0], pr[:, 1], xy_te[:, 0], xy_te[:, 1], R_norm)
                exp1_rows.append({"mode": mode, "protocol": pn, "snr_db": snr, "method": "MLP_signed_abs", "param": "a=1e-3", "ms_per_frame": float("nan"), **met})

            Ftr_sq = np.hstack([Xtr_full, Xtr_full**2])
            Fva_sq = np.hstack([Xva40, Xva40**2])
            fit_best_ridge(Ftr_sq, Fva_sq, {40: np.hstack([Xte40, Xte40**2]), 30: np.hstack([Xte30, Xte30**2])}, "Ridge_signed_sq")

            # 6. One-step linearized Tikhonov / Gauss-Newton back-projection centroid (R_tikh @ x)
            # Tune lambda and threshold fraction on val 40dB (and report separate val-tuned 30dB!)
            J_e = J_elig_base[pn]  # (M, n_elig)
            c_e = c8[elig8]
            M_ch = J_e.shape[0]
            JJt = J_e @ J_e.T  # fast dual form: R = J^T (J J^T + lam * I)^-1!
            s_max = float(np.linalg.svd(J_e, compute_uv=False)[0]) ** 2

            for snr_eval, Xva_ev, Xte_ev in [(40, Xva40, Xte40), (30, Xva30, Xte30)]:
                best_pe_g, best_lam, best_tau, best_R = 1e9, 0.0, 0.65, None
                for rel_lam in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1):
                    lam = rel_lam * s_max
                    R_mat = J_e.T @ np.linalg.inv(JJt + lam * np.eye(M_ch))  # (n_elig, M)
                    ds_va = Xva_ev @ R_mat.T
                    score_va = np.abs(ds_va)
                    mx_va = np.maximum(score_va.max(axis=1, keepdims=True), 1e-15)
                    for tau in (0.50, 0.70, 0.85, 0.95):
                        w = np.where(score_va >= tau * mx_va, score_va, 0.0)
                        ws = np.maximum(w.sum(axis=1), 1e-15)
                        xp = (w @ c_e[:, 0]) / ws
                        yp = (w @ c_e[:, 1]) / ws
                        pe = float(np.median(np.hypot(xp - xy_va[:, 0], yp - xy_va[:, 1]) / R_norm))
                        if pe < best_pe_g:
                            best_pe_g = pe
                            best_lam = rel_lam
                            best_tau = tau
                            best_R = R_mat
                # Time single-frame inference on CPU (over 400 test frames)
                t0_gn = time.perf_counter()
                ds_te = Xte_ev @ best_R.T
                sc_te = np.abs(ds_te)
                mx_te = np.maximum(sc_te.max(axis=1, keepdims=True), 1e-15)
                w_te = np.where(sc_te >= best_tau * mx_te, sc_te, 0.0)
                ws_te = np.maximum(w_te.sum(axis=1), 1e-15)
                xp_te = (w_te @ c_e[:, 0]) / ws_te
                yp_te = (w_te @ c_e[:, 1]) / ws_te
                ms_gn = (time.perf_counter() - t0_gn) * 1000.0 / Xte_ev.shape[0]
                met = compute_loc_metrics(xp_te, yp_te, xy_te[:, 0], xy_te[:, 1], R_norm)
                exp1_rows.append({"mode": mode, "protocol": pn, "snr_db": snr_eval, "method": "GN_Tikhonov_abs", "param": f"rlam={best_lam},tau={best_tau}", "ms_per_frame": ms_gn, **met})
                if mode == "cranial" and pn == "skip3_d4" and snr_eval == 40:
                    exp1_scatter_cache["GN_Tikhonov_abs"] = (xy_te.copy(), np.column_stack([xp_te, yp_te]))

    df_exp1 = pd.DataFrame(exp1_rows)
    df_exp1_dir = pd.DataFrame(exp1_dir_rows)
    df_exp1.to_csv(RES_DIR / "exp1_radial_bottleneck.csv", index=False)
    df_exp1_dir.to_csv(RES_DIR / "exp1_direction_only.csv", index=False)
    # Save compact scatter json for plotting (400 pts x 4 methods = tiny!)
    scatter_json = {k: {"xy_true": v[0].round(4).tolist(), "xy_pred": v[1].round(4).tolist()} for k, v in exp1_scatter_cache.items()}
    (RES_DIR / "exp1_cranial_skip3_40db_scatter.json").write_text(json.dumps(scatter_json))
    log(f"Experiment 1 finished in {time.perf_counter() - t_e1:.1f} s")

    # =========================================================================
    # EXPERIMENT 2: HONEST F2_HANKEL_SVD & CAUCHY-POLE ABLATION
    # =========================================================================
    t_e2 = time.perf_counter()
    log("\n=== EXPERIMENT 2: F2_HANKEL_SVD & CAUCHY-POLE ABLATION ===")
    exp2_rows = []
    exp2_lat_rows = []

    def build_feat(X: np.ndarray, pn: str, fname: str) -> np.ndarray:
        if fname == "F1_signed":
            return X.copy()
        if fname == "F_abs":
            return np.abs(X)
        if fname == "F_sq":
            return X**2
        if fname == "F_proto_svd":
            return extract_proto_svd_cheap(X, pn)
        if fname == "F2_hankel_svd":
            return extract_f2_adapted(X, pn)
        if fname == "F2_poles_only":
            return extract_f2_adapted(X, pn)[:, 15:21]
        if fname == "F2_sv_only":
            f = extract_f2_adapted(X, pn)
            return np.hstack([f[:, 0:15], f[:, 21:30]])
        raise ValueError(fname)

    feat_names = ["F1_signed", "F_abs", "F_sq", "F_proto_svd", "F2_hankel_svd", "F2_poles_only", "F2_sv_only"]

    # Benchmark median CPU extraction latency (ms/frame) over 500 frames on adj_d1, skip3_d4, hybrid_full
    for pn in ("adj_d1", "skip3_d4", "hybrid_full"):
        X500 = X_views["cranial"]["test"][f"{pn}_40"][:500]
        for fn in feat_names:
            # Measure per-frame median over 50 single calls + batch mean over 500
            build_feat(X500[:5], pn, fn)  # warmup
            t_batch = time.perf_counter()
            F_b = build_feat(X500, pn, fn)
            batch_ms = (time.perf_counter() - t_batch) * 1000.0 / 500.0
            ts = []
            for i in range(100):
                ti = time.perf_counter()
                build_feat(X500[i : i + 1], pn, fn)
                ts.append((time.perf_counter() - ti) * 1000.0)
            exp2_lat_rows.append({
                "protocol": pn, "feature": fn, "dim": int(F_b.shape[1]),
                "single_med_ms": float(np.median(ts)), "batch500_mean_ms": float(batch_ms),
            })

    # Train & test across cranial & extremity on adj_d1, skip3_d4, hybrid_full
    for mode in ("cranial", "extremity"):
        d_tr, d_va, d_te, d_mu = data[mode]["train"], data[mode]["val"], data[mode]["test"], data[mode]["multi"]
        y_tr, y_va, y_te = d_tr["y"], d_va["y"], d_te["y"]
        m_tr = y_tr == 1
        m_va = y_va == 1
        m_te = y_te == 1
        R_norm = 0.75 if mode == "cranial" else 1.0
        xy_tr = np.column_stack([d_tr["cx"][m_tr], d_tr["cy"][m_tr]])
        xy_va = np.column_stack([d_va["cx"][m_va], d_va["cy"][m_va]])
        xy_te = np.column_stack([d_te["cx"][m_te], d_te["cy"][m_te]])

        for pn in ("adj_d1", "skip3_d4", "hybrid_full"):
            Xtr = X_views[mode]["train"][f"{pn}_rb"]
            Xva40 = X_views[mode]["val"][f"{pn}_40"]
            Xte40 = X_views[mode]["test"][f"{pn}_40"]
            Xte30 = X_views[mode]["test"][f"{pn}_30"]
            Xmu40 = X_views[mode]["multi"][f"{pn}_40"]

            # Exact +22.5 deg (CCW k=1) cyclic rotation permutation on test (only adj_d1 & skip3_d4)
            if pn in ("adj_d1", "skip3_d4"):
                op_rot1 = [o for o in sym10[pn]["ops"] if o["flip"] == 0 and o["k_ccw"] == 1][0]
                Xte40_rot1 = Xte40[:, op_rot1["perm_idx"]] * op_rot1["sign_vec"]
            else:
                Xte40_rot1 = None

            for fn in feat_names:
                Ftr = build_feat(Xtr, pn, fn)
                Fva40 = build_feat(Xva40, pn, fn)
                Fte40 = build_feat(Xte40, pn, fn)
                Fte30 = build_feat(Xte30, pn, fn)
                Fmu40 = build_feat(Xmu40, pn, fn)
                Fte40_flip = build_feat(-Xte40, pn, fn)
                Fte40_rot = build_feat(Xte40_rot1, pn, fn) if Xte40_rot1 is not None else None

                # Exact feature invariance shifts (on anomaly samples with non-zero norm)
                denom = np.maximum(np.linalg.norm(Fte40[m_te], axis=1), 1e-12)
                shift_flip = float(np.median(np.linalg.norm(Fte40_flip[m_te] - Fte40[m_te], axis=1) / denom))
                shift_rot = float(np.median(np.linalg.norm(Fte40_rot[m_te] - Fte40[m_te], axis=1) / denom)) if Fte40_rot is not None else float("nan")

                sc = StandardScaler().fit(Ftr)
                Ztr, Zva40 = sc.transform(Ftr), sc.transform(Fva40)
                Zte40, Zte30 = sc.transform(Fte40), sc.transform(Fte30)
                Zmu40 = sc.transform(Fmu40)
                Zte40_flip = sc.transform(Fte40_flip)
                Zte40_rot = sc.transform(Fte40_rot) if Fte40_rot is not None else None

                # Binary LogReg & MLP(32,16)
                lr_clf = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED).fit(Ztr, y_tr)
                mlp_clf = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=64, max_iter=400, early_stopping=True, random_state=SEED).fit(Ztr, y_tr)

                # Localization Ridge(x,y) on anomaly subset
                sc_loc = StandardScaler().fit(Ftr[m_tr])
                best_a, best_pe = 10.0, 1e9
                for a in (0.1, 1.0, 10.0, 100.0, 1000.0):
                    rg = Ridge(alpha=a).fit(sc_loc.transform(Ftr[m_tr]), xy_tr)
                    pr = rg.predict(sc_loc.transform(Fva40[m_va]))
                    pe = float(np.median(np.hypot(pr[:, 0] - xy_va[:, 0], pr[:, 1] - xy_va[:, 1]) / R_norm))
                    if pe < best_pe:
                        best_pe, best_a, best_rg = pe, a, rg
                pr40 = best_rg.predict(sc_loc.transform(Fte40[m_te]))
                pr30 = best_rg.predict(sc_loc.transform(Fte30[m_te]))
                pe40 = float(np.median(np.hypot(pr40[:, 0] - xy_te[:, 0], pr40[:, 1] - xy_te[:, 1]) / R_norm))
                pe30 = float(np.median(np.hypot(pr30[:, 0] - xy_te[:, 0], pr30[:, 1] - xy_te[:, 1]) / R_norm))

                for cname, clf in [("LogReg", lr_clf), ("MLP32_16", mlp_clf)]:
                    s_va = clf.predict_proba(Zva40)[:, 1]
                    thr95 = float(np.quantile(s_va[y_va == 0], 0.95))
                    s40 = clf.predict_proba(Zte40)[:, 1]
                    s30 = clf.predict_proba(Zte30)[:, 1]
                    smu = clf.predict_proba(Zmu40)[:, 1]
                    sflip = clf.predict_proba(Zte40_flip)[:, 1]
                    srot = clf.predict_proba(Zte40_rot)[:, 1] if Zte40_rot is not None else None
                    # OOD multi2 AUROC computed against test_normal (y==0) @ 40dB
                    y_mu_bin = np.concatenate([np.zeros(np.sum(y_te == 0)), np.ones(len(smu))])
                    s_mu_bin = np.concatenate([s40[y_te == 0], smu])
                    exp2_rows.append({
                        "mode": mode, "protocol": pn, "feature": fn, "dim": int(Ftr.shape[1]),
                        "classifier": cname,
                        "auroc_40": float(roc_auc_score(y_te, s40)),
                        "auroc_30": float(roc_auc_score(y_te, s30)),
                        "rec95_40": float(np.mean(s40[y_te == 1] >= thr95)),
                        "fpr95_40": float(np.mean(s40[y_te == 0] >= thr95)),
                        "multi2_auroc_40": float(roc_auc_score(y_mu_bin, s_mu_bin)),
                        "multi2_rec95_40": float(np.mean(smu >= thr95)),
                        "auroc_flip_40": float(roc_auc_score(y_te, sflip)),
                        "auroc_rot22_40": float(roc_auc_score(y_te, srot)) if srot is not None else float("nan"),
                        "feat_shift_flip_med": shift_flip,
                        "feat_shift_rot22_med": shift_rot,
                        "ridge_pe_r_40": pe40 if cname == "LogReg" else float("nan"),
                        "ridge_pe_r_30": pe30 if cname == "LogReg" else float("nan"),
                    })

    df_exp2 = pd.DataFrame(exp2_rows)
    df_exp2_lat = pd.DataFrame(exp2_lat_rows)
    df_exp2.to_csv(RES_DIR / "exp2_f2_hankel_ablation.csv", index=False)
    df_exp2_lat.to_csv(RES_DIR / "exp2_feature_latency.csv", index=False)
    log(f"Experiment 2 finished in {time.perf_counter() - t_e2:.1f} s")

    # =========================================================================
    # EXPERIMENT 3: 32x SYMMETRY AUG & TINY CIRCULAR-1D-CNN (<= 24 KB BUDGET)
    # =========================================================================
    t_e3 = time.perf_counter()
    log("\n=== EXPERIMENT 3: 32x SYMMETRY AUG & TINY CIRCULAR-1D-CNN ===")
    exp3_rows = []
    exp3_curves = {}
    exp3_budget_rows = []

    def expand_sym_dataset(
        X: np.ndarray, y: np.ndarray, cx: np.ndarray, cy: np.ndarray, sym: dict, n_ops_max: int = 32
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Expand (X, y, sector8) using all 32 exact symmetry ops (16 shifts x 2 flips)."""
        ops = sym["ops"][:n_ops_max]
        Xs, ys, secs = [], [], []
        for op in ops:
            Xo = X[:, op["perm_idx"]] * op["sign_vec"]
            Xs.append(Xo.astype(np.float32))
            ys.append(y.copy())
            nx, ny = transform_xy_by_op(cx, cy, op)
            s_new = np.floor(np.mod(np.degrees(np.arctan2(ny, nx)), 360.0) / 45.0).astype(np.int8) % 8
            secs.append(s_new)
        return np.vstack(Xs), np.concatenate(ys), np.concatenate(secs)

    def make_flip_aug_fn(pn: str, rel_ord: np.ndarray, sym: dict):
        """Online exact flip+180 (y-axis reflection: theta -> 180-theta) for rel-order tensors."""
        op_f = [o for o in sym["ops"] if o["flip"] == 1 and o["k_ccw"] == 8][0]
        # Build flat inverse map from rel_ord so we can transform X_rel -> X_rel_flipped cleanly!
        inv_rel = np.empty(rel_ord.size, dtype=np.int32)
        flat_rel = rel_ord.reshape(-1)
        for new_k, old_k in enumerate(flat_rel):
            inv_rel[old_k] = new_k
        # Transform: v_std = flat[inv_rel], v_f_std = v_std[perm_idx]*sign, v_f_rel = v_f_std[rel_ord]
        src_flat = inv_rel[op_f["perm_idx"]][rel_ord]  # (16, C)
        sgn_rel = op_f["sign_vec"][rel_ord]  # (16, C)

        def _flip_batch(Xb: np.ndarray, yb: np.ndarray, rng: np.random.Generator, prob: float):
            for i in range(Xb.shape[0]):
                if rng.random() < prob:
                    flat = Xb[i].reshape(-1)
                    Xb[i] = flat[src_flat] * sgn_rel
                    # For sector8: theta -> 180 - theta maps sector s -> (3 - s) % 8!
                    if yb.dtype.kind in ("i", "u") and int(np.max(yb)) >= 2:
                        yb[i] = (3 - int(yb[i])) % 8
            return Xb, yb

        return _flip_batch

    # Double-check flip+180 sector mapping on actual geometry: s in 0..7 -> (3 - s) % 8
    for s in range(8):
        th_c = s * 45.0 + 22.5
        th_f = (180.0 - th_c) % 360.0
        assert int(th_f // 45.0) == (3 - s) % 8

    for mode in ("extremity", "cranial"):
        d_tr, d_va, d_te = data[mode]["train"], data[mode]["val"], data[mode]["test"]
        y_tr, y_va, y_te = d_tr["y"], d_va["y"], d_te["y"]
        m_tr, m_va, m_te = y_tr == 1, y_va == 1, y_te == 1
        s_tr = d_tr["sector8"][m_tr].astype(int)
        s_va = d_va["sector8"][m_va].astype(int)
        s_te = d_te["sector8"][m_te].astype(int)

        # Build deterministic unaligned test stress conditions (40 dB)
        rng_sh = np.random.default_rng(SEED + (1 if mode == "extremity" else 2))
        rand_k = rng_sh.integers(0, 16, size=len(y_te))

        for pn in ("skip3_d4", "adj_d1"):
            rel_ord = rel_orders[pn]
            C_in = rel_ord.shape[1]
            Xtr = X_views[mode]["train"][f"{pn}_rb"]
            Xva40 = X_views[mode]["val"][f"{pn}_40"]
            Xte40 = X_views[mode]["test"][f"{pn}_40"]
            Xte30 = X_views[mode]["test"][f"{pn}_30"]

            # Build unaligned test sets: rand_shift and flip180
            op_f180 = [o for o in sym10[pn]["ops"] if o["flip"] == 1 and o["k_ccw"] == 8][0]
            Xte40_f180 = Xte40[:, op_f180["perm_idx"]] * op_f180["sign_vec"]
            s_te_f180 = np.array([(3 - int(s)) % 8 for s in s_te], dtype=int)

            Xte40_rsh = np.empty_like(Xte40)
            s_te_rsh = np.empty_like(s_te)
            anom_idx = np.where(m_te)[0]
            anom_pos = {idx: pos for pos, idx in enumerate(anom_idx)}
            for i in range(len(y_te)):
                op_k = [o for o in sym10[pn]["ops"] if o["flip"] == 0 and o["k_ccw"] == int(rand_k[i])][0]
                Xte40_rsh[i] = Xte40[i, op_k["perm_idx"]] * op_k["sign_vec"]
                if i in anom_pos:
                    nx, ny = transform_xy_by_op(np.array([d_te["cx"][i]]), np.array([d_te["cy"][i]]), op_k)
                    s_te_rsh[anom_pos[i]] = int(np.floor(np.mod(np.degrees(np.arctan2(ny[0], nx[0])), 360.0) / 45.0)) % 8

            # ---- (1) MLP_base (NO symmetry aug) ----
            sc_b = StandardScaler().fit(Xtr)
            mlp_b_bin = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=64, max_iter=400, early_stopping=True, random_state=SEED).fit(sc_b.transform(Xtr), y_tr)
            sc_bs = StandardScaler().fit(Xtr[m_tr])
            mlp_b_s8 = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=64, max_iter=400, early_stopping=True, random_state=SEED).fit(sc_bs.transform(Xtr[m_tr]), s_tr)

            def eval_mlp(m_name, sc_bin, cb, sc_s8, cs8):
                sva = cb.predict_proba(sc_bin.transform(Xva40))[:, 1]
                thr = float(np.quantile(sva[y_va == 0], 0.95))
                s40 = cb.predict_proba(sc_bin.transform(Xte40))[:, 1]
                s30 = cb.predict_proba(sc_bin.transform(Xte30))[:, 1]
                srsh = cb.predict_proba(sc_bin.transform(Xte40_rsh))[:, 1]
                sf = cb.predict_proba(sc_bin.transform(Xte40_f180))[:, 1]
                a40 = float(np.mean(cs8.predict(sc_s8.transform(Xte40[m_te])) == s_te))
                a30 = float(np.mean(cs8.predict(sc_s8.transform(Xte30[m_te])) == s_te))
                arsh = float(np.mean(cs8.predict(sc_s8.transform(Xte40_rsh[m_te])) == s_te_rsh))
                af = float(np.mean(cs8.predict(sc_s8.transform(Xte40_f180[m_te])) == s_te_f180))
                exp3_rows.append({
                    "mode": mode, "protocol": pn, "model": m_name, "precision": "fp32",
                    "bin_auroc_40": float(roc_auc_score(y_te, s40)),
                    "bin_auroc_30": float(roc_auc_score(y_te, s30)),
                    "bin_rec95_40": float(np.mean(s40[y_te == 1] >= thr)),
                    "bin_auroc_rsh40": float(roc_auc_score(y_te, srsh)),
                    "bin_auroc_f180_40": float(roc_auc_score(y_te, sf)),
                    "s8_acc_40": a40, "s8_acc_30": a30,
                    "s8_acc_rsh40": arsh, "s8_acc_f180_40": af,
                })

            eval_mlp("MLP_base", sc_b, mlp_b_bin, sc_bs, mlp_b_s8)

            # ---- (2) MLP_SymAug (exact 32x symmetry expansion!) ----
            # Use full 32x for binary (38,400 rows) & full 32x for sector8 (25,600 rows)
            Xtr_32, ytr_32, _ = expand_sym_dataset(Xtr, y_tr, np.nan_to_num(d_tr["cx"]), np.nan_to_num(d_tr["cy"]), sym8[pn], 32)
            Xtrs_32, _, strs_32 = expand_sym_dataset(Xtr[m_tr], y_tr[m_tr], d_tr["cx"][m_tr], d_tr["cy"][m_tr], sym8[pn], 32)
            sc_sb = StandardScaler().fit(Xtr_32)
            mlp_s_bin = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=256, max_iter=60, early_stopping=True, n_iter_no_change=8, random_state=SEED).fit(sc_sb.transform(Xtr_32), ytr_32)
            sc_ss = StandardScaler().fit(Xtrs_32)
            mlp_s_s8 = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=256, max_iter=60, early_stopping=True, n_iter_no_change=8, random_state=SEED).fit(sc_ss.transform(Xtrs_32), strs_32)
            eval_mlp("MLP_SymAug32x", sc_sb, mlp_s_bin, sc_ss, mlp_s_s8)
            del Xtr_32, Xtrs_32

            # ---- (3) Tiny Circular-1D-CNN (H1=12, H2=12, Hh=12, k=3) ----
            def to_rel(Xflat):
                return Xflat[:, rel_ord]  # (N, 16, C_in)

            flip_fn_bin = make_flip_aug_fn(pn, rel_ord, sym8[pn])
            flip_fn_s8 = make_flip_aug_fn(pn, rel_ord, sym8[pn])

            cnn_bin = TinyCircular1DCNN(C_in=C_in, task="binary", H1=12, H2=12, Hh=12, k=3, sector_pair_indices=sector_pairs, seed=SEED)
            h_bin = cnn_bin.fit(
                to_rel(Xtr), y_tr, to_rel(Xva40), y_va,
                epochs=70, batch_size=64, lr=4e-3, weight_decay=1e-4, seed=SEED,
                aug_flip_fn=flip_fn_bin, aug_shift_prob=0.5, aug_flip_prob=0.5,
            )
            cnn_s8 = TinyCircular1DCNN(C_in=C_in, task="sector8", H1=12, H2=12, Hh=12, k=3, sector_pair_indices=sector_pairs, seed=SEED + 1)
            h_s8 = cnn_s8.fit(
                to_rel(Xtr[m_tr]), s_tr, to_rel(Xva40[m_va]), s_va,
                epochs=90, batch_size=64, lr=4e-3, weight_decay=1e-4, seed=SEED + 1,
                aug_flip_fn=flip_fn_s8, aug_shift_prob=0.75, aug_flip_prob=0.5,
            )

            if pn == "skip3_d4":
                exp3_curves[f"{mode}_skip3_binary"] = h_bin
                exp3_curves[f"{mode}_skip3_sector8"] = h_s8

            # Evaluate fp32 AND simulated symmetric per-channel int8!
            q_bin = cnn_bin.quantize_int8()
            q_s8 = cnn_s8.quantize_int8()
            for prec, fn_b, fn_s in [
                ("fp32", cnn_bin.predict_proba, cnn_s8.predict_proba),
                ("int8_sim", lambda Xr: cnn_bin.predict_proba_int8_sim(Xr, q_bin), lambda Xr: cnn_s8.predict_proba_int8_sim(Xr, q_s8)),
            ]:
                sva = fn_b(to_rel(Xva40))
                thr = float(np.quantile(sva[y_va == 0], 0.95))
                s40 = fn_b(to_rel(Xte40))
                s30 = fn_b(to_rel(Xte30))
                srsh = fn_b(to_rel(Xte40_rsh))
                sf = fn_b(to_rel(Xte40_f180))
                a40 = float(np.mean(np.argmax(fn_s(to_rel(Xte40[m_te])), axis=1) == s_te))
                a30 = float(np.mean(np.argmax(fn_s(to_rel(Xte30[m_te])), axis=1) == s_te))
                arsh = float(np.mean(np.argmax(fn_s(to_rel(Xte40_rsh[m_te])), axis=1) == s_te_rsh))
                af = float(np.mean(np.argmax(fn_s(to_rel(Xte40_f180[m_te])), axis=1) == s_te_f180))
                exp3_rows.append({
                    "mode": mode, "protocol": pn, "model": "CircCNN_tiny", "precision": prec,
                    "bin_auroc_40": float(roc_auc_score(y_te, s40)),
                    "bin_auroc_30": float(roc_auc_score(y_te, s30)),
                    "bin_rec95_40": float(np.mean(s40[y_te == 1] >= thr)),
                    "bin_auroc_rsh40": float(roc_auc_score(y_te, srsh)),
                    "bin_auroc_f180_40": float(roc_auc_score(y_te, sf)),
                    "s8_acc_40": a40, "s8_acc_30": a30,
                    "s8_acc_rsh40": arsh, "s8_acc_f180_40": af,
                })

            log(f"  [{mode} | {pn}] CNN done — bin last val_auc={h_bin[-1]['val_metric']:.4f} dead={h_bin[-1]['dead_relu_frac']:.2f} | s8 last val_acc={h_s8[-1]['val_metric']:.4f} dead={h_s8[-1]['dead_relu_frac']:.2f}")

    # Budget table (exact param counts, MACs/frame, estimated symmetric int8 bytes)
    for pn, C_in, M in [("skip3_d4", 12, 192), ("adj_d1", 13, 208)]:
        # MLP binary (M -> 32 -> 16 -> 1)
        wb = M * 32 + 32 * 16 + 16 * 1
        bb = 32 + 16 + 1
        # MLP sector8 (M -> 64 -> 32 -> 8)
        ws = M * 64 + 64 * 32 + 32 * 8
        bs = 64 + 32 + 8
        # Est int8 bytes (weights int8 + biases fp32 + per-col scales fp32)
        b_int8 = wb + bb * 8
        s_int8 = ws + bs * 8
        exp3_budget_rows.append({
            "protocol": pn, "model": "MLP_base / SymAug", "task": "binary+sector8",
            "params_bin": wb + bb, "params_s8": ws + bs, "params_total": wb + bb + ws + bs,
            "macs_bin": wb, "macs_s8": ws, "macs_total": wb + ws,
            "est_int8_bytes_bin": b_int8, "est_int8_bytes_s8": s_int8, "est_int8_bytes_total": b_int8 + s_int8,
            "quant_mode": "ESTIMATED_INT8_BYTES",
        })
        fp = TinyCircular1DCNN(C_in=C_in, task="binary", H1=12, H2=12, Hh=12, k=3).footprint()
        exp3_budget_rows.append({
            "protocol": pn, "model": "CircCNN_tiny", "task": "binary+sector8",
            "params_bin": fp["n_params"], "params_s8": fp["n_params"], "params_total": 2 * fp["n_params"],
            "macs_bin": fp["macs_binary"], "macs_s8": fp["macs_sector8"], "macs_total": fp["macs_binary"] + fp["macs_sector8"],
            "est_int8_bytes_bin": fp["est_int8_bytes"], "est_int8_bytes_s8": fp["est_int8_bytes"], "est_int8_bytes_total": 2 * fp["est_int8_bytes"],
            "quant_mode": "ESTIMATED_INT8_BYTES + SIMULATED_INT8_EVAL",
        })

    df_exp3 = pd.DataFrame(exp3_rows)
    df_budget = pd.DataFrame(exp3_budget_rows)
    df_exp3.to_csv(RES_DIR / "exp3_circcnn_vs_mlp.csv", index=False)
    df_budget.to_csv(RES_DIR / "exp3_tinyml_budget.csv", index=False)
    (RES_DIR / "exp3_training_curves.json").write_text(json.dumps(exp3_curves))
    log(f"Experiment 3 finished in {time.perf_counter() - t_e3:.1f} s")

    total_wall = time.perf_counter() - t_start
    log(f"\n=== ALL EXPERIMENTS COMPLETE IN {total_wall:.1f} s ===")

    # Compact summary.json
    summary = {
        "total_wall_s": round(total_wall, 2),
        "gen_wall_s": round(dt_gen, 2),
        "circcnn_grad_max_rel_err": grad_rel,
        "circcnn_45deg_equiv_err": eq_err,
        "seed": SEED,
        "dataset_counts_per_mode": {"train": 1200, "val": 360, "test": 600, "multi": 160},
        "mesh_layers": {"train_val": 8, "test_multi": 10},
        "caveats": [
            "PEM_ONLY_NO_CONTACT_IMPEDANCE",
            "CRANIAL_2LAYER_NO_SCALP_NO_CSF",
            "12_DUAL_FREQ_SLOTS_UNVERIFIED_NEEDS_LITERATURE",
            "TORCH_ABSENT_PURE_NUMPY_CIRCCNN",
            "ESTIMATED_INT8_BYTES_AND_SIMULATED_INT8_NOT_MCU_HW",
            "DESKTOP_CPU_TIMING_ONLY",
        ],
    }
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    (LOG_DIR / "run_all.txt").write_text("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
