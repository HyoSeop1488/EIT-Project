"""Experiment C: Real-hardware frontend perturbations (Nolte 14833292 profile).

Tests:
1. Per-channel static gain imbalance (±12% contact-like and 0.55–2.84x inter-freq spread)
   — uncalibrated vs calibrated (global norm vs channelwise |V_ref| norm).
2. Global session jump (+3.0% scale on V) — raw vs alpha-rescaled residual.
3. Static complex phase rotation (+155.7 deg) on PARAMETRIC_PLACEHOLDER complex fdEIT probe.
4. Electrode handedness reversal (flip_b + flip_i + 180 deg) on canonical zero-shot
   extremity_sector8_MLP64_32_int8.npz + flip/rot-augmented recovery check.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.models import forward_int8, load_int8_bundle
from src.sim_pyeit import angle_to_sector8, build_mesh, build_protocol, solve_frame
from pyeit.eit.fem import EITForward

EXP_DIR = ROOT / "eit_audit" / "stage3b_explore_physics"
RES_DIR = EXP_DIR / "results"
MODELS_DIR = ROOT / "eit_audit" / "stage2b" / "models"

SEED = 42
SIGMA_EXT = 0.25
SIGMA_BRAIN = 0.107
SIGMA_SKULL = 0.010


def sample_mode_full(
    mesh,
    proto,
    mode: str,
    n_norm: int,
    n_anom: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    fwd = EITForward(mesh, proto)
    c = mesh.node[mesh.element].mean(axis=1)
    rc = np.hypot(c[:, 0], c[:, 1])
    if mode == "extremity":
        perm_bg = np.full(mesh.n_elems, SIGMA_EXT, dtype=np.float64)
        elig = np.ones(mesh.n_elems, dtype=bool)
        r_max = 1.0 - 0.05
    else:
        skull = rc >= 0.75
        perm_bg = np.where(skull, SIGMA_SKULL, SIGMA_BRAIN).astype(np.float64)
        elig = ~skull
        r_max = 0.75 - 0.04

    v_ref = solve_frame(fwd, perm_bg).astype(np.float64)
    N = n_norm + n_anom
    V = np.zeros((N, proto.n_meas_tot), dtype=np.float64)
    y = np.zeros(N, dtype=np.int8)
    sec = np.full(N, -1, dtype=np.int8)

    V[:n_norm] = v_ref[None, :]
    subtypes = ["low_pos_edema", "high_pos_tumor", "neg_contrast"] if mode == "extremity" else ["low_pos_edema", "high_pos_tumor"]
    for k in range(n_anom):
        s_target = k % 8
        st = subtypes[k % len(subtypes)]
        for _ in range(500):
            rad = float(rng.uniform(0.04, 0.15))
            r_hi = r_max - rad
            r_c = float(np.sqrt(0.12**2 + rng.random() * (r_hi**2 - 0.12**2)))
            th = float(np.radians(rng.uniform(s_target * 45.0, (s_target + 1) * 45.0)))
            cx, cy = r_c * np.cos(th), r_c * np.sin(th)
            hit = elig & (np.hypot(c[:, 0] - cx, c[:, 1] - cy) <= rad)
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
        V[n_norm + k] = solve_frame(fwd, perm).astype(np.float64)
        y[n_norm + k] = 1
        sec[n_norm + k] = angle_to_sector8(cx, cy)

    order = rng.permutation(N)
    return V[order], v_ref, y[order], sec[order]


def add_awgn_v(V: np.ndarray, v_ref: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sig = (np.linalg.norm(v_ref) * (10.0 ** (-snr_db / 20.0))) / np.sqrt(V.shape[1])
    return V + rng.normal(0.0, sig, size=V.shape)


def eval_detector(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, kind: str = "F0") -> dict:
    if kind == "F0":
        s_va = np.linalg.norm(X_va, axis=1)
        thr = float(np.quantile(s_va[y_va == 0], 0.95))
        s_te = np.linalg.norm(X_te, axis=1)
    else:
        sc = StandardScaler().fit(X_tr)
        clf = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=64, max_iter=400, early_stopping=True, random_state=SEED).fit(sc.transform(X_tr), y_tr)
        s_va = clf.predict_proba(sc.transform(X_va))[:, 1]
        thr = float(np.quantile(s_va[y_va == 0], 0.95))
        s_te = clf.predict_proba(sc.transform(X_te))[:, 1]
    preds = (s_te >= thr).astype(int)
    fpr = float(np.mean(preds[y_te == 0] == 1))
    rec = float(np.mean(preds[y_te == 1] == 1))
    return {"auroc": float(roc_auc_score(y_te, s_te)), "fpr": fpr, "recall": rec}


def build_channel_perm(proto, map_el) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact (perm_idx, sign_vec) for 208-ch protocol under electrode relabeling map_el(e).

    Handles both excitation [a, b] and measurement [n, m] pair orientation flips (sign=-1).
    """
    n_el = proto.n_el
    # Lookup dict for (ex_a, ex_b, m_n, m_m) -> (channel_idx, sign)
    lookup = {}
    idx = 0
    for i in range(proto.n_exc):
        a, b = int(proto.ex_mat[i, 0]), int(proto.ex_mat[i, 1])
        for j in range(proto.n_meas):
            n, m = int(proto.meas_mat[i, j, 0]), int(proto.meas_mat[i, j, 1])
            lookup[(a, b, n, m)] = (idx, +1.0)
            lookup[(b, a, n, m)] = (idx, -1.0)
            lookup[(a, b, m, n)] = (idx, -1.0)
            lookup[(b, a, m, n)] = (idx, +1.0)
            idx += 1

    perm_idx = np.zeros(idx, dtype=int)
    sign_vec = np.ones(idx, dtype=np.float64)
    k = 0
    for i in range(proto.n_exc):
        a, b = map_el(int(proto.ex_mat[i, 0])), map_el(int(proto.ex_mat[i, 1]))
        for j in range(proto.n_meas):
            n, m = map_el(int(proto.meas_mat[i, j, 0])), map_el(int(proto.meas_mat[i, j, 1]))
            src_idx, sgn = lookup[(a, b, n, m)]
            perm_idx[k] = src_idx
            sign_vec[k] = sgn
            k += 1
    return perm_idx, sign_vec


def main() -> None:
    t0 = time.perf_counter()
    print("=== Experiment C: Real-Hardware Frontend Perturbations (Nolte 14833292 Profile) ===")
    proto = build_protocol(n_el=16, dist_exc=1, step_meas=1, parser_meas="std")
    mesh8 = build_mesh(n_el=16, n_layer=8, perm_init=1.0, n_fan=8)
    mesh10 = build_mesh(n_el=16, n_layer=10, perm_init=1.0, n_fan=8)
    rng = np.random.default_rng(SEED + 4000)

    gain_rows = []
    jump_rows = []

    for mode in ["extremity", "cranial_2layer"]:
        V_tr, vr_tr, y_tr, _ = sample_mode_full(mesh8, proto, mode, 200, 200, SEED + 4100)
        V_va, vr_va, y_va, _ = sample_mode_full(mesh8, proto, mode, 100, 100, SEED + 4200)
        V_te, vr_te, y_te, sec_te = sample_mode_full(mesh10, proto, mode, 200, 200, SEED + 4300)

        # Clean 40 dB normalized train/val (Regime B noise for MLP robustness)
        r_tr = np.random.default_rng(SEED + 4400)
        X_tr_clean = (V_tr - vr_tr[None, :]) / np.linalg.norm(vr_tr)
        is_n = r_tr.random(len(y_tr)) >= 0.2
        snrs = r_tr.uniform(20.0, 60.0, size=len(y_tr))
        sigs = (10.0 ** (-snrs / 20.0)) / np.sqrt(208)
        X_tr = X_tr_clean.copy()
        X_tr[is_n] += r_tr.normal(0.0, 1.0, size=(int(np.sum(is_n)), 208)) * sigs[is_n, None]
        X_va = (add_awgn_v(V_va, vr_va, 40.0, np.random.default_rng(SEED + 4401)) - vr_va[None, :]) / np.linalg.norm(vr_va)

        V_te_40 = add_awgn_v(V_te, vr_te, 40.0, np.random.default_rng(SEED + 4402))
        X_te_base = (V_te_40 - vr_te[None, :]) / np.linalg.norm(vr_te)

        # Fit baseline MLP(32,16) once per mode on global-norm X_tr
        sc = StandardScaler().fit(X_tr)
        mlp = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=64, max_iter=400, early_stopping=True, random_state=SEED).fit(sc.transform(X_tr), y_tr)
        thr_mlp = float(np.quantile(mlp.predict_proba(sc.transform(X_va[y_va == 0]))[:, 1], 0.95))
        thr_f0 = float(np.quantile(np.linalg.norm(X_va[y_va == 0], axis=1), 0.95))

        # Also fit channelwise |V_ref| norm detector baseline
        X_tr_ch = (V_tr - vr_tr[None, :]) / np.abs(vr_tr)[None, :]
        X_tr_ch[is_n] += (r_tr.normal(0.0, 1.0, size=(int(np.sum(is_n)), 208)) * (np.linalg.norm(vr_tr) * sigs[is_n, None])) / np.abs(vr_tr)[None, :]
        X_va_ch = (add_awgn_v(V_va, vr_va, 40.0, np.random.default_rng(SEED + 4401)) - vr_va[None, :]) / np.abs(vr_va)[None, :]
        thr_f0_ch = float(np.quantile(np.linalg.norm(X_va_ch[y_va == 0], axis=1), 0.95))

        def score_all(X_eval, is_ch=False):
            s_f0 = np.linalg.norm(X_eval, axis=1)
            t_f0 = thr_f0_ch if is_ch else thr_f0
            res = {
                "f0_auroc": float(roc_auc_score(y_te, s_f0)),
                "f0_fpr": float(np.mean(s_f0[y_te == 0] >= t_f0)),
                "norm_shift_med_pct": float(100.0 * np.median(s_f0[y_te == 0])),
            }
            if not is_ch:
                sm = mlp.predict_proba(sc.transform(X_eval))[:, 1]
                res["mlp_auroc"] = float(roc_auc_score(y_te, sm))
                res["mlp_fpr"] = float(np.mean(sm[y_te == 0] >= thr_mlp))
            else:
                res["mlp_auroc"] = np.nan
                res["mlp_fpr"] = np.nan
            return res

        # Baseline (clean 40 dB)
        gain_rows.append({"mode": mode, "condition": "baseline_40dB", "norm_type": "global_l2", **score_all(X_te_base)})

        # 1. Per-channel static gain imbalance
        g_12 = rng.uniform(0.88, 1.12, size=208)  # ±12% contact-like
        g_fd = np.exp(rng.uniform(np.log(0.55), np.log(2.84), size=208))  # 0.55–2.84x log-uniform
        for gname, g in [("gain_pm12pct", g_12), ("gain_0.55_2.84x", g_fd)]:
            # (a) Uncalibrated: g applied ONLY to V, not V_ref
            V_uncal = V_te_40 * g[None, :]
            X_uncal = (V_uncal - vr_te[None, :]) / np.linalg.norm(vr_te)
            gain_rows.append({"mode": mode, "condition": f"{gname}_uncalibrated", "norm_type": "global_l2", **score_all(X_uncal)})
            # (b) Calibrated global_l2: same g applied to both V and V_ref
            vr_g = vr_te * g
            X_cal_l2 = (V_uncal - vr_g[None, :]) / np.linalg.norm(vr_g)
            gain_rows.append({"mode": mode, "condition": f"{gname}_calibrated", "norm_type": "global_l2", **score_all(X_cal_l2)})
            # (c) Calibrated channelwise |V_ref|: cancels per-channel gain identically!
            X_cal_ch = (V_uncal - vr_g[None, :]) / np.abs(vr_g)[None, :]
            gain_rows.append({"mode": mode, "condition": f"{gname}_calibrated", "norm_type": "channelwise_abs", **score_all(X_cal_ch, is_ch=True)})

        # 2. Global session jump (+3.0% scale on V, mimicking Nolte potato V1 Run 5->6)
        V_jump = V_te_40 * 1.03
        # Raw uncorrected
        X_jump_raw = (V_jump - vr_te[None, :]) / np.linalg.norm(vr_te)
        jump_rows.append({"mode": mode, "condition": "session_jump_plus3pct_raw", **score_all(X_jump_raw)})
        # alpha-rescaled: alpha = <V, V_ref> / <V_ref, V_ref>
        denom = float(np.dot(vr_te, vr_te))
        alphas = (V_jump @ vr_te) / denom
        X_jump_alpha = (V_jump - alphas[:, None] * vr_te[None, :]) / np.linalg.norm(vr_te)
        jump_rows.append({"mode": mode, "condition": "session_jump_plus3pct_alpha_rescaled", **score_all(X_jump_alpha)})
        # Baseline reference row
        jump_rows.append({"mode": mode, "condition": "baseline_40dB", **score_all(X_te_base)})

    df_gain = pd.DataFrame(gain_rows)
    df_gain.to_csv(RES_DIR / "expC_gain_imbalance.csv", index=False)
    df_jump = pd.DataFrame(jump_rows)
    df_jump.to_csv(RES_DIR / "expC_session_jump.csv", index=False)

    # 3. Static complex phase rotation (+155.7 deg) on PARAMETRIC_PLACEHOLDER complex fdEIT probe
    # (NOT literature-verified human dual-freq constants — synthetic dispersion check only!)
    mesh10_c = build_mesh(n_el=16, n_layer=10, perm_init=0.25 + 0.02j, n_fan=8)
    fwd_c = EITForward(mesh10_c, proto)
    c10 = mesh10_c.node[mesh10_c.element].mean(axis=1)
    hit_c = np.hypot(c10[:, 0] - 0.35, c10[:, 1] - 0.0) <= 0.12
    # PARAMETRIC_PLACEHOLDER: background 0.25 + 0.02j -> 0.26 + 0.05j; anomaly disperses +0.10 + 0.08j
    perm_f1 = np.full(mesh10_c.n_elems, 0.25 + 0.02j, dtype=np.complex128)
    perm_f2 = np.full(mesh10_c.n_elems, 0.26 + 0.05j, dtype=np.complex128)
    perm_f1_a, perm_f2_a = perm_f1.copy(), perm_f2.copy()
    perm_f1_a[hit_c] = 0.50 + 0.04j
    perm_f2_a[hit_c] = 0.62 + 0.14j

    v1_bg = solve_frame(fwd_c, perm_f1)
    v2_bg = solve_frame(fwd_c, perm_f2)
    v1_an = solve_frame(fwd_c, perm_f1_a)
    v2_an = solve_frame(fwd_c, perm_f2_a)

    phi_rot = np.deg2rad(155.7)
    phase_factor = np.exp(1j * phi_rot)
    phase_rows = []
    for label, v1, v2 in [("normal_bg", v1_bg, v2_bg), ("anomaly_tumor", v1_an, v2_an)]:
        v2_rot = v2 * phase_factor
        # Raw fd difference without phase alignment
        raw_pct = 100.0 * float(np.linalg.norm(v2_rot - v1) / np.linalg.norm(v1))
        # True unrotated fd difference
        true_pct = 100.0 * float(np.linalg.norm(v2 - v1) / np.linalg.norm(v1))
        # Global phase-aligned residual: phi_hat = arg(<v2_rot, v1>)
        phi_hat = float(np.angle(np.vdot(v1, v2_rot)))  # v1^* . v2_rot -> phase of v2_rot relative to v1
        v2_aligned = v2_rot * np.exp(-1j * phi_hat)
        aln_pct = 100.0 * float(np.linalg.norm(v2_aligned - v1) / np.linalg.norm(v1))
        # Complex alpha-aligned (absorbs both global gain + global phase!)
        alpha_c = np.vdot(v1, v2_rot) / np.vdot(v1, v1)
        alpha_pct = 100.0 * float(np.linalg.norm(v2_rot - alpha_c * v1) / np.linalg.norm(v1))
        phase_rows.append({
            "case": label,
            "tag": "PARAMETRIC_PLACEHOLDER_COMPLEX",
            "applied_phase_deg": 155.7,
            "estimated_phase_deg": float(np.degrees(phi_hat)),
            "true_fd_shift_pct": true_pct,
            "raw_rotated_fd_shift_pct": raw_pct,
            "phase_aligned_fd_shift_pct": aln_pct,
            "complex_alpha_aligned_pct": alpha_pct,
        })
    df_phase = pd.DataFrame(phase_rows)
    df_phase.to_csv(RES_DIR / "expC_phase_rotation_placeholder.csv", index=False)

    # 4. Electrode handedness reversal (flip_b + flip_i + 180 deg)
    # Physical check on mesh10: reflect y -> -y (reverses handedness) then rotate 180° -> (x, y) -> (-x, y)
    # Verify exact permutation against our lookup map!
    # In pyeit MeshCircle, el_pos angles are [0, -22.5, -45, ..., +22.5] = -22.5*e mod 360.
    # Reflection (x, y) -> (x, -y) maps e -> (-e) % 16.
    # Flip + 180 deg maps (x, y) -> (-x, y), i.e., angle -> 180 - angle -> e -> (8 - e) % 16!
    map_flip180 = lambda e: (8 - e) % 16
    perm_f180, sgn_f180 = build_channel_perm(proto, map_flip180)
    # Verify algebraically on an asymmetric inclusion at (0.4, 0.2)!
    c10r = mesh10.node[mesh10.element].mean(axis=1)
    p_bg10 = np.full(mesh10.n_elems, SIGMA_EXT, dtype=np.float64)
    p_a = p_bg10.copy()
    p_a[np.hypot(c10r[:, 0] - 0.4, c10r[:, 1] - 0.2) <= 0.12] = 0.75
    p_b = p_bg10.copy()
    p_b[np.hypot(c10r[:, 0] + 0.4, c10r[:, 1] - 0.2) <= 0.12] = 0.75
    fwd10 = EITForward(mesh10, proto)
    va_dv = solve_frame(fwd10, p_a) - solve_frame(fwd10, p_bg10)
    vb_dv = solve_frame(fwd10, p_b) - solve_frame(fwd10, p_bg10)
    perm_err = float(np.max(np.abs(va_dv[perm_f180] * sgn_f180 - vb_dv)))
    print(f"Handedness reversal (flip+180 deg) exact protocol parity max_err={perm_err:.2e}")

    # Test canonical zero-shot extremity_sector8_MLP64_32_int8.npz
    layers = load_int8_bundle(MODELS_DIR / "extremity_sector8_MLP64_32_int8.npz")
    V_s8_te, vr_s8_te, y_s8_te, sec_s8_te = sample_mode_full(mesh10, proto, "extremity", 0, 400, SEED + 4500)
    V_s8_te_40 = add_awgn_v(V_s8_te, vr_s8_te, 40.0, np.random.default_rng(SEED + 4501))
    X_s8_orig = ((V_s8_te_40 - vr_s8_te[None, :]) / np.linalg.norm(vr_s8_te)).astype(np.float32)
    X_s8_flip180 = X_s8_orig[:, perm_f180] * sgn_f180[None, :].astype(np.float32)
    # True sector under (x, y) -> (-x, y): theta -> pi - theta
    sec_flip180_true = np.array([angle_to_sector8(-np.cos(np.deg2rad(int(s) * 45.0 + 22.5)), np.sin(np.deg2rad(int(s) * 45.0 + 22.5))) for s in sec_s8_te])

    pred_orig = np.argmax(forward_int8(X_s8_orig, layers), axis=1)
    pred_f180 = np.argmax(forward_int8(X_s8_flip180, layers), axis=1)
    # Also test un-flipped sector label (if user forgot to flip labels/wiring!)
    acc_orig = float(np.mean(pred_orig == sec_s8_te))
    acc_f180_vs_true_orig = float(np.mean(pred_f180 == sec_s8_te))
    acc_f180_vs_transformed = float(np.mean(pred_f180 == sec_flip180_true))
    # Also verify pure reflection (x, y) -> (x, -y) (e -> -e % 16)
    perm_flip0, sgn_flip0 = build_channel_perm(proto, lambda e: (-e) % 16)
    X_s8_flip0 = X_s8_orig[:, perm_flip0] * sgn_flip0[None, :].astype(np.float32)
    pred_f0 = np.argmax(forward_int8(X_s8_flip0, layers), axis=1)
    acc_f0_vs_orig = float(np.mean(pred_f0 == sec_s8_te))

    # Recovery via flip+180 augmentation (train n_layer=8 n=600 single -> test n_layer=10 n=400)
    V_s8_tr, vr_s8_tr, _, sec_s8_tr = sample_mode_full(mesh8, proto, "extremity", 0, 600, SEED + 4600)
    X_s8_tr_orig = ((add_awgn_v(V_s8_tr, vr_s8_tr, 40.0, np.random.default_rng(SEED + 4601)) - vr_s8_tr[None, :]) / np.linalg.norm(vr_s8_tr)).astype(np.float32)
    X_s8_tr_f180 = X_s8_tr_orig[:, perm_f180] * sgn_f180[None, :].astype(np.float32)
    # Note: if device wiring is reversed relative to target anatomy, we evaluate predicting *original* target sector from EIT vector!
    # So augmented train pairs BOTH (X_orig, sec_tr) AND (X_flip180, sec_tr) -> invariance to flip+180!
    # Wait: that tests ambiguity! Two distinct locations can't share the same label unless hardware knows handedness OR we test predicting transformed sector!
    # Better: test BOTH (a) explicit calibration (inverse permutation applied before inference -> exact recovery!), and
    # (b) flip+rotation augmentation when testing on flipped geometry with *transformed* ground-truth sectors (same physics!).
    sec_tr_f180 = np.array([angle_to_sector8(-np.cos(np.deg2rad(int(s) * 45.0 + 22.5)), np.sin(np.deg2rad(int(s) * 45.0 + 22.5))) for s in sec_s8_tr])
    X_s8_unflipped = X_s8_flip180[:, perm_f180] * sgn_f180[None, :].astype(np.float32)  # involution check!
    acc_inv_calib = float(np.mean(np.argmax(forward_int8(X_s8_unflipped, layers), axis=1) == sec_s8_te))

    sc_s8 = StandardScaler().fit(X_s8_tr_orig)
    mlp_s8_noaug = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=64, max_iter=400, early_stopping=True, random_state=SEED).fit(sc_s8.transform(X_s8_tr_orig), sec_s8_tr)
    X_tr_aug = np.vstack([X_s8_tr_orig, X_s8_tr_f180])
    y_tr_aug = np.concatenate([sec_s8_tr, sec_tr_f180])
    sc_aug = StandardScaler().fit(X_tr_aug)
    mlp_s8_aug = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=64, max_iter=400, early_stopping=True, random_state=SEED).fit(sc_aug.transform(X_tr_aug), y_tr_aug)

    acc_noaug_orig = float(np.mean(mlp_s8_noaug.predict(sc_s8.transform(X_s8_orig)) == sec_s8_te))
    acc_noaug_f180 = float(np.mean(mlp_s8_noaug.predict(sc_s8.transform(X_s8_flip180)) == sec_flip180_true))
    acc_noaug_f180_origlbl = float(np.mean(mlp_s8_noaug.predict(sc_s8.transform(X_s8_flip180)) == sec_s8_te))
    acc_aug_orig = float(np.mean(mlp_s8_aug.predict(sc_aug.transform(X_s8_orig)) == sec_s8_te))
    acc_aug_f180 = float(np.mean(mlp_s8_aug.predict(sc_aug.transform(X_s8_flip180)) == sec_flip180_true))

    flip_rows = [
        {"model": "canonical_int8_MLP64_32", "test_case": "orig_wiring", "s8_acc": acc_orig, "note": "zero-shot canonical bundle"},
        {"model": "canonical_int8_MLP64_32", "test_case": "flip0_handedness_vs_orig_lbl", "s8_acc": acc_f0_vs_orig, "note": "reflected e->(-e)%16"},
        {"model": "canonical_int8_MLP64_32", "test_case": "flip180_vs_orig_lbl", "s8_acc": acc_f180_vs_true_orig, "note": "wrong sector map if uncalibrated"},
        {"model": "canonical_int8_MLP64_32", "test_case": "flip180_vs_true_mirror_lbl", "s8_acc": acc_f180_vs_transformed, "note": "true mirrored sector"},
        {"model": "canonical_int8_MLP64_32", "test_case": "flip180_inv_calibrated", "s8_acc": acc_inv_calib, "note": "software permutation fix"},
        {"model": "quick_MLP64_32_no_aug", "test_case": "orig_wiring", "s8_acc": acc_noaug_orig, "note": "n8 n=600 -> n10 n=400"},
        {"model": "quick_MLP64_32_no_aug", "test_case": "flip180_vs_true_mirror_lbl", "s8_acc": acc_noaug_f180, "note": "unseen mirrored physics"},
        {"model": "quick_MLP64_32_no_aug", "test_case": "flip180_vs_orig_lbl", "s8_acc": acc_noaug_f180_origlbl, "note": "wrong label check"},
        {"model": "quick_MLP64_32_flip180_aug", "test_case": "orig_wiring", "s8_acc": acc_aug_orig, "note": "orig + mirrored train"},
        {"model": "quick_MLP64_32_flip180_aug", "test_case": "flip180_vs_true_mirror_lbl", "s8_acc": acc_aug_f180, "note": "recovers mirrored physics"},
    ]
    df_flip = pd.DataFrame(flip_rows)
    df_flip.to_csv(RES_DIR / "expC_handedness_flip.csv", index=False)

    print("\n--- Summary: Per-Channel Gain Imbalance ---")
    print(df_gain[["mode", "condition", "norm_type", "norm_shift_med_pct", "f0_auroc", "f0_fpr", "mlp_auroc", "mlp_fpr"]].to_string(index=False))
    print("\n--- Summary: +3.0% Session Jump ---")
    print(df_jump[["mode", "condition", "norm_shift_med_pct", "f0_auroc", "f0_fpr", "mlp_auroc", "mlp_fpr"]].to_string(index=False))
    print("\n--- Summary: +155.7 deg Complex Phase Rotation (PARAMETRIC_PLACEHOLDER) ---")
    print(df_phase.to_string(index=False))
    print("\n--- Summary: Electrode Handedness Reversal (S8 Accuracy @ 40 dB) ---")
    print(df_flip.to_string(index=False))
    print(f"\nExperiment C done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
