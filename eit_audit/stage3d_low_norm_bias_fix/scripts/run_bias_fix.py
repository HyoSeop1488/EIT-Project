"""Low-norm / zero-input bias fix experiment on SharedEquivCircCNN(H=8).

Tests balanced BCE class-weighting (plus true 3:1 unweighted counterfactual &
balanced val_loss checkpointing), white-noise / near-zero null anchors during
M_train fitting only, and M_train-only StandardScaler across 5.0 mm G2a
parametric 4-layer 3D FVM-CEM heads (`opp_unique_d8` & `skip5_d6`, `71` & `78 dB`).

NOTE (verified from source before running):
  - `src/circ_cnn_shared.py:834` and `opsiC_common.py:448` ALREADY apply
    1:1 balanced binary BCE weighting on M_train (`pos_weight_bin = n_neg / n_pos`).
  - `val_loss` checkpointing in `SharedEquivCircCNN.fit()` uses `pos_weight_bin = 1.0`
    (4:1 pos:neg on M_val).
  - Therefore this experiment explicitly tests:
      * C0_baseline          : exact af0f01a/cb3ac82 (train 1:1 balanced, val 4:1 unwt)
      * C1a_unweighted_3to1  : true 3:1 unweighted train BCE (78 dB counterfactual for ln(3))
      * C1b_bal_train_val    : 1:1 balanced BCE on BOTH M_train AND M_val checkpointing
      * C2_wn_null_aug       : C0 + 81 near-zero/WN M_train null anchors (27 x {0.0, 0.25, 0.5})
      * C3_bal_plus_wn       : C1b + C2 (1:1 train & val + WN null anchors)
      * C4_wn_plus_std       : C2 + M_train-only StandardScaler
      * C5_bal_wn_plus_std   : C3 + M_train-only StandardScaler

Read-only reuse of `src/` and prior audit scripts.
Writes ONLY inside `eit_audit/stage3d_low_norm_bias_fix/`.
Single-process native multi-threaded Numba (NO fork-after-Numba-prange deadlock).
Zero .npz/.pt/.pkl/.msh/.pdf dumps.

Scope labels:
  - 3D_PARAMETRIC_4LAYER_FVM_CEM
  - VOXEL_SPACING_5.0MM
  - 3888381_MSH_NOT_PRESENT_LOCALLY
  - SYNTHETIC_MULTI_ANATOMY_PROXIES
  - DESKTOP_CPU_TIMING_ONLY
"""
from __future__ import annotations

import csv
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent
PREV_3D_SCRIPTS = ROOT / "eit_audit" / "stage3d_multi_anatomy_3d_fvm_check" / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PREV_3D_SCRIPTS))

from common3d import (
    PROTOCOLS,
    SPACING_MM,
    Head3DSpec,
    build_3d_head_grid,
    build_rel_order_maps,
    load_dielectric_config,
)
from run_3d_experiment import (
    H0_BASE,
    N_MC_TEST,
    R_REF_MEAN_M,
    SEED,
    _prepare_head_state,
    _sample_bg_variant,
    _sample_lesion,
    _sample_null,
    _solve_exact_nl_item,
    _solve_mw_item,
    add_white_noise,
    compute_loc_metrics,
    compute_s8_metrics,
    make_head_families,
)
from src.circ_cnn_shared import (
    SharedEquivCircCNN,
    _balanced_accuracy_binary,
    _roc_auc_binary,
    _sigmoid,
    _softmax,
    evaluate_threshold_diagnostics,
    fit_null_thresholds,
    make_ring_tensor,
)
from src.fvm3d_cem import HAS_NUMBA, build_protocols
from src.robust_pperp import ProjectorSpec

SNRS_DB = (71.0, 78.0)
NORM_SWEEP_SCALES = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
WN_AUG_SCALES = (0.0, 0.25, 0.5)
WN_AUG_PER_SCALE = 27  # 81 anchors = 20.25% of 400 M_train nulls


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _raw_logits_bin(net: SharedEquivCircCNN, R_raw: np.ndarray) -> np.ndarray:
    outs, _ = net.forward_cache(R_raw * net.input_scale)
    return outs["bin"].astype(np.float64)


def _build_dummy_state_for_rng(spec: Head3DSpec) -> dict:
    grid, _, _, z_belt_mm, _ = build_3d_head_grid(spec, spacing_mm=SPACING_MM)
    return {"spec": spec, "grid": grid, "z_belt_mm": z_belt_mm}


def fit_circ_cnn_custom(
    net: SharedEquivCircCNN,
    X_tr_raw: np.ndarray,
    y_bin_tr: np.ndarray,
    y_2cls_tr: np.ndarray,
    y_s8_tr: np.ndarray,
    y_xy_tr: np.ndarray,
    X_va_raw: np.ndarray,
    y_bin_va: np.ndarray,
    y_2cls_va: np.ndarray,
    y_s8_va: np.ndarray,
    y_xy_va: np.ndarray,
    *,
    train_bin_mode: str = "balanced",  # "balanced" (n_neg/n_pos) or "unweighted" (1.0)
    val_bin_mode: str = "unweighted",  # "unweighted" (1.0, C0) or "balanced" (n_neg_va/n_pos_va)
    epochs: int = 75,
    batch_size: int = 64,
    lr: float = 4e-3,
    weight_decay: float = 5e-4,
    w_bin: float = 1.0,
    w_2cls: float = 0.6,
    w_s8: float = 0.7,
    w_xy: float = 0.8,
    seed: int = SEED,
) -> Tuple[List[Dict[str, float]], float, float]:
    """Exact mirror of `SharedEquivCircCNN.fit()` with configurable train/val `pos_weight_bin`."""
    rng = np.random.default_rng(seed)
    net.input_scale = float(1.0 / max(float(np.std(X_tr_raw)), 1e-12))
    Xtr = X_tr_raw * net.input_scale
    Xva = X_va_raw * net.input_scale

    yb_tr = np.asarray(y_bin_tr)
    yc_tr = np.asarray(y_2cls_tr)
    yb_va = np.asarray(y_bin_va)
    yc_va = np.asarray(y_2cls_va)
    ys_va = np.asarray(y_s8_va)

    if train_bin_mode == "balanced":
        pos_wb = float(max(int(np.sum(yb_tr == 0)), 1) / max(int(np.sum(yb_tr == 1)), 1))
    elif train_bin_mode == "unweighted":
        pos_wb = 1.0
    else:
        raise ValueError(f"Unknown train_bin_mode={train_bin_mode!r}")

    if val_bin_mode == "balanced":
        pos_wb_va = float(max(int(np.sum(yb_va == 0)), 1) / max(int(np.sum(yb_va == 1)), 1))
    elif val_bin_mode == "unweighted":
        pos_wb_va = 1.0
    else:
        raise ValueError(f"Unknown val_bin_mode={val_bin_mode!r}")

    mc_tr = (yb_tr == 1) & (yc_tr >= 0)
    pos_wc = float(
        max(int(np.sum(yc_tr[mc_tr] == 0)), 1) / max(int(np.sum(yc_tr[mc_tr] == 1)), 1)
    )

    m = {k: np.zeros_like(v) for k, v in net.params.items()}
    v = {k: np.zeros_like(v) for k, v in net.params.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    step = 0
    best_val_loss = float("inf")
    best_params = net.get_params()
    history: List[Dict[str, float]] = []
    N = Xtr.shape[0]
    ma_va = yb_va == 1
    mc_va = ma_va & (yc_va >= 0)

    for ep in range(1, epochs + 1):
        lr_t = lr * (0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs, 1))))
        perm = rng.permutation(N)
        ep_tot = 0.0
        n_b = 0
        for start in range(0, N, batch_size):
            bi = perm[start : start + batch_size]
            _, grads, ldict = net.loss_and_grads(
                Xtr[bi],
                yb_tr[bi],
                yc_tr[bi],
                y_s8_tr[bi],
                y_xy_tr[bi] if net.include_xy else None,
                w_bin=w_bin,
                w_2cls=w_2cls,
                w_s8=w_s8,
                w_xy=w_xy,
                pos_weight_bin=pos_wb,
                pos_weight_2cls=pos_wc,
                weight_decay=weight_decay,
            )
            ep_tot += ldict["total"]
            n_b += 1
            step += 1
            bc1 = 1.0 - b1 ** step
            bc2 = 1.0 - b2 ** step
            for k in net.params:
                m[k] = b1 * m[k] + (1.0 - b1) * grads[k]
                v[k] = b2 * v[k] + (1.0 - b2) * (grads[k] ** 2)
                net.params[k] -= lr_t * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + eps)

        vl, _, vld = net.loss_and_grads(
            Xva,
            yb_va,
            yc_va,
            ys_va,
            y_xy_va if net.include_xy else None,
            w_bin=w_bin,
            w_2cls=w_2cls,
            w_s8=w_s8,
            w_xy=w_xy,
            pos_weight_bin=pos_wb_va,
            pos_weight_2cls=1.0,
            weight_decay=0.0,
        )
        if vl < best_val_loss:
            best_val_loss = vl
            best_params = net.get_params()
        history.append(
            {
                "epoch": float(ep),
                "train_loss": ep_tot / max(n_b, 1),
                "val_loss": float(vl),
                "val_l_bin": vld["bin"],
                "val_l_s8": vld["s8"],
                "val_l_2cls": vld["2cls"],
                "val_l_xy": vld["xy"],
            }
        )
    net.params = best_params
    return history, pos_wb, pos_wb_va


def _self_check_fit_parity() -> float:
    """Verify fit_circ_cnn_custom(balanced, unweighted) matches SharedEquivCircCNN.fit()."""
    rng = np.random.default_rng(123)
    Xtr = rng.normal(0.0, 1.0, size=(120, 16, 24))
    yb = np.array([1] * 90 + [0] * 30, dtype=int)
    yc = np.where(yb == 1, rng.integers(0, 2, size=120), -1)
    ys = np.where(yb == 1, rng.integers(0, 8, size=120), -1)
    yxy = rng.normal(0.0, 0.3, size=(120, 2))
    Xva = rng.normal(0.0, 1.0, size=(40, 16, 24))
    yb_v = np.array([1] * 32 + [0] * 8, dtype=int)
    yc_v = np.where(yb_v == 1, rng.integers(0, 2, size=40), -1)
    ys_v = np.where(yb_v == 1, rng.integers(0, 8, size=40), -1)
    yxy_v = rng.normal(0.0, 0.3, size=(40, 2))

    n1 = SharedEquivCircCNN(24, hidden_ch=8, Hh=8, k=3, include_xy=True, seed=SEED)
    n1.fit(Xtr, yb, yc, ys, yxy, Xva, yb_v, yc_v, ys_v, yxy_v, epochs=3, batch_size=32, seed=SEED)
    n2 = SharedEquivCircCNN(24, hidden_ch=8, Hh=8, k=3, include_xy=True, seed=SEED)
    fit_circ_cnn_custom(
        n2, Xtr, yb, yc, ys, yxy, Xva, yb_v, yc_v, ys_v, yxy_v,
        train_bin_mode="balanced", val_bin_mode="unweighted", epochs=3, batch_size=32, seed=SEED,
    )
    p1, p2 = n1.get_params(), n2.get_params()
    diff = max(float(np.max(np.abs(p1[k] - p2[k]))) for k in p1)
    assert diff < 1e-12, f"fit_circ_cnn_custom parity failed: max_diff={diff}"
    return diff


def _build_wn_null_aug(
    Xp_tr_nulls: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create 81 near-zero / pure-white-noise null anchor frames (27 each of 0.0, 0.25, 0.5)."""
    chunks = []
    n_avail = len(Xp_tr_nulls)
    for sc in WN_AUG_SCALES:
        idx = rng.choice(n_avail, size=WN_AUG_PER_SCALE, replace=False)
        base = Xp_tr_nulls[idx] * float(sc)
        chunks.append(add_white_noise(base, snr_db, rng))
    return np.vstack(chunks)


def _eval_full_head_outputs(
    net: SharedEquivCircCNN,
    R_in: np.ndarray,
    yb: np.ndarray,
    c2: np.ndarray,
    s8: np.ndarray,
    q4: np.ndarray,
    xy_m: np.ndarray,
    th: float,
    neg_sids: Optional[np.ndarray] = None,
) -> Tuple[dict, np.ndarray]:
    outs, _ = net.forward_cache(R_in * net.input_scale)
    lg_b = outs["bin"].astype(np.float64)
    pb = _sigmoid(lg_b)
    ma = yb == 1
    d_th = evaluate_threshold_diagnostics(
        pb[ma], pb[~ma], th, neg_shape_ids=neg_sids, return_raw_scores=False
    )
    ps = _softmax(outs["s8"][ma], axis=1)
    pc = _sigmoid(outs["2cls"][ma])
    pxy = outs["xy"][ma] * R_REF_MEAN_M
    sm = compute_s8_metrics(ps, xy_m[ma], s8[ma], q4[ma])
    lm = compute_loc_metrics(pxy, xy_m[ma], s8[ma], q4[ma])
    b2 = float(balanced_accuracy_score(c2[ma], (pc >= 0.5).astype(int)))
    res = {
        "auroc": d_th["auroc"],
        "recall": d_th["recall"],
        "actual_spec": d_th["spec"],
        "sec8": sm["sec8"],
        "sec8_pm1": sm["sec8_pm1"],
        "quad4": sm["quad4"],
        "mae_deg": sm["mae_deg"],
        "pe_r_med": lm["pe_r_med"],
        "bal2": b2,
        "pos_n": d_th["n_pos"],
        "neg_n": d_th["n_neg"],
    }
    return res, lg_b


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("results", "plots", "logs"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    pdiff = _self_check_fit_parity()
    print(f"[Gate 0] HAS_NUMBA={HAS_NUMBA}, fit_circ_cnn_custom parity max_diff={pdiff:.2e}, SEED={SEED}", flush=True)

    rng = np.random.default_rng(SEED)
    diel = load_dielectric_config()
    protos = build_protocols(PROTOCOLS, n_el=16)
    rmaps = build_rel_order_maps(protos)
    fams = make_head_families(rng)

    # Exact RNG parity with run_3d_experiment.py & run_diag.py!
    st_h0 = _prepare_head_state(fams["H0"][0], diel, protos, rmaps, need_brain_adj=True)
    m_tr_specs = [_sample_bg_variant(sp, rng) for sp in fams["M_train"]]
    m_va_specs = [_sample_bg_variant(sp, rng) for sp in fams["M_val"]]
    id_spec = _sample_bg_variant(fams["test_ID"][0], rng)
    ood_sh_specs = [_sample_bg_variant(sp, rng) for sp in fams["test_OOD_shape"]]
    ood_th_specs = [_sample_bg_variant(sp, rng) for sp in fams["test_OOD_thick"]]
    ood_rot_specs = [_sample_bg_variant(sp, rng) for sp in fams["test_OOD_rot"]]

    t_prep = time.perf_counter()
    print("[Step 1] Preparing 40 3D head states (H0, M_train[16], M_val[10], test_ID[1], OOD_shape[6], OOD_thick[6])...", flush=True)
    st_m_tr = [_prepare_head_state(sp, diel, protos, rmaps, need_brain_adj=True) for sp in m_tr_specs]
    st_m_va = [_prepare_head_state(sp, diel, protos, rmaps, need_brain_adj=True) for sp in m_va_specs]
    st_id = [_prepare_head_state(id_spec, diel, protos, rmaps, need_brain_adj=False)]
    st_ood_sh = [_prepare_head_state(sp, diel, protos, rmaps, need_brain_adj=False) for sp in ood_sh_specs]
    st_ood_th = [_prepare_head_state(sp, diel, protos, rmaps, need_brain_adj=False) for sp in ood_th_specs]
    dummy_rot = [_build_dummy_state_for_rng(sp) for sp in ood_rot_specs]
    t_prep_s = time.perf_counter() - t_prep
    print(f"  Prep done in {t_prep_s:.1f}s", flush=True)

    # Exact item sampling order matching run_3d_experiment.py
    test_xyz_list = []
    split_items: Dict[str, List[Tuple[dict, dict]]] = {}

    def _fill_test(sname: str, states: List[dict], n_les: int, n_null: int, tags: Optional[List[str]] = None) -> None:
        lst = []
        for i in range(n_les):
            st = states[i % len(states)]
            tg = tags[i % len(tags)] if tags else sname
            it = _sample_lesion(st, tg, rng, None)
            lst.append((st, it))
            test_xyz_list.append((it["cx_mm"], it["cy_mm"], it["cz_mm"]))
        for i in range(n_null):
            st = states[i % len(states)]
            tg = tags[i % len(tags)] if tags else sname
            lst.append((st, _sample_null(st, tg, rng)))
        split_items[sname] = lst

    _fill_test("test_ID", st_id, 60, 40)
    _fill_test("test_OOD_shape", st_ood_sh, 60, 40)
    _fill_test("test_OOD_thick", st_ood_th, 60, 60)
    rot_tags = [st["spec"].split for st in dummy_rot]
    _fill_test("test_OOD_rot", dummy_rot, 50, 35, tags=rot_tags)
    forbidden_xyz = np.asarray(test_xyz_list, dtype=np.float64)

    m_tr_list = []
    for i in range(1200):
        st = st_m_tr[i % len(st_m_tr)]
        m_tr_list.append((st, _sample_lesion(st, "M_train", rng, forbidden_xyz)))
    for i in range(400):
        st = st_m_tr[i % len(st_m_tr)]
        m_tr_list.append((st, _sample_null(st, "M_train", rng)))
    split_items["M_train"] = m_tr_list

    m_va_list = []
    for i in range(400):
        st = st_m_va[i % len(st_m_va)]
        m_va_list.append((st, _sample_lesion(st, "M_val", rng, forbidden_xyz)))
    for i in range(100):
        st = st_m_va[i % len(st_m_va)]
        m_va_list.append((st, _sample_null(st, "M_val", rng)))
    split_items["M_val"] = m_va_list

    # Allocate arrays and solve MW-Born M_train + M_val lesions
    t_mw = time.perf_counter()
    active_splits = ("M_train", "M_val", "test_ID", "test_OOD_shape", "test_OOD_thick")
    data_raw: Dict[str, Dict[str, np.ndarray]] = {}
    for sname in active_splits:
        lst = split_items[sname]
        n = len(lst)
        data_raw[sname] = {
            "opp_unique_d8": np.zeros((n, 192), dtype=np.float64),
            "skip5_d6": np.zeros((n, 384), dtype=np.float64),
            "y_bin": np.array([it["is_anom"] for _, it in lst], dtype=int),
            "y_2cls": np.array([it["y_2cls"] for _, it in lst], dtype=int),
            "p_type": np.array([it["p_type"] for _, it in lst], dtype=object),
            "s8": np.array([it["sector8"] for _, it in lst], dtype=int),
            "q4": np.array([it["quad4"] for _, it in lst], dtype=int),
            "xy_m": np.array([(it["cx_mm"] * 1e-3, it["cy_mm"] * 1e-3) for _, it in lst], dtype=np.float64),
            "shape_id": np.array([it["shape_id"] for _, it in lst], dtype=object),
        }
    for sname in ("M_train", "M_val"):
        for i, (st, it) in enumerate(split_items[sname]):
            if sname == "M_val" and it["is_anom"] == 0:
                continue
            res = _solve_mw_item(st, it, diel)
            data_raw[sname]["opp_unique_d8"][i] = res["opp_unique_d8"]
            data_raw[sname]["skip5_d6"][i] = res["skip5_d6"]
    print(f"  MW-Born/adjoint solved in {time.perf_counter()-t_mw:.1f}s", flush=True)

    # Single-process native multi-threaded Numba exact-NL solves (420 solves total)
    t_nl = time.perf_counter()
    total_nl = 100 + 100 + 100 + 120
    fb_count = 0
    done_nl = 0

    def _tick(lbl: str) -> None:
        nonlocal done_nl
        done_nl += 1
        if done_nl % 60 == 0 or done_nl == total_nl:
            el = time.perf_counter() - t_nl
            rate = el / done_nl
            eta = rate * (total_nl - done_nl)
            print(f"  [NL {done_nl:3d}/{total_nl}] {lbl:14s} elapsed={el:5.1f}s ({rate:.2f} s/solve, ETA={eta:5.1f}s, fb={fb_count})", flush=True)

    print(f"[Step 2] Running {total_nl} exact-NL 3D FVM solves (single_process_numba_prange)...", flush=True)
    for i, (st, it) in enumerate(split_items["M_val"]):
        if it["is_anom"] == 0:
            res, fb = _solve_exact_nl_item(st, it, diel, protos, rmaps)
            fb_count += int(fb)
            data_raw["M_val"]["opp_unique_d8"][i] = res["opp_unique_d8"]
            data_raw["M_val"]["skip5_d6"][i] = res["skip5_d6"]
            _tick("M_val_null")
    for sname in ("test_ID", "test_OOD_shape", "test_OOD_thick"):
        for i, (st, it) in enumerate(split_items[sname]):
            res, fb = _solve_exact_nl_item(st, it, diel, protos, rmaps)
            fb_count += int(fb)
            data_raw[sname]["opp_unique_d8"][i] = res["opp_unique_d8"]
            data_raw[sname]["skip5_d6"][i] = res["skip5_d6"]
            _tick(sname)
    t_nl_s = time.perf_counter() - t_nl
    print(f"  Exact-NL done in {t_nl_s:.1f}s ({t_nl_s/total_nl:.2f} s/solve, fb={fb_count})", flush=True)

    # Projectors H0_r32 & Ens_M_r32
    projs: Dict[str, Dict[str, ProjectorSpec]] = {p: {} for p in PROTOCOLS}
    for p in PROTOCOLS:
        U0, s0, _ = np.linalg.svd(st_h0["F_nuis"][p], full_matrices=False)
        projs[p]["H0_r32"] = ProjectorSpec("H0_r32", "hard", U0[:, :32].copy(), s0[:32].copy(), 0.0, 32.0, "H0_only")
        F_m = np.hstack([st["F_nuis"][p] for st in st_m_tr]) / np.sqrt(len(st_m_tr))
        Um, sm, _ = np.linalg.svd(F_m, full_matrices=False)
        projs[p]["Ens_M_r32"] = ProjectorSpec("Ens_M_r32", "hard", Um[:, :32].copy(), sm[:32].copy(), 0.0, 32.0, "Ens_M_train16")

    # Variant definitions
    # (name, train_bin_mode, val_bin_mode, use_wn_aug, use_std_scaler, snrs_allowed)
    variants = [
        ("C0_baseline",          "balanced",   "unweighted", False, False, (71.0, 78.0)),
        ("C1a_unweighted_3to1",  "unweighted", "unweighted", False, False, (78.0,)),
        ("C1b_bal_train_val",    "balanced",   "balanced",   False, False, (71.0, 78.0)),
        ("C2_wn_null_aug",       "balanced",   "unweighted", True,  False, (71.0, 78.0)),
        ("C3_bal_plus_wn",       "balanced",   "balanced",   True,  False, (71.0, 78.0)),
        ("C4_wn_plus_std",       "balanced",   "unweighted", True,  True,  (71.0, 78.0)),
        ("C5_bal_wn_plus_std",   "balanced",   "balanced",   True,  True,  (71.0, 78.0)),
    ]

    yb_tr = data_raw["M_train"]["y_bin"]
    c2_tr = data_raw["M_train"]["y_2cls"]
    s8_tr = data_raw["M_train"]["s8"]
    q4_tr = data_raw["M_train"]["q4"]
    xy_tr_m = data_raw["M_train"]["xy_m"]
    xy_tr_n = xy_tr_m / R_REF_MEAN_M

    yb_va = data_raw["M_val"]["y_bin"]
    c2_va = data_raw["M_val"]["y_2cls"]
    s8_va = data_raw["M_val"]["s8"]
    q4_va = data_raw["M_val"]["q4"]
    xy_va_m = data_raw["M_val"]["xy_m"]
    xy_va_n = xy_va_m / R_REF_MEAN_M
    va_null_sids = data_raw["M_val"]["shape_id"][yb_va == 0]

    summary_rows: List[dict] = []
    sweep_rows: List[dict] = []
    saved_logit_rows: List[dict] = []
    repro_check: Dict[str, Any] = {}

    t_train = time.perf_counter()
    print("[Step 3] Running bias-fix ablation grid (52 SharedEquivCircCNN H=8 fits)...", flush=True)
    for proto in PROTOCOLS:
        for pp_name in ("H0_r32", "Ens_M_r32"):
            proj = projs[proto][pp_name]
            Xp = {sn: proj.apply(data_raw[sn][proto]) for sn in active_splits}

            for snr_db in SNRS_DB:
                # Exact RNG sequence matching run_3d_experiment.py & run_diag.py!
                nrng = np.random.default_rng(
                    SEED + int(snr_db) * 100 + (0 if proto == "opp_unique_d8" else 31) + (0 if pp_name == "H0_r32" else 7)
                )
                Xtr = add_white_noise(Xp["M_train"], snr_db, nrng)
                Xva = add_white_noise(Xp["M_val"], snr_db, nrng)
                X_id_mc = [add_white_noise(Xp["test_ID"], snr_db, nrng) for _ in range(N_MC_TEST)]
                X_sh_mc = [add_white_noise(Xp["test_OOD_shape"], snr_db, nrng) for _ in range(N_MC_TEST)]
                X_th_mc = [add_white_noise(Xp["test_OOD_thick"], snr_db, nrng) for _ in range(N_MC_TEST)]

                # Deterministic white-noise probe (n=200) and norm-sweep base noise draws
                prng = np.random.default_rng(
                    SEED + 55555 + int(snr_db) + (0 if proto == "opp_unique_d8" else 13) + (0 if pp_name == "H0_r32" else 3)
                )
                X_white = add_white_noise(np.zeros((200, Xtr.shape[1]), dtype=np.float64), snr_db, prng)
                base_va_nl = Xp["M_val"][yb_va == 0]
                sweep_raw = {
                    sc_f: add_white_noise(
                        base_va_nl * sc_f, snr_db, np.random.default_rng(SEED + 777 + int(sc_f * 100))
                    )
                    for sc_f in NORM_SWEEP_SCALES
                }

                # Deterministic WN null anchors (generated strictly from M_train_null!)
                arng = np.random.default_rng(
                    SEED + 8888 + int(snr_db) + (0 if proto == "opp_unique_d8" else 19) + (0 if pp_name == "H0_r32" else 5)
                )
                X_wn_aug = _build_wn_null_aug(Xp["M_train"][yb_tr == 0], snr_db, arng)
                n_aug = len(X_wn_aug)
                Xtr_with_wn = np.vstack([Xtr, X_wn_aug])
                yb_tr_wn = np.concatenate([yb_tr, np.zeros(n_aug, dtype=int)])
                c2_tr_wn = np.concatenate([c2_tr, -np.ones(n_aug, dtype=int)])
                s8_tr_wn = np.concatenate([s8_tr, -np.ones(n_aug, dtype=int)])
                q4_tr_wn = np.concatenate([q4_tr, -np.ones(n_aug, dtype=int)])
                xy_tr_m_wn = np.vstack([xy_tr_m, np.zeros((n_aug, 2), dtype=np.float64)])
                xy_tr_n_wn = np.vstack([xy_tr_n, np.zeros((n_aug, 2), dtype=np.float64)])

                for vname, tr_mode, va_mode, use_wn, use_std, snrs_ok in variants:
                    if snr_db not in snrs_ok:
                        continue
                    t_v = time.perf_counter()
                    if use_wn:
                        Xtr_c, yb_c, c2_c, s8_c, q4_c, xym_c, xyn_c = (
                            Xtr_with_wn, yb_tr_wn, c2_tr_wn, s8_tr_wn, q4_tr_wn, xy_tr_m_wn, xy_tr_n_wn
                        )
                    else:
                        Xtr_c, yb_c, c2_c, s8_c, q4_c, xym_c, xyn_c = (
                            Xtr, yb_tr, c2_tr, s8_tr, q4_tr, xy_tr_m, xy_tr_n
                        )

                    scaler: Optional[StandardScaler] = None
                    if use_std:
                        scaler = StandardScaler().fit(Xtr_c)
                        xf = scaler.transform
                    else:
                        xf = lambda a: a

                    Rtr = make_ring_tensor(xf(Xtr_c), proto, normalize_l2=False)
                    Rva = make_ring_tensor(xf(Xva), proto, normalize_l2=False)
                    R_zero = make_ring_tensor(xf(np.zeros((1, Xtr.shape[1]), dtype=np.float64)), proto, normalize_l2=False)
                    R_white = make_ring_tensor(xf(X_white), proto, normalize_l2=False)

                    net = SharedEquivCircCNN(24, hidden_ch=8, Hh=8, k=3, include_xy=True, seed=SEED)
                    hist, pos_wb_tr, pos_wb_va = fit_circ_cnn_custom(
                        net, Rtr, yb_c, c2_c, s8_c, xyn_c,
                        Rva, yb_va, c2_va, s8_va, xy_va_n,
                        train_bin_mode=tr_mode, val_bin_mode=va_mode,
                        epochs=75, batch_size=64, lr=4e-3, weight_decay=5e-4, seed=SEED,
                    )
                    best_ep = int(min(hist, key=lambda h: h["val_loss"])["epoch"])

                    # Zero-input & white-noise probes
                    logit_zero = float(_raw_logits_bin(net, R_zero)[0])
                    prob_zero = float(_sigmoid(np.array([logit_zero]))[0])
                    lg_white = _raw_logits_bin(net, R_white)
                    p_white = _sigmoid(lg_white)

                    # Validation null threshold calibration (strictly on M_val nulls!)
                    va_lg = _raw_logits_bin(net, Rva)
                    va_p = _sigmoid(va_lg)
                    ths = fit_null_thresholds(va_p[yb_va == 0], va_null_sids, alpha=0.05)

                    # Norm sweep (recorded for all variants at 78 dB & C0/C2/C3/C5 at 71 dB)
                    if snr_db == 78.0 or vname in ("C0_baseline", "C2_wn_null_aug", "C3_bal_plus_wn", "C5_bal_wn_plus_std"):
                        for sc_f in NORM_SWEEP_SCALES:
                            Rs = make_ring_tensor(xf(sweep_raw[sc_f]), proto, normalize_l2=False)
                            lg_s = _raw_logits_bin(net, Rs)
                            p_s = _sigmoid(lg_s)
                            sweep_rows.append({
                                "variant": vname, "protocol": proto, "projector": pp_name, "snr_db": snr_db,
                                "scale_factor": sc_f,
                                "norm_p50_raw": round(float(np.median(np.linalg.norm(sweep_raw[sc_f], axis=1))), 6),
                                "logit_p50": round(float(np.median(lg_s)), 4),
                                "prob_p50": round(float(np.median(p_s)), 5),
                                "fpr_at_val_th95": round(float(np.mean(p_s >= float(ths["val_th_95"]))), 5),
                                "fpr_at_shape_max95": round(float(np.mean(p_s >= float(ths["shape_max95_Mval"]))), 5),
                            })

                    # Evaluate M_train, M_val, test_ID (20 MC), test_OOD_shape (20 MC), test_OOD_thick (20 MC)
                    th_v95 = float(ths["val_th_95"])
                    th_conf = float(ths["conformal_95"])
                    th_smax = float(ths["shape_max95_Mval"])
                    wn_fpr_v95 = float(np.mean(p_white >= th_v95))
                    wn_fpr_smax = float(np.mean(p_white >= th_smax))

                    m_tr, tr_lg = _eval_full_head_outputs(net, Rtr, yb_c, c2_c, s8_c, q4_c, xym_c, th_v95)
                    m_va, _ = _eval_full_head_outputs(net, Rva, yb_va, c2_va, s8_va, q4_va, xy_va_m, th_v95, neg_sids=va_null_sids)

                    # Precompute MC logits & metrics once per split
                    split_mc_cache: Dict[str, Tuple[List[dict], List[np.ndarray], np.ndarray]] = {}
                    for sname, mc_xs in [("test_ID", X_id_mc), ("test_OOD_shape", X_sh_mc), ("test_OOD_thick", X_th_mc)]:
                        ds = data_raw[sname]
                        nsids = ds["shape_id"][ds["y_bin"] == 0] if sname != "test_ID" else None
                        ms_list, lg_list = [], []
                        for xmc in mc_xs:
                            Rmc = make_ring_tensor(xf(xmc), proto, normalize_l2=False)
                            mm, lgm = _eval_full_head_outputs(
                                net, Rmc, ds["y_bin"], ds["y_2cls"], ds["s8"], ds["q4"], ds["xy_m"], th_v95, neg_sids=nsids
                            )
                            ms_list.append(mm)
                            lg_list.append(lgm)
                        split_mc_cache[sname] = (ms_list, lg_list, ds["y_bin"])

                    common_meta = {
                        "variant": vname, "protocol": proto, "projector": pp_name, "snr_db": snr_db,
                        "train_bin_mode": tr_mode, "val_bin_mode": va_mode,
                        "pos_wb_train": round(pos_wb_tr, 5), "pos_wb_val": round(pos_wb_va, 5),
                        "n_wn_aug": n_aug if use_wn else 0, "use_std_scaler": int(use_std),
                        "best_ep": best_ep, "input_scale": round(float(net.input_scale), 4),
                        "logit_zero": round(logit_zero, 4), "prob_zero": round(prob_zero, 5),
                        "white_logit_p50": round(float(np.median(lg_white)), 4),
                        "white_prob_p50": round(float(np.median(p_white)), 5),
                        "white_fpr_val95": round(wn_fpr_v95, 5),
                        "white_fpr_smax95": round(wn_fpr_smax, 5),
                        "val_th_95": round(th_v95, 5), "conformal_95": round(th_conf, 5), "shape_max95_Mval": round(th_smax, 5),
                    }

                    # Record M_train, M_val, and test_* rows for val_th_95 + shape_max95_Mval (+ conformal_95 on test_*)
                    for cname, th_u in (("val_th_95", th_v95), ("conformal_95", th_conf), ("shape_max95_Mval", th_smax)):
                        if cname == "val_th_95":
                            for sp_lbl, mobj in (("M_train", m_tr), ("M_val", m_va)):
                                summary_rows.append({
                                    **common_meta, "calibration": cname, "th_used": round(th_u, 5),
                                    "split": sp_lbl, "n_mc": 1, "n_pos": mobj["pos_n"], "n_neg": mobj["neg_n"],
                                    "auroc": round(mobj["auroc"], 5), "recall": round(mobj["recall"], 5),
                                    "actual_spec": round(mobj["actual_spec"], 5),
                                    "sec8": round(mobj["sec8"], 5), "pe_r_med": round(mobj["pe_r_med"], 5),
                                    "bal2": round(mobj["bal2"], 5),
                                })
                        for sname in ("test_ID", "test_OOD_shape", "test_OOD_thick"):
                            ms_list, lg_list, yb_s = split_mc_cache[sname]
                            if cname == "val_th_95":
                                recs = [m["recall"] for m in ms_list]
                                specs = [m["actual_spec"] for m in ms_list]
                            else:
                                recs = [float(np.mean(_sigmoid(lg[yb_s == 1]) >= th_u)) for lg in lg_list]
                                specs = [float(np.mean(_sigmoid(lg[yb_s == 0]) < th_u)) for lg in lg_list]
                            summary_rows.append({
                                **common_meta, "calibration": cname, "th_used": round(th_u, 5),
                                "split": sname, "n_mc": N_MC_TEST,
                                "n_pos": ms_list[0]["pos_n"], "n_neg": ms_list[0]["neg_n"],
                                "auroc": round(float(np.mean([m["auroc"] for m in ms_list])), 5),
                                "recall": round(float(np.mean(recs)), 5),
                                "actual_spec": round(float(np.mean(specs)), 5),
                                "sec8": round(float(np.mean([m["sec8"] for m in ms_list])), 5),
                                "pe_r_med": round(float(np.mean([m["pe_r_med"] for m in ms_list])), 5),
                                "bal2": round(float(np.mean([m["bal2"] for m in ms_list])), 5),
                            })

                    if vname == "C0_baseline" and snr_db == 78.0:
                        id_ms = split_mc_cache["test_ID"][0]
                        repro_check[f"{proto}__{pp_name}__78dB"] = {
                            "val_th_95": round(th_v95, 5),
                            "conformal_95": round(th_conf, 5),
                            "shape_max95_Mval": round(th_smax, 5),
                            "test_ID_val95_spec": round(float(np.mean([m["actual_spec"] for m in id_ms])), 5),
                            "test_ID_val95_auroc": round(float(np.mean([m["auroc"] for m in id_ms])), 5),
                            "logit_zero": round(logit_zero, 4),
                            "prob_zero": round(prob_zero, 5),
                            "white78_fpr_val95": round(wn_fpr_v95, 5),
                        }

                    # Save compact mc0 raw logits at 78 dB (summary rows for white noise + ID/thick nulls/pos)
                    if snr_db == 78.0:
                        save_groups = [
                            ("M_val_null", va_lg[yb_va == 0]),
                            ("test_ID_null_mc0", split_mc_cache["test_ID"][1][0][split_mc_cache["test_ID"][2] == 0]),
                            ("test_ID_pos_mc0", split_mc_cache["test_ID"][1][0][split_mc_cache["test_ID"][2] == 1]),
                            ("test_OOD_thick_null_mc0", split_mc_cache["test_OOD_thick"][1][0][split_mc_cache["test_OOD_thick"][2] == 0]),
                            ("pure_white_noise_78dB", lg_white),
                        ]
                        for gname, lgg in save_groups:
                            pg = _sigmoid(lgg)
                            p05, p50, p95 = np.quantile(lgg, [0.05, 0.50, 0.95])
                            saved_logit_rows.append({
                                "variant": vname, "protocol": proto, "projector": pp_name, "snr_db": snr_db,
                                "group": gname, "n": len(lgg),
                                "logit_min": round(float(np.min(lgg)), 4),
                                "logit_p05": round(float(p05), 4),
                                "logit_p50": round(float(p50), 4),
                                "logit_p95": round(float(p95), 4),
                                "logit_max": round(float(np.max(lgg)), 4),
                                "prob_p50": round(float(np.median(pg)), 5),
                                "frac_ge_val95": round(float(np.mean(pg >= th_v95)), 5),
                                "frac_ge_smax95": round(float(np.mean(pg >= th_smax)), 5),
                                "val_th_95": round(th_v95, 5),
                                "shape_max95_Mval": round(th_smax, 5),
                            })

                    print(
                        f"  [{proto[:4]} {pp_name:9s} {snr_db:.0f}dB] {vname:20s} "
                        f"p0={prob_zero:.3f} wnFPR={wn_fpr_v95:.3f} "
                        f"ID_Spec={float(np.mean([m['actual_spec'] for m in split_mc_cache['test_ID'][0]])):.3f} "
                        f"Th_AUC={float(np.mean([m['auroc'] for m in split_mc_cache['test_OOD_thick'][0]])):.4f} "
                        f"({time.perf_counter()-t_v:.1f}s)",
                        flush=True,
                    )

    t_train_s = time.perf_counter() - t_train
    _write_csv(OUT_DIR / "results" / "bias_fix_summary.csv", summary_rows)
    _write_csv(OUT_DIR / "results" / "bias_fix_norm_sweep.csv", sweep_rows)
    _write_csv(OUT_DIR / "results" / "bias_fix_saved_logits.csv", saved_logit_rows)

    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    total_s = time.perf_counter() - t0
    metrics = {
        "scope_labels": [
            "3D_PARAMETRIC_4LAYER_FVM_CEM",
            "VOXEL_SPACING_5.0MM",
            "3888381_MSH_NOT_PRESENT_LOCALLY",
            "SYNTHETIC_MULTI_ANATOMY_PROXIES",
            "DESKTOP_CPU_TIMING_ONLY",
        ],
        "seed": SEED,
        "has_numba": HAS_NUMBA,
        "parallel_mode": "single_process_numba_prange",
        "fit_parity_max_diff": pdiff,
        "n_exact_nl_solves": total_nl,
        "fallback_count": fb_count,
        "wall_time_prep_s": round(t_prep_s, 2),
        "wall_time_nl_s": round(t_nl_s, 2),
        "wall_time_train_s": round(t_train_s, 2),
        "wall_time_total_s": round(total_s, 2),
        "max_rss_mib": round(rss_mib, 1),
        "wn_aug_config": {
            "scales": list(WN_AUG_SCALES),
            "per_scale": WN_AUG_PER_SCALE,
            "total_aug_nulls": len(WN_AUG_SCALES) * WN_AUG_PER_SCALE,
            "frac_of_orig_mtrain_nulls": round(len(WN_AUG_SCALES) * WN_AUG_PER_SCALE / 400.0, 4),
        },
        "source_code_finding_pos_weight_bin": (
            "VERIFIED: src/circ_cnn_shared.py:834 and opsiC_common.py:448 already use "
            "pos_weight_bin = n_neg/n_pos = 1/3 (1:1 balanced BCE on M_train); "
            "M_val checkpointing used pos_weight_bin = 1.0 (4:1)."
        ),
        "n_unique": {
            "M_train_anom": 1200, "M_train_null_orig": 400, "M_train_wn_aug_added": 81,
            "M_val_anom": 400, "M_val_null_exact_nl": 100,
            "test_ID_anom": 60, "test_ID_null": 40,
            "test_OOD_shape_anom": 60, "test_OOD_shape_null": 40,
            "test_OOD_thick_anom": 60, "test_OOD_thick_null": 60,
            "white_noise_probe_n": 200,
            "n_mc_test": N_MC_TEST,
        },
        "chance_baselines": {"binary_auroc": 0.5, "2class_bal_acc": 0.5, "sector8": 0.125, "quad4": 0.25},
        "repro_check_C0_78dB": repro_check,
    }
    (OUT_DIR / "results" / "stage3d_low_norm_bias_fix_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"\n[DONE] wall={total_s:.1f}s ({total_s/60:.2f} min), max_RSS={rss_mib:.1f} MiB, fb={fb_count}", flush=True)
    print(json.dumps(repro_check, indent=2), flush=True)


if __name__ == "__main__":
    main()
