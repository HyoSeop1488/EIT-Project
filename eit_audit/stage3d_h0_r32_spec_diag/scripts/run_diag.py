"""Targeted diagnostic: root-cause H0_r32 @ 78 dB test_ID specificity collapse (cb3ac82).

Read-only reuse of `src/` and `eit_audit/stage3d_multi_anatomy_3d_fvm_check/scripts/`.
Writes ONLY inside `eit_audit/stage3d_h0_r32_spec_diag/`.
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
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent
PREV_SCRIPTS = ROOT / "eit_audit" / "stage3d_multi_anatomy_3d_fvm_check" / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PREV_SCRIPTS))

from common3d import (
    LBL_BRAIN,
    PROTOCOLS,
    SPACING_MM,
    Head3DSpec,
    build_3d_head_grid,
    build_rel_order_maps,
    extract_rel_protocols,
    head3d_gammas,
    load_dielectric_config,
)
from run_3d_experiment import (
    A_ELEC_M2,
    H0_BASE,
    N_MC_TEST,
    PAIRS_REL,
    R_REF_MEAN_M,
    RHO_MAX,
    RHO_MIN,
    SEED,
    SIGMA_T_MM,
    SIGMA_Z_MM,
    _prepare_head_state,
    _sample_bg_variant,
    _sample_lesion,
    _sample_null,
    _solve_exact_nl_item,
    _solve_mw_item,
    add_white_noise,
    make_head_families,
)
from src.circ_cnn_shared import (
    SharedEquivCircCNN,
    _roc_auc_binary,
    _sigmoid,
    evaluate_threshold_diagnostics,
    fit_null_thresholds,
    make_ring_tensor,
)
from src.fvm3d_cem import (
    HAS_NUMBA,
    build_protocols,
    make_sphere_mask_brain,
)
from src.robust_pperp import ProjectorSpec

N_EXACT_NL_MTR_NULLS = 80  # 5 per M_train head across all 16 heads (native single-process Numba)


def _qstats(arr: np.ndarray) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    p05, p50, p95 = np.quantile(a, [0.05, 0.50, 0.95])
    return {
        "min": float(np.min(a)),
        "p05": float(p05),
        "p50": float(p50),
        "p95": float(p95),
        "max": float(np.max(a)),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
    }


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1, keepdims=True)
    nb = float(np.linalg.norm(b))
    if nb <= 1e-18:
        return np.zeros(a.shape[:-1], dtype=np.float64)
    return (a @ b) / np.maximum(na[..., 0] * nb, 1e-18)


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
    """Grid-only state for RNG parity with cb3ac82 on splits not solved here."""
    grid, _, _, z_belt_mm, _ = build_3d_head_grid(spec, spacing_mm=SPACING_MM)
    return {"spec": spec, "grid": grid, "z_belt_mm": z_belt_mm}


def _train_and_eval_variant(
    name: str,
    proto: str,
    pp_name: str,
    snr_db: float,
    Xtr: np.ndarray,
    yb_tr: np.ndarray,
    c2_tr: np.ndarray,
    s8_tr: np.ndarray,
    xy_tr_n: np.ndarray,
    Xva: np.ndarray,
    yb_va: np.ndarray,
    c2_va: np.ndarray,
    s8_va: np.ndarray,
    xy_va_n: np.ndarray,
    va_null_sids: np.ndarray,
    X_id_mc: List[np.ndarray],
    yb_id: np.ndarray,
    X_th_mc: List[np.ndarray],
    yb_th: np.ndarray,
    th_null_sids: np.ndarray,
    *,
    normalize_l2: bool = False,
    use_std_scaler: bool = False,
    scaler_fit_on: str = "all",
    save_raw: bool = False,
) -> Tuple[List[dict], dict, SharedEquivCircCNN, Optional[StandardScaler]]:
    """Train SharedEquivCircCNN(H=8) under a single ablation config and return diagnostics."""
    scaler = None
    if use_std_scaler:
        fit_X = Xtr if scaler_fit_on == "all" else Xtr[yb_tr == 1]
        scaler = StandardScaler().fit(fit_X)
        Xtr_u = scaler.transform(Xtr)
        Xva_u = scaler.transform(Xva)
        X_id_u = [scaler.transform(x) for x in X_id_mc]
        X_th_u = [scaler.transform(x) for x in X_th_mc]
    else:
        Xtr_u, Xva_u, X_id_u, X_th_u = Xtr, Xva, X_id_mc, X_th_mc

    Rtr = make_ring_tensor(Xtr_u, proto, normalize_l2=normalize_l2)
    Rva = make_ring_tensor(Xva_u, proto, normalize_l2=normalize_l2)

    net = SharedEquivCircCNN(24, hidden_ch=8, Hh=8, k=3, include_xy=True, seed=SEED)
    hist = net.fit(
        Rtr, yb_tr, c2_tr, s8_tr, xy_tr_n,
        Rva, yb_va, c2_va, s8_va, xy_va_n,
        epochs=75, batch_size=64, lr=4e-3, weight_decay=5e-4,
        w_bin=1.0, w_2cls=0.6, w_s8=0.7, w_xy=0.8, seed=SEED,
    )
    best_ep = int(min(hist, key=lambda h: h["val_loss"])["epoch"])

    va_logits = _raw_logits_bin(net, Rva)
    va_probs = _sigmoid(va_logits)
    ths = fit_null_thresholds(va_probs[yb_va == 0], va_null_sids, alpha=0.05)

    # Zero-input and white-noise probes (computed on same input transform!)
    x_zero = np.zeros((1, Xtr.shape[1]), dtype=np.float64)
    x_zero_u = scaler.transform(x_zero) if scaler is not None else x_zero
    R_zero = make_ring_tensor(x_zero_u, proto, normalize_l2=normalize_l2)
    logit_zero = float(_raw_logits_bin(net, R_zero)[0])
    prob_zero = float(_sigmoid(np.array([logit_zero]))[0])

    # Evaluate M_val + test_ID (20 MC) + test_OOD_thick (20 MC) via src.circ_cnn_shared!
    rows = []
    id_mc_probs = []
    id_mc_logits = []
    th_mc_probs = []
    th_mc_logits = []
    for x in X_id_u:
        R = make_ring_tensor(x, proto, normalize_l2=normalize_l2)
        lg = _raw_logits_bin(net, R)
        id_mc_logits.append(lg)
        id_mc_probs.append(_sigmoid(lg))
    for x in X_th_u:
        R = make_ring_tensor(x, proto, normalize_l2=normalize_l2)
        lg = _raw_logits_bin(net, R)
        th_mc_logits.append(lg)
        th_mc_probs.append(_sigmoid(lg))

    for cname in ("val_th_95", "conformal_95", "shape_max95_Mval"):
        th_u = float(ths[cname])
        d_va = evaluate_threshold_diagnostics(
            va_probs[yb_va == 1], va_probs[yb_va == 0], th_u, neg_shape_ids=va_null_sids, return_raw_scores=False
        )
        rows.append({
            "variant": name, "protocol": proto, "projector": pp_name, "snr_db": snr_db,
            "calibration": cname, "th_val": round(th_u, 5), "split": "M_val", "n_mc": 1,
            "n_pos": d_va["n_pos"], "n_neg": d_va["n_neg"],
            "auroc": round(d_va["auroc"], 5), "recall": round(d_va["recall"], 5), "actual_spec": round(d_va["spec"], 5),
            "best_ep": best_ep, "input_scale": round(net.input_scale, 3),
            "logit_zero": round(logit_zero, 4), "prob_zero": round(prob_zero, 5),
        })
        for sname, mc_ps, nsids in [("test_ID", id_mc_probs, None), ("test_OOD_thick", th_mc_probs, th_null_sids)]:
            yb_s = yb_id if sname == "test_ID" else yb_th
            diags = [
                evaluate_threshold_diagnostics(
                    p[yb_s == 1], p[yb_s == 0], th_u, neg_shape_ids=nsids, return_raw_scores=False
                )
                for p in mc_ps
            ]
            rows.append({
                "variant": name, "protocol": proto, "projector": pp_name, "snr_db": snr_db,
                "calibration": cname, "th_val": round(th_u, 5), "split": sname, "n_mc": len(diags),
                "n_pos": diags[0]["n_pos"], "n_neg": diags[0]["n_neg"],
                "auroc": round(float(np.mean([d["auroc"] for d in diags])), 5),
                "recall": round(float(np.mean([d["recall"] for d in diags])), 5),
                "actual_spec": round(float(np.mean([d["spec"] for d in diags])), 5),
                "best_ep": best_ep, "input_scale": round(net.input_scale, 3),
                "logit_zero": round(logit_zero, 4), "prob_zero": round(prob_zero, 5),
            })

    extra = {
        "ths": ths,
        "best_ep": best_ep,
        "input_scale": float(net.input_scale),
        "logit_zero": logit_zero,
        "prob_zero": prob_zero,
        "tr_logits": _raw_logits_bin(net, Rtr),
        "va_logits": va_logits,
        "id_mc_logits": id_mc_logits,
        "th_mc_logits": th_mc_logits,
    } if save_raw else {
        "ths": ths,
        "best_ep": best_ep,
        "input_scale": float(net.input_scale),
        "logit_zero": logit_zero,
        "prob_zero": prob_zero,
    }
    return rows, extra, net, scaler


def main() -> None:
    t0 = time.perf_counter()
    for sub in ("results", "plots", "logs"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    print(f"[Start] HAS_NUMBA={HAS_NUMBA}, native_threads (no fork), N_EXACT_NL_MTR_NULLS={N_EXACT_NL_MTR_NULLS}, SEED={SEED}", flush=True)

    rng = np.random.default_rng(SEED)
    diel = load_dielectric_config()
    protos = build_protocols(PROTOCOLS, n_el=16)
    rmaps = build_rel_order_maps(protos)
    fams = make_head_families(rng)

    # Exact RNG parity with run_3d_experiment.py!
    st_h0 = _prepare_head_state(fams["H0"][0], diel, protos, rmaps, need_brain_adj=True)
    m_tr_specs = [_sample_bg_variant(sp, rng) for sp in fams["M_train"]]
    m_va_specs = [_sample_bg_variant(sp, rng) for sp in fams["M_val"]]
    id_spec = _sample_bg_variant(fams["test_ID"][0], rng)
    ood_sh_specs = [_sample_bg_variant(sp, rng) for sp in fams["test_OOD_shape"]]
    ood_th_specs = [_sample_bg_variant(sp, rng) for sp in fams["test_OOD_thick"]]
    ood_rot_specs = [_sample_bg_variant(sp, rng) for sp in fams["test_OOD_rot"]]

    t_prep = time.perf_counter()
    print("[Step 1] Preparing H0, M_train(16), M_val(10) adjoint states + test_ID(1), test_OOD_thick(6)...", flush=True)
    st_m_tr = [_prepare_head_state(sp, diel, protos, rmaps, need_brain_adj=True) for sp in m_tr_specs]
    st_m_va = [_prepare_head_state(sp, diel, protos, rmaps, need_brain_adj=True) for sp in m_va_specs]
    st_id = [_prepare_head_state(id_spec, diel, protos, rmaps, need_brain_adj=False)]
    st_ood_th = [_prepare_head_state(sp, diel, protos, rmaps, need_brain_adj=False) for sp in ood_th_specs]
    dummy_sh = [_build_dummy_state_for_rng(sp) for sp in ood_sh_specs]
    dummy_rot = [_build_dummy_state_for_rng(sp) for sp in ood_rot_specs]
    t_prep_s = time.perf_counter() - t_prep
    print(f"  Prep done in {t_prep_s:.1f}s (ID bg_variant: wm={id_spec.wm_scale:.4f}, sk={id_spec.skull_scale:.4f}, sc={id_spec.scalp_scale:.4f}, csf={id_spec.csf_scale:.4f}, z={id_spec.z_scale:.4f})", flush=True)

    # Exact item sampling order matching run_3d_experiment.py
    test_xyz_list = []
    split_items: Dict[str, List[Tuple[dict, dict]]] = {}

    def _fill_test(sname: str, states: List[dict], n_les: int, n_null: int, tags: Optional[List[str]] = None):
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
    _fill_test("test_OOD_shape", dummy_sh, 60, 40)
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

    # Solve MW-Born M_train & M_val lesions + adjoint M_train nulls synchronously (fast!)
    t_mw = time.perf_counter()
    data_raw: Dict[str, Dict[str, np.ndarray]] = {}
    for sname in ("M_train", "M_val", "test_ID", "test_OOD_thick"):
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
        lst = split_items[sname]
        for i, (st, it) in enumerate(lst):
            if sname == "M_val" and it["is_anom"] == 0:
                continue
            res = _solve_mw_item(st, it, diel)
            data_raw[sname]["opp_unique_d8"][i] = res["opp_unique_d8"]
            data_raw[sname]["skip5_d6"][i] = res["skip5_d6"]
    print(f"  MW-Born/adjoint solved in {time.perf_counter()-t_mw:.1f}s", flush=True)

    # Single-process native multi-threaded Numba exact-NL solves (zero fork deadlock!):
    #   - M_val nulls: 100
    #   - test_ID: 100 (60 les + 40 null)
    #   - test_OOD_thick: 120 (60 les + 60 null)
    #   - Factor B: 80 M_train nulls (5 per M_train head across all 16 heads)
    #   - Factor C: 40 H0 nominal nulls (exact same perturbations as test_ID nulls!)
    t_nl = time.perf_counter()
    mtr_null_sub_offsets = np.array([h + 16 * k for k in range(5) for h in range(16)], dtype=int)
    mtr_null_sub_offsets.sort()
    assert len(mtr_null_sub_offsets) == N_EXACT_NL_MTR_NULLS

    id_null_items = [it for _, it in split_items["test_ID"] if it["is_anom"] == 0]
    total_nl = 100 + 100 + 120 + N_EXACT_NL_MTR_NULLS + len(id_null_items)
    mtr_nl_nulls = {p: np.zeros((N_EXACT_NL_MTR_NULLS, 192 if p == "opp_unique_d8" else 384), dtype=np.float64) for p in PROTOCOLS}
    h0_nom_nulls = {p: np.zeros((len(id_null_items), 192 if p == "opp_unique_d8" else 384), dtype=np.float64) for p in PROTOCOLS}
    fb_count = 0
    done_nl = 0

    def _tick(label: str) -> None:
        nonlocal done_nl
        done_nl += 1
        if done_nl % 40 == 0 or done_nl == total_nl:
            el = time.perf_counter() - t_nl
            rate = el / done_nl
            eta = rate * (total_nl - done_nl)
            print(f"  [NL {done_nl:3d}/{total_nl}] {label:16s} elapsed={el:5.1f}s ({rate:.2f} s/solve, ETA={eta:5.1f}s, fb={fb_count})", flush=True)

    print(f"[Step 2] Running {total_nl} exact-NL 3D FVM solves (single-process multi-threaded Numba)...", flush=True)
    for i, (st, it) in enumerate(split_items["M_val"]):
        if it["is_anom"] == 0:
            res, fb = _solve_exact_nl_item(st, it, diel, protos, rmaps)
            fb_count += int(fb)
            data_raw["M_val"]["opp_unique_d8"][i] = res["opp_unique_d8"]
            data_raw["M_val"]["skip5_d6"][i] = res["skip5_d6"]
            _tick("M_val_null")
    for i, (st, it) in enumerate(split_items["test_ID"]):
        res, fb = _solve_exact_nl_item(st, it, diel, protos, rmaps)
        fb_count += int(fb)
        data_raw["test_ID"]["opp_unique_d8"][i] = res["opp_unique_d8"]
        data_raw["test_ID"]["skip5_d6"][i] = res["skip5_d6"]
        _tick("test_ID")
    for i, (st, it) in enumerate(split_items["test_OOD_thick"]):
        res, fb = _solve_exact_nl_item(st, it, diel, protos, rmaps)
        fb_count += int(fb)
        data_raw["test_OOD_thick"]["opp_unique_d8"][i] = res["opp_unique_d8"]
        data_raw["test_OOD_thick"]["skip5_d6"][i] = res["skip5_d6"]
        _tick("test_OOD_thick")
    for k, off in enumerate(mtr_null_sub_offsets):
        st, it = split_items["M_train"][1200 + int(off)]
        res, fb = _solve_exact_nl_item(st, it, diel, protos, rmaps)
        fb_count += int(fb)
        mtr_nl_nulls["opp_unique_d8"][k] = res["opp_unique_d8"]
        mtr_nl_nulls["skip5_d6"][k] = res["skip5_d6"]
        _tick("M_train_nl_null")
    for j, it in enumerate(id_null_items):
        res, fb = _solve_exact_nl_item(st_h0, it, diel, protos, rmaps)
        fb_count += int(fb)
        h0_nom_nulls["opp_unique_d8"][j] = res["opp_unique_d8"]
        h0_nom_nulls["skip5_d6"][j] = res["skip5_d6"]
        _tick("H0_nom_null")
    t_nl_s = time.perf_counter() - t_nl
    n_exact_nl_solves = total_nl
    print(f"  Exact-NL solves done in {t_nl_s:.1f}s ({t_nl_s/total_nl:.2f} s/solve, fallbacks={fb_count})", flush=True)

    # Build H0_r32 and Ens_M_r32 projectors identically to run_3d_experiment.py
    projs: Dict[str, Dict[str, ProjectorSpec]] = {p: {} for p in PROTOCOLS}
    for p in PROTOCOLS:
        U0, s0, _ = np.linalg.svd(st_h0["F_nuis"][p], full_matrices=False)
        projs[p]["H0_r32"] = ProjectorSpec("H0_r32", "hard", U0[:, :32].copy(), s0[:32].copy(), 0.0, 32.0, "H0_only")
        F_m = np.hstack([st["F_nuis"][p] for st in st_m_tr]) / np.sqrt(len(st_m_tr))
        Um, sm, _ = np.linalg.svd(F_m, full_matrices=False)
        projs[p]["Ens_M_r32"] = ProjectorSpec("Ens_M_r32", "hard", Um[:, :32].copy(), sm[:32].copy(), 0.0, 32.0, "Ens_M_train16")

    # ------------------------------------------------------------------
    # Step 3: Exact reproduction + Saved logits + Factor A, B, C audits!
    # ------------------------------------------------------------------
    ablation_rows: List[dict] = []
    saved_logit_rows: List[dict] = []
    norm_cos_rows: List[dict] = []
    factor_b_parity: List[dict] = []
    factor_c_summary: List[dict] = []
    norm_sweep_probe: List[dict] = []
    repro_summary: Dict[str, Any] = {}
    plot_payload: Dict[str, Any] = {}

    yb_tr = data_raw["M_train"]["y_bin"]
    c2_tr = data_raw["M_train"]["y_2cls"]
    s8_tr = data_raw["M_train"]["s8"]
    xy_tr_n = data_raw["M_train"]["xy_m"] / R_REF_MEAN_M
    yb_va = data_raw["M_val"]["y_bin"]
    c2_va = data_raw["M_val"]["y_2cls"]
    s8_va = data_raw["M_val"]["s8"]
    xy_va_n = data_raw["M_val"]["xy_m"] / R_REF_MEAN_M
    va_null_sids = data_raw["M_val"]["shape_id"][yb_va == 0]
    yb_id = data_raw["test_ID"]["y_bin"]
    yb_th = data_raw["test_OOD_thick"]["y_bin"]
    th_null_sids = data_raw["test_OOD_thick"]["shape_id"][yb_th == 0]

    # Factor B raw adjoint-vs-exact-NL parity across all 160 nulls
    for p in PROTOCOLS:
        adj_sub = data_raw["M_train"][p][1200 + mtr_null_sub_offsets]
        nl_sub = mtr_nl_nulls[p]
        rels = np.linalg.norm(nl_sub - adj_sub, axis=1) / np.maximum(np.linalg.norm(nl_sub, axis=1), 1e-18)
        for pp_name in ("H0_r32", "Ens_M_r32"):
            pr_adj = projs[p][pp_name].apply(adj_sub)
            pr_nl = projs[p][pp_name].apply(nl_sub)
            rels_pr = np.linalg.norm(pr_nl - pr_adj, axis=1) / np.maximum(np.linalg.norm(pr_nl, axis=1), 1e-18)
            factor_b_parity.append({
                "protocol": p, "projector": pp_name, "n": N_EXACT_NL_MTR_NULLS,
                "raw_rel_diff_med": round(float(np.median(rels)), 4),
                "raw_rel_diff_p95": round(float(np.percentile(rels, 95)), 4),
                "post_pperp_rel_diff_med": round(float(np.median(rels_pr)), 4),
                "post_pperp_rel_diff_p95": round(float(np.percentile(rels_pr, 95)), 4),
                "raw_rms_adj_pct": round(float(np.sqrt(np.mean(np.sum(adj_sub ** 2, axis=1))) * 100.0), 5),
                "raw_rms_nl_pct": round(float(np.sqrt(np.mean(np.sum(nl_sub ** 2, axis=1))) * 100.0), 5),
                "post_rms_adj_pct": round(float(np.sqrt(np.mean(np.sum(pr_adj ** 2, axis=1))) * 100.0), 5),
                "post_rms_nl_pct": round(float(np.sqrt(np.mean(np.sum(pr_nl ** 2, axis=1))) * 100.0), 5),
            })

    # Factor C raw H0 nominal vs test_ID bg_variant geometry coupling
    for p in PROTOCOLS:
        raw_h0_nom = h0_nom_nulls[p]
        raw_id_bg = data_raw["test_ID"][p][yb_id == 0]
        raw_va = data_raw["M_val"][p][yb_va == 0]
        raw_tr_adj = data_raw["M_train"][p][yb_tr == 0]
        raw_tr_nl = mtr_nl_nulls[p]
        for pp_name in ("H0_r32", "Ens_M_r32"):
            proj = projs[p][pp_name]
            pr_h0_nom = proj.apply(raw_h0_nom)
            pr_id_bg = proj.apply(raw_id_bg)
            pr_va = proj.apply(raw_va)
            pr_tr_adj = proj.apply(raw_tr_adj)
            pr_tr_nl = proj.apply(raw_tr_nl)
            pr_id_pos = proj.apply(data_raw["test_ID"][p][yb_id == 1])
            pr_th_null = proj.apply(data_raw["test_OOD_thick"][p][yb_th == 0])

            # Difference between test_ID (bg_variant) and H0 (nominal) with identical electrode perturbations
            diff_bg = pr_id_bg - pr_h0_nom
            rms_h0 = float(np.sqrt(np.mean(np.sum(pr_h0_nom ** 2, axis=1))))
            rms_id = float(np.sqrt(np.mean(np.sum(pr_id_bg ** 2, axis=1))))
            rms_diff = float(np.sqrt(np.mean(np.sum(diff_bg ** 2, axis=1))))
            factor_c_summary.append({
                "protocol": p, "projector": pp_name,
                "h0_nom_raw_rms_pct": round(float(np.sqrt(np.mean(np.sum(raw_h0_nom ** 2, axis=1))) * 100.0), 5),
                "id_bgvar_raw_rms_pct": round(float(np.sqrt(np.mean(np.sum(raw_id_bg ** 2, axis=1))) * 100.0), 5),
                "h0_nom_post_rms_pct": round(rms_h0 * 100.0, 5),
                "id_bgvar_post_rms_pct": round(rms_id * 100.0, 5),
                "id_vs_h0_post_mean_offset_pct": round(float(np.linalg.norm(pr_id_bg.mean(axis=0) - pr_h0_nom.mean(axis=0)) * 100.0), 5),
                "id_vs_h0_post_rms_diff_pct": round(rms_diff * 100.0, 5),
                "id_vs_h0_post_rel_diff": round(rms_diff / max(rms_h0, 1e-18), 4),
                "h0_nom_null_supp": round(float(np.sqrt(np.mean(np.sum(raw_h0_nom ** 2, axis=1)))) / max(rms_h0, 1e-18), 3),
                "id_bgvar_null_supp": round(float(np.sqrt(np.mean(np.sum(raw_id_bg ** 2, axis=1)))) / max(rms_id, 1e-18), 3),
                "va_post_rms_pct": round(float(np.sqrt(np.mean(np.sum(pr_va ** 2, axis=1))) * 100.0), 5),
                "va_null_supp": round(float(np.sqrt(np.mean(np.sum(raw_va ** 2, axis=1)))) / max(float(np.sqrt(np.mean(np.sum(pr_va ** 2, axis=1)))), 1e-18), 3),
                "tr_nl_post_rms_pct": round(float(np.sqrt(np.mean(np.sum(pr_tr_nl ** 2, axis=1))) * 100.0), 5),
                "tr_adj_post_rms_pct": round(float(np.sqrt(np.mean(np.sum(pr_tr_adj ** 2, axis=1))) * 100.0), 5),
                "id_pos_post_rms_pct": round(float(np.sqrt(np.mean(np.sum(pr_id_pos ** 2, axis=1))) * 100.0), 5),
                "th_null_post_rms_pct": round(float(np.sqrt(np.mean(np.sum(pr_th_null ** 2, axis=1))) * 100.0), 5),
            })

    # Main diagnostic loop: BOTH protocols, BOTH projectors, 78 dB (primary) & 71 dB (control)
    for proto in PROTOCOLS:
        for pp_name in ("H0_r32", "Ens_M_r32"):
            proj = projs[proto][pp_name]
            Xp = {sn: proj.apply(data_raw[sn][proto]) for sn in ("M_train", "M_val", "test_ID", "test_OOD_thick")}
            Xp_h0_nom_null = proj.apply(h0_nom_nulls[proto])
            Xp_mtr_nl_null = proj.apply(mtr_nl_nulls[proto])

            for snr_db in (78.0, 71.0):
                # Reproduce exact nrng sequence of run_3d_experiment.py!
                nrng = np.random.default_rng(SEED + int(snr_db) * 100 + (0 if proto == "opp_unique_d8" else 31) + (0 if pp_name == "H0_r32" else 7))
                Xtr = add_white_noise(Xp["M_train"], snr_db, nrng)
                Xva = add_white_noise(Xp["M_val"], snr_db, nrng)
                X_id_mc = [add_white_noise(Xp["test_ID"], snr_db, nrng) for _ in range(N_MC_TEST)]
                # Consume exact RNG draws for test_OOD_shape (100 rows)
                _ = nrng.normal(0.0, 1.0, size=(N_MC_TEST, 100, Xp["test_ID"].shape[1]))
                X_th_mc = [add_white_noise(Xp["test_OOD_thick"], snr_db, nrng) for _ in range(N_MC_TEST)]

                # A0: Exact baseline reproduction (normalize_l2=False, global input_scale=1/std(Xtr))
                r_a0, ex_a0, net_a0, _ = _train_and_eval_variant(
                    "A0_baseline_cb3ac82", proto, pp_name, snr_db,
                    Xtr, yb_tr, c2_tr, s8_tr, xy_tr_n,
                    Xva, yb_va, c2_va, s8_va, xy_va_n, va_null_sids,
                    X_id_mc, yb_id, X_th_mc, yb_th, th_null_sids,
                    normalize_l2=False, use_std_scaler=False, save_raw=True,
                )
                ablation_rows.extend(r_a0)
                if snr_db == 78.0:
                    key = f"{proto}__{pp_name}__78dB"
                    th_v95 = float(ex_a0["ths"]["val_th_95"])
                    repro_summary[key] = {
                        "val_th_95": round(th_v95, 5),
                        "conformal_95": round(float(ex_a0["ths"]["conformal_95"]), 5),
                        "shape_max95_Mval": round(float(ex_a0["ths"]["shape_max95_Mval"]), 5),
                        "best_ep": ex_a0["best_ep"],
                        "input_scale": round(ex_a0["input_scale"], 4),
                        "logit_zero": round(ex_a0["logit_zero"], 4),
                        "prob_zero": round(ex_a0["prob_zero"], 5),
                        "test_ID_val95_spec": next(r["actual_spec"] for r in r_a0 if r["calibration"] == "val_th_95" and r["split"] == "test_ID"),
                        "test_ID_val95_recall": next(r["recall"] for r in r_a0 if r["calibration"] == "val_th_95" and r["split"] == "test_ID"),
                        "test_ID_val95_auroc": next(r["auroc"] for r in r_a0 if r["calibration"] == "val_th_95" and r["split"] == "test_ID"),
                    }

                    # Audit centroids, norms, cosines, z-scores & saved logits across all groups!
                    va_null_cent = Xva[yb_va == 0].mean(axis=0)
                    tr_null_cent = Xtr[yb_tr == 0].mean(axis=0)
                    tr_pos_cent = Xtr[yb_tr == 1].mean(axis=0)
                    sc_diag = StandardScaler().fit(Xtr)

                    # Same noise draw for Factor C (H0 nominal nulls) & Factor B (exact-NL vs adj M_train nulls)
                    crng = np.random.default_rng(SEED + 55555 + int(snr_db) + (0 if proto == "opp_unique_d8" else 13) + (0 if pp_name == "H0_r32" else 3))
                    X_h0_nom_n = add_white_noise(Xp_h0_nom_null, snr_db, crng)
                    X_white_only = add_white_noise(np.zeros((100, Xp["test_ID"].shape[1]), dtype=np.float64), snr_db, crng)
                    X_mtr_nl_n = add_white_noise(Xp_mtr_nl_null, snr_db, crng)
                    X_mtr_adj_matched_n = add_white_noise(Xp["M_train"][1200 + mtr_null_sub_offsets], snr_db, crng)

                    groups = [
                        ("M_train_null", Xtr[yb_tr == 0], ex_a0["tr_logits"][yb_tr == 0]),
                        ("M_train_pos", Xtr[yb_tr == 1], ex_a0["tr_logits"][yb_tr == 1]),
                        ("M_val_null", Xva[yb_va == 0], ex_a0["va_logits"][yb_va == 0]),
                        ("M_val_pos", Xva[yb_va == 1], ex_a0["va_logits"][yb_va == 1]),
                        ("test_ID_null_mc0", X_id_mc[0][yb_id == 0], ex_a0["id_mc_logits"][0][yb_id == 0]),
                        ("test_ID_null_all20", np.vstack([x[yb_id == 0] for x in X_id_mc]), np.concatenate([lg[yb_id == 0] for lg in ex_a0["id_mc_logits"]])),
                        ("test_ID_pos_mc0", X_id_mc[0][yb_id == 1], ex_a0["id_mc_logits"][0][yb_id == 1]),
                        ("test_ID_pos_all20", np.vstack([x[yb_id == 1] for x in X_id_mc]), np.concatenate([lg[yb_id == 1] for lg in ex_a0["id_mc_logits"]])),
                        ("test_OOD_thick_null_all20", np.vstack([x[yb_th == 0] for x in X_th_mc]), np.concatenate([lg[yb_th == 0] for lg in ex_a0["th_mc_logits"]])),
                        ("test_OOD_thick_pos_all20", np.vstack([x[yb_th == 1] for x in X_th_mc]), np.concatenate([lg[yb_th == 1] for lg in ex_a0["th_mc_logits"]])),
                        ("H0_nom_null_exact", X_h0_nom_n, _raw_logits_bin(net_a0, make_ring_tensor(X_h0_nom_n, proto))),
                        ("pure_white_noise_78dB", X_white_only, _raw_logits_bin(net_a0, make_ring_tensor(X_white_only, proto))),
                        ("M_train_adj_paired", X_mtr_adj_matched_n, _raw_logits_bin(net_a0, make_ring_tensor(X_mtr_adj_matched_n, proto))),
                        ("M_train_nl_paired", X_mtr_nl_n, _raw_logits_bin(net_a0, make_ring_tensor(X_mtr_nl_n, proto))),
                    ]
                    for gname, Xg, lgg in groups:
                        pg = _sigmoid(lgg)
                        ng = np.linalg.norm(Xg, axis=1)
                        ls = _qstats(lgg)
                        ps = _qstats(pg)
                        ns = _qstats(ng)
                        zg = sc_diag.transform(Xg)
                        c_va = _cosine(Xg, va_null_cent)
                        c_tr = _cosine(Xg, tr_null_cent)
                        c_tp = _cosine(Xg, tr_pos_cent)
                        norm_cos_rows.append({
                            "protocol": proto, "projector": pp_name, "snr_db": snr_db, "group": gname, "n": len(Xg),
                            "logit_min": round(ls["min"], 4), "logit_p05": round(ls["p05"], 4), "logit_p50": round(ls["p50"], 4),
                            "logit_p95": round(ls["p95"], 4), "logit_max": round(ls["max"], 4), "logit_mean": round(ls["mean"], 4),
                            "prob_min": round(ps["min"], 5), "prob_p05": round(ps["p05"], 5), "prob_p50": round(ps["p50"], 5),
                            "prob_p95": round(ps["p95"], 5), "prob_max": round(ps["max"], 5),
                            "frac_ge_val_th95": round(float(np.mean(pg >= th_v95)), 5),
                            "norm_p05": round(ns["p05"], 6), "norm_p50": round(ns["p50"], 6), "norm_p95": round(ns["p95"], 6), "norm_mean": round(ns["mean"], 6),
                            "mean_abs_offset_norm": round(float(np.linalg.norm(Xg.mean(axis=0))), 6),
                            "cos_va_null_cent_med": round(float(np.median(c_va)), 4),
                            "cos_tr_null_cent_med": round(float(np.median(c_tr)), 4),
                            "cos_tr_pos_cent_med": round(float(np.median(c_tp)), 4),
                            "zscore_min": round(float(np.min(zg)), 3), "zscore_max": round(float(np.max(zg)), 3),
                            "zscore_abs_p95": round(float(np.quantile(np.abs(zg), 0.95)), 3),
                            "scaled_in_abs_p95": round(float(np.quantile(np.abs(Xg * net_a0.input_scale), 0.95)), 3),
                        })

                    # Save compact per-sample raw logits (mc0) for exact reproducibility & transparency
                    for gname, Xg, lgg in [
                        ("M_train_null", Xtr[yb_tr == 0], ex_a0["tr_logits"][yb_tr == 0]),
                        ("M_val_null", Xva[yb_va == 0], ex_a0["va_logits"][yb_va == 0]),
                        ("test_ID_null_mc0", X_id_mc[0][yb_id == 0], ex_a0["id_mc_logits"][0][yb_id == 0]),
                        ("test_OOD_thick_null_mc0", X_th_mc[0][yb_th == 0], ex_a0["th_mc_logits"][0][yb_th == 0]),
                        ("test_ID_pos_mc0", X_id_mc[0][yb_id == 1], ex_a0["id_mc_logits"][0][yb_id == 1]),
                        ("test_OOD_thick_pos_mc0", X_th_mc[0][yb_th == 1], ex_a0["th_mc_logits"][0][yb_th == 1]),
                        ("H0_nom_null_exact", X_h0_nom_n, _raw_logits_bin(net_a0, make_ring_tensor(X_h0_nom_n, proto))),
                    ]:
                        pg = _sigmoid(lgg)
                        ng = np.linalg.norm(Xg, axis=1)
                        for idx_s in range(len(lgg)):
                            saved_logit_rows.append({
                                "protocol": proto, "projector": pp_name, "snr_db": snr_db,
                                "group": gname, "sample_idx": idx_s,
                                "logit": round(float(lgg[idx_s]), 5),
                                "prob": round(float(pg[idx_s]), 6),
                                "norm_l2": round(float(ng[idx_s]), 7),
                                "val_th_95": round(th_v95, 5),
                                "pred_pos": int(pg[idx_s] >= th_v95),
                            })

                    # Norm-scaling counterfactual probe on M_val_null (noiseless scaled + fixed 78 dB noise!)
                    base_va_nl = Xp["M_val"][yb_va == 0]
                    for sc_f in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0):
                        X_sc = add_white_noise(base_va_nl * sc_f, snr_db, np.random.default_rng(SEED + 777 + int(sc_f * 100)))
                        lg_sc = _raw_logits_bin(net_a0, make_ring_tensor(X_sc, proto))
                        p_sc = _sigmoid(lg_sc)
                        norm_sweep_probe.append({
                            "protocol": proto, "projector": pp_name, "snr_db": snr_db,
                            "scale_factor": sc_f,
                            "norm_p50": round(float(np.median(np.linalg.norm(X_sc, axis=1))), 6),
                            "logit_p50": round(float(np.median(lg_sc)), 4),
                            "prob_p50": round(float(np.median(p_sc)), 5),
                            "fpr_at_val_th95": round(float(np.mean(p_sc >= th_v95)), 5),
                        })

                    # Save compact plotting arrays in memory (JSON-less)
                    plot_payload[key] = {
                        "val_th_95": th_v95,
                        "shape_max95_Mval": float(ex_a0["ths"]["shape_max95_Mval"]),
                        "M_train_null_logit": ex_a0["tr_logits"][yb_tr == 0].tolist(),
                        "M_val_null_logit": ex_a0["va_logits"][yb_va == 0].tolist(),
                        "test_ID_null_logit": np.concatenate([lg[yb_id == 0] for lg in ex_a0["id_mc_logits"]]).tolist(),
                        "test_OOD_thick_null_logit": np.concatenate([lg[yb_th == 0] for lg in ex_a0["th_mc_logits"]]).tolist(),
                        "test_ID_pos_logit": np.concatenate([lg[yb_id == 1] for lg in ex_a0["id_mc_logits"]]).tolist(),
                        "M_train_null_norm": np.linalg.norm(Xtr[yb_tr == 0], axis=1).tolist(),
                        "M_val_null_norm": np.linalg.norm(Xva[yb_va == 0], axis=1).tolist(),
                        "test_ID_null_norm": np.concatenate([np.linalg.norm(x[yb_id == 0], axis=1) for x in X_id_mc]).tolist(),
                        "test_OOD_thick_null_norm": np.concatenate([np.linalg.norm(x[yb_th == 0], axis=1) for x in X_th_mc]).tolist(),
                        "test_ID_pos_norm": np.concatenate([np.linalg.norm(x[yb_id == 1], axis=1) for x in X_id_mc]).tolist(),
                    }

                # A1: normalize_l2=True (unit-L2 per sample)
                r_a1, _, _, _ = _train_and_eval_variant(
                    "A1_normalize_l2_true", proto, pp_name, snr_db,
                    Xtr, yb_tr, c2_tr, s8_tr, xy_tr_n,
                    Xva, yb_va, c2_va, s8_va, xy_va_n, va_null_sids,
                    X_id_mc, yb_id, X_th_mc, yb_th, th_null_sids,
                    normalize_l2=True, use_std_scaler=False,
                )
                ablation_rows.extend(r_a1)

                # A2: StandardScaler (fit strictly on M_train all) before ring tensor
                r_a2, _, _, _ = _train_and_eval_variant(
                    "A2_std_scaler_Mtrain", proto, pp_name, snr_db,
                    Xtr, yb_tr, c2_tr, s8_tr, xy_tr_n,
                    Xva, yb_va, c2_va, s8_va, xy_va_n, va_null_sids,
                    X_id_mc, yb_id, X_th_mc, yb_th, th_null_sids,
                    normalize_l2=False, use_std_scaler=True, scaler_fit_on="all",
                )
                ablation_rows.extend(r_a2)

                # A3: Low-norm null augmentation (scale half of M_train nulls by U(0.05, 1.0) during training only!)
                # Tests directly whether exposing the classifier to low-norm nulls fixes H0_r32 collapse.
                arng = np.random.default_rng(SEED + 3333 + int(snr_db))
                Xtr_aug = Xtr.copy()
                null_idx = np.where(yb_tr == 0)[0]
                sel = null_idx[: len(null_idx) // 2]
                scales_aug = arng.uniform(0.05, 1.0, size=(len(sel), 1))
                Xtr_aug[sel] = add_white_noise(Xp["M_train"][sel] * scales_aug, snr_db, arng)
                r_a3, _, _, _ = _train_and_eval_variant(
                    "A3_low_norm_null_aug", proto, pp_name, snr_db,
                    Xtr_aug, yb_tr, c2_tr, s8_tr, xy_tr_n,
                    Xva, yb_va, c2_va, s8_va, xy_va_n, va_null_sids,
                    X_id_mc, yb_id, X_th_mc, yb_th, th_null_sids,
                    normalize_l2=False, use_std_scaler=False,
                )
                ablation_rows.extend(r_a3)

                # Factor B ablations (78 dB primary + 71 dB control on H0_r32, 78 dB on Ens_M_r32)
                if snr_db == 78.0 or pp_name == "H0_r32":
                    # Exact paired 160-null subset comparison: adj160 vs exact_NL160
                    keep_adj = np.concatenate([np.arange(1200), 1200 + mtr_null_sub_offsets])
                    Xtr_b0 = Xtr[keep_adj]
                    r_b0, _, _, _ = _train_and_eval_variant(
                        "B0_adj_nulls_paired", proto, pp_name, snr_db,
                        Xtr_b0, yb_tr[keep_adj], c2_tr[keep_adj], s8_tr[keep_adj], xy_tr_n[keep_adj],
                        Xva, yb_va, c2_va, s8_va, xy_va_n, va_null_sids,
                        X_id_mc, yb_id, X_th_mc, yb_th, th_null_sids,
                    )
                    ablation_rows.extend(r_b0)

                    brng = np.random.default_rng(SEED + 4444 + int(snr_db) + (0 if proto == "opp_unique_d8" else 17))
                    X_nl160_n = add_white_noise(Xp_mtr_nl_null, snr_db, brng)
                    Xtr_b1 = np.vstack([Xtr[:1200], X_nl160_n])
                    r_b1, _, _, _ = _train_and_eval_variant(
                        "B1_exact_nl_nulls_only", proto, pp_name, snr_db,
                        Xtr_b1, yb_tr[keep_adj], c2_tr[keep_adj], s8_tr[keep_adj], xy_tr_n[keep_adj],
                        Xva, yb_va, c2_va, s8_va, xy_va_n, va_null_sids,
                        X_id_mc, yb_id, X_th_mc, yb_th, th_null_sids,
                    )
                    ablation_rows.extend(r_b1)

                    Xtr_b2 = Xtr.copy()
                    Xtr_b2[1200 + mtr_null_sub_offsets] = X_nl160_n
                    r_b2, _, _, _ = _train_and_eval_variant(
                        "B2_hybrid_nl_plus_adj", proto, pp_name, snr_db,
                        Xtr_b2, yb_tr, c2_tr, s8_tr, xy_tr_n,
                        Xva, yb_va, c2_va, s8_va, xy_va_n, va_null_sids,
                        X_id_mc, yb_id, X_th_mc, yb_th, th_null_sids,
                    )
                    ablation_rows.extend(r_b2)

                print(f"  [Diag] Done proto={proto:13s} P_perp={pp_name:9s} SNR={snr_db:4.0f}dB (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    # Save CSVs & JSON
    _write_csv(OUT_DIR / "results" / "diag_ablation_summary.csv", ablation_rows)
    _write_csv(OUT_DIR / "results" / "saved_null_and_pos_logits.csv", saved_logit_rows)
    _write_csv(OUT_DIR / "results" / "diag_factor_norms_and_cosines.csv", norm_cos_rows)
    (OUT_DIR / "logs" / "plot_payload_tmp.json").write_text(json.dumps(plot_payload), encoding="utf-8")

    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = {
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
        "n_exact_nl_solves": n_exact_nl_solves,
        "fallback_count": fb_count,
        "wall_time_prep_s": round(t_prep_s, 2),
        "wall_time_nl_s": round(t_nl_s, 2),
        "wall_time_total_s": round(time.perf_counter() - t0, 2),
        "max_rss_mib": round(rss_mib, 1),
        "test_id_bg_variant": {
            "wm_scale": round(id_spec.wm_scale, 5),
            "skull_scale": round(id_spec.skull_scale, 5),
            "scalp_scale": round(id_spec.scalp_scale, 5),
            "csf_scale": round(id_spec.csf_scale, 5),
            "z_scale": round(id_spec.z_scale, 5),
        },
        "cb3ac82_repro_78dB": repro_summary,
        "factor_b_adj_vs_nl_parity_paired": factor_b_parity,
        "factor_c_h0_nom_vs_id_bgvar": factor_c_summary,
        "norm_sweep_probe_M_val_null_78dB": norm_sweep_probe,
        "n_unique": {
            "M_train_anom": 1200, "M_train_null": 400, "M_train_exact_nl_null_sub": N_EXACT_NL_MTR_NULLS,
            "M_val_anom": 400, "M_val_null": 100,
            "test_ID_anom": 60, "test_ID_null": 40,
            "test_OOD_thick_anom": 60, "test_OOD_thick_null": 60,
            "H0_nom_null_exact": len(id_null_items),
            "n_mc_test": N_MC_TEST,
        },
        "chance_baselines": {"binary_auroc": 0.5, "2class_bal_acc": 0.5, "sector8": 0.125, "quad4": 0.25},
    }
    (OUT_DIR / "results" / "stage3d_h0_r32_spec_diag_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\n[DONE] Total wall={summary['wall_time_total_s']:.1f}s ({summary['wall_time_total_s']/60:.2f} min), max_RSS={rss_mib:.1f} MiB", flush=True)
    print(json.dumps({"repro_78dB": repro_summary, "norm_sweep": norm_sweep_probe[:12]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
