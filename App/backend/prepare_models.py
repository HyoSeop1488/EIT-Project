#!/usr/bin/env python3
"""Offline CLI to train, cache, and parity-check `ring_g2a` bundles (`App/backend/cache/`).

Reuses `src/` read-only with locked `B1_w15 + W3a_wn_q95_max` hyperparameters.
Generated `.npz` bundles and `manifest.json` remain uncommitted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from App.backend.constants import (
    ALPHA,
    AUDIT_SEED,
    BATCH_SIZE,
    BUNDLE_SCHEMA_VERSION,
    BYTES_SCOPE_TAG,
    CAL_SEED,
    CI_CLIP_ABS,
    DEFAULT_CACHE_REL,
    EPOCHS,
    EVAL_SCOPE_TAG,
    EXTRA_2CLS_DIM,
    FEATURE_CONTRACT,
    GATE0_DATA_REL,
    HIDDEN_CH,
    INCLUDE_XY,
    LEARNING_RATE,
    LOCKED_SEED,
    MANIFEST_SCHEMA_VERSION,
    MODEL_NAME,
    PARAM_KEY_PREFIX,
    PARITY_TOLERANCES,
    PPERP_MAX_RANK,
    PROTOCOLS,
    RHO_CLIP,
    RING_MODE,
    RING_PAIRS,
    SCOPE_TAGS,
    SENSOR_TYPE_RING,
    SUMMARY_JSON_REL,
    TEST_SIDS,
    TH_POLICY,
    TRAIN_SIDS,
    UNSEEN_SEED,
    VAL_SIDS,
    W_2CLS,
    WN_AUDIT_SAMPLES,
    WN_CAL_N,
    bundle_filename,
    dataset_filename,
    to_repo_relative,
)
from App.backend.inference import BundleLoadError, InferenceEngine, load_bundle
from src.circ_cnn_shared import (
    SharedEquivCircCNN,
    _roc_auc_binary,
    audit_zero_and_white_noise_fpr,
    evaluate_threshold_diagnostics,
    fit_w3a_wn_q95_max_threshold,
    make_ring_tensor,
)
from src.dataset_schema import load_gate0_dataset, split_disjoint_subjects
from src.multimode_pipeline import (
    apply_pperp_real,
    compute_calibrated_fd_features,
    compute_dataset_rho_perp_2d,
    fit_train_null_pperp,
    reorder_std_to_rel_if_needed,
)


def _balanced_acc_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m0 = y_true == 0
    m1 = y_true == 1
    r0 = float(np.mean(y_pred[m0] == 0)) if np.any(m0) else 0.0
    r1 = float(np.mean(y_pred[m1] == 1)) if np.any(m1) else 0.0
    return 0.5 * (r0 + r1)


def _load_summary_index(summary_path: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in raw.get("results", []):
        key = (str(row["pair"]), str(row["protocol"]))
        index[key] = row
    return index


def _compute_parity(
    metrics: Dict[str, Any],
    ref_row: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if ref_row is None:
        return {"reference_found": False, "parity_ok": False, "deltas": {}}
    deltas: Dict[str, Optional[float]] = {}
    all_ok = True
    for key, tol in PARITY_TOLERANCES.items():
        actual = metrics.get(key)
        expected = ref_row.get(key)
        if actual is None or expected is None:
            deltas[key] = None
            all_ok = False
            continue
        delta = round(float(actual) - float(expected), 8)
        deltas[key] = delta
        if abs(delta) > tol:
            all_ok = False
    return {
        "reference_found": True,
        "parity_ok": all_ok,
        "tolerances": dict(PARITY_TOLERANCES),
        "deltas": deltas,
        "binding_match": metrics.get("th_binding_source") == ref_row.get("th_binding_source"),
    }


def _train_and_save_one(
    pair: str,
    protocol: str,
    *,
    data_dir: Path,
    out_dir: Path,
    ref_row: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ds_path = data_dir / dataset_filename(pair, protocol)
    if not ds_path.is_file():
        raise FileNotFoundError(f"Missing dataset file: {to_repo_relative(ds_path)}")

    ds = load_gate0_dataset(ds_path)
    splits = split_disjoint_subjects(
        ds.subject_id,
        train_subjects=TRAIN_SIDS,
        val_subjects=VAL_SIDS,
        test_subjects=TEST_SIDS,
    )
    m_tr, m_va, m_te = splits["train"], splits["val"], splits["test"]

    X_all = reorder_std_to_rel_if_needed(
        compute_calibrated_fd_features(ds, ci_clip_abs=CI_CLIP_ABS),
        protocol=ds.protocol,
        sensor_type=ds.sensor_type,
        input_rel_order=False,
    )
    U_nuis = fit_train_null_pperp(X_all[m_tr], ds.label_bin[m_tr], max_rank=PPERP_MAX_RANK)
    X_proj = apply_pperp_real(X_all, U_nuis)
    null_tr = X_proj[m_tr][ds.label_bin[m_tr] == 0]
    e_floor = float(np.quantile(np.linalg.norm(null_tr, axis=1), 0.05)) if len(null_tr) else 0.0

    R_all = make_ring_tensor(X_proj, protocol=ds.protocol, normalize_l2=False)

    pos_all = ds.label_bin == 1
    cx_ref = 0.5 * (float(ds.extent_mm[0]) + float(ds.extent_mm[1]))
    cy_ref = 0.5 * (float(ds.extent_mm[2]) + float(ds.extent_mm[3]))
    xy_scale = 0.5 * max(
        float(ds.extent_mm[1] - ds.extent_mm[0]),
        float(ds.extent_mm[3] - ds.extent_mm[2]),
        1.0,
    )
    y_xy = np.zeros((ds.n_samples, 2), dtype=np.float64)
    y_xy[pos_all, 0] = np.clip((ds.lesion_xyz_r[pos_all, 0] - cx_ref) / xy_scale, -1.0, 1.0)
    y_xy[pos_all, 1] = np.clip((ds.lesion_xyz_r[pos_all, 1] - cy_ref) / xy_scale, -1.0, 1.0)
    y_2cls = (
        ds.label_2cls
        if ds.label_2cls is not None
        else np.full(ds.n_samples, -1, dtype=np.int64)
    )

    rho_all = compute_dataset_rho_perp_2d(ds, clip_abs=CI_CLIP_ABS, rho_clip=RHO_CLIP)
    tr_pos_m = m_tr & (ds.label_bin == 1)
    rho_mu = rho_all[tr_pos_m].mean(axis=0, keepdims=True)
    rho_sd = np.maximum(rho_all[tr_pos_m].std(axis=0, keepdims=True), 1e-6)
    rho_s = (rho_all - rho_mu) / rho_sd

    model = SharedEquivCircCNN(
        C_in=int(R_all.shape[2]),
        hidden_ch=HIDDEN_CH,
        include_xy=INCLUDE_XY,
        extra_2cls_dim=EXTRA_2CLS_DIM,
        seed=LOCKED_SEED,
    )
    hist = model.fit(
        R_all[m_tr],
        ds.label_bin[m_tr],
        y_2cls[m_tr],
        ds.sector8[m_tr],
        y_xy[m_tr],
        R_all[m_va],
        ds.label_bin[m_va],
        y_2cls[m_va],
        ds.sector8[m_va],
        y_xy[m_va],
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        w_2cls=W_2CLS,
        seed=LOCKED_SEED,
        X_extra_tr=rho_s[m_tr],
        X_extra_va=rho_s[m_va],
    )
    best_ep = int(np.argmin([h["val_loss"] for h in hist])) + 1
    best_vl = float(min(h["val_loss"] for h in hist))

    va_i8 = model.forward_int8_sim(R_all[m_va], X_extra=rho_s[m_va])
    va_null = ds.label_bin[m_va] == 0
    noise_std = float(np.std(R_all[m_va][va_null])) if np.any(va_null) else 1e-4
    eff_noise_std = max(noise_std, 1e-6)

    w3a_info = fit_w3a_wn_q95_max_threshold(
        model,
        va_i8["bin"][va_null],
        ds.subject_id[m_va][va_null],
        noise_std=eff_noise_std,
        alpha=ALPHA,
        wn_cal_n=WN_CAL_N,
        cal_seed=CAL_SEED,
        use_int8_sim=True,
        disjoint_from_seeds=(LOCKED_SEED, AUDIT_SEED, UNSEEN_SEED),
    )
    th_val = float(w3a_info["threshold"])

    te_i8 = model.forward_int8_sim(R_all[m_te], X_extra=rho_s[m_te])
    te_yb = ds.label_bin[m_te]
    te_pos, te_neg = te_yb == 1, te_yb == 0
    diag = evaluate_threshold_diagnostics(
        te_i8["bin"][te_pos],
        te_i8["bin"][te_neg],
        th_val,
        neg_shape_ids=ds.subject_id[m_te][te_neg],
    )
    auroc = float(_roc_auc_binary(te_yb, te_i8["bin"]))

    te_2 = y_2cls[m_te][te_pos]
    p2_i8 = te_i8["2cls"][te_pos]
    bal2 = _balanced_acc_binary(te_2, (p2_i8 >= 0.5).astype(np.int64))

    p_s8 = np.argmax(te_i8["s8"], axis=1)
    t_s8 = ds.sector8[m_te]
    s8_acc = float(np.mean(p_s8[te_pos] == t_s8[te_pos]))
    d_sec = np.minimum((p_s8[te_pos] - t_s8[te_pos]) % 8, (t_s8[te_pos] - p_s8[te_pos]) % 8)
    s8_pm1 = float(np.mean(d_sec <= 1))

    pred_xy_mm = te_i8["xy"] * xy_scale + np.array([cx_ref, cy_ref])
    pe_arr = np.linalg.norm(pred_xy_mm[te_pos] - ds.lesion_xyz_r[m_te][te_pos, :2], axis=1)
    pe_med = float(np.median(pe_arr))

    wn_aud = audit_zero_and_white_noise_fpr(
        model,
        thresholds={"cal_th": th_val},
        noise_std=eff_noise_std,
        n_samples=WN_AUDIT_SAMPLES,
        use_int8_sim=True,
        seed=AUDIT_SEED,
    )
    wn_aud_unseen = audit_zero_and_white_noise_fpr(
        model,
        thresholds={"cal_th": th_val},
        noise_std=eff_noise_std,
        n_samples=WN_AUDIT_SAMPLES,
        use_int8_sim=True,
        seed=UNSEEN_SEED,
    )
    fp = model.estimate_int8_bytes_and_macs()

    # Save strictly numeric / unicode scalars (allow_pickle=False safe)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / bundle_filename(pair, protocol)
    payload: Dict[str, Any] = {
        "schema_version": np.array(BUNDLE_SCHEMA_VERSION),
        "pair": np.array(pair),
        "protocol": np.array(protocol),
        "sensor_type": np.array(SENSOR_TYPE_RING),
        "model_name": np.array(MODEL_NAME),
        "ring_mode": np.array(RING_MODE),
        "th_policy": np.array(TH_POLICY),
        "feature_contract": np.array(FEATURE_CONTRACT),
        "C_in": np.int64(R_all.shape[2]),
        "hidden_ch": np.int64(HIDDEN_CH),
        "include_xy": np.bool_(INCLUDE_XY),
        "extra_2cls_dim": np.int64(EXTRA_2CLS_DIM),
        "input_scale": np.float64(model.input_scale),
        "U_nuis": np.asarray(U_nuis, dtype=np.float64),
        "rho_mu": np.asarray(rho_mu, dtype=np.float64),
        "rho_sd": np.asarray(rho_sd, dtype=np.float64),
        "xy_scale": np.float64(xy_scale),
        "cx_ref": np.float64(cx_ref),
        "cy_ref": np.float64(cy_ref),
        "th_val": np.float64(th_val),
        "th_val_q95": np.float64(w3a_info["val_th_95"]),
        "th_conformal_95": np.float64(w3a_info["conformal_95"]),
        "th_wn_cal_q95": np.float64(w3a_info["wn_cal_q95"]),
        "th_binding_source": np.array(str(w3a_info["binding_source"])),
        "noise_std": np.float64(eff_noise_std),
        "energy_floor": np.float64(e_floor),
        "ci_clip_abs": np.float64(CI_CLIP_ABS),
        "rho_clip": np.float64(RHO_CLIP),
        "w_2cls": np.float64(W_2CLS),
        "seed": np.int64(LOCKED_SEED),
        "wn_cal_n": np.int64(WN_CAL_N),
        "cal_seed": np.int64(CAL_SEED),
        "audit_seed": np.int64(AUDIT_SEED),
        "unseen_seed": np.int64(UNSEEN_SEED),
    }
    for k, arr in model.get_params().items():
        payload[f"{PARAM_KEY_PREFIX}{k}"] = np.asarray(arr, dtype=np.float64)

    np.savez_compressed(str(bundle_path), **payload)

    # Round-trip reload + single-sample vs batch parity check
    engine = InferenceEngine(cache_dir=out_dir)
    te_idx = np.where(m_te)[0]
    sample_positions = [0, len(te_idx) // 2, len(te_idx) - 1]
    max_single_diff = 0.0
    for pos in sample_positions:
        idx = int(te_idx[pos])
        sid = int(ds.subject_id[idx])
        res = engine.infer_frame(
            pair=pair,
            protocol=protocol,
            V_10k=ds.V_10k[idx],
            V_100k=ds.V_100k[idx],
            V_ref_10k=ds.V_ref_10k[sid],
            V_ref_100k=ds.V_ref_100k[sid],
            scanning=True,
            input_rel_order=False,
        )
        tel = res["telemetry"]
        if tel["p_bin"] is None or tel["p_2cls"] is None:
            raise RuntimeError(f"Round-trip inference failed on {pair}:{protocol} idx={idx}")
        # Compare unrounded single-frame forward pass against batch
        bundle = load_bundle(pair, protocol, cache_dir=out_dir)
        out_one = bundle.model.forward_int8_sim(
            R_all[idx : idx + 1],
            qparams=bundle.qparams,
            X_extra=rho_s[idx : idx + 1],
        )
        diff_b = abs(float(out_one["bin"][0]) - float(te_i8["bin"][pos]))
        diff_c = abs(float(out_one["2cls"][0]) - float(te_i8["2cls"][pos]))
        diff_s = float(np.max(np.abs(out_one["s8"][0] - te_i8["s8"][pos])))
        max_single_diff = max(max_single_diff, diff_b, diff_c, diff_s)

    metrics: Dict[str, Any] = {
        "pair": pair,
        "protocol": protocol,
        "bundle_file": to_repo_relative(bundle_path),
        "dataset_file": to_repo_relative(ds_path),
        "model": MODEL_NAME,
        "ring_mode": RING_MODE,
        "th_policy": TH_POLICY,
        "feature_contract": FEATURE_CONTRACT,
        "n_train": int(m_tr.sum()),
        "n_val": int(m_va.sum()),
        "n_test_unseen": int(m_te.sum()),
        "auroc_i8": round(auroc, 4),
        "recall_cal": round(float(diag["recall"]), 4),
        "spec_cal": round(float(diag["spec"]), 4),
        "bal2_i8": round(float(bal2), 4),
        "sector8_acc": round(s8_acc, 4),
        "sector8_pm1": round(s8_pm1, 4),
        "pe_median_mm": round(pe_med, 2),
        "th_val": round(th_val, 6),
        "th_val_q95": round(float(w3a_info["val_th_95"]), 6),
        "th_conformal_95": round(float(w3a_info["conformal_95"]), 6),
        "th_wn_cal_q95": round(float(w3a_info["wn_cal_q95"]), 6),
        "th_binding_source": str(w3a_info["binding_source"]),
        "wn_fpr": round(float(wn_aud["white_noise_fpr"]["cal_th"]), 4),
        "wn_fpr_unseen": round(float(wn_aud_unseen["white_noise_fpr"]["cal_th"]), 4),
        "noise_std": eff_noise_std,
        "energy_floor": float(e_floor),
        "best_epoch": best_ep,
        "best_val_loss": round(best_vl, 6),
        "int8_bytes_est": int(fp["est_int8_bytes_4head"]),
        "extra_scaler_bytes_fp32": 16,
        "total_est_bytes_4head": int(fp["est_int8_bytes_4head"] + 16),
        "macs_est": int(fp["macs_4head_worst"]),
        "reload_single_vs_batch_max_diff": max_single_diff,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parity": _compute_parity(
            {
                "th_val": round(th_val, 6),
                "auroc_i8": round(auroc, 4),
                "recall_cal": round(float(diag["recall"]), 4),
                "spec_cal": round(float(diag["spec"]), 4),
                "bal2_i8": round(float(bal2), 4),
                "sector8_acc": round(s8_acc, 4),
                "sector8_pm1": round(s8_pm1, 4),
                "pe_median_mm": round(pe_med, 2),
                "th_binding_source": str(w3a_info["binding_source"]),
            },
            ref_row,
        ),
    }
    return metrics


def _parse_pairs(raw: Optional[str]) -> List[str]:
    if not raw:
        return list(RING_PAIRS)
    items = [p.strip() for p in raw.split(",") if p.strip()]
    for item in items:
        if item not in RING_PAIRS:
            raise SystemExit(f"Unsupported pair {item!r}; allowed: {RING_PAIRS}")
    return items


def _parse_protocols(raw: Optional[str]) -> List[str]:
    if not raw:
        return list(PROTOCOLS)
    items = [p.strip() for p in raw.split(",") if p.strip()]
    for item in items:
        if item not in PROTOCOLS:
            raise SystemExit(f"Unsupported protocol {item!r}; allowed: {PROTOCOLS}")
    return items


def _verify_existing(
    targets: Sequence[Tuple[str, str]],
    *,
    out_dir: Path,
    summary_index: Dict[Tuple[str, str], Dict[str, Any]],
) -> int:
    manifest_path = out_dir / "manifest.json"
    manifest_rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if manifest_path.is_file():
        m_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        for r in m_raw.get("runs", []):
            manifest_rows[(str(r["pair"]), str(r["protocol"]))] = r

    failures = 0
    for pair, protocol in targets:
        try:
            bundle = load_bundle(pair, protocol, cache_dir=out_dir)
        except BundleLoadError as exc:
            print(f"[FAIL] {pair}:{protocol} -> {exc.code}: {exc}")
            failures += 1
            continue

        ref_row = summary_index.get((pair, protocol))
        m_row = manifest_rows.get((pair, protocol))
        th_rounded = round(bundle.th_val, 6)
        ref_th = ref_row.get("th_val") if ref_row else None
        th_delta = round(th_rounded - float(ref_th), 8) if ref_th is not None else None
        ok_th = th_delta is not None and abs(th_delta) <= PARITY_TOLERANCES["th_val"]
        ok_man = bool(m_row and m_row.get("parity", {}).get("parity_ok", False))
        status = "OK" if (ok_th and ok_man) else "FAIL"
        if status != "OK":
            failures += 1
        print(
            f"[{status}] {pair:12s} | {protocol:13s} | th_val={th_rounded:.6f} "
            f"(delta={th_delta}) | bind={bundle.th_binding_source} | manifest_parity={ok_man}"
        )
    return failures


def _write_manifest(
    out_dir: Path,
    new_rows: Sequence[Dict[str, Any]],
    *,
    summary_path: Path,
) -> Path:
    manifest_path = out_dir / "manifest.json"
    merged: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if manifest_path.is_file():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        for row in prev.get("runs", []):
            merged[(str(row["pair"]), str(row["protocol"]))] = row
    for row in new_rows:
        merged[(str(row["pair"]), str(row["protocol"]))] = row

    ordered_rows: List[Dict[str, Any]] = []
    for pair in RING_PAIRS:
        for proto in PROTOCOLS:
            if (pair, proto) in merged:
                ordered_rows.append(merged[(pair, proto)])

    n_ok = sum(1 for r in ordered_rows if r.get("parity", {}).get("parity_ok"))
    doc: Dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "model": MODEL_NAME,
        "ring_mode": RING_MODE,
        "th_policy": TH_POLICY,
        "feature_contract": FEATURE_CONTRACT,
        "scope_tags": list(SCOPE_TAGS),
        "eval_scope": EVAL_SCOPE_TAG,
        "bytes_scope": BYTES_SCOPE_TAG,
        "reference_summary": to_repo_relative(summary_path),
        "cache_dir": to_repo_relative(out_dir),
        "n_runs_cached": len(ordered_rows),
        "n_runs_parity_ok": n_ok,
        "config": {
            "train_sids": list(TRAIN_SIDS),
            "val_sids": list(VAL_SIDS),
            "test_sids": list(TEST_SIDS),
            "seed": LOCKED_SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LEARNING_RATE,
            "ci_clip_abs": CI_CLIP_ABS,
            "rho_clip": RHO_CLIP,
            "w_2cls": W_2CLS,
            "alpha": ALPHA,
            "wn_cal_n": WN_CAL_N,
            "cal_seed": CAL_SEED,
            "audit_seed": AUDIT_SEED,
            "unseen_seed": UNSEEN_SEED,
            "wn_audit_samples": WN_AUDIT_SAMPLES,
            "pperp_max_rank": PPERP_MAX_RANK,
        },
        "runs": ordered_rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return manifest_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train and cache QUICK-EIT ring_g2a B1_w15 + W3a_wn_q95_max bundles."
    )
    parser.add_argument(
        "--pairs",
        type=str,
        default=None,
        help="Comma-separated ring pairs to build/verify (default: all 5).",
    )
    parser.add_argument(
        "--protocols",
        type=str,
        default=None,
        help="Comma-separated protocols to build/verify (default: opp_unique_d8,skip5_d6).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(REPO_ROOT / DEFAULT_CACHE_REL),
        help="Output cache directory (default: App/backend/cache).",
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default=str(REPO_ROOT / SUMMARY_JSON_REL),
        help="Reference summary JSON for parity verification.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing cached bundles without retraining.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned targets and exit without training or writing.",
    )
    args = parser.parse_args(argv)

    pairs = _parse_pairs(args.pairs)
    protocols = _parse_protocols(args.protocols)
    targets = [(p, pr) for p in pairs for pr in protocols]
    data_dir = REPO_ROOT / GATE0_DATA_REL
    out_dir = Path(args.out_dir)
    summary_path = Path(args.summary_json)

    if args.dry_run:
        print(f"DRY RUN: {len(targets)} targets -> {to_repo_relative(out_dir)}")
        for pair, proto in targets:
            print(f"  - {pair}:{proto} <- {to_repo_relative(data_dir / dataset_filename(pair, proto))}")
        return 0

    summary_index = _load_summary_index(summary_path)

    if args.verify_only:
        failures = _verify_existing(targets, out_dir=out_dir, summary_index=summary_index)
        return 1 if failures else 0

    t_all = time.perf_counter()
    new_rows: List[Dict[str, Any]] = []
    parity_failures = 0
    for pair, proto in targets:
        row = _train_and_save_one(
            pair,
            proto,
            data_dir=data_dir,
            out_dir=out_dir,
            ref_row=summary_index.get((pair, proto)),
        )
        new_rows.append(row)
        p_ok = bool(row["parity"]["parity_ok"])
        if not p_ok:
            parity_failures += 1
        print(
            f"[{'OK' if p_ok else 'DRIFT'}] {pair:12s} | {proto:13s} | "
            f"th={row['th_val']:.6f} ({row['th_binding_source']}) | "
            f"AUROC={row['auroc_i8']:.4f} R={row['recall_cal']:.4f} Sp={row['spec_cal']:.4f} "
            f"2cls={row['bal2_i8']:.4f} S8={row['sector8_acc']:.4f} PE={row['pe_median_mm']:.2f}mm | "
            f"reload_diff={row['reload_single_vs_batch_max_diff']:.2e} | {row['elapsed_s']:.1f}s",
            flush=True,
        )
        if not p_ok:
            print(f"       deltas={row['parity']['deltas']}", flush=True)

    manifest_path = _write_manifest(out_dir, new_rows, summary_path=summary_path)
    wall = time.perf_counter() - t_all
    print(
        f"SAVED -> {to_repo_relative(manifest_path)} "
        f"({len(new_rows)} run(s), parity_failures={parity_failures}, wall={wall:.1f}s)"
    )
    return 1 if parity_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
