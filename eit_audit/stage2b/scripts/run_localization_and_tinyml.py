"""Stage 2B Step 3 — Single-Inclusion Localization & True TinyML int8 Quantization.

1. Compares F1_dv_norm vs F2_hankel_svd vs F3_hybrid at SNR = clean, 40, 30, 20 dB
   (Regime B noise-augmented training) on true single-inclusion Anomaly rows of test_mesh:
   - 8-sector & 4-quadrant classification (LogReg + MLP): top-1 acc, +/-1 sector acc, quad4 acc
   - Continuous (cx, cy) regression (Ridge + MLPRegressor): GREIT-style PE/R (med, p90),
     angular error (med, p90 deg), and geometric scaling note (x50 mm forearm, x90 mm head).
2. Exact TinyML footprint & post-training symmetric int8 quantization (pure NumPy int32 MAC sim):
   - Binary & Sector-8 LogReg and MLP models (with StandardScaler folded into layer 0!).
   - Evaluated on test_mesh at 40 dB and 30 dB: exact ΔAUROC / ΔAcc vs float32!
   - Saves quantized .npz weight bundles & JSON schema inside models/.
"""

import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import EXTRACTORS

warnings.filterwarnings("ignore")

SEED = 42
DATA_DIR = "eit_audit/stage2a/data"
OUT_DIR = "eit_audit/stage2b"
RESULT_DIR = os.path.join(OUT_DIR, "results")
MODEL_DIR = os.path.join(OUT_DIR, "models")

LOC_NOISE = [
    ("clean", 0.0),
    ("40dB", 10.0 ** (-40.0 / 20.0)),
    ("30dB", 10.0 ** (-30.0 / 20.0)),
    ("20dB", 10.0 ** (-20.0 / 20.0)),
]


def add_awgn(x, rel_std, rng):
    if rel_std <= 0.0:
        return x.copy()
    return x + rng.normal(0.0, rel_std / np.sqrt(x.shape[1]), size=x.shape)


def augment_train_noise(x, rng):
    n = x.shape[0]
    x_aug = x.copy()
    use_noise = rng.random(n) >= 0.20
    snr_db = rng.uniform(20.0, 60.0, size=n)
    rel_std = 10.0 ** (-snr_db / 20.0)
    sigma = np.where(use_noise, rel_std / np.sqrt(x.shape[1]), 0.0)[:, None]
    x_aug += rng.normal(0.0, 1.0, size=x.shape) * sigma
    return x_aug


def circ_adj_acc(y_true, y_pred, n_sec=8, tol=1):
    d = np.abs(y_true - y_pred)
    cd = np.minimum(d, n_sec - d)
    return float((cd <= tol).mean())


def angular_err_deg(xy_true, xy_pred):
    t1 = np.rad2deg(np.arctan2(xy_true[:, 1], xy_true[:, 0]))
    t2 = np.rad2deg(np.arctan2(xy_pred[:, 1], xy_pred[:, 0]))
    d = np.abs(t1 - t2) % 360.0
    return np.minimum(d, 360.0 - d)


def fold_scaler(W, b, mean, scale):
    inv_s = 1.0 / scale
    W_eff = W * inv_s[:, None]
    b_eff = b - (mean * inv_s) @ W
    return W_eff.astype(np.float32), b_eff.astype(np.float32)


def quant_sym_int8_per_col(W):
    max_abs = np.max(np.abs(W), axis=0)
    scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
    Wq = np.clip(np.round(W / scales[None, :]), -127, 127).astype(np.int8)
    return Wq, scales


def quant_sym_int8_tensor(x):
    mx = float(np.max(np.abs(x)))
    s = mx / 127.0 if mx > 0 else 1.0
    xq = np.clip(np.round(x / s), -127, 127).astype(np.int8)
    return xq, np.float32(s)


def run_fp32_mlp(X, ws, bs):
    h = X.astype(np.float32)
    for i, (W, b) in enumerate(zip(ws, bs)):
        h = h @ W + b
        if i < len(ws) - 1:
            h = np.maximum(h, 0.0)
    return h


def run_int8_mlp_sim(X, Wq_list, sW_list, bs):
    """Pure NumPy int8 weight x int8 dynamic activation with exact int32 accumulator."""
    out = np.empty((X.shape[0], Wq_list[-1].shape[1]), dtype=np.float32)
    for n in range(X.shape[0]):
        a = X[n].astype(np.float32)
        for i, (Wq, sW, b) in enumerate(zip(Wq_list, sW_list, bs)):
            aq, sA = quant_sym_int8_tensor(a)
            acc = aq.astype(np.int32) @ Wq.astype(np.int32)
            y = acc.astype(np.float32) * (sA * sW) + b
            if i < len(Wq_list) - 1:
                a = np.maximum(y, 0.0)
            else:
                a = y
        out[n] = a
    return out


def measure_latency_ms(fn, X, n_iter=1000):
    _ = fn(X[0:1])
    ts = []
    n = X.shape[0]
    for i in range(n_iter):
        xi = X[i % n: (i % n) + 1]
        t0 = time.perf_counter()
        _ = fn(xi)
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


def footprint_dict(ws, bs, input_dim=208):
    n_w = sum(W.size for W in ws)
    n_b = sum(b.size for b in bs)
    n_params = n_w + n_b
    n_scales = sum(W.shape[1] for W in ws)
    macs = sum(W.shape[0] * W.shape[1] for W in ws)
    flash_fp32 = n_params * 4
    flash_int8 = n_w * 1 + n_b * 4 + n_scales * 4  # int8 weights + int32/fp32 biases + per-ch fp32 scale
    return {
        "n_params": int(n_params),
        "n_weights": int(n_w),
        "n_biases": int(n_b),
        "macs": int(macs),
        "flash_fp32_bytes": int(flash_fp32),
        "flash_int8_bytes": int(flash_int8),
        "scale_overhead_bytes": int(n_scales * 4),
    }


def main():
    t0 = time.time()
    manifest = pd.read_csv(os.path.join(DATA_DIR, "manifest.csv"))

    cls_rows = []
    reg_rows = []
    quant_rows = []
    cm_store = {}
    err_store = {}
    loc_models = {}

    for mode in ["extremity", "cranial"]:
        print(f"\n==================== LOCALIZATION MODE: {mode} ====================")
        R_mm = 50.0 if mode == "extremity" else 90.0

        d_tr = np.load(os.path.join(DATA_DIR, f"{mode}_train.npz"))
        d_te = np.load(os.path.join(DATA_DIR, f"{mode}_test_mesh.npz"))
        m_tr = manifest[(manifest["mode"] == mode) & (manifest["split"] == "train")].sort_values("sample_idx").reset_index(drop=True)
        m_te = manifest[(manifest["mode"] == mode) & (manifest["split"] == "test_mesh")].sort_values("sample_idx").reset_index(drop=True)

        anom_tr = d_tr["label"] == 1
        anom_te = d_te["label"] == 1

        x_tr_c = (d_tr["dV"][anom_tr].astype(np.float64) / np.linalg.norm(d_tr["V_ref_subj"][anom_tr].astype(np.float64), axis=1, keepdims=True))
        x_te_c = (d_te["dV"][anom_te].astype(np.float64) / np.linalg.norm(d_te["V_ref_subj"][anom_te].astype(np.float64), axis=1, keepdims=True))

        sec_tr = m_tr.loc[anom_tr, "sector8"].to_numpy(dtype=np.int64)
        sec_te = m_te.loc[anom_te, "sector8"].to_numpy(dtype=np.int64)
        q4_tr = m_tr.loc[anom_tr, "quadrant4"].to_numpy(dtype=np.int64)
        q4_te = m_te.loc[anom_te, "quadrant4"].to_numpy(dtype=np.int64)
        xy_tr = m_tr.loc[anom_tr, ["cx", "cy"]].to_numpy(dtype=np.float64)
        xy_te = m_te.loc[anom_te, ["cx", "cy"]].to_numpy(dtype=np.float64)

        x_tr_aug = augment_train_noise(x_tr_c, np.random.default_rng(SEED + (3100 if mode == "extremity" else 4100)))
        noisy_te = {}
        for idx, (nname, rel) in enumerate(LOC_NOISE):
            noisy_te[nname] = add_awgn(x_te_c, rel, np.random.default_rng(SEED + 3200 + 100 * idx + (0 if mode == "extremity" else 10000)))

        loc_models[mode] = {}

        for feat_name in ["F1_dv_norm", "F2_hankel_svd", "F3_hybrid"]:
            fn = EXTRACTORS[feat_name]
            sc = StandardScaler()
            Xtr = sc.fit_transform(fn(x_tr_aug))
            Xte_dict = {nname: sc.transform(fn(noisy_te[nname])) for nname, _ in LOC_NOISE}

            # Classification: sector8 & quadrant4
            for tname, ytr, yte in [("sector8", sec_tr, sec_te), ("quadrant4", q4_tr, q4_te)]:
                n_sec = 8 if tname == "sector8" else 4
                for mname, clf in [
                    ("LogReg", LogisticRegression(C=2.0, max_iter=2000, random_state=SEED)),
                    ("MLP", MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3,
                                          batch_size=64, max_iter=400, early_stopping=True, random_state=SEED)),
                ]:
                    clf.fit(Xtr, ytr)
                    if feat_name == "F1_dv_norm" and tname == "sector8":
                        loc_models[mode][f"sec8_{mname}_F1"] = {"scaler": sc, "clf": clf}
                    for nname, _ in LOC_NOISE:
                        yp = clf.predict(Xte_dict[nname])
                        acc = float(accuracy_score(yte, yp))
                        adj1 = circ_adj_acc(yte, yp, n_sec=n_sec, tol=1)
                        cls_rows.append({
                            "mode": mode, "feature": feat_name, "target": tname,
                            "model": mname, "noise": nname, "acc": acc, "adj1_acc": adj1,
                        })
                        if feat_name == "F1_dv_norm" and tname == "sector8" and mname == "MLP" and nname == "40dB":
                            cm_store[mode] = {"y_true": yte, "y_pred": yp}

            # Continuous (cx, cy) regression
            for mname, reg in [
                ("Ridge", Ridge(alpha=10.0)),
                ("MLPRegressor", MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3,
                                              batch_size=64, max_iter=400, early_stopping=True, random_state=SEED)),
            ]:
                reg.fit(Xtr, xy_tr)
                for nname, _ in LOC_NOISE:
                    xy_p = reg.predict(Xte_dict[nname])
                    pe = np.linalg.norm(xy_p - xy_te, axis=1)
                    ang_e = angular_err_deg(xy_te, xy_p)
                    reg_rows.append({
                        "mode": mode, "feature": feat_name, "model": mname, "noise": nname,
                        "pe_med": float(np.median(pe)), "pe_p90": float(np.percentile(pe, 90)),
                        "pe_med_mm": float(np.median(pe) * R_mm),
                        "ang_err_med_deg": float(np.median(ang_e)),
                        "ang_err_p90_deg": float(np.percentile(ang_e, 90)),
                    })
                    if feat_name == "F1_dv_norm" and mname == "MLPRegressor" and nname == "40dB":
                        err_store[mode] = {"pe": pe, "ang_err_deg": ang_e}

        # Print concise localization summary at 40 dB
        dfc = pd.DataFrame([r for r in cls_rows if r["mode"] == mode and r["target"] == "sector8" and r["noise"] == "40dB"])
        print("\n  [sector8 @ 40 dB] Top-1 Acc (adj1 in table):")
        print(dfc.pivot(index="feature", columns="model", values="acc").round(4).to_string())
        dfr = pd.DataFrame([r for r in reg_rows if r["mode"] == mode and r["noise"] == "40dB"])
        print("\n  [cx,cy reg @ 40 dB] Median PE/R (mm note in CSV):")
        print(dfr.pivot(index="feature", columns="model", values="pe_med").round(4).to_string())

    pd.DataFrame(cls_rows).to_csv(os.path.join(RESULT_DIR, "localization_classification.csv"), index=False)
    pd.DataFrame(reg_rows).to_csv(os.path.join(RESULT_DIR, "localization_regression.csv"), index=False)
    np.savez_compressed(
        os.path.join(RESULT_DIR, "localization_plot_cache.npz"),
        ext_cm_true=cm_store["extremity"]["y_true"],
        ext_cm_pred=cm_store["extremity"]["y_pred"],
        cra_cm_true=cm_store["cranial"]["y_true"],
        cra_cm_pred=cm_store["cranial"]["y_pred"],
        ext_pe=err_store["extremity"]["pe"],
        ext_ang=err_store["extremity"]["ang_err_deg"],
        cra_pe=err_store["cranial"]["pe"],
        cra_ang=err_store["cranial"]["ang_err_deg"],
    )

    # ===== TINYML POST-TRAINING INT8 QUANTIZATION AUDIT =====
    print("\n==================== TINYML INT8 QUANTIZATION AUDIT ====================")
    with open(os.path.join(MODEL_DIR, "binary_regB_models.pkl"), "rb") as f:
        bin_models = pickle.load(f)

    quant_schema = {}
    for mode in ["extremity", "cranial"]:
        d_te = np.load(os.path.join(DATA_DIR, f"{mode}_test_mesh.npz"))
        m_te = manifest[(manifest["mode"] == mode) & (manifest["split"] == "test_mesh")].sort_values("sample_idx").reset_index(drop=True)
        x_te_c = d_te["dV"].astype(np.float64) / np.linalg.norm(d_te["V_ref_subj"].astype(np.float64), axis=1, keepdims=True)
        y_te = d_te["label"].astype(np.int64)
        anom = y_te == 1
        sec_te = m_te.loc[anom, "sector8"].to_numpy(dtype=np.int64)

        eval_sets = {
            "40dB": add_awgn(x_te_c, 0.01, np.random.default_rng(SEED + 7100 + (0 if mode == "extremity" else 100))),
            "30dB": add_awgn(x_te_c, 10.0 ** (-30.0 / 20.0), np.random.default_rng(SEED + 7200 + (0 if mode == "extremity" else 100))),
        }

        specs = [
            ("binary", "LogReg", bin_models[mode]["bin_LogReg_RegB_F1"]),
            ("binary", "MLP(32,16)", bin_models[mode]["bin_MLP_RegB_F1"]),
            ("sector8", "LogReg", loc_models[mode]["sec8_LogReg_F1"]),
            ("sector8", "MLP(64,32)", loc_models[mode]["sec8_MLP_F1"]),
        ]

        for task, mname, bundle in specs:
            sc, clf = bundle["scaler"], bundle["clf"]
            if mname == "LogReg":
                ws = [clf.coef_.T.copy()]
                bs = [clf.intercept_.copy()]
            else:
                ws = [W.copy() for W in clf.coefs_]
                bs = [b.copy() for b in clf.intercepts_]
            ws[0], bs[0] = fold_scaler(ws[0], bs[0], sc.mean_, sc.scale_)
            ws = [W.astype(np.float32) for W in ws]
            bs = [b.astype(np.float32) for b in bs]

            Wq_list, sW_list = zip(*[quant_sym_int8_per_col(W) for W in ws])
            fp = footprint_dict(ws, bs, 208)

            # Save quantized bundle
            safe_name = f"{mode}_{task}_{mname.replace('(', '').replace(')', '').replace(',', '_')}_int8"
            save_dict = {}
            for li, (Wq, sW, b) in enumerate(zip(Wq_list, sW_list, bs)):
                save_dict[f"W{li}_int8"] = Wq
                save_dict[f"sW{li}_fp32"] = sW
                save_dict[f"b{li}_fp32"] = b
            np.savez_compressed(os.path.join(MODEL_DIR, f"{safe_name}.npz"), **save_dict)
            quant_schema[safe_name] = {
                "mode": mode, "task": task, "model": mname,
                "layer_shapes": [list(W.shape) for W in ws], **fp,
            }

            # Local CPU single-sample latency (1000 calls)
            lat_fp32_ms = measure_latency_ms(lambda xi: run_fp32_mlp(xi, ws, bs), eval_sets["40dB"], 1000)
            lat_int8_ms = measure_latency_ms(lambda xi: run_int8_mlp_sim(xi, Wq_list, sW_list, bs), eval_sets["40dB"], 1000)

            for nname, X_ev in eval_sets.items():
                if task == "binary":
                    yf = run_fp32_mlp(X_ev, ws, bs).ravel()
                    yq = run_int8_mlp_sim(X_ev, Wq_list, sW_list, bs).ravel()
                    s_fp = float(roc_auc_score(y_te, yf))
                    s_iq = float(roc_auc_score(y_te, yq))
                    metric = "AUROC"
                else:
                    yf = run_fp32_mlp(X_ev[anom], ws, bs)
                    yq = run_int8_mlp_sim(X_ev[anom], Wq_list, sW_list, bs)
                    s_fp = float(accuracy_score(sec_te, np.argmax(yf, axis=1)))
                    s_iq = float(accuracy_score(sec_te, np.argmax(yq, axis=1)))
                    metric = "Acc"

                quant_rows.append({
                    "mode": mode, "task": task, "model": mname, "noise": nname,
                    "metric": metric, "fp32": s_fp, "int8": s_iq, "delta": s_iq - s_fp,
                    "max_logit_err": float(np.max(np.abs(yf - yq))),
                    "cpu_fp32_ms": lat_fp32_ms, "cpu_int8_sim_ms": lat_int8_ms,
                    **fp,
                })

    qdf = pd.DataFrame(quant_rows)
    qdf.to_csv(os.path.join(RESULT_DIR, "tinyml_int8_audit.csv"), index=False)
    with open(os.path.join(MODEL_DIR, "tinyml_int8_schema.json"), "w") as f:
        json.dump(quant_schema, f, indent=2)

    print(qdf[["mode", "task", "model", "noise", "metric", "fp32", "int8", "delta", "n_params", "flash_fp32_bytes", "flash_int8_bytes", "macs", "cpu_fp32_ms"]].round(5).to_string(index=False))
    print(f"\nDone in {time.time() - t0:.2f}s. Saved results to {RESULT_DIR}/ and quantized bundles to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
