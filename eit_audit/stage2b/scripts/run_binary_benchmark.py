"""Stage 2B Step 2 — Binary Detection Benchmark, Feature Ablation & K-Frame Averaging.

Strictly leakage-free:
  - StandardScaler & classifiers fitted strictly on `train` (n_layer=8).
  - Hyperparameters (LogReg C, LinearSVC C) & thresholds (Spec>=0.95 and Youden J) selected on `val` (n_layer=8).
  - Final metrics evaluated strictly on untouched `test_mesh` (n_layer=10) and `test_multi` (n_layer=10).
Exact AWGN convention (matching Stage 2A):
  sigma_ch = (||v_ref||_2 * rel_std) / sqrt(208)
"""

import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import EXTRACTORS

warnings.filterwarnings("ignore")

SEED = 42
DATA_DIR = "eit_audit/stage2a/data"
OUT_DIR = "eit_audit/stage2b"
RESULT_DIR = os.path.join(OUT_DIR, "results")
MODEL_DIR = os.path.join(OUT_DIR, "models")

NOISE_GRID = [
    ("clean", 0.0),
    ("50dB", 10.0 ** (-50.0 / 20.0)),
    ("liuxx_leg_0.91%", 0.0091),
    ("40dB", 10.0 ** (-40.0 / 20.0)),
    ("35dB", 10.0 ** (-35.0 / 20.0)),
    ("liuxx_arm_2.90%", 0.0290),
    ("30dB", 10.0 ** (-30.0 / 20.0)),
    ("20dB", 10.0 ** (-20.0 / 20.0)),
]

REGIME_A_NOISE = ["clean", "liuxx_leg_0.91%", "40dB", "liuxx_arm_2.90%", "30dB", "20dB"]


def load_mode(mode, manifest):
    splits = {}
    for sp in ["train", "val", "test_mesh", "test_multi"]:
        d = np.load(os.path.join(DATA_DIR, f"{mode}_{sp}.npz"))
        m = manifest[(manifest["mode"] == mode) & (manifest["split"] == sp)].sort_values("sample_idx").reset_index(drop=True)
        vref_subj = d["V_ref_subj"].astype(np.float64)
        vref_norm = np.linalg.norm(vref_subj, axis=1, keepdims=True)
        splits[sp] = {
            "x_clean": d["dV"].astype(np.float64) / vref_norm,  # dimensionless dV / ||V_ref_subj||_2
            "label": d["label"].astype(np.int64),
            "anomaly_type": m["anomaly_type"].to_numpy(),
            "sector8": m["sector8"].to_numpy(dtype=np.int64),
            "quadrant4": m["quadrant4"].to_numpy(dtype=np.int64),
        }
    return splits


def add_awgn_to_x(x_clean, rel_std, rng):
    """Exact Stage 2A AWGN on dimensionless x = dV / ||v_ref||_2: sigma_ch = rel_std / sqrt(208)."""
    if rel_std <= 0.0:
        return x_clean.copy()
    return x_clean + rng.normal(0.0, rel_std / np.sqrt(x_clean.shape[1]), size=x_clean.shape)


def augment_train_noise(x_clean, rng):
    """Regime B noise augmentation: 20% clean + 80% log-uniform rel_std covering 60 dB to 20 dB (0.001..0.10)."""
    n = x_clean.shape[0]
    x_aug = x_clean.copy()
    use_noise = rng.random(n) >= 0.20
    snr_db = rng.uniform(20.0, 60.0, size=n)
    rel_std = 10.0 ** (-snr_db / 20.0)
    sigma = np.where(use_noise, rel_std / np.sqrt(x_clean.shape[1]), 0.0)[:, None]
    x_aug += rng.normal(0.0, 1.0, size=x_clean.shape) * sigma
    return x_aug


def pick_thresholds(y_val, s_val):
    """Select two thresholds strictly on val:
       1) spec95: largest threshold keeping Specificity >= 0.95 (maximizing sensitivity).
       2) youden: maximizes Sensitivity + Specificity - 1.
    """
    neg = s_val[y_val == 0]
    pos = s_val[y_val == 1]
    thr_spec95 = float(np.quantile(neg, 0.95))
    # Youden scan
    grid = np.unique(np.quantile(s_val, np.linspace(0.01, 0.99, 250)))
    best_j, thr_youden = -2.0, float(grid[0])
    for t in grid:
        tpr = float((pos >= t).mean())
        tnr = float((neg < t).mean())
        j = tpr + tnr - 1.0
        if j > best_j:
            best_j = j
            thr_youden = float(t)
    return thr_spec95, thr_youden


def score_model(clf, X):
    if hasattr(clf, "decision_function"):
        return clf.decision_function(X)
    return clf.predict_proba(X)[:, 1]


def fit_best_model(model_name, X_tr, y_tr, X_va, y_va):
    if model_name == "LogReg":
        best = None
        for C in [0.1, 1.0, 10.0]:
            clf = LogisticRegression(C=C, max_iter=2000, random_state=SEED)
            clf.fit(X_tr, y_tr)
            auc = roc_auc_score(y_va, score_model(clf, X_va))
            if best is None or auc > best[0]:
                best = (auc, clf, C)
        return best[1], best[2]
    elif model_name == "LinearSVC":
        best = None
        for C in [0.1, 1.0]:
            clf = LinearSVC(C=C, max_iter=5000, dual="auto", random_state=SEED)
            clf.fit(X_tr, y_tr)
            auc = roc_auc_score(y_va, score_model(clf, X_va))
            if best is None or auc > best[0]:
                best = (auc, clf, C)
        return best[1], best[2]
    elif model_name == "MLP":
        clf = MLPClassifier(
            hidden_layer_sizes=(32, 16), activation="relu", alpha=1e-3,
            batch_size=64, max_iter=500, early_stopping=True,
            n_iter_no_change=20, random_state=SEED,
        )
        clf.fit(X_tr, y_tr)
        return clf, "32,16"
    raise ValueError(model_name)


def eval_metrics(y_true, scores, thr):
    pred = (scores >= thr).astype(int)
    pos = y_true == 1
    neg = y_true == 0
    return {
        "auroc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else float("nan"),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "sens": float(pred[pos].mean()) if pos.any() else float("nan"),
        "spec": float((pred[neg] == 0).mean()) if neg.any() else float("nan"),
        "acc": float(accuracy_score(y_true, pred)),
        "pred": pred,
    }


def main():
    t0 = time.time()
    manifest = pd.read_csv(os.path.join(DATA_DIR, "manifest.csv"))
    noise_map = dict(NOISE_GRID)

    all_rows = []
    sub_rows = []
    kframe_rows = []
    saved_models = {}

    # Pre-cache test_mesh & test_multi noisy draws and extracted features? Compute per mode cleanly.
    for mode in ["extremity", "cranial"]:
        print(f"\n==================== MODE: {mode} ====================")
        splits = load_mode(mode, manifest)
        y_tr = splits["train"]["label"]
        y_va = splits["val"]["label"]
        y_te = splits["test_mesh"]["label"]
        y_mu = splits["test_multi"]["label"]
        st_te = splits["test_mesh"]["anomaly_type"]
        subtypes = sorted([s for s in np.unique(st_te) if s != "normal"])

        saved_models[mode] = {}

        # Pre-generate deterministic noisy X tensors for val, test_mesh, test_multi at every noise level
        noisy_va, noisy_te, noisy_mu = {}, {}, {}
        for idx, (nname, rel) in enumerate(NOISE_GRID):
            offset = 0 if mode == "extremity" else 50000
            noisy_va[nname] = add_awgn_to_x(splits["val"]["x_clean"], rel, np.random.default_rng(SEED + offset + 100 * idx + 1))
            noisy_te[nname] = add_awgn_to_x(splits["test_mesh"]["x_clean"], rel, np.random.default_rng(SEED + offset + 100 * idx + 2))
            noisy_mu[nname] = add_awgn_to_x(splits["test_multi"]["x_clean"], rel, np.random.default_rng(SEED + offset + 100 * idx + 3))

        # Regime B augmented train
        rng_aug = np.random.default_rng(SEED + (777 if mode == "extremity" else 888))
        x_tr_aug = augment_train_noise(splits["train"]["x_clean"], rng_aug)

        # Precompute features for both regimes across noise grid (saves lots of redundant Hilbert-Hankel calls!)
        feat_tr_clean = {fn_name: fn(splits["train"]["x_clean"]) for fn_name, fn in EXTRACTORS.items()}
        feat_tr_aug = {fn_name: fn(x_tr_aug) for fn_name, fn in EXTRACTORS.items()}
        feat_va = {nname: {fn_name: fn(noisy_va[nname]) for fn_name, fn in EXTRACTORS.items()} for nname, _ in NOISE_GRID}
        feat_te = {nname: {fn_name: fn(noisy_te[nname]) for fn_name, fn in EXTRACTORS.items()} for nname, _ in NOISE_GRID}
        feat_mu = {nname: {fn_name: fn(noisy_mu[nname]) for fn_name, fn in EXTRACTORS.items()} for nname, _ in NOISE_GRID}

        for regime in ["RegimeA_clean_train", "RegimeB_noise_aug"]:
            f_tr_dict = feat_tr_clean if regime == "RegimeA_clean_train" else feat_tr_aug
            eval_noises = REGIME_A_NOISE if regime == "RegimeA_clean_train" else [n for n, _ in NOISE_GRID]
            thr_ref_noise = "clean" if regime == "RegimeA_clean_train" else "40dB"

            for feat_name in ["F0_norm", "F1_dv_norm", "F2_hankel_svd", "F3_hybrid"]:
                # Fit scaler strictly on train
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(f_tr_dict[feat_name])
                X_va_ref_s = scaler.transform(feat_va[thr_ref_noise][feat_name])

                # 1. Pure scalar norm threshold baseline (only for F0_norm)
                if feat_name == "F0_norm":
                    s_va_ref = feat_va[thr_ref_noise]["F0_norm"][:, 0]
                    thr_s95, thr_y = pick_thresholds(y_va, s_va_ref)
                    for nname in eval_noises:
                        s_te = feat_te[nname]["F0_norm"][:, 0]
                        s_mu = feat_mu[nname]["F0_norm"][:, 0]
                        m95 = eval_metrics(y_te, s_te, thr_s95)
                        my = eval_metrics(y_te, s_te, thr_y)
                        all_rows.append({
                            "mode": mode, "regime": regime, "feature": feat_name,
                            "model": "NormThreshold", "best_hp": "||x||_2",
                            "noise": nname, "rel_noise": noise_map[nname],
                            "auroc": m95["auroc"],
                            "f1_spec95": m95["f1"], "sens_spec95": m95["sens"], "spec_spec95": m95["spec"],
                            "f1_youden": my["f1"], "sens_youden": my["sens"], "spec_youden": my["spec"],
                            "multi2_recall_spec95": float((s_mu >= thr_s95).mean()),
                        })
                        for st in subtypes:
                            mk = st_te == st
                            sub_rows.append({
                                "mode": mode, "regime": regime, "feature": feat_name,
                                "model": "NormThreshold", "noise": nname, "subtype": st,
                                "n": int(mk.sum()), "recall_spec95": float(m95["pred"][mk].mean()),
                                "recall_youden": float(my["pred"][mk].mean()),
                            })

                # 2. Learned classifiers
                for mname in ["LogReg", "LinearSVC", "MLP"]:
                    clf, best_hp = fit_best_model(mname, X_tr_s, y_tr, X_va_ref_s, y_va)
                    s_va_ref = score_model(clf, X_va_ref_s)
                    thr_s95, thr_y = pick_thresholds(y_va, s_va_ref)

                    # Save Regime B F1_dv_norm LogReg & MLP for Stage 2B quantization & physical ablations
                    if regime == "RegimeB_noise_aug" and feat_name == "F1_dv_norm" and mname in ("LogReg", "MLP"):
                        saved_models[mode][f"bin_{mname}_RegB_F1"] = {
                            "scaler": scaler, "clf": clf, "thr_spec95": thr_s95, "thr_youden": thr_y, "hp": best_hp,
                        }
                    if regime == "RegimeB_noise_aug" and feat_name == "F2_hankel_svd" and mname == "LogReg":
                        saved_models[mode]["bin_LogReg_RegB_F2"] = {
                            "scaler": scaler, "clf": clf, "thr_spec95": thr_s95, "thr_youden": thr_y, "hp": best_hp,
                        }

                    for nname in eval_noises:
                        X_te_s = scaler.transform(feat_te[nname][feat_name])
                        X_mu_s = scaler.transform(feat_mu[nname][feat_name])
                        s_te = score_model(clf, X_te_s)
                        s_mu = score_model(clf, X_mu_s)
                        m95 = eval_metrics(y_te, s_te, thr_s95)
                        my = eval_metrics(y_te, s_te, thr_y)
                        all_rows.append({
                            "mode": mode, "regime": regime, "feature": feat_name,
                            "model": mname, "best_hp": str(best_hp),
                            "noise": nname, "rel_noise": noise_map[nname],
                            "auroc": m95["auroc"],
                            "f1_spec95": m95["f1"], "sens_spec95": m95["sens"], "spec_spec95": m95["spec"],
                            "f1_youden": my["f1"], "sens_youden": my["sens"], "spec_youden": my["spec"],
                            "multi2_recall_spec95": float((s_mu >= thr_s95).mean()),
                        })
                        for st in subtypes:
                            mk = st_te == st
                            sub_rows.append({
                                "mode": mode, "regime": regime, "feature": feat_name,
                                "model": mname, "noise": nname, "subtype": st,
                                "n": int(mk.sum()), "recall_spec95": float(m95["pred"][mk].mean()),
                                "recall_youden": float(my["pred"][mk].mean()),
                            })

        # Print concise summary for Regime B at 40 dB and 30 dB
        dfm = pd.DataFrame([r for r in all_rows if r["mode"] == mode and r["regime"] == "RegimeB_noise_aug"])
        for nshow in ["clean", "40dB", "30dB", "liuxx_leg_0.91%", "liuxx_arm_2.90%"]:
            sub = dfm[dfm["noise"] == nshow]
            print(f"\n  [{mode} | RegimeB | {nshow}] AUROC (spec95 F1):")
            piv = sub.pivot(index="feature", columns="model", values="auroc").round(4)
            print(piv.to_string())

        # K-frame coherent averaging curve (CRANIAL mode, base 30 dB and 20 dB)
        if mode == "cranial":
            print("\n=== CRANIAL K-FRAME COHERENT AVERAGING CURVE (RegimeB F1_dv_norm LogReg) ===")
            bundle = saved_models["cranial"]["bin_LogReg_RegB_F1"]
            sc_c, clf_c, thr_c = bundle["scaler"], bundle["clf"], bundle["thr_spec95"]
            for base_snr_db in [30.0, 20.0]:
                base_rel = 10.0 ** (-base_snr_db / 20.0)
                for K in [1, 4, 16, 64]:
                    eff_rel = base_rel / np.sqrt(K)
                    eff_snr_db = base_snr_db + 10.0 * np.log10(K)
                    rng_k = np.random.default_rng(SEED + 9000 + int(base_snr_db) * 100 + K)
                    xk = add_awgn_to_x(splits["test_mesh"]["x_clean"], eff_rel, rng_k)
                    s_k = score_model(clf_c, sc_c.transform(xk))
                    mk = eval_metrics(y_te, s_k, thr_c)
                    ed_rec = float(mk["pred"][st_te == "low_pos_edema"].mean())
                    tu_rec = float(mk["pred"][st_te == "high_pos_tumor"].mean())
                    row = {
                        "base_snr_db": base_snr_db, "K": K,
                        "eff_snr_db": eff_snr_db, "eff_rel_pct": eff_rel * 100.0,
                        "auroc": mk["auroc"], "f1_spec95": mk["f1"],
                        "spec_spec95": mk["spec"], "edema_recall": ed_rec, "tumor_recall": tu_rec,
                    }
                    kframe_rows.append(row)
                    print(
                        f"  base={base_snr_db:2.0f}dB, K={K:2d} (eff={eff_snr_db:4.1f}dB / {eff_rel*100:.2f}%): "
                        f"AUROC={mk['auroc']:.4f}, F1={mk['f1']:.4f}, Spec={mk['spec']:.3f}, "
                        f"Edema={ed_rec:.3f}, Tumor={tu_rec:.3f}"
                    )

    pd.DataFrame(all_rows).to_csv(os.path.join(RESULT_DIR, "binary_benchmark.csv"), index=False)
    pd.DataFrame(sub_rows).to_csv(os.path.join(RESULT_DIR, "binary_subtype_breakdown.csv"), index=False)
    pd.DataFrame(kframe_rows).to_csv(os.path.join(RESULT_DIR, "cranial_kframe_averaging.csv"), index=False)
    with open(os.path.join(MODEL_DIR, "binary_regB_models.pkl"), "wb") as f:
        pickle.dump(saved_models, f)

    print(f"\nDone in {time.time() - t0:.2f}s. Saved results to {RESULT_DIR}/")


if __name__ == "__main__":
    main()
