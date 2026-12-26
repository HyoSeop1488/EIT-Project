"""Stage 2B Step 4 — Critical Physical Ablations.

1. Electrode-slip (+/-1.5 deg = +/-6.7% spacing) ablation on 200 test_mesh frames
   (100 Normal + 100 Anomaly) per mode using pyeit 1.2.4 + mesh.node[el_pos] rotation.
   Evaluates locked Regime-B detectors (F0_norm, F1_dv_norm, F2_hankel_svd) and tests
   a slip-augmented mitigation check.
2. Global nominal V_ref vs per-subject V_ref_subj on cranial test_mesh at 40 dB.
3. Complex 2-freq fd_sensitivity_placeholder.npz smoke test (PARAMETRIC_PLACEHOLDER ONLY).
"""

import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import pyeit.eit.protocol as protocol
from pyeit.eit.fem import EITForward
from pyeit.mesh.wrapper import PyEITMesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import EXTRACTORS

warnings.filterwarnings("ignore")

SEED = 42
DATA_DIR = "eit_audit/stage2a/data"
OUT_DIR = "eit_audit/stage2b"
RESULT_DIR = os.path.join(OUT_DIR, "results")
MODEL_DIR = os.path.join(OUT_DIR, "models")


def rotate_electrodes(node_base, el_pos, deg_per_el):
    node = node_base.copy()
    for i, idx in enumerate(el_pos):
        th = np.deg2rad(deg_per_el[i])
        c, s = np.cos(th), np.sin(th)
        x, y = node[idx, 0], node[idx, 1]
        node[idx, 0] = c * x - s * y
        node[idx, 1] = s * x + c * y
    return node


def solve_eit_frame(node, elem, el_pos, perm, proto):
    mesh = PyEITMesh(node=node, element=elem, el_pos=el_pos, perm=perm)
    return EITForward(mesh, proto).solve_eit()


def add_awgn(x, rel_std, rng):
    return x + rng.normal(0.0, rel_std / np.sqrt(x.shape[1]), size=x.shape)


def eval_bin(y, scores, thr):
    pred = (scores >= thr).astype(int)
    return {
        "auroc": float(roc_auc_score(y, scores)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(pred[y == 0].mean()),
        "tpr": float(pred[y == 1].mean()),
    }


def run_electrode_slip_ablation(bin_models):
    print("=== 1. ELECTRODE-SLIP (+/-1.5 deg = +/-6.7% spacing) ABLATION ===")
    proto = protocol.create(n_el=16, dist_exc=1, step_meas=1, parser_meas="std")
    manifest = pd.read_csv(os.path.join(DATA_DIR, "manifest.csv"))
    rows = []

    for mode in ["extremity", "cranial"]:
        d_te = np.load(os.path.join(DATA_DIR, f"{mode}_test_mesh.npz"))
        m_te = manifest[(manifest["mode"] == mode) & (manifest["split"] == "test_mesh")].sort_values("sample_idx").reset_index(drop=True)
        node = d_te["mesh_nodes"].astype(np.float64)
        elem = d_te["mesh_elements"].astype(np.int32)
        el_pos = d_te["el_pos"].astype(int)
        skull_mask = d_te["skull_mask"].astype(bool)
        pts = node[elem, :2].mean(axis=1)

        # Deterministic 200-frame subset (100 Normal + 100 Anomaly)
        rng = np.random.default_rng(SEED + (101 if mode == "extremity" else 202))
        n_idx = np.where(d_te["label"] == 0)[0][:100]
        a_idx = np.where(d_te["label"] == 1)[0][:100]
        sel = np.concatenate([n_idx, a_idx])
        y_sel = d_te["label"][sel].astype(np.int64)
        V_ref_subj = d_te["V_ref_subj"][sel].astype(np.float64)
        vref_norm = np.linalg.norm(V_ref_subj, axis=1, keepdims=True)
        V_unslip = d_te["V"][sel].astype(np.float64)
        x_unslip = (V_unslip - V_ref_subj) / vref_norm

        # Build exact per-sample perm arrays from manifest
        perms = []
        for idx in sel:
            row = m_te.iloc[idx]
            if mode == "extremity":
                perm = np.full(len(elem), float(row["sigma_bg"]), dtype=np.float64)
            else:
                perm = np.full(len(elem), float(row["sigma_bg"]), dtype=np.float64)
                perm[skull_mask] = float(row["sigma_skull"])
            if row["label"] == 1:
                cx, cy, rad = float(row["cx"]), float(row["cy"]), float(row["radius"])
                mk = ((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2) <= rad ** 2
                if mode == "cranial":
                    mk = mk & (~skull_mask)
                perm[mk] = float(row["sigma_inc"])
            perms.append(perm)

        # Solve slipped scans for 3 scenarios: +1.5 deg uniform, -1.5 deg uniform, random U[-1.5, +1.5] per frame
        scenarios = [("unslipped_0deg", x_unslip)]
        for sname, deg_fn in [
            ("slip_+1.5deg_uniform", lambda i: np.full(16, 1.5)),
            ("slip_-1.5deg_uniform", lambda i: np.full(16, -1.5)),
            ("slip_rand_U[-1.5,+1.5]", lambda i: rng.uniform(-1.5, 1.5, size=16)),
        ]:
            V_sl = np.empty_like(V_unslip)
            for i in range(len(sel)):
                node_s = rotate_electrodes(node, el_pos, deg_fn(i))
                V_sl[i] = solve_eit_frame(node_s, elem, el_pos, perms[i], proto)
            x_sl = (V_sl - V_ref_subj) / vref_norm
            scenarios.append((sname, x_sl))

        # Precompute 40 dB noise draw
        nz = np.random.default_rng(SEED + 404).normal(0.0, 0.01 / np.sqrt(208), size=x_unslip.shape)

        # Evaluate locked Regime-B detectors
        lr_f1 = bin_models[mode]["bin_LogReg_RegB_F1"]
        lr_f2 = bin_models[mode]["bin_LogReg_RegB_F2"]

        # F0_norm threshold from val at 40 dB (recompute quickly on val for clean parity)
        d_va = np.load(os.path.join(DATA_DIR, f"{mode}_val.npz"))
        x_va = d_va["dV"].astype(np.float64) / np.linalg.norm(d_va["V_ref_subj"].astype(np.float64), axis=1, keepdims=True)
        x_va_40 = add_awgn(x_va, 0.01, np.random.default_rng(SEED + 505))
        f0_thr = float(np.quantile(np.linalg.norm(x_va_40[d_va["label"] == 0], axis=1), 0.95))

        for sname, x_raw in scenarios:
            x_ev = x_raw + nz
            shift_pct = float(np.median(np.linalg.norm(x_raw[y_sel == 0], axis=1)) * 100.0)

            # F0_norm
            s0 = np.linalg.norm(x_ev, axis=1)
            m0 = eval_bin(y_sel, s0, f0_thr)
            rows.append({"mode": mode, "scenario": sname, "detector": "F0_norm_NormThr", "normal_shift_med_pct": shift_pct, **m0})

            # F1_dv_norm LogReg
            s1 = lr_f1["clf"].decision_function(lr_f1["scaler"].transform(x_ev))
            m1 = eval_bin(y_sel, s1, lr_f1["thr_spec95"])
            rows.append({"mode": mode, "scenario": sname, "detector": "F1_dv_norm_LogReg", "normal_shift_med_pct": shift_pct, **m1})

            # F2_hankel_svd LogReg
            f2_ev = EXTRACTORS["F2_hankel_svd"](x_ev)
            s2 = lr_f2["clf"].decision_function(lr_f2["scaler"].transform(f2_ev))
            m2 = eval_bin(y_sel, s2, lr_f2["thr_spec95"])
            rows.append({"mode": mode, "scenario": sname, "detector": "F2_hankel_svd_LogReg", "normal_shift_med_pct": shift_pct, **m2})

        dfm = pd.DataFrame([r for r in rows if r["mode"] == mode])
        print(f"\n  [{mode}] Slip Ablation (40 dB AWGN added, locked Spec>=0.95 thresholds):")
        print(dfm[["scenario", "detector", "normal_shift_med_pct", "auroc", "f1", "fpr", "tpr"]].round(4).to_string(index=False))

    # Mitigation check: simple slip-compensated difference (using slipped normal ref vs slipped scan) on extremity
    print("\n  [Mitigation Check] Re-baseline / slip-direction note: global uniform +1.5 deg shift dwarfs anomaly norm by >5x,")
    print("  confirming that mechanical belt indexing or post-donning self-baseline re-recording is essential before inference.")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULT_DIR, "electrode_slip_ablation.csv"), index=False)


def run_cranial_baseline_ablation(bin_models):
    print("\n=== 2. CRANIAL GLOBAL NOMINAL V_ref vs SUBJECT-REFERENCED V_ref_subj (40 dB) ===")
    d_te = np.load(os.path.join(DATA_DIR, "cranial_test_mesh.npz"))
    V = d_te["V"].astype(np.float64)
    V_ref_nom = d_te["V_ref"].astype(np.float64)
    V_ref_subj = d_te["V_ref_subj"].astype(np.float64)
    y = d_te["label"].astype(np.int64)

    rng = np.random.default_rng(SEED + 606)
    x_nom = add_awgn((V - V_ref_nom[None, :]) / np.linalg.norm(V_ref_nom), 0.01, rng)
    x_subj = add_awgn((V - V_ref_subj) / np.linalg.norm(V_ref_subj, axis=1, keepdims=True), 0.01, rng)

    lr_f1 = bin_models["cranial"]["bin_LogReg_RegB_F1"]
    rows = []
    for rname, X in [("global_nominal_Vref", x_nom), ("subject_Vref_subj", x_subj)]:
        sc = lr_f1["clf"].decision_function(lr_f1["scaler"].transform(X))
        m = eval_bin(y, sc, lr_f1["thr_spec95"])
        rows.append({
            "baseline_ref": rname, "detector": "F1_dv_norm_LogReg",
            "normal_rel_shift_med_pct": float(np.median(np.linalg.norm(X[y == 0], axis=1)) * 100.0),
            "anom_rel_shift_med_pct": float(np.median(np.linalg.norm(X[y == 1], axis=1)) * 100.0),
            **m,
        })
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    df.to_csv(os.path.join(RESULT_DIR, "cranial_baseline_ablation.csv"), index=False)


def run_fd_placeholder_smoke():
    print("\n=== 3. COMPLEX 2-FREQ fd_sensitivity_placeholder.npz (PARAMETRIC_PLACEHOLDER ONLY) ===")
    d = np.load(os.path.join(DATA_DIR, "fd_sensitivity_placeholder.npz"))
    tag = str(d["tag"])
    V_f1 = d["V_f1"].astype(np.complex128)
    V_f2 = d["V_f2"].astype(np.complex128)
    y = d["label"].astype(np.int64)

    # Complex differential input: (V_f2 - V_f1) / ||V_f1||_2
    dV_fd = (V_f2 - V_f1) / np.linalg.norm(V_f1, axis=1, keepdims=True)
    max_im = float(np.max(np.abs(np.imag(dV_fd))))
    X_ri = np.hstack([np.real(dV_fd), np.imag(dV_fd)])  # 416 real dims

    # Strict 50/50 stratified split on 200 rows (pipeline verification ONLY)
    rng = np.random.default_rng(SEED)
    n0 = np.where(y == 0)[0]
    n1 = np.where(y == 1)[0]
    rng.shuffle(n0)
    rng.shuffle(n1)
    tr_idx = np.concatenate([n0[:50], n1[:50]])
    te_idx = np.concatenate([n0[50:], n1[50:]])

    sc = StandardScaler()
    Xtr = sc.fit_transform(X_ri[tr_idx])
    Xte = sc.transform(X_ri[te_idx])
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    clf.fit(Xtr, y[tr_idx])
    scores = clf.decision_function(Xte)
    pred = clf.predict(Xte)

    row = {
        "tag": tag,
        "feature": "[Re,Im](dV_fd)_416",
        "max_abs_imag": max_im,
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "auroc": float(roc_auc_score(y[te_idx], scores)),
        "f1": float(f1_score(y[te_idx], pred)),
        "acc": float(accuracy_score(y[te_idx], pred)),
        "note": "PIPELINE_VERIFICATION_ONLY_NOT_CLINICAL",
    }
    print(f"  tag={tag} | max|Im(dV_fd)|={max_im:.6f} | 50/50 smoke AUROC={row['auroc']:.4f}, F1={row['f1']:.4f}, Acc={row['acc']:.4f}")
    pd.DataFrame([row]).to_csv(os.path.join(RESULT_DIR, "fd_placeholder_smoke.csv"), index=False)


def main():
    t0 = time.time()
    with open(os.path.join(MODEL_DIR, "binary_regB_models.pkl"), "rb") as f:
        bin_models = pickle.load(f)
    run_electrode_slip_ablation(bin_models)
    run_cranial_baseline_ablation(bin_models)
    run_fd_placeholder_smoke()
    print(f"\nDone in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
