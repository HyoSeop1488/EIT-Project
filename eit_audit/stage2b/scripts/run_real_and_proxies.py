"""Stage 2B Step 5 — Real-Hardware Validation & Stage 1B Proxy Sanity Checks.

1. eehernandez 1022.1 (real 16-electrode saline phantom, Localization ONLY):
   - Skips corrupted Block 0 (# Counter:2) and trailing footer 'Unknown Circles:,0'.
   - Retains 722 clean blocks (# Counter:3..724), 16 electrodes x 2048 ADC samples.
   - Features: (a) AC RMS (DC-removed), (b) DFT mag 9.75-10.25 Hz (conditional on fs=128 Hz),
     normalized per frame; logs upper-rail saturation fraction (== 4095).
   - Least-squares circle fit for center (cx0, cy0) vs bbox center (538, 356).
   - Evaluates LogReg (sector8 / quad4) & Ridge (cos, sin -> angle theta) under:
       * PRIMARY: 5-fold contiguous block CV (sequential chunks of ~144 frames)
       * PRIMARY (balanced coverage): 5-fold strided block CV (width=20 frames, gap>=20 frames)
       * SECONDARY (LEAKY_COMPARISON_ONLY): naive random 5-fold CV
2. tarktunataalt (data.csv, drop dup row -> 105 rows):
   - 5-fold Stratified CV (StandardScaler inside pipeline, LogReg + MLP) on:
       * car vs rest (21 / 84)
       * car+fad+mas vs gla+con+adi (54 / 51)
3. yutingpei (train/val/test.npz, 120 complex spectra, 0.001-8192 Hz, 1-3% noise):
   - Complex Hankel-SVD singular values (s_0..s_4) on z_clean vs z_noisy:
     relative error (median / p90 %) & Pearson r across all 120 spectra.
"""

import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
STAGE1B_DIR = "eit_audit/stage1b/downloads"
RESULT_DIR = "eit_audit/stage2b/results"
FS_META = 128.0  # Conditional on metadata claim; excitation carrier freq = UNVERIFIED


def circ_err_deg(a, b):
    d = np.abs(a - b) % 360.0
    return np.minimum(d, 360.0 - d)


def circ_adj_acc(yt, yp, n_sec, tol=1):
    d = np.abs(yt - yp)
    cd = np.minimum(d, n_sec - d)
    return float((cd <= tol).mean())


def fit_circle_ls(xy):
    x, y = xy[:, 0], xy[:, 1]
    x0, y0 = x.mean(), y.mean()
    r0 = np.hypot(x - x0, y - y0).mean()

    def res(p):
        return np.hypot(x - p[0], y - p[1]) - p[2]

    sol = least_squares(res, x0=[x0, y0, r0])
    cx, cy, r = sol.x
    radii = np.hypot(x - cx, y - cy)
    return float(cx), float(cy), float(r), float(radii.std())


def run_eehernandez():
    print("=== 1. EEHERNANDEZ 1022.1 REAL 16-ELECTRODE PHANTOM (LOCALIZATION ONLY) ===")
    ee_dir = os.path.join(STAGE1B_DIR, "eehernandez", "data", "1022.1")
    labels_path = os.path.join(ee_dir, "labels.csv")
    voltage_path = os.path.join(ee_dir, "voltage.csv")

    raw_lbl = pd.read_csv(labels_path, header=None, dtype=str)
    xy_list = []
    skipped_footer = 0
    for i in range(len(raw_lbl)):
        try:
            xy_list.append((float(raw_lbl.iloc[i, 0]), float(raw_lbl.iloc[i, 1])))
        except ValueError:
            skipped_footer += 1
    xy = np.array(xy_list, dtype=np.float64)
    assert len(xy) == 723, f"Expected 723 numeric rows, got {len(xy)}"

    freqs = np.fft.rfftfreq(2048, d=1.0 / FS_META)
    band_mask = (freqs >= 9.75) & (freqs <= 10.25)

    rms_list, dft_list, sat_list = [], [], []
    block_idx = -1
    cur_rows = []

    def flush(bi, rows):
        if bi == 0:
            return  # Drop corrupted Block 0 (# Counter:2)
        arr = np.array(rows, dtype=np.float64)
        assert arr.shape == (16, 2048)
        ac = arr - arr.mean(axis=1, keepdims=True)
        rms = np.sqrt(np.mean(ac ** 2, axis=1))
        spec = np.abs(np.fft.rfft(ac, axis=1))
        dft = np.sqrt(np.mean(spec[:, band_mask] ** 2, axis=1))
        sat = np.mean(arr == 4095.0, axis=1)
        rms_list.append(rms)
        dft_list.append(dft)
        sat_list.append(sat)

    with open(voltage_path, "r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if cur_rows:
                    flush(block_idx, cur_rows)
                    cur_rows = []
                block_idx += 1
            else:
                cur_rows.append(np.fromstring(s, sep=",", dtype=np.float64))
        if cur_rows:
            flush(block_idx, cur_rows)

    rms = np.array(rms_list, dtype=np.float64)
    dft = np.array(dft_list, dtype=np.float64)
    sat = np.array(sat_list, dtype=np.float64)
    xy_c = xy[1:]  # Align with Blocks 1..722
    assert len(rms) == 722 and len(xy_c) == 722

    # Frame L2-normalization to suppress global gain drift
    rms_n = rms / np.linalg.norm(rms, axis=1, keepdims=True)
    dft_n = dft / np.linalg.norm(dft, axis=1, keepdims=True)
    comb_n = np.hstack([rms_n, dft_n])

    cx_ls, cy_ls, r_ls, r_std = fit_circle_ls(xy_c)
    print(f"  Clean blocks: {len(rms)} (dropped Block 0 & {skipped_footer} footer row)")
    print(f"  Rail saturation (==4095): mean={sat.mean()*100:.3f}%, max_block={sat.mean(axis=1).max()*100:.3f}%")
    print(f"  Circle fit: center=({cx_ls:.2f}, {cy_ls:.2f}) vs bbox=(538.00, 356.00) | R={r_ls:.2f} +/- {r_std:.2f} px")

    theta_gt = (np.rad2deg(np.arctan2(xy_c[:, 1] - cy_ls, xy_c[:, 0] - cx_ls)) + 360.0) % 360.0
    quad4 = (theta_gt // 90.0).astype(int) % 4
    sec8 = (theta_gt // 45.0).astype(int) % 8
    cs_gt = np.column_stack([np.cos(np.deg2rad(theta_gt)), np.sin(np.deg2rad(theta_gt))])

    # CV fold definitions
    N = len(rms)
    # 1. Sequential 5-fold contiguous blocks (~144 frames each)
    seq_folds = np.zeros(N, dtype=int)
    for k in range(5):
        s0 = k * N // 5
        s1 = (k + 1) * N // 5
        seq_folds[s0:s1] = k

    # 2. Periodic strided 20-frame blocks (5 folds, every fold sees all quadrants, zero adjacent leakage!)
    block_width = 20
    block_id = np.arange(N) // block_width
    strided_folds = block_id % 5

    # Check angular coverage of sequential vs strided folds
    print("  Sequential fold angle ranges (deg):")
    for k in range(5):
        thk = theta_gt[seq_folds == k]
        print(f"    fold {k} (n={len(thk)}): min={thk.min():.1f}, med={np.median(thk):.1f}, max={thk.max():.1f}, n_sec8={len(np.unique(sec8[seq_folds==k]))}")
    print("  Strided-20 fold sector8 coverage:", [len(np.unique(sec8[strided_folds == k])) for k in range(5)])

    cv_schemes = [
        ("contiguous_seq_5fold", [(np.where(seq_folds != k)[0], np.where(seq_folds == k)[0]) for k in range(5)]),
        ("strided_blk20_5fold", [(np.where(strided_folds != k)[0], np.where(strided_folds == k)[0]) for k in range(5)]),
        ("random_5fold_LEAKY_COMPARISON_ONLY", list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(rms))),
    ]

    feat_sets = {
        "RMS_norm16": rms_n,
        "DFT10_norm16": dft_n,
        "RMS+DFT10_norm32": comb_n,
    }

    rows = []
    plot_cache = {}

    for cv_name, splits in cv_schemes:
        for fname, X in feat_sets.items():
            # Sector-8 & Quad-4 LogReg
            for tname, y, n_sec in [("sector8", sec8, 8), ("quadrant4", quad4, 4)]:
                accs, adj1s = [], []
                for tr, te in splits:
                    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=2.0, max_iter=2000, random_state=SEED))
                    pipe.fit(X[tr], y[tr])
                    yp = pipe.predict(X[te])
                    accs.append(accuracy_score(y[te], yp))
                    adj1s.append(circ_adj_acc(y[te], yp, n_sec, tol=1))
                rows.append({
                    "cv": cv_name, "features": fname, "task": tname, "model": "LogReg",
                    "metric_primary": float(np.mean(accs)), "std": float(np.std(accs)),
                    "adj1_acc": float(np.mean(adj1s)), "ang_err_med_deg": float("nan"), "ang_err_p90_deg": float("nan"),
                })

            # Ridge (cos, sin -> theta)
            oof_theta = np.zeros(N, dtype=np.float64)
            for tr, te in splits:
                pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
                pipe.fit(X[tr], cs_gt[tr])
                pred_cs = pipe.predict(X[te])
                oof_theta[te] = (np.rad2deg(np.arctan2(pred_cs[:, 1], pred_cs[:, 0])) + 360.0) % 360.0
            errs = circ_err_deg(theta_gt, oof_theta)
            sec_pred = (oof_theta // 45.0).astype(int) % 8
            rows.append({
                "cv": cv_name, "features": fname, "task": "angle_reg", "model": "Ridge(cos,sin)",
                "metric_primary": float(accuracy_score(sec8, sec_pred)), "std": float("nan"),
                "adj1_acc": circ_adj_acc(sec8, sec_pred, 8, tol=1),
                "ang_err_med_deg": float(np.median(errs)), "ang_err_p90_deg": float(np.percentile(errs, 90)),
            })
            if cv_name == "strided_blk20_5fold" and fname == "RMS+DFT10_norm32":
                plot_cache["theta_pred_strided"] = oof_theta
                plot_cache["errs_strided"] = errs

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULT_DIR, "eehernandez_1022_1_validation.csv"), index=False)
    print("\n  Results:")
    print(df[df["features"] == "RMS+DFT10_norm32"].round(4).to_string(index=False))

    np.savez_compressed(
        os.path.join(RESULT_DIR, "eehernandez_plot_cache.npz"),
        xy=xy_c, cx_ls=cx_ls, cy_ls=cy_ls, r_ls=r_ls,
        theta_gt=theta_gt, strided_folds=strided_folds,
        **plot_cache,
    )


def run_tarktunataalt():
    print("\n=== 2. TARKTUNATAALT BREAST EIS PROXY (105 DEDUPED ROWS, 5-FOLD STRATIFIED CV) ===")
    path = os.path.join(STAGE1B_DIR, "tarktunataalt", "data.csv")
    df = pd.read_csv(path)
    n_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"  Raw rows: {n_raw} -> Deduplicated: {len(df)} | Counts: {df['Class'].value_counts().to_dict()}")

    X = df.drop(columns=["Class"]).to_numpy(dtype=np.float64)
    tasks = {
        "car_vs_rest": (df["Class"] == "car").astype(int).to_numpy(),
        "path_car_fad_mas_vs_gla_con_adi": df["Class"].isin(["car", "fad", "mas"]).astype(int).to_numpy(),
    }

    rows = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tname, y in tasks.items():
        pos_c = int(y.sum())
        neg_c = int((1 - y).sum())
        for mname, clf in [
            ("LogReg", LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)),
            ("MLP", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=SEED)),
        ]:
            aucs, f1s = [], []
            for tr, te in skf.split(X, y):
                pipe = make_pipeline(StandardScaler(), clf)
                pipe.fit(X[tr], y[tr])
                sc = pipe.decision_function(X[te]) if hasattr(pipe, "decision_function") else pipe.predict_proba(X[te])[:, 1]
                yp = pipe.predict(X[te])
                aucs.append(roc_auc_score(y[te], sc))
                f1s.append(f1_score(y[te], yp))
            row = {
                "task": tname, "pos_neg": f"{pos_c}/{neg_c}", "model": mname,
                "auroc_mean": float(np.mean(aucs)), "auroc_std": float(np.std(aucs)),
                "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
            }
            rows.append(row)
            print(f"  {tname:32s} ({pos_c}/{neg_c}) | {mname:6s}: AUROC={row['auroc_mean']:.4f}+/-{row['auroc_std']:.4f}, F1={row['f1_mean']:.4f}+/-{row['f1_std']:.4f}")
    pd.DataFrame(rows).to_csv(os.path.join(RESULT_DIR, "tarktunataalt_proxy_cv.csv"), index=False)


def hankel_sv(z, L=10):
    K = len(z) - L + 1
    H = np.empty((L, K), dtype=np.complex128)
    for i in range(L):
        H[i] = z[i:i + K]
    return np.linalg.svd(H, compute_uv=False)


def run_yutingpei():
    print("\n=== 3. YUTINGPEI COMPLEX SPECTRA PROXY (120 SPECTRA, HANKEL-SVD ROBUSTNESS) ===")
    y_dir = os.path.join(STAGE1B_DIR, "yutingpei", "data", "example")
    zc_all, zn_all = [], []
    for sp in ["train", "val", "test"]:
        d = np.load(os.path.join(y_dir, f"{sp}.npz"))
        zc_all.append(d["z_clean"].astype(np.complex128))
        zn_all.append(d["z"].astype(np.complex128))
    zc = np.vstack(zc_all)
    zn = np.vstack(zn_all)
    assert zc.shape == (120, 20)

    rel_errs = []
    pearsons = []
    for i in range(len(zc)):
        sc = hankel_sv(zc[i], L=10)[:5]
        sn = hankel_sv(zn[i], L=10)[:5]
        rel_errs.append(np.linalg.norm(sn - sc) / np.linalg.norm(sc))
        pearsons.append(pearsonr(sc, sn)[0])

    row = {
        "n_spectra": int(len(zc)),
        "hankel_shape": "10x11_complex",
        "sv_compared": "s0..s4",
        "rel_err_med_pct": float(np.median(rel_errs) * 100.0),
        "rel_err_p90_pct": float(np.percentile(rel_errs, 90) * 100.0),
        "pearson_r_med": float(np.median(pearsons)),
        "pearson_r_min": float(np.min(pearsons)),
    }
    print(
        f"  120 complex spectra (10x11 Hankel, s0..s4): rel_err med={row['rel_err_med_pct']:.3f}%, "
        f"p90={row['rel_err_p90_pct']:.3f}%, Pearson r med={row['pearson_r_med']:.6f}, min={row['pearson_r_min']:.6f}"
    )
    pd.DataFrame([row]).to_csv(os.path.join(RESULT_DIR, "yutingpei_hankel_robustness.csv"), index=False)


def main():
    t0 = time.time()
    run_eehernandez()
    run_tarktunataalt()
    run_yutingpei()
    print(f"\nDone in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
