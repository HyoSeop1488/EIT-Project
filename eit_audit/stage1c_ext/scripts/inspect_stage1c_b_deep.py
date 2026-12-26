#!/usr/bin/env python3
"""Stage 1C-B Deep Follow-up Inspection (100% local, strict safety invariants):
1. RestrictedUnpickler for Zenodo 14833292 v0.pkl & noise.pkl (EXACT 11 audited numpy+pandas+slice globals ONLY).
2. Static read of 24120439 Example_CylinderPhantom_LinearDifferenceImaging.m + mesh stats.
3. KTC 2023 EvaluationData_full/evaluation_datasets/* & TrainingData/* measurement arrays + ref shift.
4. FIPS 1203914 ALL 38 .mat files + adjacent-slice signal shift vs datamat_1_0.mat.
5. Zenodo 25520786 LabOne .txt parser + baseline CV (%) per site & frequency (vs liuxx012 0.91% / 2.90%).
"""
import collections
import glob
import json
import os
import pickle
import sys
import numpy as np
import pandas as pd
import scipy.io

STAGE_DIR = "eit_audit/stage1c_ext"
DL_DIR = os.path.join(STAGE_DIR, "downloads")
LOG_PATH = os.path.join(STAGE_DIR, "logs/inspect_stage1c_b_deep.txt")

# EXACT 11 globals verified via memo-aware pickletools.genops opcode audit in step 2:
STRICT_ALLOWLIST = {
    ("builtins", "slice"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.numeric", "_frombuffer"),
    ("pandas._libs.internals", "_unpickle_block"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
    ("pandas.core.internals.managers", "BlockManager"),
}


class AllowlistedPandasUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in STRICT_ALLOWLIST:
            raise pickle.UnpicklingError(f"BLOCKED global: {module}.{name}")
        mod = __import__(module, fromlist=[name])
        return getattr(mod, name)


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def write(self, msg=""):
        sys.stdout.write(msg + "\n")
        self.f.write(msg + "\n")

    def close(self):
        self.f.close()


def check_14833292(log):
    log.write("\n=== [1] Zenodo 14833292 v0.pkl & noise.pkl (Strict 11-global Allowlist) ===")
    objs = {}
    for fname in ["v0.pkl", "noise.pkl"]:
        p = os.path.join(DL_DIR, "14833292", fname)
        with open(p, "rb") as f:
            obj = AllowlistedPandasUnpickler(f).load()
        objs[fname] = obj
        log.write(f"  {fname}: type={type(obj).__name__}, shape={obj.shape}, columns={list(obj.columns)}")
        for col in obj.columns:
            s = obj[col]
            log.write(f"    col '{col}': dtype={s.dtype}, len={len(s)}")
            sample = s.iloc[0]
            if isinstance(sample, np.ndarray):
                shapes = collections.Counter(np.asarray(x).shape for x in s)
                dtypes = collections.Counter(str(np.asarray(x).dtype) for x in s)
                log.write(f"      cell ndarray shapes={dict(shapes)}, dtypes={dict(dtypes)}")
                arr = np.stack([np.asarray(x) for x in s], axis=0)
                if np.iscomplexobj(arr):
                    z = arr.astype(np.complex128)
                    nans = int((np.isnan(z.real) | np.isnan(z.imag)).sum())
                    infs = int((np.isinf(z.real) | np.isinf(z.imag)).sum())
                    mag = np.abs(z)
                    log.write(f"      stacked {arr.shape}: NaN={nans}, Inf={infs}, |z|=[{mag.min():.4g}, med={np.median(mag):.4g}, max={mag.max():.4g}], Re=[{z.real.min():.4g}, {z.real.max():.4g}], Im=[{z.imag.min():.4g}, {z.imag.max():.4g}]")
                else:
                    x = arr.astype(np.float64)
                    log.write(f"      stacked {arr.shape}: NaN={int(np.isnan(x).sum())}, Inf={int(np.isinf(x).sum())}, range=[{x.min():.4g}, {x.max():.4g}]")
            else:
                log.write(f"      first 3 vals: {list(s.iloc[:3])}")

    v0_df, ns_df = objs["v0.pkl"], objs["noise.pkl"]
    v0_arr = v0_df["v0"].to_numpy(dtype=np.float64)
    ns_arr = np.stack([np.asarray(x) for x in ns_df["voltages"]], axis=0).astype(np.complex128)
    v0_norm = float(np.linalg.norm(v0_arr))
    mag_ns = np.abs(ns_arr)
    re_ns = ns_arr.real
    # Check whether v0 equals mean(|voltages|) or mean(Re(voltages))
    err_vs_mag = float(np.linalg.norm(mag_ns.mean(axis=0) - v0_arr)) / v0_norm
    err_vs_re = float(np.linalg.norm(re_ns.mean(axis=0) - v0_arr)) / v0_norm
    # Complex frame-to-frame noise relative to mean complex frame & vs v0
    ns_mean_c = ns_arr.mean(axis=0)
    c_norm = float(np.linalg.norm(ns_mean_c))
    diff_c = np.linalg.norm(ns_arr - ns_mean_c[None, :], axis=1) / c_norm
    ch_std_c = float(np.linalg.norm(np.std(ns_arr, axis=0))) / c_norm
    diff_mag_v0 = np.linalg.norm(mag_ns - v0_arr[None, :], axis=1) / v0_norm
    diff_re_v0 = np.linalg.norm(re_ns - v0_arr[None, :], axis=1) / v0_norm
    snr_c_db = -20.0 * np.log10(np.median(diff_c)) if np.median(diff_c) > 0 else np.inf
    snr_mag_db = -20.0 * np.log10(np.median(diff_mag_v0)) if np.median(diff_mag_v0) > 0 else np.inf
    log.write(f"  v0 vs mean(noise.voltages) check (n_frames={len(ns_arr)}, n_ch={v0_arr.size}):")
    log.write(f"    ||v0||_2 = {v0_norm:.6g}, ||mean(complex)||_2 = {c_norm:.6g}, zero_ch(v0) = {int((v0_arr == 0).sum())}")
    log.write(f"    ||mean(|V|) - v0|| / ||v0|| = {err_vs_mag*100:.6f}% | ||mean(Re(V)) - v0|| / ||v0|| = {err_vs_re*100:.6f}%")
    log.write(f"    complex noise CV (||V - mean(V)|| / ||mean(V)||): med={np.median(diff_c)*100:.4f}%, mean={np.mean(diff_c)*100:.4f}%, p95={np.percentile(diff_c,95)*100:.4f}%, max={np.max(diff_c)*100:.4f}% (SNR_med={snr_c_db:.2f} dB)")
    log.write(f"    ||std(V_complex, axis=0)|| / ||mean(V_complex)|| = {ch_std_c*100:.4f}%")
    log.write(f"    magnitude CV vs v0 (|| |V| - v0 || / ||v0||): med={np.median(diff_mag_v0)*100:.4f}%, max={np.max(diff_mag_v0)*100:.4f}% (SNR_med={snr_mag_db:.2f} dB)")
    log.write(f"    real-part CV vs v0 (|| Re(V) - v0 || / ||v0||): med={np.median(diff_re_v0)*100:.4f}%, max={np.max(diff_re_v0)*100:.4f}%")
    log.write(f"    v0[:8]      = {[round(float(x), 6) for x in v0_arr[:8]]}")
    log.write(f"    mean|V|[:8] = {[round(float(x), 6) for x in mag_ns.mean(axis=0)[:8]]}")
    log.write(f"    meanRe [:8] = {[round(float(x), 6) for x in re_ns.mean(axis=0)[:8]]}")
    # Also check if images in noise.pkl are all zeros (empty tank)
    imgs = np.stack([np.asarray(x) for x in ns_df["images"]], axis=0)
    log.write(f"    noise.images min={imgs.min()}, max={imgs.max()}, unique_vals_count={len(np.unique(imgs))}")


def check_24120439(log):
    log.write("\n=== [2] Zenodo 24120439 AgarCylinderPhantom Static Code & Meshes ===")
    ex_m = os.path.join(DL_DIR, "24120439/extracted/AgarCylinderPhantom/ExampleCodes/Example_CylinderPhantom_LinearDifferenceImaging.m")
    if os.path.exists(ex_m):
        log.write("  --- Example_CylinderPhantom_LinearDifferenceImaging.m (STATIC TEXT) ---")
        with open(ex_m, "r", encoding="utf-8", errors="replace") as f:
            log.write(f.read().strip())
    for mname in ["mesh_AgarCylinderPhantom_2D_forward_2815.mat", "mesh_AgarCylinderPhantom_2D_inverse_1197.mat"]:
        mp = os.path.join(DL_DIR, "24120439/extracted/AgarCylinderPhantom/Data", mname)
        mat = scipy.io.loadmat(mp)
        ms = mat["mesh"][0, 0]
        nodes = ms["nodes"]
        elems = ms["elements"]
        el_field = ms["electrodes"]
        all_el = ms["allElectrodes"]
        r = np.linalg.norm(nodes[:, :2], axis=1)
        log.write(f"  {mname}: nodes={nodes.shape}, elements={elems.shape}, n_el_struct={el_field.shape}, allElectrodes={all_el.shape}, r_nodes=[{r.min():.4f}, {r.max():.4f}]")


def check_10986692(log):
    log.write("\n=== [3] Zenodo 10986692 KTC 2023 Measurement Arrays ===")
    eval_mats = sorted(glob.glob(os.path.join(DL_DIR, "10986692/extracted/eval/EvaluationData_full/evaluation_datasets", "*", "*.mat")))
    log.write(f"  Evaluation measurement .mat files: {len(eval_mats)}")
    for mp in eval_mats[:8]:
        rel = os.path.relpath(mp, os.path.join(DL_DIR, "10986692/extracted/eval"))
        mat = scipy.io.loadmat(mp)
        keys = [k for k in mat.keys() if not k.startswith("__")]
        parts = []
        for k in keys:
            v = mat[k]
            if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
                parts.append(f"{k}:{v.shape}/{v.dtype} NaN={int(np.isnan(v).sum())} Inf={int(np.isinf(v).sum())} [{v.min():.4g},{v.max():.4g}]")
            else:
                parts.append(f"{k}:{type(v).__name__}")
        log.write(f"    {rel}: " + "; ".join(parts))

    # Signal shifts on level1..7
    ref_p = os.path.join(DL_DIR, "10986692/extracted/eval/EvaluationData_full/evaluation_datasets/level1/ref.mat")
    if os.path.exists(ref_p):
        ref = scipy.io.loadmat(ref_p)
        u_ref = ref["Uelref"].ravel()
        rn = float(np.linalg.norm(u_ref))
        log.write(f"  level1 ref.mat: Injref={ref['Injref'].shape}, Mpat={ref['Mpat'].shape}, Uelref={u_ref.shape}, ||Uelref||={rn:.4g}")
        for lvl in ["level1", "level2", "level3", "level4", "level5", "level6", "level7"]:
            d_dir = os.path.join(DL_DIR, "10986692/extracted/eval/EvaluationData_full/evaluation_datasets", lvl)
            if not os.path.isdir(d_dir):
                continue
            lr = scipy.io.loadmat(os.path.join(d_dir, "ref.mat"))["Uelref"].ravel()
            lrn = float(np.linalg.norm(lr))
            shifts = []
            for dn in sorted(glob.glob(os.path.join(d_dir, "data*.mat"))):
                du = scipy.io.loadmat(dn)["Uel"].ravel()
                shifts.append(f"{os.path.basename(dn)}:{np.linalg.norm(du-lr)/lrn*100:.2f}%")
            log.write(f"    {lvl} (||ref||={lrn:.3g}, len={lr.size}): " + ", ".join(shifts))

    # TrainingData inside Codes_Python
    td_dir = os.path.join(DL_DIR, "10986692/extracted/codes_python/Codes_Python/TrainingData")
    if os.path.isdir(td_dir):
        tref = scipy.io.loadmat(os.path.join(td_dir, "ref.mat"))
        tu_key = "Uelref" if "Uelref" in tref else "Uel"
        tu_ref = tref[tu_key].ravel()
        trn = float(np.linalg.norm(tu_ref))
        log.write(f"  TrainingData ref.mat: keys={[k for k in tref if not k.startswith('__')]}, Injref={tref['Injref'].shape}, Mpat={tref['Mpat'].shape}, {tu_key}={tu_ref.shape}, ||ref||={trn:.4g}")
        for dn in sorted(glob.glob(os.path.join(td_dir, "data*.mat"))):
            dm = scipy.io.loadmat(dn)
            du = dm["Uel"].ravel()
            log.write(f"    {os.path.basename(dn)}: len={du.size}, NaN={int(np.isnan(du).sum())}, Inf={int(np.isinf(du).sum())}, ||dV||/||ref||={np.linalg.norm(du-tu_ref)/trn*100:.2f}%")


def check_1203914(log):
    log.write("\n=== [4] Zenodo 1203914 FIPS 2D Circular Saline Tank (All 38 .mat files) ===")
    mats = sorted(glob.glob(os.path.join(DL_DIR, "1203914/extracted/data_mat_files", "*.mat")))
    log.write(f"  Total .mat files: {len(mats)}")
    ref_p = os.path.join(DL_DIR, "1203914/extracted/data_mat_files/datamat_1_0.mat")
    ref = scipy.io.loadmat(ref_p)
    cp = ref["CurrentPattern"]
    mp = ref["MeasPattern"]
    u_ref = ref["Uel"]
    log.write(f"  datamat_1_0.mat: CurrentPattern={cp.shape}, MeasPattern={mp.shape}, Uel={u_ref.shape}")
    # Inspect adjacent set (cols 0..15 per LoadData.m UseTheseInj = 1:16)
    cp_adj = cp[:, :16]
    log.write(f"  First 3 adjacent CurrentPattern cols (nonzero el idx, val):")
    for c in range(3):
        nz = [(int(i), round(float(cp_adj[i, c]), 3)) for i in np.where(cp_adj[:, c] != 0)[0]]
        log.write(f"    col {c}: {nz}")
    log.write(f"  First 3 MeasPattern cols (nonzero el idx, val):")
    for c in range(3):
        nz = [(int(i), int(mp[i, c])) for i in np.where(mp[:, c] != 0)[0]]
        log.write(f"    col {c}: {nz}")
    # Build 208-ch mask: exclude measurements touching current-injecting electrodes
    adj_mask = np.zeros((16, 16), dtype=bool)
    for j in range(16):
        inj_els = set(np.where(cp_adj[:, j] != 0)[0])
        for m in range(16):
            meas_els = set(np.where(mp[:, m] != 0)[0])
            if not (inj_els & meas_els):
                adj_mask[m, j] = True
    log.write(f"  Non-current-carrying adjacent channels: {int(adj_mask.sum())} (expected 16x13 = 208!)")
    u_ref_all = u_ref.ravel()
    u_ref_208 = u_ref[:, :16][adj_mask]
    rn_all = float(np.linalg.norm(u_ref_all))
    rn_208 = float(np.linalg.norm(u_ref_208))
    log.write(f"  ||ref_all(1264)||={rn_all:.4g}, ||ref_adj208||={rn_208:.4g}")

    nan_total = 0
    inf_total = 0
    shifts_208 = []
    shifts_all = []
    names = []
    for mpath in mats:
        bname = os.path.basename(mpath)
        names.append(bname)
        m = scipy.io.loadmat(mpath)
        u = m["Uel"]
        nan_total += int(np.isnan(u).sum())
        inf_total += int(np.isinf(u).sum())
        if bname == "datamat_1_0.mat":
            continue
        s_all = float(np.linalg.norm(u.ravel() - u_ref_all)) / rn_all * 100
        s_208 = float(np.linalg.norm(u[:, :16][adj_mask] - u_ref_208)) / rn_208 * 100
        shifts_all.append(s_all)
        shifts_208.append(s_208)
    log.write(f"  Files: {names}")
    log.write(f"  Total NaN={nan_total}, Total Inf={inf_total} across all {len(mats)} files")
    log.write(f"  Relative shift vs datamat_1_0 (all 1264 ch): min={min(shifts_all):.2f}%, med={np.median(shifts_all):.2f}%, max={max(shifts_all):.2f}%")
    log.write(f"  Relative shift vs datamat_1_0 (adj 208 ch):  min={min(shifts_208):.2f}%, med={np.median(shifts_208):.2f}%, max={max(shifts_208):.2f}%")


def parse_labone_txt(path):
    """Parse Zurich Instruments LabOne config + tab-separated data block (European comma decimals)."""
    meta = {}
    header = None
    data_start_line = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, raw in enumerate(f):
            line = raw.strip()
            if not line:
                continue
            if header is None:
                if line.startswith("#"):
                    continue
                # Header line contains column names like 'timestamp' or 'freq' or non-slash tokens
                if "/" not in line and ("\t" in line):
                    header = [c.strip() for c in line.split("\t") if c.strip() != ""]
                    data_start_line = i + 1
                    break
                parts = line.split("\t")
                if len(parts) >= 2:
                    k = parts[0].strip()
                    v = parts[1].strip().replace(",", ".")
                    meta[k] = v
    if header is None:
        return meta, None, None
    # Load data rows fast using pandas
    df = pd.read_csv(
        path,
        sep="\t",
        skiprows=data_start_line,
        header=None,
        decimal=",",
        engine="c",
        on_bad_lines="skip",
    )
    # Trim trailing empty column if present
    if df.shape[1] == len(header) + 1 and df.iloc[:, -1].isna().all():
        df = df.iloc[:, :-1]
    if df.shape[1] == len(header):
        df.columns = header
    return meta, header, df


def check_25520786(log):
    log.write("\n=== [5] Zenodo 25520786 Peripheral Artery EBI + ECG/PPG (All 21 files) ===")
    files = sorted(glob.glob(os.path.join(DL_DIR, "25520786/extracted", "*.txt")))
    log.write(f"  Files found: {len(files)}")
    if not files:
        return

    # Show full metadata & header structure of the first file
    meta0, hdr0, df0 = parse_labone_txt(files[0])
    log.write(f"  Sample file: {os.path.basename(files[0])}")
    interesting_keys = [k for k in sorted(meta0.keys()) if any(tok in k for tok in ("FREQ", "RATE", "TIMECONSTANT", "AMPLITUDE", "IMP", "RANGE", "ENABLE"))]
    log.write(f"  LabOne config keys (subset of {len(meta0)}):")
    for k in interesting_keys[:30]:
        log.write(f"    {k} = {meta0[k]}")
    log.write(f"  Header ({len(hdr0) if hdr0 else 0} cols): {hdr0}")
    if df0 is not None:
        log.write(f"  Data shape={df0.shape}, dtypes={dict(df0.dtypes.astype(str))}")
        log.write(f"  First 3 rows:\n{df0.head(3).to_string()}")

    # Wait: check whether each file has 1 freq or multiple demodulators / freqs!
    rows = []
    for p in files:
        bn = os.path.basename(p)
        site = bn.split("_", 1)[0]
        meta, hdr, df = parse_labone_txt(p)
        if df is None or len(df) == 0:
            log.write(f"  SKIP {bn}: failed to parse")
            continue
        freqs = sorted({round(float(v), 1) for k, v in meta.items() if "OSCS/" in k and k.endswith("/FREQ") and float(v) > 0})
        rate_vals = [float(v) for k, v in meta.items() if k.endswith("/RATE") and float(v) > 0]
        fs_cfg = rate_vals[0] if rate_vals else np.nan
        # Detect time column
        time_col = hdr[0] if hdr else None
        t_vals = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().values
        if len(t_vals) > 2:
            dt = np.diff(t_vals)
            med_dt = float(np.median(dt))
            # Zurich Instruments timestamps may be seconds or ticks (check scale)
            dur = float(t_vals[-1] - t_vals[0])
            fs_est = 1.0 / med_dt if med_dt > 0 else np.nan
        else:
            med_dt, dur, fs_est = np.nan, np.nan, np.nan
        nans = int(df.isna().sum().sum())
        num_df = df.apply(pd.to_numeric, errors="coerce")
        infs = int(np.isinf(num_df.to_numpy(dtype=float)).sum())
        row = {
            "file": bn,
            "site": site,
            "rows": len(df),
            "cols": df.shape[1],
            "nans": nans,
            "infs": infs,
            "freqs_hz_cfg": freqs,
            "fs_cfg": round(fs_cfg, 2) if np.isfinite(fs_cfg) else None,
            "med_dt": med_dt,
            "dur_raw": dur,
            "fs_est": fs_est,
            "col_cv_pct": {},
            "col_mean": {},
            "col_std": {},
        }
        # Compute CV (%) for every numeric column except timestamp
        for c in num_df.columns[1:]:
            arr = num_df[c].dropna().to_numpy(dtype=float)
            if len(arr) == 0:
                continue
            mu = float(np.mean(arr))
            sd = float(np.std(arr))
            row["col_mean"][str(c)] = round(mu, 6)
            row["col_std"][str(c)] = round(sd, 6)
            if abs(mu) > 1e-12:
                row["col_cv_pct"][str(c)] = round(abs(sd / mu) * 100.0, 4)
        rows.append(row)

    summary_json = os.path.join(STAGE_DIR, "logs/zenodo_25520786_summary.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    log.write(f"\n  Saved full per-file summary to {summary_json}")
    log.write("  Per-file summary (site | rows | freqs_Hz_cfg | dur_raw | NaN/Inf | col_CV%):")
    for r in rows:
        log.write(f"    {r['file']:<38} | {r['site']:<8} | n={r['rows']:>6} | f={r['freqs_hz_cfg']} | fs_cfg={r['fs_cfg']} | dur={r['dur_raw']:.2f} | NaN={r['nans']} Inf={r['infs']} | CV%={r['col_cv_pct']}")


def main():
    log = Tee(LOG_PATH)
    log.write("=== STAGE 1C-B DEEP FOLLOW-UP INSPECTION ===")
    check_14833292(log)
    check_24120439(log)
    check_10986692(log)
    check_1203914(log)
    check_25520786(log)
    log.write("\n=== DEEP INSPECTION COMPLETE ===")
    log.close()
    print(f"\nSaved {LOG_PATH}")


if __name__ == "__main__":
    main()
