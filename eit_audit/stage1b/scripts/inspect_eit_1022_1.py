import os
import math
import numpy as np
import pandas as pd

DATA_DIR = "./eit_audit/stage1b/downloads/eehernandez"
LOG_PATH = "./eit_audit/stage1b/logs/eit_1022_1_inspection.txt"

lines = []
def log(s=""):
    print(s)
    lines.append(s)

labels_path = os.path.join(DATA_DIR, "data/1022.1/labels.csv")
voltage_path = os.path.join(DATA_DIR, "data/1022.1/voltage.csv")

log("=== EEHERNANDEZ/EIT-SIGNAL-RECONSTRUCTION (1022.1) BLOCK-AWARE STREAMING INSPECTION ===")

# 0. Files on disk
log("\n--- 0. FILES PRESENT ON DISK ---")
for root, _, files in os.walk(DATA_DIR):
    for f in sorted(files):
        p = os.path.join(root, f)
        log(f"  {os.path.relpath(p, DATA_DIR)}: {os.path.getsize(p):,} bytes ({os.path.getsize(p)/(1024*1024):.3f} MB)")

# 1. labels.csv
log("\n--- 1. labels.csv INSPECTION ---")
ldf_raw = pd.read_csv(labels_path, header=None, dtype=str)
log(f"  path: {labels_path} | size={os.path.getsize(labels_path):,} B")
log(f"  raw shape (header=None): {ldf_raw.shape} (incl. footer)")
log(f"  raw first 3 lines: {ldf_raw.iloc[:3].values.tolist()}")
log(f"  raw last 3 lines: {ldf_raw.iloc[-3:].values.tolist()}")
log(f"  raw null counts: {ldf_raw.isna().sum().to_dict()}")
ldf_num = ldf_raw.apply(pd.to_numeric, errors="coerce")
valid_mask = ldf_num.notna().all(axis=1)
bad_rows = ldf_raw[~valid_mask]
valid_label_rows = int(valid_mask.sum())
log(f"  numeric (x,y) rows: {valid_label_rows} | non-numeric rows: {len(bad_rows)}")
if len(bad_rows) > 0:
    log(f"  non-numeric row(s): {bad_rows.values.tolist()}")
ldf = ldf_num[valid_mask].copy()
ldf.columns = ["x_px", "y_px"]
log(f"  duplicate numeric (x,y) pairs: {int(ldf.duplicated().sum())}")
for c in ldf.columns:
    s = ldf[c]
    log(f"  [{c}] min={s.min():.6g}, med={s.median():.6g}, mean={s.mean():.6g}, max={s.max():.6g}, std={s.std():.6g}, zeros={int((s==0).sum())}, neg={int((s<0).sum())}")
# Check spatial geometry of (x, y) trajectory
cx, cy = (ldf["x_px"].min() + ldf["x_px"].max()) / 2.0, (ldf["y_px"].min() + ldf["y_px"].max()) / 2.0
radii = np.hypot(ldf["x_px"] - cx, ldf["y_px"] - cy)
log(f"  (x,y) bbox center=({cx:.1f}, {cy:.1f}) | radius from bbox center: min={radii.min():.1f}, med={radii.median():.1f}, max={radii.max():.1f}, std={radii.std():.1f}")
text_blob = ldf_raw.astype(str).agg(" ".join, axis=1).str.lower()
hits = int(text_blob.str.contains(r"empty|base|ref|norm|none|null|blank|bg|background|unknown", regex=True).sum())
log(f"  Raw rows containing empty/baseline/normal/unknown keywords: {hits}")

# 2. voltage.csv block-aware stream
log("\n--- 2. voltage.csv BLOCK-AWARE STREAMING INSPECTION ---")
sz = os.path.getsize(voltage_path)
log(f"  path: {voltage_path} | size={sz:,} B ({sz/(1024*1024):.3f} MB)")
with open(voltage_path, "r", encoding="utf-8", errors="replace") as f:
    raw3 = [f.readline().rstrip("\r\n") for _ in range(3)]
for i, rl in enumerate(raw3):
    log(f"  raw L{i} (len={len(rl)}): {rl[:200]}")

comment_lines = []
block_row_counts = []
cur_count = None
data_rows = 0
col_counts = {}
nan_cnt = 0
inf_cnt = 0
nonnum_cnt = 0
non_int_cnt = 0
neg_cnt = 0
zero_cnt = 0
pos_cnt = 0
g_min = np.inf
g_max = -np.inf
total_n = 0
total_mean = 0.0
total_m2 = 0.0

col_min = None
col_max = None
col_all_zero = None

block0_rows = []
block1_row0 = None
block_last_row0 = None
block_means = []
cur_block_vals = []
cur_block_idx = -1

with open(voltage_path, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            comment_lines.append(s)
            if cur_count is not None:
                block_row_counts.append(cur_count)
                if cur_block_vals:
                    block_means.append(float(np.mean(cur_block_vals)))
            cur_count = 0
            cur_block_vals = []
            cur_block_idx += 1
            continue
        arr = np.fromstring(s, sep=",", dtype=np.float64)
        expected = s.count(",") + 1
        if arr.size != expected:
            parts = s.split(",")
            vals = np.full(len(parts), np.nan, dtype=np.float64)
            for j, tok in enumerate(parts):
                t = tok.strip()
                if t == "" or t.lower() == "nan":
                    nan_cnt += 1
                else:
                    try:
                        vals[j] = float(t)
                    except ValueError:
                        nonnum_cnt += 1
            arr = vals

        col_counts[int(arr.size)] = col_counts.get(int(arr.size), 0) + 1
        if col_min is None and arr.size == 2048:
            col_min = np.full(2048, np.inf)
            col_max = np.full(2048, -np.inf)
            col_all_zero = np.ones(2048, dtype=bool)

        fin = np.isfinite(arr)
        inf_c = int(np.isinf(arr).sum())
        inf_cnt += inf_c
        nan_c = int(np.isnan(arr).sum())
        if arr.size == expected and nan_c > 0:
            nan_cnt += nan_c
        if fin.any():
            v = arr[fin]
            neg_cnt += int((v < 0).sum())
            zero_cnt += int((v == 0).sum())
            pos_cnt += int((v > 0).sum())
            non_int_cnt += int(np.sum(v != np.floor(v)))
            cmin, cmax = float(v.min()), float(v.max())
            if cmin < g_min: g_min = cmin
            if cmax > g_max: g_max = cmax
            cn = v.size
            cmean = float(v.mean())
            cm2 = float(np.sum((v - cmean) ** 2))
            if total_n == 0:
                total_n, total_mean, total_m2 = cn, cmean, cm2
            else:
                delta = cmean - total_mean
                new_n = total_n + cn
                total_mean += delta * cn / new_n
                total_m2 += cm2 + delta * delta * total_n * cn / new_n
                total_n = new_n
            cur_block_vals.append(cmean)
        if arr.size == 2048 and fin.all():
            col_min = np.minimum(col_min, arr)
            col_max = np.maximum(col_max, arr)
            col_all_zero &= (arr == 0)

        if cur_block_idx == 0 and len(block0_rows) < 16:
            block0_rows.append(arr.copy())
        elif cur_block_idx == 1 and block1_row0 is None:
            block1_row0 = arr.copy()
        if cur_count == 0:
            block_last_row0 = arr.copy()

        cur_count = (cur_count or 0) + 1
        data_rows += 1

if cur_count is not None:
    block_row_counts.append(cur_count)
    if cur_block_vals:
        block_means.append(float(np.mean(cur_block_vals)))

g_std = math.sqrt(total_m2 / total_n) if total_n > 0 else float("nan")
from collections import Counter
log("\n  --- BLOCK & FORMAT SUMMARY ---")
log(f"  comment header lines (# ...): {len(comment_lines)} | first 5: {comment_lines[:5]} | last 5: {comment_lines[-5:]}")
log(f"  unique comment texts: {len(set(comment_lines))} / {len(comment_lines)} (e.g. duplicated Counter IDs? {Counter(comment_lines).most_common(3)})")
log(f"  rows per block distribution: {dict(Counter(block_row_counts))}")
log(f"  total numeric data rows: {data_rows:,} | row-width distribution: {col_counts}")
log(f"  total finite values: {total_n:,} | NaN={nan_cnt:,} | Inf={inf_cnt:,} | non-numeric={nonnum_cnt:,} | non-integer floats={non_int_cnt:,}")
log(f"  polarity: neg={neg_cnt:,} | zero={zero_cnt:,} | pos={pos_cnt:,}")
log(f"  global stats: min={g_min:.6g} | mean={total_mean:.6g} | std={g_std:.6g} | max={g_max:.6g}")
if col_min is not None:
    log(f"  constant cols (of 2048): {int(np.sum((col_max - col_min) == 0))} | all-zero cols: {int(np.sum(col_all_zero))}")
log(f"  per-block mean voltage: min={min(block_means):.2f}, med={np.median(block_means):.2f}, max={max(block_means):.2f}, std={np.std(block_means):.2f}")

# Alignment vs labels.csv & metadata
log("\n  --- ALIGNMENT VS LABELS & METADATA ---")
log(f"  labels.csv numeric (x,y) rows = {valid_label_rows}")
log(f"  voltage.csv # Counter blocks  = {len(comment_lines)} | block_rows_per_block = {set(block_row_counts)}")
log(f"  voltage.csv total data rows   = {data_rows} (723 * 16 = {723 * 16})")
log(f"  values per data row           = {list(col_counts.keys())} (metadata claims: '16 electrodes', '2048 values per electrode', '128 Hz')")
log(f"  exact match blocks == labels? {len(comment_lines) == valid_label_rows}")
log(f"  exact match rows == labels*16? {data_rows == valid_label_rows * 16}")

# CRITICAL CHECK: Verify rolling-shift / duplicate relationship inside Block 0!
log("\n  --- ROW-TO-ROW SHIFT / OVERLAP CHECK (BLOCK 0, 16 ROWS x 2048 VALUES) ---")
if len(block0_rows) >= 16:
    B0 = np.vstack(block0_rows)
    log(f"  Block 0 shape: {B0.shape}")
    for r in range(1, 16):
        # Check exact shift s in [0..10]
        matched_s = None
        for s in range(0, 16):
            if s == 0:
                if np.array_equal(B0[r], B0[r-1]):
                    matched_s = 0; break
            else:
                if np.array_equal(B0[r, :-s], B0[r-1, s:]):
                    matched_s = s; break
        if matched_s is not None:
            new_vals = B0[r, -matched_s:] if matched_s > 0 else []
            if r <= 5 or matched_s != 1:
                log(f"    row {r:2d} == row {r-1:2d} shifted LEFT by {matched_s} (tail={new_vals.tolist()})")
        else:
            max_diff = float(np.max(np.abs(B0[r] - B0[r-1])))
            log(f"    row {r:2d} != small shift of row {r-1:2d} (max|diff|={max_diff:.2f})")
    # Summarize shift=1 across all 15 adjacent pairs in Block 0
    s1_cnt = sum(np.array_equal(B0[r, :-1], B0[r-1, 1:]) for r in range(1, 16))
    log(f"  Adjacent row pairs in Block 0 with exact LEFT shift by 1: {s1_cnt} / 15")
    # Also check Block 0 row 15 vs Block 1 row 0
    if block1_row0 is not None:
        s1_b01 = np.array_equal(block1_row0[:-1], B0[15, 1:])
        eq_b01 = np.array_equal(block1_row0, B0[15])
        log(f"  Block 1 row 0 vs Block 0 row 15: exact_equal={eq_b01}, left_shift_by_1={s1_b01}, max|diff|={float(np.max(np.abs(block1_row0 - B0[15]))):.2f}")
        # Check correlation & overlap with Block 0 row 0
        corr01 = float(np.corrcoef(B0[0], block1_row0)[0, 1])
        log(f"  Corr(Block0_row0, Block1_row0) = {corr01:.6f} | max|diff|={float(np.max(np.abs(block1_row0 - B0[0]))):.2f}")
    # Inspect unique values and periodicity of Block 0 row 0
    r0 = B0[0]
    log(f"  Block 0 row 0 first 20 values: {r0[:20].astype(int).tolist()}")
    log(f"  Block 0 row 0 unique count: {len(np.unique(r0))} / {len(r0)}")
    # Autocorrelation to find exact cycle length
    r0_zm = r0 - r0.mean()
    ac = np.correlate(r0_zm, r0_zm, mode="full")[len(r0)-1:]
    ac /= ac[0]
    top_lags = sorted([(float(ac[lag]), lag) for lag in range(1, 512)], reverse=True)[:8]
    log(f"  Block 0 row 0 top autocorrelation lags (1..511): {[(lag, round(val,4)) for val, lag in top_lags]}")
    # Check exact Block 0 row 0 vs row 1 stats
    log(f"  Block 0 row 0 min={r0.min():.1f}, med={np.median(r0):.1f}, max={r0.max():.1f}, std={r0.std():.1f}")
    log(f"  Block 0 row 15 min={B0[15].min():.1f}, med={np.median(B0[15]):.1f}, max={B0[15].max():.1f}, std={B0[15].std():.1f}")

# 3. FFT spectral check (conditional on metadata's 128 Hz)
log("\n--- 3. FFT TOP-5 PEAKS (fs=128 Hz CONDITIONAL ON METADATA; excitation/carrier freq = UNVERIFIED) ---")
fs_meta = 128.0
def report_fft(sig, tag):
    sig_zm = sig - sig.mean()
    spec = np.abs(np.fft.rfft(sig_zm))
    freqs = np.fft.rfftfreq(sig.size, d=1.0 / fs_meta)
    order = np.argsort(-spec[1:])[:5] + 1
    peaks = [(float(freqs[k]), float(spec[k]), int(k)) for k in order]
    log(f"  [{tag}] N={sig.size}, mean={sig.mean():.2f}, std={sig.std():.2f}")
    log("    Top-5 non-DC peaks (assuming fs=128 Hz): " + ", ".join(f"{f:.3f} Hz (bin {b}, amp={a:.4g})" for f, a, b in peaks))

if len(block0_rows) >= 16:
    report_fft(block0_rows[0], "block0_row0")
    report_fft(block0_rows[1], "block0_row1")
if block_last_row0 is not None:
    report_fft(block_last_row0, "block_last_row0")

os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
with open(LOG_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
log(f"\nSaved log to {LOG_PATH}")
