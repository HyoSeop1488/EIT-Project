import os
import numpy as np
import pandas as pd

DATA_DIR = "./eit_audit/stage1b/downloads/liuxx012"
LOG_PATH = "./eit_audit/stage1b/logs/liuxx012_inspection.txt"

lines = []
def log(s=""):
    print(s)
    lines.append(s)

log("=== LIUXX012 / SPORT ACTIVITY (IMU + BIO-IMPEDANCE) INSPECTION ===")

csv_files = []
for root, _, files in os.walk(DATA_DIR):
    for f in sorted(files):
        if f.endswith(".csv"):
            csv_files.append(os.path.join(root, f))
        else:
            log(f"  non-csv file: {os.path.relpath(os.path.join(root, f), DATA_DIR)} ({os.path.getsize(os.path.join(root, f)):,} B)")

for p in sorted(csv_files):
    rel = os.path.relpath(p, DATA_DIR)
    log(f"\n--- FILE: {rel} ({os.path.getsize(p):,} bytes) ---")
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        raw_lines = [f.readline().rstrip("\n") for _ in range(3)]
    log("  first 3 raw lines (<=200 chars):")
    for i, rl in enumerate(raw_lines):
        log(f"    L{i}: {rl[:200]}")

    df = pd.read_csv(p)
    log(f"  shape: {df.shape}")
    log(f"  verbatim columns ({len(df.columns)}): {list(df.columns)}")
    log(f"  dtypes:\n{df.dtypes.to_string()}")
    log(f"  head(5):\n{df.head(5).to_string()}")
    log(f"  null counts: {df.isna().sum().to_dict()}")
    log(f"  duplicate rows: {int(df.duplicated().sum())}")

    # Timestamp / sampling rate inference
    ts_candidates = [c for c in df.columns if any(k in c.lower() for k in ("time", "ts", "stamp", "date", "tick", "index"))]
    log(f"  timestamp candidate cols: {ts_candidates}")
    for c in ts_candidates:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            dt = s.diff().dropna()
            if len(dt) > 0:
                med_dt = float(dt.median())
                log(f"    [{c}] numeric: min={s.min():.6g}, max={s.max():.6g}, median_dt={med_dt:.6g}, p05_dt={dt.quantile(0.05):.6g}, p95_dt={dt.quantile(0.95):.6g}, neg_dt={int((dt<0).sum())}, zero_dt={int((dt==0).sum())}")
                # Infer plausible units -> Hz
                if med_dt > 0:
                    log(f"      If unit=s  -> fs≈{1.0/med_dt:.3f} Hz | If unit=ms -> fs≈{1000.0/med_dt:.3f} Hz | If unit=us -> fs≈{1e6/med_dt:.3f} Hz | If unit=ns -> fs≈{1e9/med_dt:.3f} Hz")
                    log(f"      Duration span={s.max()-s.min():.6g} (same raw unit)")
        else:
            try:
                parsed = pd.to_datetime(s, errors="coerce")
                ok = parsed.notna().sum()
                if ok > 1:
                    dt = parsed.diff().dt.total_seconds().dropna()
                    med_dt = float(dt.median())
                    log(f"    [{c}] datetime parsed {ok}/{len(s)}: median_dt={med_dt:.6f} s -> fs≈{(1.0/med_dt if med_dt>0 else 0):.3f} Hz, duration={(parsed.max()-parsed.min()).total_seconds():.2f} s")
            except Exception as e:
                log(f"    [{c}] datetime parse err: {e}")

    # Summary stats for ALL numeric columns
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    log("  numeric column stats (min / med / mean / std / max / neg_cnt / zero_cnt):")
    for c in num_cols:
        s = df[c].dropna()
        if len(s) == 0:
            log(f"    {c}: ALL NULL")
            continue
        log(f"    {c:22s}: min={s.min():.6g} | med={s.median():.6g} | mean={s.mean():.6g} | std={s.std():.6g} | max={s.max():.6g} | neg={int((s<0).sum())} | zero={int((s==0).sum())}")

    # Categorical / label columns
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    for c in cat_cols:
        vc = df[c].value_counts(dropna=False)
        if len(vc) <= 20:
            log(f"  value_counts[{c}]: {vc.to_dict()}")
        else:
            log(f"  unique[{c}]: {vc.size} (top 5: {vc.head(5).to_dict()})")

    # Check if any column name mentions freq
    freq_cols = [c for c in df.columns if "freq" in c.lower() or "hz" in c.lower()]
    log(f"  frequency-indicator columns: {freq_cols if freq_cols else 'NONE (UNVERIFIED)'}")
    # Check low-cardinality numeric label candidates
    for c in num_cols:
        nu = int(df[c].nunique(dropna=True))
        if nu <= 15 and c not in freq_cols:
            log(f"  low-card numeric [{c}] ({nu} unique): {df[c].value_counts(dropna=False).sort_index().to_dict()}")

os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
with open(LOG_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
log(f"\nSaved log to {LOG_PATH}")
