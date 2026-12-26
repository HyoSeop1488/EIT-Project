import os
import numpy as np
import pandas as pd

LOG_PATH = "./eit_audit/stage1b/logs/tiny_eis_inspection.txt"
TARK_DIR = "./eit_audit/stage1b/downloads/tarktunataalt"
YUT_DIR = "./eit_audit/stage1b/downloads/yutingpei"

lines = []
def log(s=""):
    print(s)
    lines.append(s)

log("=== TINY EIS PROXY BENCHMARKS INSPECTION ===")

# 1. tarktunataalt/breast-tissue-impedance-measurements
log("\n--- 1. TARKTUNATAALT / BREAST TISSUE IMPEDANCE MEASUREMENTS ---")
for root, _, files in os.walk(TARK_DIR):
    for f in sorted(files):
        p = os.path.join(root, f)
        log(f"  file: {os.path.relpath(p, TARK_DIR)} | size={os.path.getsize(p):,} bytes")
data_csv = os.path.join(TARK_DIR, "data.csv")
if os.path.exists(data_csv):
    df = pd.read_csv(data_csv)
    log(f"  shape: {df.shape}")
    log(f"  verbatim columns ({len(df.columns)}): {list(df.columns)}")
    log(f"  dtypes:\n{df.dtypes.to_string()}")
    log(f"  head(5):\n{df.head(5).to_string()}")
    log(f"  null counts per col: {df.isna().sum().to_dict()}")
    log(f"  total duplicate rows: {int(df.duplicated().sum())}")
    # Identify class column
    obj_cols = [c for c in df.columns if df[c].dtype == "object" or str(df[c].dtype) == "string" or str(df[c].dtype) == "category"]
    for c in obj_cols:
        log(f"  value_counts[{c}]: {df[c].value_counts(dropna=False).to_dict()}")
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    log(f"  numeric feature stats (min / median / mean / std / max):")
    for c in num_cols:
        s = df[c].dropna()
        log(f"    {c:12s}: min={s.min():.6g} | med={s.median():.6g} | mean={s.mean():.6g} | std={s.std():.6g} | max={s.max():.6g}")
    # Duplicates excluding Case # if present
    feat_cols = [c for c in df.columns if c.lower().replace("#","").strip() not in ("case", "id")]
    log(f"  duplicate rows excluding case/id ({feat_cols[0]}..): {int(df.duplicated(subset=feat_cols).sum())}")
    # Binary grouping check
    if "Class" in df.columns:
        cls_counts = df["Class"].value_counts().to_dict()
        log(f"  Exact unique classes: {sorted(cls_counts.keys())}")
        # Check common clinical groupings explicitly as candidate mappings
        malignant = {"car"}
        benign_nonpath = {"fad", "mas", "gla", "con", "adi"}
        path_all = {"car", "fad", "mas"}
        norm_all = {"gla", "con", "adi"}
        log(f"  Candidate binary split A (car vs rest): pos={df['Class'].isin(malignant).sum()}, neg={df['Class'].isin(benign_nonpath).sum()}")
        log(f"  Candidate binary split B (car+fad+mas vs gla+con+adi): pos={df['Class'].isin(path_all).sum()}, neg={df['Class'].isin(norm_all).sum()}")
        log(f"  Candidate binary split C (car+fad+mas+gla vs con+adi [note: breast parenchymal vs connective/adipose]): {(df['Class'].isin(path_all | {'gla'})).sum()} vs {(df['Class'].isin({'con','adi'})).sum()}")
    log("  Feature-type verdict: 9 derived Cole/spectral summary features (I0, PA500, HFS, DA, Area, A/DA, Max IP, DR, P) — NOT raw per-frequency (R, Xc) sweeps across 10-100 kHz.")
else:
    log("  data.csv NOT FOUND!")

# 2. yutingpei/cole-dataset
log("\n--- 2. YUTINGPEI / COLE DATASET ---")
all_yut = []
for root, _, files in os.walk(YUT_DIR):
    for f in sorted(files):
        p = os.path.join(root, f)
        rel = os.path.relpath(p, YUT_DIR)
        all_yut.append((rel, p))
        log(f"  file: {rel} | size={os.path.getsize(p):,} bytes")

for rel, p in sorted(all_yut):
    if rel.endswith(".csv"):
        df = pd.read_csv(p)
        log(f"\n  [{rel}] shape={df.shape}")
        log(f"    columns ({len(df.columns)}): {list(df.columns)}")
        log(f"    dtypes: { {c: str(t) for c, t in df.dtypes.items()} }")
        log(f"    nulls: {int(df.isna().sum().sum())} | duplicates: {int(df.duplicated().sum())}")
        log(f"    head(5):\n{df.head(5).to_string()}")
    elif rel.endswith(".npz"):
        z = np.load(p, allow_pickle=False)
        log(f"\n  [{rel}] keys={list(z.keys())}")
        for k in z.keys():
            arr = z[k]
            is_num = np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating)
            if is_num:
                if np.issubdtype(arr.dtype, np.complexfloating):
                    nan_c = int(np.isnan(arr).sum())
                    inf_c = int(np.isinf(arr).sum())
                    mag = np.abs(arr)
                    log(f"    {k}: shape={arr.shape}, dtype={arr.dtype}, NaN={nan_c}, Inf={inf_c}, |z|=[{mag.min():.6g}, {mag.max():.6g}], Re=[{arr.real.min():.6g}, {arr.real.max():.6g}], Im=[{arr.imag.min():.6g}, {arr.imag.max():.6g}]")
                else:
                    nan_c = int(np.isnan(arr).sum())
                    inf_c = int(np.isinf(arr).sum())
                    fin = arr[np.isfinite(arr)]
                    extra = ""
                    if fin.size > 0 and fin.size <= 30:
                        extra = f", vals={np.round(fin, 6).tolist()}"
                    log(f"    {k}: shape={arr.shape}, dtype={arr.dtype}, NaN={nan_c}, Inf={inf_c}, min={fin.min():.6g}, med={np.median(fin):.6g}, max={fin.max():.6g}{extra}")
            else:
                log(f"    {k}: shape={arr.shape}, dtype={arr.dtype}, sample={arr[:3]}")
        z.close()

os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
with open(LOG_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
log(f"\nSaved log to {LOG_PATH}")
