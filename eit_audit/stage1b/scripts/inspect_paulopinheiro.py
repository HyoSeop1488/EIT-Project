import os
import numpy as np
import pandas as pd
from collections import Counter

DATA_DIR = "./eit_audit/stage1b/downloads/paulopinheiro"
LOG_PATH = "./eit_audit/stage1b/logs/paulopinheiro_inspection.txt"

lines = []
def log(s=""):
    print(s)
    lines.append(s)

log("=== PAULOPINHEIRO/FEM-SIMULATION STATIC INSPECTION ===")
log(f"Directory: {os.path.abspath(DATA_DIR)}")
log("\n--- 1. EXTRACTED FILES & BYTE SIZES ---")
all_files = []
for root, _, files in os.walk(DATA_DIR):
    for f in sorted(files):
        p = os.path.join(root, f)
        rel = os.path.relpath(p, DATA_DIR)
        sz = os.path.getsize(p)
        all_files.append((rel, p, sz))
for rel, _, sz in sorted(all_files):
    log(f"  {rel}: {sz:,} bytes ({sz/1024:.2f} KB / {sz/(1024*1024):.3f} MB)")

file_map = {os.path.basename(p): p for _, p, _ in all_files}

def detect_header(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        first = f.readline().strip()
        second = f.readline().strip()
    def is_all_float(line):
        if not line:
            return False
        parts = [x.strip() for x in line.split(",") if x.strip() != ""]
        if not parts:
            return False
        try:
            for x in parts:
                float(x)
            return True
        except ValueError:
            return False
    has_hdr = not is_all_float(first)
    return has_hdr, first, second

csv_names = [
    "MeshNodes.csv", "MeshElements.csv",
    "TestMeshNodes.csv", "TestMeshElements.csv",
    "ReferenceVoltages.csv", "ReferenceMaps.csv",
    "Voltages.csv", "Maps.csv",
    "TestVoltages.csv", "TestMaps.csv",
    "ReferenceTestVoltages.csv", "ReferenceTestMaps.csv",
]

arrays = {}
log("\n--- 2. CSV FILE SUMMARY (ALL 12 EXPECTED CSVs) ---")
for name in csv_names:
    if name not in file_map:
        log(f"\n[{name}] MISSING!")
        continue
    p = file_map[name]
    has_hdr, line1, line2 = detect_header(p)
    log(f"\n[{name}] size={os.path.getsize(p):,} B | header_detected={has_hdr}")
    log(f"  line1 preview: {line1[:140]}")
    if line2:
        log(f"  line2 preview: {line2[:140]}")
    if has_hdr:
        df = pd.read_csv(p)
        log(f"  columns ({len(df.columns)}): {list(df.columns[:20])}" + (" ..." if len(df.columns) > 20 else ""))
        arr = df.to_numpy()
    else:
        df = pd.read_csv(p, header=None)
        arr = df.to_numpy()
    arrays[name] = arr
    is_num = np.issubdtype(arr.dtype, np.number)
    if not is_num:
        try:
            arr_f = arr.astype(np.float64)
            is_num = True
        except Exception:
            arr_f = None
    else:
        arr_f = arr.astype(np.float64, copy=False)
    log(f"  shape={arr.shape} | pandas_dtypes={dict(Counter(str(d) for d in df.dtypes))}")
    if arr_f is not None:
        nan_cnt = int(np.isnan(arr_f).sum())
        inf_cnt = int(np.isinf(arr_f).sum())
        finite = arr_f[np.isfinite(arr_f)]
        if finite.size > 0:
            log(f"  NaN={nan_cnt} | Inf={inf_cnt} | min={finite.min():.6g} | med={np.median(finite):.6g} | mean={finite.mean():.6g} | max={finite.max():.6g} | std={finite.std():.6g}")
        else:
            log(f"  NaN={nan_cnt} | Inf={inf_cnt} | no finite values")
    else:
        log(f"  non-numeric array")

def check_extra_csvs():
    known = set(csv_names)
    extras = [k for k in sorted(file_map) if k not in known]
    log(f"\n--- EXTRA NON-CSV/UNLISTED FILES: {extras} ---")
check_extra_csvs()

def analyze_mesh(node_name, elem_name, label):
    if node_name not in arrays or elem_name not in arrays:
        return None
    nodes = arrays[node_name].astype(np.float64)
    elems = arrays[elem_name]
    log(f"\n--- 3. MESH GEOMETRY: {label} ---")
    log(f"  nodes shape: {nodes.shape} | elems shape: {elems.shape} | elems dtype: {elems.dtype}")
    log(f"  first 3 nodes:\n{nodes[:3]}")
    log(f"  first 3 elems:\n{elems[:3]}")
    # Determine if col 0 is an index or x coordinate
    if nodes.shape[1] == 2:
        xy = nodes
        idx_base = None
    elif nodes.shape[1] >= 3:
        xy = nodes[:, :2]
        log(f"  NOTE: nodes has {nodes.shape[1]} cols; col0..2 min/max: " +
            ", ".join(f"c{i}=[{nodes[:,i].min():.4g},{nodes[:,i].max():.4g}]" for i in range(nodes.shape[1])))
        # Check if col0 looks like 0..N-1 or 1..N integer node IDs
        c0 = nodes[:, 0]
        if np.allclose(c0, np.arange(len(nodes))) or np.allclose(c0, np.arange(1, len(nodes)+1)):
            xy = nodes[:, 1:3]
            log("  Interpreted col0 as node ID, cols 1:3 as (x,y).")
    else:
        return None
    # Element index base
    e_int = elems.astype(np.int64)
    if e_int.shape[1] == 3:
        tri = e_int
    elif e_int.shape[1] >= 4:
        c0 = e_int[:, 0]
        if np.allclose(c0, np.arange(len(e_int))) or np.allclose(c0, np.arange(1, len(e_int)+1)):
            tri = e_int[:, 1:4]
        else:
            tri = e_int[:, :3]
    else:
        tri = None
    emin, emax = int(tri.min()), int(tri.max())
    log(f"  tri index range: [{emin}, {emax}] vs n_nodes={len(xy)}")
    if emin == 1 and emax == len(xy):
        tri0 = tri - 1
        log("  Interpreted element indices as 1-based.")
    elif emin == 0 and emax == len(xy) - 1:
        tri0 = tri
        log("  Interpreted element indices as 0-based.")
    else:
        tri0 = tri - emin if (emax - emin == len(xy) - 1) else tri
        log("  WARNING: unusual element index base; check raw preview.")

    xmin, ymin = xy.min(axis=0)
    xmax, ymax = xy.max(axis=0)
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    r = np.sqrt(xy[:, 0]**2 + xy[:, 1]**2)
    log(f"  Bounding box: x=[{xmin:.6g}, {xmax:.6g}], y=[{ymin:.6g}, {ymax:.6g}] | center=({cx:.6g}, {cy:.6g})")
    log(f"  Radius from origin: min={r.min():.6g}, med={np.median(r):.6g}, mean={r.mean():.6g}, max={r.max():.6g}, std={r.std():.6g}")

    # Find boundary edges (edges appearing exactly once)
    edge_counts = Counter()
    for t in tri0:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            e = (a, b) if a < b else (b, a)
            edge_counts[e] += 1
    b_nodes = sorted({v for (a, b), c in edge_counts.items() if c == 1 for v in (a, b)})
    rb = r[b_nodes]
    angles = np.degrees(np.arctan2(xy[b_nodes, 1], xy[b_nodes, 0]))
    log(f"  Boundary nodes (from unique edges): count={len(b_nodes)} (out of {len(xy)} total nodes)")
    log(f"  Boundary radius: min={rb.min():.6g}, p05={np.percentile(rb,5):.6g}, med={np.median(rb):.6g}, max={rb.max():.6g}, std={rb.std():.6g}")
    # Centroids & element areas
    p0, p1, p2 = xy[tri0[:, 0]], xy[tri0[:, 1]], xy[tri0[:, 2]]
    centroids = (p0 + p1 + p2) / 3.0
    areas = 0.5 * np.abs((p1[:,0]-p0[:,0])*(p2[:,1]-p0[:,1]) - (p2[:,0]-p0[:,0])*(p1[:,1]-p0[:,1]))
    log(f"  Element areas: min={areas.min():.6g}, med={np.median(areas):.6g}, max={areas.max():.6g}, sum={areas.sum():.6g} (pi*rmax^2={np.pi*rb.max()**2:.6g})")
    is_disk = (rb.std() / rb.mean() < 0.01) if rb.mean() > 0 else False
    log(f"  Circular disk check (std/mean < 0.01): {is_disk} (ratio={rb.std()/rb.mean():.6g})")
    return {"xy": xy, "tri0": tri0, "centroids": centroids, "areas": areas, "b_nodes": b_nodes, "rb": rb}

train_mesh = analyze_mesh("MeshNodes.csv", "MeshElements.csv", "TRAIN MESH")
test_mesh = analyze_mesh("TestMeshNodes.csv", "TestMeshElements.csv", "TEST MESH")

# Check Voltages vs ReferenceVoltages
def analyze_dv(v_name, ref_name, label):
    if v_name not in arrays or ref_name not in arrays:
        return
    V = arrays[v_name].astype(np.float64)
    R = arrays[ref_name].astype(np.float64)
    log(f"\n--- 4. VOLTAGE DIFFERENCE ANALYSIS: {label} ---")
    log(f"  {v_name} shape={V.shape} | {ref_name} shape={R.shape}")
    # Align orientation if needed
    if R.shape == (V.shape[1], 1):
        rvec = R[:, 0]
    elif R.shape == (1, V.shape[1]):
        rvec = R[0, :]
    elif R.shape == V.shape:
        rvec = R[0, :]
        log(f"  NOTE: ref has same shape as V; checking row-wise equality across all rows.")
    elif R.size == V.shape[1]:
        rvec = R.ravel()
    elif R.size == V.shape[0]:
        log(f"  NOTE: V appears transposed relative to R! V={V.shape}, R={R.shape}")
        V = V.T
        rvec = R.ravel()
        log(f"  Transposed V -> {V.shape}")
    else:
        log(f"  CANNOT align shapes {V.shape} and {R.shape}")
        return
    dV = V - rvec[None, :]
    norms = np.linalg.norm(dV, axis=1)
    max_abs = np.max(np.abs(dV), axis=1)
    log(f"  Reference vector stats: min={rvec.min():.6g}, med={np.median(rvec):.6g}, mean={rvec.mean():.6g}, max={rvec.max():.6g}, std={rvec.std():.6g}")
    log(f"  dV = V - ref stats: min={dV.min():.6g}, p01={np.percentile(dV,1):.6g}, med={np.median(dV):.6g}, mean={dV.mean():.6g}, p99={np.percentile(dV,99):.6g}, max={dV.max():.6g}, std={dV.std():.6g}")
    log(f"  dV polarity counts: neg={(dV<0).sum():,}, zero={(dV==0).sum():,}, pos={(dV>0).sum():,}")
    log(f"  Row L2 ||dV||_2: min={norms.min():.6g}, p01={np.percentile(norms,1):.6g}, med={np.median(norms):.6g}, mean={norms.mean():.6g}, p99={np.percentile(norms,99):.6g}, max={norms.max():.6g}")
    log(f"  Row max|dV|: min={max_abs.min():.6g}, med={np.median(max_abs):.6g}, max={max_abs.max():.6g}")
    const_cols = int(np.sum(np.std(V, axis=0) == 0))
    zero_cols = int(np.sum(np.all(V == 0, axis=0)))
    near_zero_dv_cols = int(np.sum(np.max(np.abs(dV), axis=0) < 1e-12))
    log(f"  Constant V cols={const_cols} | All-zero V cols={zero_cols} | Near-zero dV cols (<1e-12)={near_zero_dv_cols}")
    exact_ref_rows = int(np.sum(max_abs == 0))
    tiny_ref_1e12 = int(np.sum(max_abs < 1e-12))
    tiny_ref_1e6 = int(np.sum(max_abs < 1e-6))
    tiny_ref_1e3 = int(np.sum(max_abs < 1e-3))
    log(f"  Normal/ref-equal rows: exact(0)={exact_ref_rows}, <1e-12={tiny_ref_1e12}, <1e-6={tiny_ref_1e6}, <1e-3={tiny_ref_1e3}")
    # Also check duplicated rows in V
    v_round = np.round(V, 10)
    n_uniq = len(np.unique(v_round, axis=0))
    log(f"  Unique rows (rounded 1e-10): {n_uniq} / {V.shape[0]}")

analyze_dv("Voltages.csv", "ReferenceVoltages.csv", "TRAIN (Voltages - ReferenceVoltages)")
analyze_dv("TestVoltages.csv", "ReferenceTestVoltages.csv", "TEST (TestVoltages - ReferenceTestVoltages)")

# Check Maps + ReferenceMaps
def analyze_maps(m_name, rm_name, mesh_info, label):
    if m_name not in arrays:
        return
    M = arrays[m_name].astype(np.float64)
    RM = arrays[rm_name].astype(np.float64) if rm_name in arrays else None
    log(f"\n--- 5. CONDUCTIVITY MAPS ANALYSIS: {label} ---")
    log(f"  {m_name} shape={M.shape}" + (f" | {rm_name} shape={RM.shape}" if RM is not None else ""))
    if RM is not None and M.shape[1] != RM.size and M.shape[0] == RM.size:
        M = M.T
        log(f"  Transposed M -> {M.shape}")
    if RM is not None:
        rvec = RM.ravel()
        log(f"  Reference map unique values ({len(np.unique(rvec))}): {np.unique(rvec)[:10]}")
        bg_val = float(np.median(rvec))
    else:
        bg_val = float(np.median(M))
    uniq_vals, uniq_counts = np.unique(np.round(M, 6), return_counts=True)
    log(f"  Unique conductivity values (rounded 1e-6): count={len(uniq_vals)}")
    if len(uniq_vals) <= 20:
        for v, c in zip(uniq_vals, uniq_counts):
            log(f"    sigma={v:.6g}: {c:,} cells ({100*c/M.size:.2f}%)")
    else:
        top_idx = np.argsort(-uniq_counts)[:10]
        log("  Top 10 most frequent values:")
        for i in top_idx:
            log(f"    sigma={uniq_vals[i]:.6g}: {uniq_counts[i]:,} cells ({100*uniq_counts[i]/M.size:.2f}%)")
        qs = np.percentile(M, [0, 1, 5, 25, 50, 75, 95, 99, 100])
        log(f"  Percentiles [0,1,5,25,50,75,95,99,100]: {[round(float(x),6) for x in qs]}")

    # Detect anomaly elements (deviating from background)
    tol = max(1e-6, 1e-3 * abs(bg_val))
    anom_mask = np.abs(M - bg_val) > tol
    n_anom_elems = anom_mask.sum(axis=1)
    log(f"  Background value={bg_val:.6g}, tol={tol:.6g}")
    log(f"  Anomalous elements per map: min={n_anom_elems.min()}, p05={np.percentile(n_anom_elems,5):.1f}, med={np.median(n_anom_elems):.1f}, max={n_anom_elems.max()}")
    log(f"  Zero-anomaly (Normal) maps: {int((n_anom_elems == 0).sum())} / {M.shape[0]}")
    elem_hist = Counter(n_anom_elems.tolist())
    log(f"  Anomalous elem count distribution (top 15): {elem_hist.most_common(15)}")

    # Polarity of inclusions vs background
    n_higher = int((M > bg_val + tol).any(axis=1).sum())
    n_lower = int((M < bg_val - tol).any(axis=1).sum())
    n_both = int(((M > bg_val + tol).any(axis=1) & (M < bg_val - tol).any(axis=1)).sum())
    log(f"  Maps with sigma > bg: {n_higher} | sigma < bg: {n_lower} | both: {n_both}")

    if mesh_info is not None and M.shape[1] == len(mesh_info["tri0"]):
        tri = mesh_info["tri0"]
        centroids = mesh_info["centroids"]
        areas = mesh_info["areas"]
        # Build element adjacency (sharing >= 2 vertices)
        edge_to_elems = {}
        for ei, t in enumerate(tri):
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                e = (a, b) if a < b else (b, a)
                edge_to_elems.setdefault(e, []).append(ei)
        adj = [[] for _ in range(len(tri))]
        for es in edge_to_elems.values():
            if len(es) == 2:
                adj[es[0]].append(es[1])
                adj[es[1]].append(es[0])
        comp_counts = []
        anom_area_fracs = []
        cxs, cys, r_cents, sectors_8, quads_4 = [], [], [], [], []
        total_area = areas.sum()
        for row_i in range(M.shape[0]):
            active = set(np.where(anom_mask[row_i])[0].tolist())
            if not active:
                comp_counts.append(0)
                anom_area_fracs.append(0.0)
                continue
            # Connected components on element adjacency
            visited = set()
            n_comp = 0
            for start in active:
                if start in visited:
                    continue
                n_comp += 1
                stack = [start]
                visited.add(start)
                while stack:
                    cur = stack.pop()
                    for nb in adj[cur]:
                        if nb in active and nb not in visited:
                            visited.add(nb)
                            stack.append(nb)
            comp_counts.append(n_comp)
            idx = np.array(sorted(active), dtype=np.int64)
            w = areas[idx]
            anom_area_fracs.append(float(w.sum() / total_area))
            cx = float(np.sum(centroids[idx, 0] * w) / w.sum())
            cy = float(np.sum(centroids[idx, 1] * w) / w.sum())
            cxs.append(cx); cys.append(cy)
            rc = float(np.hypot(cx, cy))
            r_cents.append(rc)
            ang = float(np.degrees(np.arctan2(cy, cx)) % 360.0)
            sectors_8.append(int(ang // 45.0))
            quads_4.append(int(ang // 90.0))
        log(f"  Connected-component inclusion count distribution (edge-adjacent): {Counter(comp_counts)}")
        # Also check vertex-adjacent for 1st 500 or all if small
        if M.shape[0] <= 12000:
            v_to_elems = {}
            for ei, t in enumerate(tri):
                for v in t:
                    v_to_elems.setdefault(int(v), []).append(ei)
            v_adj = [set() for _ in range(len(tri))]
            for es in v_to_elems.values():
                for e1 in es:
                    v_adj[e1].update(es)
            v_adj = [list(s - {i}) for i, s in enumerate(v_adj)]
            vcomp_counts = []
            sample_n = min(M.shape[0], 2000)
            for row_i in range(sample_n):
                active = set(np.where(anom_mask[row_i])[0].tolist())
                if not active:
                    vcomp_counts.append(0); continue
                visited = set(); nc = 0
                for st in active:
                    if st in visited: continue
                    nc += 1; stk = [st]; visited.add(st)
                    while stk:
                        cur = stk.pop()
                        for nb in v_adj[cur]:
                            if nb in active and nb not in visited:
                                visited.add(nb); stk.append(nb)
                vcomp_counts.append(nc)
            log(f"  Connected-component count (vertex-adjacent, first {sample_n} maps): {Counter(vcomp_counts)}")
        af = np.array(anom_area_fracs)
        log(f"  Anomaly area fraction: min={af.min():.4f}, med={np.median(af):.4f}, max={af.max():.4f}")
        if cxs:
            cxs, cys, r_cents = np.array(cxs), np.array(cys), np.array(r_cents)
            log(f"  Centroid x range: [{cxs.min():.4f}, {cxs.max():.4f}], y range: [{cys.min():.4f}, {cys.max():.4f}]")
            log(f"  Centroid radius: min={r_cents.min():.4f}, p25={np.percentile(r_cents,25):.4f}, med={np.median(r_cents):.4f}, p75={np.percentile(r_cents,75):.4f}, max={r_cents.max():.4f}")
            log(f"  4-quadrant counts (0=0..90,1=90..180,2=180..270,3=270..360 deg): {dict(sorted(Counter(quads_4).items()))}")
            log(f"  8-sector counts (45-deg bins): {dict(sorted(Counter(sectors_8).items()))}")
    else:
        log("  NOTE: mesh element count does not match map column count; skipped spatial centroid analysis.")

analyze_maps("Maps.csv", "ReferenceMaps.csv", train_mesh, "TRAIN (Maps.csv)")
analyze_maps("TestMaps.csv", "ReferenceTestMaps.csv", test_mesh, "TEST (TestMaps.csv)")

os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
with open(LOG_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
log(f"\nSaved log to {LOG_PATH}")
