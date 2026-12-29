#!/usr/bin/env python3
"""Step 0 — Streaming pickletools opcode audit, allowlisted RestrictedUnpickler load,
schema verification, and v0.pkl / potato orientation check vs src.cem_2d & src.protocols.

Safety invariants:
  - NEVER calls raw pickle.load().
  - Streams opcodes via pickletools.genops(f) directly on the binary file handle (O(1) RAM).
  - Deserializes ONLY if 0 suspicious globals and 0 unallowlisted globals appear.
  - Saves compact reusable float/complex .npz cache strictly inside gitignored lit_cache/14833292/.
"""

from __future__ import annotations

import gc
import hashlib
import json
import pathlib
import pickle
import pickletools
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

REPO_DIR = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_DIR))

from src.cem_2d import CEMForward, build_disk_mesh, extract_voltages
from src.protocols import build_protocol_pairs

STAGE1C_DL = REPO_DIR / "eit_audit/stage1c_ext/downloads/14833292"
OUT_DIR = REPO_DIR / "eit_audit/stage3d_real_nolte_fdeit_val"
LIT_CACHE = OUT_DIR / "lit_cache/14833292"
LOG_DIR = OUT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

POTATO_PATH = LIT_CACHE / "potato_target.pkl"
V0_PATH = STAGE1C_DL / "v0.pkl"
NOISE_PATH = STAGE1C_DL / "noise.pkl"
MANIFEST_PATH = REPO_DIR / "eit_audit/stage1c_ext/manifest_zenodo_selected.json"

ALLOWED_GLOBALS: Set[Tuple[str, str]] = {
    ("builtins", "slice"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.numeric", "_frombuffer"),
    ("pandas._libs.internals", "_unpickle_block"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
    ("pandas.core.internals.managers", "BlockManager"),
}

SUSPICIOUS_MODULES = {
    "os", "posix", "nt", "subprocess", "sys", "shutil", "socket",
    "urllib", "http", "importlib", "ctypes", "code", "codecs",
}
SUSPICIOUS_NAMES = {
    "eval", "exec", "compile", "__import__", "getattr", "setattr",
    "delattr", "open", "system", "popen",
}


def md5_file(path: pathlib.Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def audit_pickle_streaming(path: pathlib.Path) -> Dict[str, Any]:
    """O(1)-RAM lazy streaming opcode scan collecting all GLOBAL/STACK_GLOBAL/INST/OBJ/REDUCE."""
    t0 = time.perf_counter()
    op_counts: Counter[str] = Counter()
    globals_found: Set[Tuple[str, str]] = set()
    memo: Dict[int, str | None] = {}
    memo_next = 0
    stack: List[str | None] = []
    proto = None
    has_ext = False

    with open(path, "rb") as f:
        for opcode, arg, _pos in pickletools.genops(f):
            name = opcode.name
            op_counts[name] += 1
            if name == "PROTO":
                proto = arg
            elif name == "FRAME":
                continue
            elif name in ("EXT1", "EXT2", "EXT4"):
                has_ext = True
            elif name in ("GLOBAL", "INST"):
                if isinstance(arg, str) and " " in arg:
                    mod, nm = arg.split(" ", 1)
                    globals_found.add((mod, nm))
                else:
                    globals_found.add(("__UNKNOWN__", str(arg)))
                stack.append(None)
            elif name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "BINSTRING"):
                stack.append(arg if isinstance(arg, str) and len(arg) < 200 else None)
            elif name == "MEMOIZE":
                if stack and stack[-1] is not None:
                    memo[memo_next] = stack[-1]
                memo_next += 1
            elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
                if stack and stack[-1] is not None:
                    memo[int(arg)] = stack[-1]
            elif name in ("GET", "BINGET", "LONG_BINGET"):
                stack.append(memo.get(int(arg)))
            elif name == "STACK_GLOBAL":
                nm = stack.pop() if stack else None
                mod = stack.pop() if stack else None
                if isinstance(mod, str) and isinstance(nm, str):
                    globals_found.add((mod, nm))
                else:
                    globals_found.add(("__UNRESOLVED_STACK_GLOBAL__", f"{mod!r}:{nm!r}"))
                stack.append(None)
            elif name == "DUP":
                stack.append(stack[-1] if stack else None)
            elif name == "POP":
                if stack:
                    stack.pop()
            elif name == "POP_MARK":
                while stack and stack.pop() != "__MARK__":
                    pass
            elif name == "MARK":
                stack.append("__MARK__")
            elif name in ("TUPLE", "LIST", "DICT", "FROZENSET"):
                while stack and stack.pop() != "__MARK__":
                    pass
                stack.append(None)
            elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
                cnt = int(name[-1])
                for _ in range(cnt):
                    if stack:
                        stack.pop()
                stack.append(None)
            elif name in ("REDUCE", "NEWOBJ", "BUILD"):
                for _ in range(2):
                    if stack:
                        stack.pop()
                stack.append(None)
            elif name == "NEWOBJ_EX":
                for _ in range(3):
                    if stack:
                        stack.pop()
                stack.append(None)
            elif name in ("SETITEM", "APPEND"):
                for _ in range(2 if name == "SETITEM" else 1):
                    if stack:
                        stack.pop()
            elif name in ("SETITEMS", "APPENDS", "ADDITEMS"):
                while stack and stack.pop() != "__MARK__":
                    pass
            elif name in (
                "NONE", "NEWTRUE", "NEWFALSE", "INT", "BININT", "BININT1", "BININT2",
                "LONG", "LONG1", "LONG4", "BINFLOAT", "FLOAT", "SHORT_BINBYTES",
                "BINBYTES", "BINBYTES8", "BYTEARRAY8", "NEXT_BUFFER", "EMPTY_LIST",
                "EMPTY_DICT", "EMPTY_TUPLE", "EMPTY_SET",
            ):
                stack.append(None)

    memo.clear()
    stack.clear()
    suspicious = sorted(
        (m, n) for (m, n) in globals_found
        if m.split(".")[0] in SUSPICIOUS_MODULES or n in SUSPICIOUS_NAMES or m.startswith("__")
    )
    not_allowed = sorted(globals_found - ALLOWED_GLOBALS)
    return {
        "file": path.name,
        "bytes": int(path.stat().st_size),
        "proto": proto,
        "has_ext": has_ext,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "op_counts": {
            k: int(op_counts[k])
            for k in ("GLOBAL", "STACK_GLOBAL", "INST", "OBJ", "REDUCE", "NEWOBJ", "NEWOBJ_EX", "BUILD", "EXT1", "EXT2", "EXT4")
            if op_counts[k]
        },
        "unique_globals_count": len(globals_found),
        "unique_globals": [list(g) for g in sorted(globals_found)],
        "suspicious_globals": [list(g) for g in suspicious],
        "not_in_allowlist": [list(g) for g in not_allowed],
    }


class RestrictedUnpickler(pickle.Unpickler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen_globals: Set[Tuple[str, str]] = set()

    def find_class(self, module: str, name: str):
        key = (module, name)
        self.seen_globals.add(key)
        if key not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"BLOCKED disallowed global: {key!r}")
        target_mod = module
        if module == "numpy.core.multiarray":
            try:
                __import__(module)
            except ImportError:
                target_mod = "numpy._core.multiarray"
        elif module == "numpy.core.numeric":
            try:
                __import__(module)
            except ImportError:
                target_mod = "numpy._core.numeric"
        mod_obj = sys.modules.get(target_mod) or __import__(target_mod, fromlist=[name])
        return getattr(mod_obj, name)


def safe_load_pkl(path: pathlib.Path) -> Tuple[Any, List[List[str]]]:
    with open(path, "rb") as f:
        u = RestrictedUnpickler(f)
        obj = u.load()
        seen = sorted([m, n] for (m, n) in u.seen_globals)
    return obj, seen


def extract_array_column(df: pd.DataFrame, col: str) -> np.ndarray:
    vals = df[col].to_numpy()
    arr = np.stack([np.asarray(x) for x in vals], axis=0)
    return arr


def extract_centroids(images: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, h, w = images.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cx = np.full(n, np.nan, dtype=np.float64)
    cy = np.full(n, np.nan, dtype=np.float64)
    area = np.zeros(n, dtype=np.float64)
    for i in range(n):
        im = images[i]
        m = im > 0.5
        a = float(m.sum())
        if a > 0:
            wt = np.where(im > 0, im, 0.0)
            ws = float(wt.sum())
            cx[i] = float((wt * xx).sum() / ws)
            cy[i] = float((wt * yy).sum() / ws)
            area[i] = a
    return cx, cy, area


def check_array_health(name: str, arr: np.ndarray) -> Dict[str, Any]:
    if np.iscomplexobj(arr):
        re = np.real(arr)
        im = np.imag(arr)
        n_nan = int(np.isnan(re).sum() + np.isnan(im).sum())
        n_inf = int(np.isinf(re).sum() + np.isinf(im).sum())
        n_zero = int((np.abs(arr) == 0.0).sum())
        mag = np.abs(arr)
        return {
            "name": name,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "is_complex": True,
            "nan_count": n_nan,
            "inf_count": n_inf,
            "exact_zero_count": n_zero,
            "min_mag": float(np.nanmin(mag)),
            "max_mag": float(np.nanmax(mag)),
            "med_mag": float(np.nanmedian(mag)),
            "min_real": float(np.nanmin(re)),
            "max_real": float(np.nanmax(re)),
            "min_imag": float(np.nanmin(im)),
            "max_imag": float(np.nanmax(im)),
            "imag_over_real_norm": float(np.linalg.norm(im) / max(np.linalg.norm(re), 1e-30)),
        }
    a = np.asarray(arr, dtype=np.float64)
    return {
        "name": name,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "is_complex": False,
        "nan_count": int(np.isnan(a).sum()),
        "inf_count": int(np.isinf(a).sum()),
        "exact_zero_count": int((a == 0.0).sum()),
        "min": float(np.nanmin(a)),
        "max": float(np.nanmax(a)),
        "med": float(np.nanmedian(a)),
    }


def apply_block_orientation(v: np.ndarray, shift: int, flip_b: bool, flip_i: bool) -> np.ndarray:
    """Apply electrode-order transformation on flat (208,) or (N, 208) adj_d1 block vector."""
    single = v.ndim == 1
    M = v.reshape(16, 13) if single else v.reshape(v.shape[0], 16, 13)
    if flip_b:
        M = M[:, ::-1, :] if not single else M[::-1, :]
    if flip_i:
        M = M[:, :, ::-1] if not single else M[:, ::-1]
    if shift != 0:
        M = np.roll(M, shift=shift, axis=0 if single else 1)
    return M.reshape(v.shape)


def verify_v0_and_orientation(v0: np.ndarray, V1: np.ndarray, V500: np.ndarray, cx: np.ndarray, cy: np.ndarray) -> Dict[str, Any]:
    """Compare v0.pkl profile and potato sensitivity orientation against src.cem_2d & src.protocols."""
    # Tank: 19.5 cm dia -> r = 0.0975 m; h_z = 0.15 m (15 cm height), saline = 5.37 S/m, I = 1 mA
    mesh = build_disk_mesh(radius=0.0975, n_rings=10, n_per_period=8, edges_per_el=2, n_el=16)
    fwd = CEMForward(mesh, h_z=0.15)
    sig_bg = np.full(mesh.n_tri, 5.37, dtype=np.float64)
    z_el = 1e-4
    phi_b, U_b, _ = fwd.solve_basis(sig_bg, z_el)
    pairs_std = build_protocol_pairs("adj_d1", n_el=16, rel_order=False)
    v_pred_std = extract_voltages(U_b, pairs_std) * 1e-3  # 1 mA

    v0_r = np.real(v0)
    # Sweep shift, flip_b, flip_i on v0 profile correlation
    prof_rows = []
    for flip_b in (False, True):
        for flip_i in (False, True):
            for sh in range(16):
                vt = apply_block_orientation(v0_r, sh, flip_b, flip_i)
                r = float(np.corrcoef(vt, v_pred_std)[0, 1])
                prof_rows.append({"flip_b": flip_b, "flip_i": flip_i, "shift": sh, "corr": r})
    prof_rows.sort(key=lambda d: -abs(d["corr"]))
    r_direct_std = float(np.corrcoef(v0_r, v_pred_std)[0, 1])

    # Also test pairs with flipped (c, d) polarity (d, c) -> sign flip
    # Check spatial localization orientation using a single-step linear Tikhonov Jacobian on src.cem_2d!
    # At 1 kHz, potato (0.165 S/m) < saline (5.37 S/m) -> negative dsigma (dV_pot - v_mean)
    J = fwd.compute_jacobian(phi_b, pairs_std) * 1e-3
    # Build Tikhonov projector
    lam = 1e-1 * float(np.sum(J ** 2) / J.shape[0])
    R = J.T @ np.linalg.inv(J @ J.T + lam * np.eye(J.shape[0]))
    tri_xy = mesh.tri_centroid

    # Use 64 well-separated outer-half positions (Run 1) to verify handedness & rotation angle
    xc = 0.5 * (np.nanmin(cx) + np.nanmax(cx))
    yc = 0.5 * (np.nanmin(cy) + np.nanmax(cy))
    rx = cx - xc
    ry = cy - yc
    rr = np.sqrt(rx ** 2 + ry ** 2)
    r_max = float(np.nanmax(rr))
    run0 = np.arange(0, 1247)
    outer_idx = run0[(rr[run0] > 0.55 * r_max) & (rr[run0] < 0.90 * r_max)]
    sub = outer_idx[:: max(1, len(outer_idx) // 48)][:48]

    # For 1 kHz: subtract mean across Run 0 (removes static hardware offset) and align with +1/-1 sign
    v1_ref = np.mean(V1[run0], axis=0)
    dV1_sub = V1[sub] - v1_ref[None, :]
    # Also compute potato 500k - c_i * 1k using global channel mean ratio c_i = mean(V500)/mean(V1)
    v500_ref = np.mean(V500[run0], axis=0)
    c_i_run0 = v500_ref / v1_ref
    dVfd_sub = (V500[sub] - c_i_run0[None, :] * V1[sub])
    # True image angle in standard image coords (x right, y down -> -ry for math CCW up, check both!)
    ang_true_raw = np.arctan2(ry[sub], rx[sub])
    ang_true_yup = np.arctan2(-ry[sub], rx[sub])

    orient_results = []
    # Check both (V1 - v1_ref) sign=-1 (resistive) and fdEIT (500-1k) sign=+1 (Delta sigma > 0)
    # Using Re(dV) after mean-centering for 1kHz, and optimal phase projection for fdEIT
    # Phase of mean outer fdEIT sensitivity: find angle maximizing correlation with |dV|
    for flip_b in (False, True):
        for flip_i in (False, True):
            for sh in range(16):
                # 1 kHz resistive: -ds (Wait: potato at 1 kHz has sigma < saline, so delta sigma < 0 -> peak of -ds)
                dv_t = apply_block_orientation(np.real(dV1_sub), sh, flip_b, flip_i)
                # Use both sign=-1 and sign=+1 on 1 kHz to check polarity
                ds_mat = (R @ dv_t.T)  # (n_tri, n_sub)
                for sgn_label, sgn_v in [("neg_ds", -1.0), ("pos_ds", +1.0)]:
                    s = ds_mat * sgn_v
                    mx = np.max(s, axis=0, keepdims=True)
                    mask = s >= 0.7 * mx
                    pred_ang = np.empty(len(sub))
                    for k in range(len(sub)):
                        mk = mask[:, k]
                        w = s[mk, k] ** 2
                        px = float(np.sum(w * tri_xy[mk, 0]) / np.sum(w))
                        py = float(np.sum(w * tri_xy[mk, 1]) / np.sum(w))
                        pred_ang[k] = np.arctan2(py, px)
                    # Best constant offset angle theta0 (deg) and MAE for raw (y-down) & yup (y-up)
                    for ymode, a_true in [("img_y_down", ang_true_raw), ("math_y_up", ang_true_yup)]:
                        diff = np.angle(np.exp(1j * (pred_ang - a_true)))
                        ang_off = float(np.angle(np.mean(np.exp(1j * diff))))
                        resid = np.abs(np.degrees(np.angle(np.exp(1j * (diff - ang_off)))))
                        med_err = float(np.median(resid))
                        if med_err < 35.0:
                            orient_results.append({
                                "flip_b": flip_b,
                                "flip_i": flip_i,
                                "shift": sh,
                                "sgn": sgn_label,
                                "ymode": ymode,
                                "offset_deg": round(float(np.degrees(ang_off)), 2),
                                "med_err_deg": round(med_err, 2),
                                "p90_err_deg": round(float(np.percentile(resid, 90)), 2),
                            })
    orient_results.sort(key=lambda d: d["med_err_deg"])

    # Verify best fdEIT complex projection orientation too (using top V1 orientation + checking phase)
    return {
        "cem2d_r_direct_std_relFalse": r_direct_std,
        "cem2d_top5_v0_corrs": prof_rows[:5],
        "cem2d_best_v0_corr_relFalse_shift0": {
            "flip_b_False_flip_i_False_shift_0": r_direct_std,
            "flip_b_True_flip_i_True_shift_0": float(np.corrcoef(apply_block_orientation(v0_r, 0, True, True), v_pred_std)[0, 1]),
        },
        "tank_centroid_px": [float(xc), float(yc)],
        "tank_r_max_px": r_max,
        "top_10_orientation_matches_1khz": orient_results[:10],
        "note_polarity": (
            "src.protocols.build_protocol_pairs('adj_d1', 16, rel_order=False) uses (k+1, k) polarity "
            "(V[k+1]-V[k]), matching standard pyeit U-profile; check sign=-1 vs +1 in top_10_orientation_matches_1khz."
        ),
    }


def main() -> None:
    t0 = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text())
    expected: Dict[str, Dict[str, Any]] = {}
    for entry in manifest["downloaded_now"] + manifest["deferred_colab_candidates"]:
        if int(entry["record_id"]) == 14833292:
            expected[entry["filename"]] = entry

    files_check = [
        ("v0.pkl", V0_PATH),
        ("noise.pkl", NOISE_PATH),
        ("potato_target.pkl", POTATO_PATH),
    ]

    pickle_lines = ["=== STEP 0 STREAMING PICKLE OPCODE & ALLOWLIST AUDIT (Zenodo 14833292) ==="]
    md5_report = {}
    for fname, fpath in files_check:
        if not fpath.exists():
            raise FileNotFoundError(f"Missing required file: {fpath}")
        sz = fpath.stat().st_size
        md5_act = md5_file(fpath)
        exp_sz = int(expected[fname]["bytes"])
        exp_md5 = expected[fname]["checksum"].replace("md5:", "")
        ok_sz = (sz == exp_sz)
        ok_md5 = (md5_act == exp_md5)
        md5_report[fname] = {
            "bytes": sz, "expected_bytes": exp_sz, "size_match": ok_sz,
            "md5": md5_act, "expected_md5": exp_md5, "md5_match": ok_md5,
        }
        pickle_lines.append(f"\n[{fname}] size={sz:,} B (match={ok_sz}) md5={md5_act} (match={ok_md5})")
        if not (ok_sz and ok_md5):
            raise RuntimeError(f"Checksum/size mismatch for {fname}!")

        aud = audit_pickle_streaming(fpath)
        pickle_lines.append(
            f"  proto={aud['proto']} has_ext={aud['has_ext']} elapsed={aud['elapsed_s']}s "
            f"op_counts={aud['op_counts']}"
        )
        pickle_lines.append(f"  unique_globals ({aud['unique_globals_count']}):")
        for g in aud["unique_globals"]:
            pickle_lines.append(f"    - {g[0]}.{g[1]}")
        pickle_lines.append(f"  suspicious_globals: {aud['suspicious_globals']}")
        pickle_lines.append(f"  not_in_allowlist:   {aud['not_in_allowlist']}")
        if aud["suspicious_globals"] or aud["not_in_allowlist"] or aud["has_ext"]:
            (LOG_DIR / "step0_pickle_audit.txt").write_text("\n".join(pickle_lines) + "\n")
            raise RuntimeError(f"BLOCKED unsafe pickle {fname}: {aud['suspicious_globals']} / {aud['not_in_allowlist']}")

    (LOG_DIR / "step0_pickle_audit.txt").write_text("\n".join(pickle_lines) + "\n")
    print("\n".join(pickle_lines))

    # Load safely via RestrictedUnpickler ONE AT A TIME and cache compact arrays in lit_cache/
    schema_lines = ["=== STEP 0 SCHEMA & ORIENTATION INSPECTION (Zenodo 14833292) ==="]
    schema_lines.append(f"MD5 report: {json.dumps(md5_report)}")

    df_v0, seen_v0 = safe_load_pkl(V0_PATH)
    schema_lines.append(f"\n[v0.pkl] type={type(df_v0).__name__} shape={getattr(df_v0, 'shape', None)} cols={list(df_v0.columns)} seen={len(seen_v0)}")
    v0_col = df_v0.columns[0]
    v0_arr = extract_array_column(df_v0, v0_col)
    if v0_arr.shape[0] == 1:
        v0_vec = v0_arr[0]
    else:
        v0_vec = v0_arr.reshape(-1)
    h_v0 = check_array_health(f"v0[{v0_col}]", v0_vec)
    schema_lines.append(f"  {json.dumps(h_v0)}")
    del df_v0
    gc.collect()

    df_noise, seen_n = safe_load_pkl(NOISE_PATH)
    schema_lines.append(f"\n[noise.pkl] type={type(df_noise).__name__} shape={getattr(df_noise, 'shape', None)} cols={list(df_noise.columns)} seen={len(seen_n)}")
    noise_cols = {}
    for col in df_noise.columns:
        arr = extract_array_column(df_noise, col)
        noise_cols[col] = arr
        schema_lines.append(f"  {json.dumps(check_array_health(f'noise[{col}]', arr))}")
    noise_mat = noise_cols["voltages"].astype(np.complex128)
    del df_noise, noise_cols
    gc.collect()

    t_p = time.perf_counter()
    df_pot, seen_p = safe_load_pkl(POTATO_PATH)
    schema_lines.append(
        f"\n[potato_target.pkl] loaded in {time.perf_counter()-t_p:.2f}s "
        f"type={type(df_pot).__name__} shape={getattr(df_pot, 'shape', None)} "
        f"cols={list(df_pot.columns)} seen={len(seen_p)}"
    )
    print(f"Loaded potato_target.pkl safely: shape={df_pot.shape}, cols={list(df_pot.columns)}")

    pot_arrays: Dict[str, np.ndarray] = {}
    for col in df_pot.columns:
        arr = extract_array_column(df_pot, col)
        pot_arrays[col] = arr
        schema_lines.append(f"  {json.dumps(check_array_health(f'potato[{col}]', arr))}")
    del df_pot
    gc.collect()

    # Check exact column names
    img_col = "images"
    v1_col = "voltages_1khz"
    v500_col = "voltages_500khz"
    vdiff_col = "voltage_diff" if "voltage_diff" in pot_arrays else ("voltages_diff" if "voltages_diff" in pot_arrays else "")
    images = pot_arrays[img_col].astype(np.float32)
    V1 = pot_arrays[v1_col].astype(np.complex128)
    V500 = pot_arrays[v500_col].astype(np.complex128)
    Vdiff = pot_arrays[vdiff_col].astype(np.complex128) if vdiff_col else None

    cx, cy, area = extract_centroids(images)
    # Count unique rounded positions and runs
    pos_keys = np.round(np.column_stack([cx, cy]), 3)
    uniq_pos, inv_pos, counts_pos = np.unique(pos_keys, axis=0, return_inverse=True, return_counts=True)
    n_empty = int(np.sum(area == 0))
    schema_lines.append(f"\n[positions] n_rows={len(cx)} n_empty_masks={n_empty} n_unique_pos={len(uniq_pos)} "
                        f"counts_min={int(counts_pos.min())} counts_max={int(counts_pos.max())} "
                        f"area_min={float(area.min()):.1f} area_med={float(np.median(area)):.1f} area_max={float(area.max()):.1f}")
    # Check duplicate exact position rows inside blocks of 1247
    n_runs_exact = len(cx) // len(uniq_pos) if len(uniq_pos) > 0 else 0
    schema_lines.append(f"  exact_div={len(cx) % len(uniq_pos) == 0} n_runs={n_runs_exact}")

    # Verify voltage_diff vs V500 - V1
    if Vdiff is not None:
        raw_fd = V500 - V1
        rel_vd_vs_raw = float(np.median(np.linalg.norm(Vdiff - raw_fd, axis=1) / np.maximum(np.linalg.norm(raw_fd, axis=1), 1e-30)))
        rel_vd_vs_neg = float(np.median(np.linalg.norm(Vdiff + raw_fd, axis=1) / np.maximum(np.linalg.norm(raw_fd, axis=1), 1e-30)))
        rel_vd_vs_mag = float(np.median(np.linalg.norm(np.abs(Vdiff) - np.abs(raw_fd), axis=1) / np.maximum(np.linalg.norm(raw_fd, axis=1), 1e-30)))
        schema_lines.append(
            f"\n[voltage_diff check] col={vdiff_col} med||vd-(V500-V1)||/||V500-V1||={rel_vd_vs_raw:.6f}, "
            f"vs -(V500-V1)={rel_vd_vs_neg:.6f}, mag_diff={rel_vd_vs_mag:.6f}, "
            f"med||vd||={float(np.median(np.linalg.norm(Vdiff, axis=1))):.6f}, "
            f"med||V500-V1||={float(np.median(np.linalg.norm(raw_fd, axis=1))):.6f}, "
            f"med||V500||={float(np.median(np.linalg.norm(V500, axis=1))):.6f}, "
            f"med||V1||={float(np.median(np.linalg.norm(V1, axis=1))):.6f}"
        )
        # Check if voltage_diff matches V500 / V1 or V1 - v0 or normalized versions
        if Vdiff.shape[1] == v0_vec.shape[0]:
            d1_v0 = V1 - v0_vec[None, :]
            d500_v0 = V500 - v0_vec[None, :]
            schema_lines.append(
                f"  extra checks: med||vd-(V1-v0)||/||V1-v0||={float(np.median(np.linalg.norm(Vdiff - d1_v0, axis=1) / np.maximum(np.linalg.norm(d1_v0, axis=1), 1e-30))):.6f}, "
                f"med||vd-(V500-v0)||/||V500-v0||={float(np.median(np.linalg.norm(Vdiff - d500_v0, axis=1) / np.maximum(np.linalg.norm(d500_v0, axis=1), 1e-30))):.6f}, "
                f"med_corr_abs(vd, raw_fd)={float(np.median([np.corrcoef(np.abs(Vdiff[i]), np.abs(raw_fd[i]))[0,1] for i in range(0, len(Vdiff), 137)])):.4f}, "
                f"sample_vd[0,:5]={np.round(Vdiff[0,:5], 4).tolist()}, sample_raw_fd[0,:5]={np.round(raw_fd[0,:5], 4).tolist()}"
            )
            # Check if voltage_diff is normalized (|V500|-|V1|)/|V1| or V500/V1 - 1
            rel_div = (V500 - V1) / np.where(np.abs(V1) > 1e-12, V1, 1.0)
            schema_lines.append(
                f"  med||vd-(V500-V1)/V1||/||rel||={float(np.median(np.linalg.norm(Vdiff - rel_div, axis=1) / np.maximum(np.linalg.norm(rel_div, axis=1), 1e-30))):.6f}"
            )
            # Check Vdiff[0] - Vdiff[1] vs V500-V1 or constant offset
            std_row = float(np.median(np.std(np.abs(Vdiff), axis=0)))
            schema_lines.append(f"  med_std_across_rows(|voltage_diff|)={std_row:.6f}, med_abs(voltage_diff)={float(np.median(np.abs(Vdiff))):.6f}")

    # Verify Run 0..10 continuity & run-by-run pos_id equality
    n_u = len(uniq_pos)
    run_match = []
    for r in range(n_runs_exact):
        sl = slice(r * n_u, (r + 1) * n_u)
        same_as_0 = bool(np.array_equal(inv_pos[sl], inv_pos[:n_u]))
        v1_med = float(np.median(np.linalg.norm(V1[sl], axis=1)))
        v500_med = float(np.median(np.linalg.norm(V500[sl], axis=1)))
        run_match.append({"run": r, "same_pos_order_as_run0": same_as_0, "med_norm_V1": round(v1_med, 6), "med_norm_V500": round(v500_med, 6)})
    schema_lines.append(f"\n[run_summary] {json.dumps(run_match)}")

    # Verify orientation vs src.cem_2d & src.protocols
    orient = verify_v0_and_orientation(v0_vec, V1, V500, cx, cy)
    schema_lines.append(f"\n[orientation_vs_cem2d] {json.dumps(orient, indent=2)}")

    # Check exact duplicate rows in V1/V500 or exact pos match
    (LOG_DIR / "step0_schema.txt").write_text("\n".join(schema_lines) + "\n")
    print("\n".join(schema_lines))

    # Save compact reusable cache inside gitignored lit_cache/14833292/ (NO images blob needed!)
    cache_path = LIT_CACHE / "nolte_potato_compact.npz"
    save_kw = dict(
        v0=v0_vec,
        noise=noise_mat,
        V1=V1,
        V500=V500,
        cx=cx,
        cy=cy,
        area=area,
        inv_pos=inv_pos,
        uniq_pos=uniq_pos,
    )
    if Vdiff is not None:
        save_kw["Vdiff"] = Vdiff
    np.savez(cache_path, **save_kw)
    print(f"\nSaved compact cache: {cache_path.name} ({cache_path.stat().st_size:,} B) in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
