#!/usr/bin/env python3
"""Step 3: Lazy streaming opcode audit + allowlisted RestrictedUnpickler + compact cache for Nolte 14833292.

Safety:
- NEVER calls raw pickle.load()!
- First streams opcodes via pickletools.genops(f) in O(1) RAM (no list collection!).
- Deserializes strictly through RestrictedUnpickler allowing ONLY Stage 1C-B verified NumPy/pandas/builtins globals
  (+ numpy.core -> numpy._core shim for NumPy 2.x if needed).
- Loads pla_target.pkl and potato_target.pkl ONE AT A TIME, saves compact .npz caches, deletes DataFrame, gc.collect().
"""
from __future__ import annotations

import gc
import json
import pickle
import pickletools
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

REPO_DIR = Path("/content/EIT-Project")
sys.path.insert(0, str(REPO_DIR))
from src import sim_pyeit

DL_14833 = REPO_DIR / "eit_audit" / "stage1c_ext" / "downloads" / "14833292"
CACHE_DIR = DL_14833 / "cache"
OUT_DIR = REPO_DIR / "eit_audit" / "stage1c_ext" / "stage1c_c"

# Exact 11 globals verified in Stage 1C-B from v0.pkl & noise.pkl
STAGE1CB_11_GLOBALS: Set[Tuple[str, str]] = {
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

# Allow safe NumPy 2.x equivalent module names too
ALLOWED_GLOBALS: Set[Tuple[str, str]] = set(STAGE1CB_11_GLOBALS) | {
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.numeric", "_frombuffer"),
}

SUSPICIOUS_MODULES = {"os", "posix", "nt", "subprocess", "sys", "shutil", "socket", "urllib", "http", "importlib", "ctypes", "code", "codecs"}
SUSPICIOUS_NAMES = {"eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "open", "system", "popen"}


def audit_pickle_streaming(path: Path) -> Dict[str, Any]:
    """O(1)-RAM lazy streaming opcode audit via pickletools.genops.

    Tracks exact memo index (storing only short strings < 200 chars to keep RAM tiny)
    so STACK_GLOBAL resolves module/name accurately across proto 4/5 pickles.
    """
    t0 = time.time()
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
            elif name == "GLOBAL":
                if isinstance(arg, str) and " " in arg:
                    mod, nm = arg.split(" ", 1)
                    globals_found.add((mod, nm))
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
            elif name == "TUPLE1":
                if stack:
                    stack.pop()
                stack.append(None)
            elif name == "TUPLE2":
                for _ in range(2):
                    if stack:
                        stack.pop()
                stack.append(None)
            elif name == "TUPLE3":
                for _ in range(3):
                    if stack:
                        stack.pop()
                stack.append(None)
            elif name == "REDUCE":
                for _ in range(2):
                    if stack:
                        stack.pop()
                stack.append(None)
            elif name == "NEWOBJ":
                for _ in range(2):
                    if stack:
                        stack.pop()
                stack.append(None)
            elif name == "NEWOBJ_EX":
                for _ in range(3):
                    if stack:
                        stack.pop()
                stack.append(None)
            elif name == "BUILD":
                for _ in range(2):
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
            elif name in ("NONE", "NEWTRUE", "NEWFALSE", "INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4",
                          "BINFLOAT", "FLOAT", "SHORT_BINBYTES", "BINBYTES", "BINBYTES8", "BYTEARRAY8", "NEXT_BUFFER",
                          "EMPTY_LIST", "EMPTY_DICT", "EMPTY_TUPLE", "EMPTY_SET"):
                stack.append(None)
            elif name in ("STOP", "READONLY_BUFFER"):
                pass

    memo.clear()
    stack.clear()
    elapsed = round(time.time() - t0, 2)
    suspicious = sorted(
        (m, n) for (m, n) in globals_found
        if m.split(".")[0] in SUSPICIOUS_MODULES or n in SUSPICIOUS_NAMES
    )
    not_in_allowlist = sorted(globals_found - ALLOWED_GLOBALS)
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "proto": proto,
        "has_ext": has_ext,
        "elapsed_s": elapsed,
        "op_summary": {k: op_counts[k] for k in ["GLOBAL", "STACK_GLOBAL", "NEWOBJ", "NEWOBJ_EX", "REDUCE", "BUILD", "INST", "OBJ", "EXT1", "EXT2", "EXT4"] if op_counts[k]},
        "unique_globals_count": len(globals_found),
        "unique_globals": sorted(list(g) for g in globals_found),
        "matches_stage1cb_11": (globals_found == STAGE1CB_11_GLOBALS),
        "extra_vs_stage1cb": sorted(list(g) for g in (globals_found - STAGE1CB_11_GLOBALS)),
        "suspicious_globals": [list(g) for g in suspicious],
        "not_in_allowlist": [list(g) for g in not_in_allowlist],
    }


def _safe_audit_globals_via_unpickler_dryrun(path: Path) -> None:
    # Actual enforcement happens in RestrictedUnpickler.find_class below!
    pass


class RestrictedUnpickler(pickle.Unpickler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen_globals: Set[Tuple[str, str]] = set()

    def find_class(self, module: str, name: str):
        key = (module, name)
        self.seen_globals.add(key)
        if key not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"BLOCKED disallowed global: ({module!r}, {name!r})")
        # Map numpy.core -> numpy._core safely for NumPy 2.x compatibility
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


def safe_load_pkl(path: Path) -> Tuple[Any, List[List[str]]]:
    with open(path, "rb") as f:
        u = RestrictedUnpickler(f)
        obj = u.load()
        seen = sorted([m, n] for (m, n) in u.seen_globals)
    return obj, seen


def extract_mask_centroids_and_stats(images: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute centroid (cx, cy) in pixel coordinates, pixel area, and empty-mask flags."""
    n, h, w = images.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cx = np.full(n, np.nan, dtype=np.float32)
    cy = np.full(n, np.nan, dtype=np.float32)
    area = np.zeros(n, dtype=np.float32)
    for i in range(n):
        im = images[i]
        m = im > 0.5
        a = float(m.sum())
        if a > 0:
            wgt = np.where(im > 0, im, 0.0)
            ws = float(wgt.sum())
            cx[i] = float((wgt * xx).sum() / ws)
            cy[i] = float((wgt * yy).sum() / ws)
            area[i] = a
    return {"cx": cx, "cy": cy, "area": area, "is_empty": (area == 0)}


def fit_disk_center_radius(cx: np.ndarray, cy: np.ndarray) -> Dict[str, float]:
    valid = np.isfinite(cx) & np.isfinite(cy)
    x = cx[valid].astype(np.float64)
    y = cy[valid].astype(np.float64)
    # Center of bounding box / median / mean
    x_min, x_max = float(x.min()), float(x.max())
    y_min, y_max = float(y.min()), float(y.max())
    x_c_bb = 0.5 * (x_min + x_max)
    y_c_bb = 0.5 * (y_min + y_max)
    r_bb = 0.5 * max(x_max - x_min, y_max - y_min)
    r_vals = np.hypot(x - x_c_bb, y - y_c_bb)
    return {
        "n_valid": int(valid.sum()),
        "x_min": x_min, "x_max": x_max,
        "y_min": y_min, "y_max": y_max,
        "center_x_bbox": x_c_bb, "center_y_bbox": y_c_bb,
        "radius_bbox": r_bb,
        "radius_p99": float(np.percentile(r_vals, 99)),
        "radius_max": float(r_vals.max()),
        "x_mean": float(x.mean()), "y_mean": float(y.mean()),
    }


def stack_col(series: pd.Series, dtype) -> np.ndarray:
    return np.stack([np.asarray(x, dtype=dtype) for x in series.to_numpy()], axis=0)


def summarize_shifts(vals: np.ndarray) -> Dict[str, float]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    return {
        "n": int(v.size),
        "p10_pct": float(np.percentile(v, 10) * 100.0),
        "median_pct": float(np.median(v) * 100.0),
        "mean_pct": float(np.mean(v) * 100.0),
        "p90_pct": float(np.percentile(v, 90) * 100.0),
        "max_pct": float(np.max(v) * 100.0),
    }


def check_pyeit_profile_alignment(v_meas: np.ndarray) -> Dict[str, Any]:
    """Compare measured 208-ch homogeneous |V| profile against pyeit adj-208 ref (cyclic shifts + flip)."""
    mesh = sim_pyeit.build_mesh(n_el=16, n_layer=8, perm_init=1.0, n_fan=8)
    proto = sim_pyeit.build_protocol(n_el=16, dist_exc=1, step_meas=1, parser_meas="std")
    from pyeit.eit.fem import EITForward
    fwd = EITForward(mesh, proto)
    v_pyeit = np.asarray(sim_pyeit.solve_frame(fwd, np.ones(mesh.n_elems)), dtype=np.float64)

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        a0 = a - a.mean()
        b0 = b - b.mean()
        return float(np.dot(a0, b0) / (np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-30))

    m_block = v_meas.reshape(16, 13)
    best = {"corr": -2.0, "shift": 0, "flipped_blocks": False, "flipped_inner": False}
    all_corrs = []
    for flip_b in (False, True):
        for flip_i in (False, True):
            mb = m_block[::-1] if flip_b else m_block
            if flip_i:
                mb = mb[:, ::-1]
            for sh in range(16):
                cand = np.roll(mb, sh, axis=0).ravel()
                r = corr(cand, v_pyeit)
                all_corrs.append({"shift": sh, "flip_b": flip_b, "flip_i": flip_i, "corr": r})
                if r > best["corr"]:
                    best = {"corr": r, "shift": sh, "flipped_blocks": flip_b, "flipped_inner": flip_i}
    unshifted_corr = corr(v_meas, v_pyeit)
    # Check inner U-shape symmetry on each 16-block
    block_means = m_block.mean(axis=0)
    pyeit_block_means = v_pyeit.reshape(16, 13).mean(axis=0)
    return {
        "unshifted_pearson_r": unshifted_corr,
        "best_alignment": best,
        "meas_inner13_mean_normed": (block_means / np.linalg.norm(block_means)).tolist(),
        "pyeit_inner13_mean_normed": (pyeit_block_means / np.linalg.norm(pyeit_block_means)).tolist(),
        "meas_block16_max_ratio": float(m_block.max() / max(m_block.min(), 1e-30)),
        "pyeit_block16_max_ratio": float(v_pyeit.max() / max(v_pyeit.min(), 1e-30)),
        "pyeit_vref_norm": float(np.linalg.norm(v_pyeit)),
    }


def main() -> int:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"opcode_audits": {}, "loaded_globals": {}, "files": {}, "alignment": {}, "shifts": {}}

    # 1. Opcode audit ALL 4 pickles (lazy streaming O(1) RAM)
    print("=== 1. STREAMING OPCODE AUDIT ===")
    for fname in ["v0.pkl", "noise.pkl", "pla_target.pkl", "potato_target.pkl"]:
        fp = DL_14833 / fname
        aud = audit_pickle_streaming(fp)
        report["opcode_audits"][fname] = aud
        print(f"  {fname}: {aud['bytes']/1e6:.2f} MB | proto={aud['proto']} | elapsed={aud['elapsed_s']}s | "
              f"globals={aud['unique_globals_count']} | matches_11={aud['matches_stage1cb_11']} | "
              f"suspicious={aud['suspicious_globals']} | not_in_allow={aud['not_in_allowlist']} | has_ext={aud['has_ext']}")
        print(f"    op_summary={aud['op_summary']}")
        if aud["suspicious_globals"] or aud["has_ext"]:
            print(f"    STOP: suspicious globals detected in {fname}!")
            (OUT_DIR / "nolte_audit_abort.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            return 2

    # 2. Load v0.pkl & noise.pkl via RestrictedUnpickler
    print("\n=== 2. LOADING v0.pkl & noise.pkl ===")
    df_v0, g_v0 = safe_load_pkl(DL_14833 / "v0.pkl")
    report["loaded_globals"]["v0.pkl"] = g_v0
    print(f"  v0.pkl: shape={df_v0.shape}, cols={list(df_v0.columns)}, dtypes={df_v0.dtypes.astype(str).to_dict()}")
    v0 = np.asarray(df_v0.iloc[:, 0].to_numpy(), dtype=np.float64).ravel()
    assert v0.shape == (208,) and np.all(np.isfinite(v0))
    report["files"]["v0.pkl"] = {
        "shape": list(df_v0.shape),
        "columns": list(df_v0.columns),
        "dtype": str(df_v0.iloc[:, 0].dtype),
        "nan_count": int(np.isnan(v0).sum()),
        "inf_count": int(np.isinf(v0).sum()),
        "l2_norm": float(np.linalg.norm(v0)),
        "min": float(v0.min()),
        "max": float(v0.max()),
        "is_real": True,
    }

    df_noise, g_noise = safe_load_pkl(DL_14833 / "noise.pkl")
    report["loaded_globals"]["noise.pkl"] = g_noise
    print(f"  noise.pkl: shape={df_noise.shape}, cols={list(df_noise.columns)}")
    V_noise = stack_col(df_noise["voltages"], np.complex128)
    I_noise = stack_col(df_noise["images"], np.float32)
    report["files"]["noise.pkl"] = {
        "shape": list(df_noise.shape),
        "columns": list(df_noise.columns),
        "voltages_shape": list(V_noise.shape),
        "voltages_dtype": str(V_noise.dtype),
        "voltages_nan": int(np.isnan(V_noise.real).sum() + np.isnan(V_noise.imag).sum()),
        "voltages_inf": int(np.isinf(V_noise.real).sum() + np.isinf(V_noise.imag).sum()),
        "images_shape": list(I_noise.shape),
        "images_dtype": str(I_noise.dtype),
        "images_nan": int(np.isnan(I_noise).sum()),
        "images_min": float(I_noise.min()),
        "images_max": float(I_noise.max()),
    }
    del df_v0, df_noise
    gc.collect()

    mean_noise_c = V_noise.mean(axis=0)
    mean_noise_abs = np.abs(V_noise).mean(axis=0)
    mean_noise_re = np.real(V_noise).mean(axis=0)
    abs_mean_noise = np.abs(mean_noise_c)
    report["domain_check"] = {
        "v0_vs_mean_abs_noise_rel_pct": float(np.linalg.norm(mean_noise_abs - v0) / np.linalg.norm(v0) * 100.0),
        "v0_vs_abs_mean_noise_rel_pct": float(np.linalg.norm(abs_mean_noise - v0) / np.linalg.norm(v0) * 100.0),
        "v0_vs_mean_re_noise_rel_pct": float(np.linalg.norm(mean_noise_re - v0) / np.linalg.norm(v0) * 100.0),
        "mean_noise_imag_over_real_norm_pct": float(np.linalg.norm(mean_noise_c.imag) / np.linalg.norm(mean_noise_c.real) * 100.0),
    }
    print(f"  domain_check: {report['domain_check']}")

    # Alignment check against pyeit homogeneous adj-208
    report["alignment"]["v0_vs_pyeit"] = check_pyeit_profile_alignment(v0)
    report["alignment"]["mean_abs_noise_vs_pyeit"] = check_pyeit_profile_alignment(mean_noise_abs)
    print(f"  v0 vs pyeit: unshifted_r={report['alignment']['v0_vs_pyeit']['unshifted_pearson_r']:.5f}, "
          f"best={report['alignment']['v0_vs_pyeit']['best_alignment']}")

    # Noise shift distributions
    report["shifts"]["noise_complex_vs_mean_noise"] = summarize_shifts(
        np.linalg.norm(V_noise - mean_noise_c, axis=1) / np.linalg.norm(mean_noise_c)
    )
    report["shifts"]["noise_mag_vs_mean_abs_noise"] = summarize_shifts(
        np.linalg.norm(np.abs(V_noise) - mean_noise_abs, axis=1) / np.linalg.norm(mean_noise_abs)
    )
    report["shifts"]["noise_mag_vs_v0"] = summarize_shifts(
        np.linalg.norm(np.abs(V_noise) - v0, axis=1) / np.linalg.norm(v0)
    )
    report["shifts"]["noise_re_vs_v0"] = summarize_shifts(
        np.linalg.norm(np.real(V_noise) - v0, axis=1) / np.linalg.norm(v0)
    )
    np.savez_compressed(CACHE_DIR / "v0_noise_cache.npz", v0=v0, V_noise=V_noise.astype(np.complex64))
    del I_noise
    gc.collect()

    # 3. Load pla_target.pkl ALONE
    print("\n=== 3. LOADING pla_target.pkl (ALONE) ===")
    t0 = time.time()
    df_pla, g_pla = safe_load_pkl(DL_14833 / "pla_target.pkl")
    print(f"  Loaded in {time.time()-t0:.2f}s | shape={df_pla.shape} | cols={list(df_pla.columns)}")
    report["loaded_globals"]["pla_target.pkl"] = g_pla
    col_sample_types = {c: (type(df_pla[c].iloc[0]).__name__, getattr(df_pla[c].iloc[0], "shape", None), str(getattr(df_pla[c].iloc[0], "dtype", ""))) for c in df_pla.columns}
    print(f"  sample types: {col_sample_types}")

    pla_V = stack_col(df_pla["voltages"], np.complex128)
    pla_I = stack_col(df_pla["images"], np.float32)
    diff_col_pla = [c for c in df_pla.columns if "diff" in c.lower()]
    pla_dV_stored = stack_col(df_pla[diff_col_pla[0]], np.complex128) if diff_col_pla else None
    pla_meta = extract_mask_centroids_and_stats(pla_I)
    # Verify unique positions
    xy_round = np.round(np.column_stack([pla_meta["cx"], pla_meta["cy"]]), 3)
    valid_xy = xy_round[np.all(np.isfinite(xy_round), axis=1)]
    uniq_xy, uniq_counts = np.unique(valid_xy, axis=0, return_counts=True)

    pla_info = {
        "shape": list(df_pla.shape),
        "columns": list(df_pla.columns),
        "col_sample_types": {k: [v[0], list(v[1]) if v[1] is not None else None, v[2]] for k, v in col_sample_types.items()},
        "voltages_shape": list(pla_V.shape),
        "voltages_nan": int(np.isnan(pla_V.real).sum() + np.isnan(pla_V.imag).sum()),
        "voltages_inf": int(np.isinf(pla_V.real).sum() + np.isinf(pla_V.imag).sum()),
        "images_shape": list(pla_I.shape),
        "images_nan": int(np.isnan(pla_I).sum()),
        "images_unique_vals_sample": np.unique(pla_I[0]).tolist()[:10],
        "empty_mask_count": int(pla_meta["is_empty"].sum()),
        "mask_area_min_med_max": [float(np.min(pla_meta["area"][~pla_meta["is_empty"]])),
                                  float(np.median(pla_meta["area"][~pla_meta["is_empty"]])),
                                  float(np.max(pla_meta["area"][~pla_meta["is_empty"]]))] if np.any(~pla_meta["is_empty"]) else None,
        "unique_positions_round3": int(len(uniq_xy)),
        "frames_per_pos_min_med_max": [int(uniq_counts.min()), float(np.median(uniq_counts)), int(uniq_counts.max())],
        "disk_fit": fit_disk_center_radius(pla_meta["cx"], pla_meta["cy"]),
    }
    if pla_dV_stored is not None:
        # Check how stored voltages_diff relates to voltages - v0 or voltages - mean(noise)
        err_vs_v0_c = float(np.median(np.linalg.norm(pla_dV_stored - (pla_V - v0), axis=1) / np.maximum(np.linalg.norm(pla_dV_stored, axis=1), 1e-12)))
        err_vs_mag_v0 = float(np.median(np.linalg.norm(pla_dV_stored - (np.abs(pla_V) - v0), axis=1) / np.maximum(np.linalg.norm(pla_dV_stored, axis=1), 1e-12)))
        err_vs_mn = float(np.median(np.linalg.norm(pla_dV_stored - (pla_V - mean_noise_c), axis=1) / np.maximum(np.linalg.norm(pla_dV_stored, axis=1), 1e-12)))
        pla_info["stored_diff_col"] = diff_col_pla[0]
        pla_info["stored_diff_dtype"] = str(df_pla[diff_col_pla[0]].iloc[0].dtype)
        pla_info["stored_diff_rel_err_vs_V_minus_v0"] = err_vs_v0_c
        pla_info["stored_diff_rel_err_vs_absV_minus_v0"] = err_vs_mag_v0
        pla_info["stored_diff_rel_err_vs_V_minus_meanNoise"] = err_vs_mn
        print(f"  PLA stored diff '{diff_col_pla[0]}': rel_err vs (V-v0)={err_vs_v0_c:.4g}, (|V|-v0)={err_vs_mag_v0:.4g}, (V-meanNoise)={err_vs_mn:.4g}")

    # Compare PLA mean vs v0 / mean_noise to check background drift
    pla_info["pla_mean_abs_vs_v0_pct"] = float(np.linalg.norm(np.abs(pla_V).mean(axis=0) - v0) / np.linalg.norm(v0) * 100.0)
    pla_info["pla_mean_c_vs_mean_noise_pct"] = float(np.linalg.norm(pla_V.mean(axis=0) - mean_noise_c) / np.linalg.norm(mean_noise_c) * 100.0)
    pla_info["pla_mean_abs_vs_mean_abs_noise_pct"] = float(np.linalg.norm(np.abs(pla_V).mean(axis=0) - mean_noise_abs) / np.linalg.norm(mean_noise_abs) * 100.0)

    report["files"]["pla_target.pkl"] = pla_info
    report["shifts"]["pla_1kHz_complex_vs_mean_noise"] = summarize_shifts(
        np.linalg.norm(pla_V - mean_noise_c, axis=1) / np.linalg.norm(mean_noise_c)
    )
    report["shifts"]["pla_1kHz_mag_vs_v0"] = summarize_shifts(
        np.linalg.norm(np.abs(pla_V) - v0, axis=1) / np.linalg.norm(v0)
    )
    report["shifts"]["pla_1kHz_mag_vs_mean_abs_noise"] = summarize_shifts(
        np.linalg.norm(np.abs(pla_V) - mean_noise_abs, axis=1) / np.linalg.norm(mean_noise_abs)
    )
    if pla_dV_stored is not None:
        report["shifts"]["pla_1kHz_stored_diff_vs_v0"] = summarize_shifts(
            np.linalg.norm(pla_dV_stored, axis=1) / np.linalg.norm(v0)
        )

    save_pla = dict(
        V=pla_V.astype(np.complex64),
        cx=pla_meta["cx"],
        cy=pla_meta["cy"],
        area=pla_meta["area"],
        is_empty=pla_meta["is_empty"],
    )
    if pla_dV_stored is not None:
        save_pla["dV_stored"] = pla_dV_stored.astype(np.complex64)
    np.savez_compressed(CACHE_DIR / "pla_cache.npz", **save_pla)
    print(f"  PLA cached -> unique_pos={pla_info['unique_positions_round3']}, frames/pos={pla_info['frames_per_pos_min_med_max']}, empty_masks={pla_info['empty_mask_count']}")
    print(f"  PLA shift vs mean_noise: med={report['shifts']['pla_1kHz_complex_vs_mean_noise']['median_pct']:.3f}% | vs v0 (|V|): med={report['shifts']['pla_1kHz_mag_vs_v0']['median_pct']:.3f}%")

    # Free ALL PLA memory before loading potato!
    del df_pla, pla_V, pla_I, pla_dV_stored, pla_meta, save_pla
    gc.collect()

    # 4. Load potato_target.pkl ALONE
    print("\n=== 4. LOADING potato_target.pkl (ALONE) ===")
    t0 = time.time()
    df_pot, g_pot = safe_load_pkl(DL_14833 / "potato_target.pkl")
    print(f"  Loaded in {time.time()-t0:.2f}s | shape={df_pot.shape} | cols={list(df_pot.columns)}")
    report["loaded_globals"]["potato_target.pkl"] = g_pot
    col_sample_types_p = {c: (type(df_pot[c].iloc[0]).__name__, getattr(df_pot[c].iloc[0], "shape", None), str(getattr(df_pot[c].iloc[0], "dtype", ""))) for c in df_pot.columns}
    print(f"  sample types: {col_sample_types_p}")

    c_1k = [c for c in df_pot.columns if "1k" in c.lower()][0]
    c_500k = [c for c in df_pot.columns if "500" in c.lower()][0]
    diff_col_pot = [c for c in df_pot.columns if "diff" in c.lower()]
    pot_V1 = stack_col(df_pot[c_1k], np.complex128)
    pot_V500 = stack_col(df_pot[c_500k], np.complex128)
    pot_I = stack_col(df_pot["images"], np.float32)
    pot_dV_stored = stack_col(df_pot[diff_col_pot[0]], np.complex128) if diff_col_pot else None
    pot_meta = extract_mask_centroids_and_stats(pot_I)

    xy_round_p = np.round(np.column_stack([pot_meta["cx"], pot_meta["cy"]]), 3)
    valid_xy_p = xy_round_p[np.all(np.isfinite(xy_round_p), axis=1)]
    uniq_xy_p, uniq_counts_p = np.unique(valid_xy_p, axis=0, return_counts=True)

    pot_info = {
        "shape": list(df_pot.shape),
        "columns": list(df_pot.columns),
        "col_1kHz": c_1k,
        "col_500kHz": c_500k,
        "col_sample_types": {k: [v[0], list(v[1]) if v[1] is not None else None, v[2]] for k, v in col_sample_types_p.items()},
        "V1_shape": list(pot_V1.shape),
        "V1_nan": int(np.isnan(pot_V1.real).sum() + np.isnan(pot_V1.imag).sum()),
        "V1_inf": int(np.isinf(pot_V1.real).sum() + np.isinf(pot_V1.imag).sum()),
        "V500_shape": list(pot_V500.shape),
        "V500_nan": int(np.isnan(pot_V500.real).sum() + np.isnan(pot_V500.imag).sum()),
        "V500_inf": int(np.isinf(pot_V500.real).sum() + np.isinf(pot_V500.imag).sum()),
        "images_shape": list(pot_I.shape),
        "images_nan": int(np.isnan(pot_I).sum()),
        "empty_mask_count": int(pot_meta["is_empty"].sum()),
        "unique_positions_round3": int(len(uniq_xy_p)),
        "frames_per_pos_min_med_max": [int(uniq_counts_p.min()), float(np.median(uniq_counts_p)), int(uniq_counts_p.max())],
        "disk_fit": fit_disk_center_radius(pot_meta["cx"], pot_meta["cy"]),
    }

    # Alpha-weighted fdEIT: alpha = Re(<V_500, V_1>) / <V_1, V_1> (complex scalar projection)
    num_a = np.sum(pot_V500.real * pot_V1.real + pot_V500.imag * pot_V1.imag, axis=1)
    den_a = np.sum(pot_V1.real**2 + pot_V1.imag**2, axis=1)
    alpha = num_a / np.maximum(den_a, 1e-30)
    dv_fd_raw = pot_V500 - pot_V1
    dv_fd_mag = np.abs(pot_V500) - np.abs(pot_V1)
    dv_fd_alpha = pot_V500 - alpha[:, None] * pot_V1
    norm_v1 = np.linalg.norm(pot_V1, axis=1)
    norm_av1 = np.linalg.norm(alpha[:, None] * pot_V1, axis=1)
    pot_info["fd_alpha_p10_med_p90"] = [float(np.percentile(alpha, 10)), float(np.median(alpha)), float(np.percentile(alpha, 90))]

    # Also check how stored voltage_diff compares to raw V500-V1 or alpha-weighted or complex projection
    if pot_dV_stored is not None:
        err_raw = float(np.median(np.linalg.norm(pot_dV_stored - dv_fd_raw, axis=1) / np.maximum(np.linalg.norm(pot_dV_stored, axis=1), 1e-12)))
        err_alpha = float(np.median(np.linalg.norm(pot_dV_stored - dv_fd_alpha, axis=1) / np.maximum(np.linalg.norm(pot_dV_stored, axis=1), 1e-12)))
        err_mag = float(np.median(np.linalg.norm(pot_dV_stored - dv_fd_mag, axis=1) / np.maximum(np.linalg.norm(pot_dV_stored, axis=1), 1e-12)))
        pot_info["stored_diff_col"] = diff_col_pot[0]
        pot_info["stored_diff_dtype"] = str(df_pot[diff_col_pot[0]].iloc[0].dtype)
        pot_info["stored_diff_rel_err_vs_raw"] = err_raw
        pot_info["stored_diff_rel_err_vs_alpha"] = err_alpha
        pot_info["stored_diff_rel_err_vs_mag"] = err_mag
        print(f"  Potato stored diff '{diff_col_pot[0]}': rel_err vs raw={err_raw:.4g}, alpha={err_alpha:.4g}, mag={err_mag:.4g}")

    # Potato background drift vs v0 / noise
    pot_info["pot1k_mean_abs_vs_v0_pct"] = float(np.linalg.norm(np.abs(pot_V1).mean(axis=0) - v0) / np.linalg.norm(v0) * 100.0)
    pot_info["pot1k_mean_c_vs_mean_noise_pct"] = float(np.linalg.norm(pot_V1.mean(axis=0) - mean_noise_c) / np.linalg.norm(mean_noise_c) * 100.0)
    pot_info["pot500k_norm_over_pot1k_norm_med"] = float(np.median(np.linalg.norm(pot_V500, axis=1) / norm_v1))

    report["files"]["potato_target.pkl"] = pot_info
    report["shifts"]["potato_1kHz_complex_vs_mean_noise"] = summarize_shifts(
        np.linalg.norm(pot_V1 - mean_noise_c, axis=1) / np.linalg.norm(mean_noise_c)
    )
    report["shifts"]["potato_1kHz_mag_vs_v0"] = summarize_shifts(
        np.linalg.norm(np.abs(pot_V1) - v0, axis=1) / np.linalg.norm(v0)
    )
    report["shifts"]["potato_1kHz_mag_vs_mean_abs_noise"] = summarize_shifts(
        np.linalg.norm(np.abs(pot_V1) - mean_noise_abs, axis=1) / np.linalg.norm(mean_noise_abs)
    )
    report["shifts"]["potato_fd_raw_over_V1"] = summarize_shifts(np.linalg.norm(dv_fd_raw, axis=1) / norm_v1)
    report["shifts"]["potato_fd_mag_over_absV1"] = summarize_shifts(np.linalg.norm(dv_fd_mag, axis=1) / np.linalg.norm(np.abs(pot_V1), axis=1))
    report["shifts"]["potato_fd_alpha_over_V1"] = summarize_shifts(np.linalg.norm(dv_fd_alpha, axis=1) / norm_v1)
    report["shifts"]["potato_fd_alpha_over_alphaV1"] = summarize_shifts(np.linalg.norm(dv_fd_alpha, axis=1) / norm_av1)
    if pot_dV_stored is not None:
        report["shifts"]["potato_fd_stored_diff_over_V1"] = summarize_shifts(np.linalg.norm(pot_dV_stored, axis=1) / norm_v1)

    # Check if PLA and potato share the exact same (cx, cy) positions
    save_pot = dict(
        V1=pot_V1.astype(np.complex64),
        V500=pot_V500.astype(np.complex64),
        cx=pot_meta["cx"],
        cy=pot_meta["cy"],
        area=pot_meta["area"],
        is_empty=pot_meta["is_empty"],
    )
    if pot_dV_stored is not None:
        save_pot["dV_stored"] = pot_dV_stored.astype(np.complex64)
    np.savez_compressed(CACHE_DIR / "potato_cache.npz", **save_pot)

    print(f"  Potato cached -> unique_pos={pot_info['unique_positions_round3']}, frames/pos={pot_info['frames_per_pos_min_med_max']}, alpha_med={np.median(alpha):.5f}")
    print(f"  Potato 1kHz vs mean_noise: med={report['shifts']['potato_1kHz_complex_vs_mean_noise']['median_pct']:.3f}% | vs v0(|V|): med={report['shifts']['potato_1kHz_mag_vs_v0']['median_pct']:.3f}%")
    print(f"  Potato fdEIT raw: med={report['shifts']['potato_fd_raw_over_V1']['median_pct']:.3f}% | mag: med={report['shifts']['potato_fd_mag_over_absV1']['median_pct']:.3f}% | alpha: med={report['shifts']['potato_fd_alpha_over_V1']['median_pct']:.3f}%")

    del df_pot, pot_V1, pot_V500, pot_I, pot_dV_stored, pot_meta, save_pot
    gc.collect()

    (OUT_DIR / "nolte_audit_and_stats.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'nolte_audit_and_stats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
