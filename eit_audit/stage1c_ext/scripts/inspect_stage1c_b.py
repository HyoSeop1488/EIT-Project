#!/usr/bin/env python3
"""Stage 1C-B: Safe static & structural inspection of all 13 downloaded Zenodo files.

Safety invariants:
- ZERO execution of downloaded .py, .m, or shell scripts (text read only).
- ZERO raw pickle.load(): pickletools.genops opcode audit FIRST; allowlisted
  RestrictedUnpickler ONLY if zero suspicious globals exist.
- Safe ZIP check: reject path traversal ('..', leading '/'), symlinks, and
  archives >= 250 MB uncompressed. Extract ONLY inside downloads/<record_id>/extracted/.
"""
import collections
import glob
import json
import os
import pickle
import pickletools
import re
import stat
import subprocess
import sys
import zipfile
import numpy as np
import pandas as pd
import scipy.io

STAGE_DIR = "eit_audit/stage1c_ext"
DL_DIR = os.path.join(STAGE_DIR, "downloads")
LOG_PATH = os.path.join(STAGE_DIR, "logs/inspect_stage1c_b.txt")

MAX_UNCOMP_BYTES = 250 * 1000 * 1000  # 250 MB SI cap per archive

SAFE_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("collections", "OrderedDict"),
    ("builtins", "complex"),
    ("builtins", "bytes"),
    ("builtins", "bytearray"),
    ("builtins", "slice"),
    ("builtins", "tuple"),
    ("builtins", "dict"),
    ("builtins", "list"),
    ("builtins", "set"),
    ("_codecs", "encode"),
}

AUDIT_OPS = {
    "GLOBAL", "STACK_GLOBAL", "EXT1", "EXT2", "EXT4",
    "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX", "REDUCE", "BUILD",
}


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")

    def write(self, msg=""):
        sys.stdout.write(msg + "\n")
        self.f.write(msg + "\n")

    def close(self):
        self.f.close()


def safe_zip_inspect_and_extract(zip_path, extract_dir, log):
    log.write(f"  ZIP: {zip_path} ({os.path.getsize(zip_path):,} B)")
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        total_uncomp = sum(i.file_size for i in infos)
        total_comp = sum(i.compress_size for i in infos)
        ratio = total_uncomp / total_comp if total_comp > 0 else 0.0
        bad = []
        for i in infos:
            name = i.filename.replace("\\", "/")
            mode = (i.external_attr >> 16)
            is_symlink = stat.S_ISLNK(mode)
            if name.startswith("/") or ".." in name.split("/") or is_symlink:
                bad.append((i.filename, "symlink" if is_symlink else "path_traversal"))
        ext_counts = collections.Counter()
        for i in infos:
            if not i.is_dir():
                ext = os.path.splitext(i.filename)[1].lower() or "<noext>"
                ext_counts[ext] += 1
        log.write(f"    members={len(infos)}, uncomp={total_uncomp:,} B ({total_uncomp/1e6:.2f} MB SI), ratio={ratio:.2f}x")
        log.write(f"    exts={dict(ext_counts)}")
        log.write(f"    unsafe_members={bad}")
        for i in infos[:20]:
            log.write(f"      {i.file_size:>10,} B  {i.filename}")
        if len(infos) > 20:
            log.write(f"      ... ({len(infos) - 20} more)")

        if bad or total_uncomp >= MAX_UNCOMP_BYTES:
            log.write("    -> SKIPPED extraction (safety gate failed)")
            return None
        os.makedirs(extract_dir, exist_ok=True)
        zf.extractall(extract_dir)
        log.write(f"    -> EXTRACTED safely to {extract_dir}")
        return extract_dir


def opcode_audit(path):
    with open(path, "rb") as f:
        raw = f.read()
    op_counts = collections.Counter()
    globals_list = []
    str_stack = []
    proto = None
    for op, arg, _pos in pickletools.genops(raw):
        if op.name == "PROTO" and proto is None:
            proto = arg
        if op.name in AUDIT_OPS:
            op_counts[op.name] += 1
        if op.name == "GLOBAL":
            parts = arg.split(" ", 1) if isinstance(arg, str) and " " in arg else [str(arg), ""]
            globals_list.append((parts[0], parts[1]))
        elif op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "STRING"):
            str_stack.append(str(arg))
            if len(str_stack) > 8:
                str_stack.pop(0)
        elif op.name == "STACK_GLOBAL":
            if len(str_stack) >= 2:
                globals_list.append((str_stack[-2], str_stack[-1]))
                str_stack.pop()
                str_stack.pop()
            else:
                globals_list.append(("UNKNOWN", "UNKNOWN"))
        elif op.name == "MEMOIZE":
            pass
    # Note: STACK_GLOBAL with memoized refs can mislead naive stack tracking.
    # Double check directly with pickletools.dis capture? Let's run a simple stack-aware scan too!
    return proto, dict(op_counts), sorted(set(globals_list))


def exact_stack_global_audit(path):
    """Accurate memo-aware static extraction of GLOBAL / STACK_GLOBAL / INST ops."""
    with open(path, "rb") as f:
        raw = f.read()
    op_counts = collections.Counter()
    globals_found = set()
    memo = {}
    stack = []
    proto = None
    for op, arg, _pos in pickletools.genops(raw):
        name = op.name
        if name == "PROTO" and proto is None:
            proto = arg
        if name in AUDIT_OPS:
            op_counts[name] += 1
        if name == "GLOBAL":
            parts = arg.split(" ", 1) if isinstance(arg, str) and " " in arg else [str(arg), ""]
            pair = (parts[0], parts[1])
            globals_found.add(pair)
            stack.append(("GLOBAL", pair))
        elif name == "INST":
            parts = arg.split(" ", 1) if isinstance(arg, str) and " " in arg else [str(arg), ""]
            globals_found.add((parts[0], parts[1]))
            stack.append(("OBJ", parts))
        elif name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING"):
            stack.append(("STR", arg.decode("utf-8", errors="replace") if isinstance(arg, bytes) else str(arg)))
        elif name == "STACK_GLOBAL":
            if len(stack) >= 2:
                attr = stack.pop()
                mod = stack.pop()
                m = mod[1] if mod[0] == "STR" else f"<{mod[0]}>"
                a = attr[1] if attr[0] == "STR" else f"<{attr[0]}>"
                globals_found.add((m, a))
                stack.append(("GLOBAL", (m, a)))
            else:
                globals_found.add(("UNKNOWN", "UNKNOWN"))
                stack.append(("GLOBAL", ("UNKNOWN", "UNKNOWN")))
        elif name == "MEMOIZE":
            if stack:
                memo[len(memo)] = stack[-1]
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            if stack:
                memo[int(arg)] = stack[-1]
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            stack.append(memo.get(int(arg), ("UNKNOWN_MEMO", arg)))
        elif name in ("MARK", "EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE", "NONE", "NEWTRUE", "NEWFALSE"):
            stack.append((name, None))
        elif name in ("BININT", "BININT1", "BININT2", "INT", "LONG", "LONG1", "LONG4", "BINFLOAT", "FLOAT"):
            stack.append(("NUM", arg))
        elif name in ("BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"):
            stack.append(("BYTES", len(arg) if arg is not None else 0))
        elif name == "POP":
            if stack:
                stack.pop()
        elif name == "DUP":
            if stack:
                stack.append(stack[-1])
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            k = int(name[-1])
            items = stack[-k:] if len(stack) >= k else []
            del stack[-k:]
            stack.append(("TUPLE", items))
        elif name == "REDUCE":
            if len(stack) >= 2:
                args = stack.pop()
                fn = stack.pop()
                stack.append(("REDUCE_RES", fn))
        elif name in ("NEWOBJ", "NEWOBJ_EX"):
            if name == "NEWOBJ_EX" and len(stack) >= 3:
                stack.pop(); stack.pop(); cls = stack.pop()
                stack.append(("OBJ", cls))
            elif len(stack) >= 2:
                stack.pop(); cls = stack.pop()
                stack.append(("OBJ", cls))
        elif name == "BUILD":
            if stack:
                stack.pop()
        elif name == "STOP":
            break
    unique_globals = sorted(globals_found)
    unsafe = [g for g in unique_globals if g not in SAFE_GLOBALS]
    has_ext = any(k.startswith("EXT") for k in op_counts)
    return proto, dict(op_counts), unique_globals, unsafe, has_ext


class RestrictedNumpyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in SAFE_GLOBALS:
            raise pickle.UnpicklingError(f"BLOCKED global: {module}.{name}")
        if module == "numpy.core.multiarray":
            import numpy.core.multiarray as m
            return getattr(m, name)
        if module == "numpy._core.multiarray":
            import numpy._core.multiarray as m
            return getattr(m, name)
        if module == "numpy":
            return getattr(np, name)
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "builtins":
            import builtins
            return getattr(builtins, name)
        if module == "_codecs" and name == "encode":
            import _codecs
            return _codecs.encode
        raise pickle.UnpicklingError(f"BLOCKED global: {module}.{name}")


def describe_array(arr, name="arr"):
    arr = np.asarray(arr)
    info = f"{name}: shape={arr.shape}, dtype={arr.dtype}"
    if arr.size == 0:
        return info + " (empty)"
    if np.iscomplexobj(arr):
        z = arr.astype(np.complex128)
        nans = int((np.isnan(z.real) | np.isnan(z.imag)).sum())
        infs = int((np.isinf(z.real) | np.isinf(z.imag)).sum())
        mag = np.abs(z)
        return (
            f"{info}, NaN={nans}, Inf={infs}, "
            f"|z|=[{np.nanmin(mag):.4g}, {np.nanmedian(mag):.4g}, {np.nanmax(mag):.4g}], "
            f"mean|z|={np.nanmean(mag):.4g}, std|z|={np.nanstd(mag):.4g}, "
            f"Re=[{np.nanmin(z.real):.4g}, {np.nanmax(z.real):.4g}], "
            f"Im=[{np.nanmin(z.imag):.4g}, {np.nanmax(z.imag):.4g}]"
        )
    if np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_):
        x = arr.astype(np.float64)
        nans = int(np.isnan(x).sum())
        infs = int(np.isinf(x).sum())
        return (
            f"{info}, NaN={nans}, Inf={infs}, "
            f"min={np.nanmin(x):.4g}, med={np.nanmedian(x):.4g}, "
            f"mean={np.nanmean(x):.4g}, std={np.nanstd(x):.4g}, max={np.nanmax(x):.4g}"
        )
    return info


def inspect_mat_file(path, log, max_keys=25):
    try:
        mat = scipy.io.loadmat(path, squeeze_me=False)
    except NotImplementedError as e:
        log.write(f"    MAT {os.path.basename(path)}: v7.3 HDF5 (SKIPPED_MISSING_H5PY): {e}")
        return None
    except Exception as e:
        log.write(f"    MAT {os.path.basename(path)}: ERROR {e}")
        return None
    keys = [k for k in mat.keys() if not k.startswith("__")]
    log.write(f"    MAT {os.path.basename(path)} ({os.path.getsize(path):,} B): keys={keys[:max_keys]}")
    for k in keys[:max_keys]:
        v = mat[k]
        if isinstance(v, np.ndarray):
            if v.dtype.names:
                log.write(f"      struct {k}: shape={v.shape}, fields={v.dtype.names}")
            elif np.issubdtype(v.dtype, np.number) or np.issubdtype(v.dtype, np.bool_):
                log.write("      " + describe_array(v, k))
            else:
                log.write(f"      {k}: shape={v.shape}, dtype={v.dtype}")
        else:
            log.write(f"      {k}: {type(v).__name__}")
    return mat


def main():
    log = Tee(LOG_PATH)
    log.write("=== STAGE 1C-B SAFE STATIC & STRUCTURAL INSPECTION ===")

    # 1. PDFs & READMEs
    log.write("\n[1] PDFs & READMEs")
    readme_2412 = os.path.join(DL_DIR, "24120439/README.md")
    if os.path.exists(readme_2412):
        log.write("--- 24120439/README.md ---")
        with open(readme_2412, "r", encoding="utf-8", errors="replace") as f:
            log.write(f.read().strip())
    for pdf_rel, out_name in [
        ("24120439/KIT4AgarCylinderTank_DataTracking.pdf", "pdf_24120439_kit4_agar.txt"),
        ("24120439/KIT5HeadTank_DataTracking.pdf", "pdf_24120439_kit5_head.txt"),
        ("14833292/Dataset_Description.pdf", "pdf_14833292_nolte.txt"),
    ]:
        pdf_path = os.path.join(DL_DIR, pdf_rel)
        if os.path.exists(pdf_path):
            out_txt = os.path.join(STAGE_DIR, "logs", out_name)
            info = subprocess.run(["pdfinfo", pdf_path], capture_output=True, text=True).stdout
            pages = [ln for ln in info.splitlines() if ln.startswith("Pages:")]
            subprocess.run(["pdftotext", "-layout", pdf_path, out_txt], check=False)
            n_lines = sum(1 for _ in open(out_txt, encoding="utf-8", errors="replace")) if os.path.exists(out_txt) else 0
            log.write(f"  PDF {pdf_rel}: {pages[0] if pages else 'Pages: ?'} -> extracted {n_lines} lines to {out_txt}")

    # 2. Zenodo 14833292 pickles (static opcode audit FIRST!)
    log.write("\n[2] Zenodo 14833292 Pickle Static Opcode Audit & Restricted Unpickle")
    loaded_1483 = {}
    for fname in ["v0.pkl", "noise.pkl"]:
        pkl_path = os.path.join(DL_DIR, "14833292", fname)
        if not os.path.exists(pkl_path):
            log.write(f"  MISSING: {pkl_path}")
            continue
        proto, op_counts, uglobals, unsafe, has_ext = exact_stack_global_audit(pkl_path)
        log.write(f"  FILE {fname} ({os.path.getsize(pkl_path):,} B): proto={proto}, op_counts={op_counts}")
        log.write(f"    unique_globals={uglobals}")
        log.write(f"    unsafe_globals={unsafe}, has_ext={has_ext}")
        if unsafe or has_ext:
            log.write(f"    -> STOPPED at opcode audit (unsafe globals or EXT ops present)")
            continue
        try:
            with open(pkl_path, "rb") as f:
                obj = RestrictedNumpyUnpickler(f).load()
            loaded_1483[fname] = obj
            log.write(f"    -> RestrictedUnpickler OK: type={type(obj).__name__}")
            if isinstance(obj, np.ndarray):
                log.write("    " + describe_array(obj, fname))
            elif isinstance(obj, dict):
                log.write(f"    dict keys ({len(obj)}): {list(obj.keys())[:25]}")
                for k in list(obj.keys())[:10]:
                    v = obj[k]
                    if isinstance(v, np.ndarray):
                        log.write("      " + describe_array(v, f"[{k}]"))
                    else:
                        log.write(f"      [{k}]: {type(v).__name__} = {repr(v)[:120]}")
            elif isinstance(obj, (list, tuple)):
                log.write(f"    seq len={len(obj)}, elem0 type={type(obj[0]).__name__ if obj else None}")
                if obj and isinstance(obj[0], np.ndarray):
                    log.write("      " + describe_array(obj[0], "[0]"))
        except Exception as exc:
            log.write(f"    -> RestrictedUnpickler BLOCKED/ERROR: {exc}")

    # Compute noise CV if both v0 and noise are arrays/compatible
    if "v0.pkl" in loaded_1483 and "noise.pkl" in loaded_1483:
        v0 = loaded_1483["v0.pkl"]
        ns = loaded_1483["noise.pkl"]
        if isinstance(v0, dict) and isinstance(ns, dict):
            log.write(f"  Comparing dict keys v0 vs noise: v0={list(v0.keys())[:10]}, noise={list(ns.keys())[:10]}")
            common = [k for k in v0.keys() if k in ns]
            for k in common[:10]:
                try:
                    a = np.asarray(v0[k])
                    b = np.asarray(ns[k])
                    if np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number):
                        v0_norm = float(np.linalg.norm(a))
                        if b.ndim == a.ndim + 1 and b.shape[1:] == a.shape:
                            n_norms = np.linalg.norm(b.reshape(b.shape[0], -1), axis=1)
                            cv = n_norms / v0_norm if v0_norm > 0 else np.nan
                            log.write(f"    CV[{k}]: ||v0||={v0_norm:.4g}, ||noise|| med={np.median(n_norms):.4g}, CV med={np.median(cv)*100:.4f}%, max={np.max(cv)*100:.4f}%")
                        elif b.shape == a.shape:
                            log.write(f"    diff[{k}]: ||b||/||a||={np.linalg.norm(b)/v0_norm*100:.4f}%")
                except Exception as exc:
                    log.write(f"    CV[{k}] error: {exc}")
        elif isinstance(v0, np.ndarray) and isinstance(ns, np.ndarray):
            v0_flat = v0.ravel()
            v0_norm = float(np.linalg.norm(v0_flat))
            log.write(f"  ||v0||_2 = {v0_norm:.6g}")
            if ns.ndim >= 2:
                # check which axis matches v0.size
                if ns.shape[-1] == v0_flat.size:
                    n2 = ns.reshape(-1, v0_flat.size)
                    n_norms = np.linalg.norm(n2, axis=1)
                    d_norms = np.linalg.norm(n2 - v0_flat[None, :], axis=1)
                    log.write(f"  noise reshaped ({n2.shape}): ||noise|| med={np.median(n_norms):.6g}, mean={np.mean(n_norms):.6g}, std={np.std(n_norms):.6g}")
                    log.write(f"  ||noise||/||v0||: med={np.median(n_norms)/v0_norm*100:.4f}%, p95={np.percentile(n_norms,95)/v0_norm*100:.4f}%")
                    log.write(f"  ||noise - v0||/||v0||: med={np.median(d_norms)/v0_norm*100:.4f}%, p95={np.percentile(d_norms,95)/v0_norm*100:.4f}%")
                    std_over_v0 = np.linalg.norm(np.std(n2, axis=0)) / v0_norm
                    log.write(f"  ||std_across_frames(noise)||/||v0|| = {std_over_v0*100:.4f}%")
                elif ns.shape[0] == v0_flat.size:
                    n2 = ns.reshape(v0_flat.size, -1).T
                    n_norms = np.linalg.norm(n2, axis=1)
                    d_norms = np.linalg.norm(n2 - v0_flat[None, :], axis=1)
                    log.write(f"  noise transposed ({n2.shape}): ||noise|| med={np.median(n_norms):.6g}")
                    log.write(f"  ||noise||/||v0||: med={np.median(n_norms)/v0_norm*100:.4f}%")
                    log.write(f"  ||noise - v0||/||v0||: med={np.median(d_norms)/v0_norm*100:.4f}%")
                    std_over_v0 = np.linalg.norm(np.std(n2, axis=0)) / v0_norm
                    log.write(f"  ||std_across_frames(noise)||/||v0|| = {std_over_v0*100:.4f}%")

    # 3. Zenodo 24120439 AgarCylinderPhantom.zip
    log.write("\n[3] Zenodo 24120439 AgarCylinderPhantom.zip")
    z2412 = os.path.join(DL_DIR, "24120439/AgarCylinderPhantom.zip")
    if os.path.exists(z2412):
        ext_dir = safe_zip_inspect_and_extract(z2412, os.path.join(DL_DIR, "24120439/extracted"), log)
        if ext_dir:
            mats = sorted(glob.glob(os.path.join(ext_dir, "**", "*.mat"), recursive=True))
            log.write(f"  Found {len(mats)} .mat files")
            ref_vecs = {}
            tgt_vecs = {}
            for mpath in mats[:25]:
                rel = os.path.relpath(mpath, ext_dir)
                log.write(f"  -- {rel}")
                mat = inspect_mat_file(mpath, log)
                if mat:
                    for k, v in mat.items():
                        if k.startswith("__") or not isinstance(v, np.ndarray):
                            continue
                        if np.issubdtype(v.dtype, np.number) and v.size in (104, 192, 208, 256, 384, 480, 992, 1024):
                            if "ref" in rel.lower() or "empty" in rel.lower() or "base" in rel.lower() or "homog" in rel.lower():
                                ref_vecs[f"{rel}:{k}"] = v.ravel()
                            else:
                                tgt_vecs[f"{rel}:{k}"] = v.ravel()
            if ref_vecs and tgt_vecs:
                rk, rv = next(iter(ref_vecs.items()))
                rn = float(np.linalg.norm(rv))
                log.write(f"  Signal shift vs ref ({rk}, len={rv.size}, ||ref||={rn:.4g}):")
                for tk, tv in list(tgt_vecs.items())[:10]:
                    if tv.size == rv.size and rn > 0:
                        rel_shift = float(np.linalg.norm(tv - rv)) / rn * 100
                        log.write(f"    {tk}: ||V_tgt - V_ref||/||V_ref|| = {rel_shift:.4f}%")
            # also check any .csv/.json/.txt/.m
            others = sorted(
                p for ext in ("*.csv", "*.json", "*.txt", "*.m", "*.md")
                for p in glob.glob(os.path.join(ext_dir, "**", ext), recursive=True)
            )
            if others:
                log.write(f"  Other text files ({len(others)}): {[os.path.relpath(p, ext_dir) for p in others[:15]]}")

    # 4. Zenodo 10986692 KTC 2023 v3
    log.write("\n[4] Zenodo 10986692 KTC 2023 v3")
    for zname, sub in [("EvaluationData_full.zip", "eval"), ("Codes_Python.zip", "codes_python")]:
        zpath = os.path.join(DL_DIR, "10986692", zname)
        if os.path.exists(zpath):
            ext_dir = safe_zip_inspect_and_extract(zpath, os.path.join(DL_DIR, "10986692/extracted", sub), log)
            if ext_dir and zname == "EvaluationData_full.zip":
                mats = sorted(glob.glob(os.path.join(ext_dir, "**", "*.mat"), recursive=True))
                log.write(f"  Found {len(mats)} .mat files in EvaluationData_full")
                for mpath in mats[:10]:
                    log.write(f"  -- {os.path.relpath(mpath, ext_dir)}")
                    inspect_mat_file(mpath, log)
            elif ext_dir and zname == "Codes_Python.zip":
                pys = sorted(glob.glob(os.path.join(ext_dir, "**", "*.py"), recursive=True))
                mats = sorted(glob.glob(os.path.join(ext_dir, "**", "*.mat"), recursive=True))
                log.write(f"  STATIC READ ONLY — Python files ({len(pys)}): {[os.path.relpath(p, ext_dir) for p in pys[:20]]}")
                log.write(f"  MAT files inside Codes_Python ({len(mats)}): {[os.path.relpath(p, ext_dir) for p in mats[:20]]}")
                for pyp in pys[:12]:
                    with open(pyp, "r", encoding="utf-8", errors="replace") as f:
                        lines = f.readlines()
                    imports = [ln.strip() for ln in lines if ln.strip().startswith(("import ", "from "))][:10]
                    log.write(f"    {os.path.relpath(pyp, ext_dir)} ({len(lines)} lines) imports={imports}")
                for mpath in mats[:5]:
                    log.write(f"  -- {os.path.relpath(mpath, ext_dir)}")
                    inspect_mat_file(mpath, log)

    # 5. Zenodo 1203914 FIPS 2D tank
    log.write("\n[5] Zenodo 1203914 FIPS 2D Circular Saline Tank")
    load_m = os.path.join(DL_DIR, "1203914/LoadData.m")
    if os.path.exists(load_m):
        log.write("  --- LoadData.m (STATIC TEXT ONLY) ---")
        with open(load_m, "r", encoding="utf-8", errors="replace") as f:
            log.write(f.read().strip())
    z1203 = os.path.join(DL_DIR, "1203914/data_mat_files.zip")
    if os.path.exists(z1203):
        ext_dir = safe_zip_inspect_and_extract(z1203, os.path.join(DL_DIR, "1203914/extracted"), log)
        if ext_dir:
            mats = sorted(glob.glob(os.path.join(ext_dir, "**", "*.mat"), recursive=True))
            log.write(f"  Found {len(mats)} .mat files")
            for mpath in mats[:8]:
                log.write(f"  -- {os.path.relpath(mpath, ext_dir)}")
                inspect_mat_file(mpath, log)

    # 6. Zenodo 16838 Rods_arm_1981.xls
    log.write("\n[6] Zenodo 16838 Rods_arm_1981.xls")
    xls_path = os.path.join(DL_DIR, "16838/Rods_arm_1981.xls")
    if os.path.exists(xls_path):
        with open(xls_path, "rb") as f:
            hdr = f.read(16)
        log.write(f"  size={os.path.getsize(xls_path):,} B, magic={hdr.hex()}")
        is_ole2 = hdr.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")
        log.write(f"  OLE2/BIFF .xls header: {is_ole2}")
        try:
            import xlrd  # noqa: F401
            log.write("  xlrd available")
        except ImportError:
            log.write("  SKIPPED_MISSING_XLRD (no package install permitted)")

    # 7. Zenodo 25520786 EBI 50/100/500/1000 kHz
    log.write("\n[7] Zenodo 25520786 Peripheral Artery EBI + ECG/PPG")
    z2552 = os.path.join(DL_DIR, "25520786/Logs_from_peripheral_artery_EBI_PPG_ECG.zip")
    if os.path.exists(z2552):
        ext_dir = safe_zip_inspect_and_extract(z2552, os.path.join(DL_DIR, "25520786/extracted"), log)
        if ext_dir:
            all_files = sorted(p for p in glob.glob(os.path.join(ext_dir, "**", "*"), recursive=True) if os.path.isfile(p))
            log.write(f"  Total extracted files: {len(all_files)}")
            for p in all_files[:25]:
                log.write(f"    {os.path.getsize(p):>10,} B  {os.path.relpath(p, ext_dir)}")
            if len(all_files) > 25:
                log.write(f"    ... ({len(all_files) - 25} more)")
            # Preview first non-empty text file
            txt_files = [p for p in all_files if p.lower().endswith((".txt", ".csv", ".tsv", ".md"))]
            for tp in txt_files[:4]:
                rel = os.path.relpath(tp, ext_dir)
                log.write(f"  -- Preview {rel} (first 12 lines) --")
                with open(tp, "r", encoding="utf-8", errors="replace") as f:
                    for _ in range(12):
                        ln = f.readline()
                        if not ln:
                            break
                        log.write("    " + ln.rstrip("\n")[:200])

    log.write("\n=== INSPECTION COMPLETE ===")
    log.close()
    print(f"\nFull log saved to {LOG_PATH}")


if __name__ == "__main__":
    main()
