#!/usr/bin/env python3
"""Step 2: Safe extraction & HDF5/MAT inspection of KIT4 AgarCylinderPhantom and KIT5 HeadPhantom.

Safety:
- Validates zip members against path traversal ('..'), leading '/', symlinks, and uncompressed size > 1.5 GB.
- NEVER executes any downloaded .py or .m files (static text read only).
- Inspects .mat v7.3 files via h5py (falls back to scipy.io.loadmat for v5/v7).
"""
from __future__ import annotations

import json
import os
import stat
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import scipy.io

REPO_DIR = Path("/content/EIT-Project")
STAGE_DIR = REPO_DIR / "eit_audit" / "stage1c_ext"
DL_24120 = STAGE_DIR / "downloads" / "24120439"
EXTRACT_DIR = DL_24120 / "extracted"
OUT_DIR = STAGE_DIR / "stage1c_c"
MAX_UNCOMPRESSED_BYTES = 1_500_000_000  # 1.5 GB


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> Dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    unsafe: List[str] = []
    total_uncomp = 0
    members_info = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            mode = (info.external_attr >> 16) & 0o170000
            is_symlink = (mode == stat.S_IFLNK)
            p = Path(name)
            if name.startswith("/") or ".." in p.parts or is_symlink:
                unsafe.append(name)
            total_uncomp += info.file_size
            members_info.append({"name": name, "size": info.file_size, "is_symlink": is_symlink})
        if unsafe:
            raise RuntimeError(f"Unsafe zip members in {zip_path.name}: {unsafe}")
        if total_uncomp >= MAX_UNCOMPRESSED_BYTES:
            raise RuntimeError(f"Zip {zip_path.name} uncompressed size {total_uncomp} >= 1.5 GB")
        zf.extractall(dest_dir)
    return {
        "zip": zip_path.name,
        "n_members": len(members_info),
        "total_uncompressed_bytes": total_uncomp,
        "total_uncompressed_mb_si": round(total_uncomp / 1e6, 3),
        "unsafe_members": unsafe,
        "members": [m["name"] for m in members_info],
    }


def _decode_h5_refs(f: h5py.File, dset: h5py.Dataset) -> Any:
    return dset[()]


def inspect_mat_file(path: Path) -> Tuple[str, Dict[str, Any], Dict[str, np.ndarray]]:
    """Inspect .mat (v7.3 HDF5 or v5/v7). Returns (format, schema_info, numeric_arrays)."""
    schema: Dict[str, Any] = {}
    arrays: Dict[str, np.ndarray] = {}
    # Check HDF5 signature first
    is_h5 = False
    try:
        is_h5 = h5py.is_hdf5(str(path))
    except Exception:
        is_h5 = False

    if is_h5:
        with h5py.File(str(path), "r") as f:
            def visitor(name: str, obj: Any):
                if name.startswith("#refs#"):
                    return
                if isinstance(obj, h5py.Dataset):
                    dt = str(obj.dtype)
                    sh = list(obj.shape)
                    entry: Dict[str, Any] = {"shape": sh, "dtype": dt}
                    try:
                        val = obj[()]
                        # MATLAB v7.3 complex compound dtype ('real', 'imag')
                        if isinstance(val, np.ndarray) and val.dtype.names and set(val.dtype.names) >= {"real", "imag"}:
                            arr = val["real"].astype(np.float64) + 1j * val["imag"].astype(np.float64)
                            entry["interpreted_dtype"] = "complex128"
                            entry["nan_count"] = int(np.isnan(arr.real).sum() + np.isnan(arr.imag).sum())
                            entry["inf_count"] = int(np.isinf(arr.real).sum() + np.isinf(arr.imag).sum())
                            arrays[name] = arr
                        elif np.issubdtype(val.dtype, np.number) or np.issubdtype(val.dtype, np.bool_):
                            arr = np.asarray(val)
                            entry["nan_count"] = int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating) else 0
                            entry["inf_count"] = int(np.isinf(arr).sum()) if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating) else 0
                            if arr.size <= 500_000:
                                entry["min"] = float(np.nanmin(arr)) if arr.size else None
                                entry["max"] = float(np.nanmax(arr)) if arr.size else None
                            arrays[name] = arr
                        elif val.dtype == object:
                            entry["note"] = "object/ref dataset"
                    except Exception as e:
                        entry["read_error"] = repr(e)
                    schema[name] = entry
            f.visititems(visitor)
        return "v7.3_HDF5", schema, arrays

    # Fallback: scipy.io.loadmat
    d = scipy.io.loadmat(str(path))
    for k, v in d.items():
        if k.startswith("__"):
            continue
        if isinstance(v, np.ndarray):
            entry = {"shape": list(v.shape), "dtype": str(v.dtype)}
            if np.issubdtype(v.dtype, np.number):
                if np.iscomplexobj(v):
                    entry["nan_count"] = int(np.isnan(v.real).sum() + np.isnan(v.imag).sum())
                    entry["inf_count"] = int(np.isinf(v.real).sum() + np.isinf(v.imag).sum())
                elif np.issubdtype(v.dtype, np.floating):
                    entry["nan_count"] = int(np.isnan(v).sum())
                    entry["inf_count"] = int(np.isinf(v).sum())
                    if v.size:
                        entry["min"] = float(np.nanmin(v))
                        entry["max"] = float(np.nanmax(v))
                else:
                    entry["nan_count"] = 0
                    entry["inf_count"] = 0
                arrays[k] = v
            schema[k] = entry
    return "v5_v7_MAT", schema, arrays


def read_pdf_text_if_possible(pdf_path: Path) -> str:
    if not pdf_path.exists():
        return ""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf_path))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    except Exception as e:
        return f"[PDF_READ_ERROR: {type(e).__name__}: {e}]"


def extract_primary_voltage_vec(arrays: Dict[str, np.ndarray]) -> Tuple[str, np.ndarray]:
    """Identify the primary voltage vector/matrix (like Uel, Umeas, v, etc.)."""
    candidates = []
    for k, a in arrays.items():
        kl = k.lower()
        if any(tok in kl for tok in ["uel", "umeas", "volt", "meas", "data", "v_"]):
            if a.ndim in (1, 2) and min(a.shape) == 1 or a.size in range(100, 50000):
                candidates.append((k, a))
    if not candidates:
        for k, a in arrays.items():
            if np.issubdtype(a.dtype, np.number) and a.ndim in (1, 2) and a.size > 50:
                candidates.append((k, a))
    if not candidates:
        raise ValueError(f"No voltage array found in keys={list(arrays.keys())}")
    # Prefer Uel if present
    for k, a in candidates:
        if k.lower() == "uel":
            return k, np.asarray(a, dtype=np.float64 if not np.iscomplexobj(a) else np.complex128).ravel()
    k, a = sorted(candidates, key=lambda kv: -kv[1].size)[0]
    return k, np.asarray(a, dtype=np.float64 if not np.iscomplexobj(a) else np.complex128).ravel()


def main() -> int:
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"readme_text": "", "docs": {}, "zips": {}, "kit4": {}, "kit5": {}}

    readme = DL_24120 / "README.md"
    if readme.exists():
        report["readme_text"] = readme.read_text(encoding="utf-8", errors="replace")

    for pdf in sorted(DL_24120.glob("*.pdf")):
        txt = read_pdf_text_if_possible(pdf)
        report["docs"][pdf.name] = {"bytes": pdf.stat().st_size, "text_preview": txt[:4000]}
        (OUT_DIR / f"doc_{pdf.stem}.txt").write_text(txt, encoding="utf-8")
        print(f"PDF {pdf.name}: {pdf.stat().st_size:,} B | extracted chars={len(txt)}")

    # Safe extract both zips
    for zname, sub in [("AgarCylinderPhantom.zip", "agar"), ("HeadPhantom.zip", "head")]:
        zpath = DL_24120 / zname
        if zpath.exists():
            info = safe_extract_zip(zpath, EXTRACT_DIR / sub)
            report["zips"][zname] = info
            print(f"Extracted {zname}: {info['n_members']} members, {info['total_uncompressed_mb_si']:.2f} MB SI, unsafe={len(info['unsafe_members'])}")

    # Static text read of ExampleCodes / README / .py / .m inside extracted dirs
    static_snippets: Dict[str, str] = {}
    for ext in ("*.py", "*.m", "*.txt", "*.md"):
        for fp in sorted(EXTRACT_DIR.rglob(ext)):
            rel = str(fp.relative_to(EXTRACT_DIR))
            static_snippets[rel] = fp.read_text(encoding="utf-8", errors="replace")[:3500]
    report["static_code_files"] = list(static_snippets.keys())
    (OUT_DIR / "kit_static_scripts_dump.txt").write_text(
        "\n\n".join(f"===== {k} =====\n{v}" for k, v in static_snippets.items()),
        encoding="utf-8",
    )
    print(f"Static code/doc files dumped: {len(static_snippets)}")

    # Inspect KIT4 AgarCylinderPhantom .mat files (skip macOS AppleDouble ._ files & __MACOSX)
    agar_mats = sorted(
        mp for mp in (EXTRACT_DIR / "agar").rglob("*.mat")
        if not mp.name.startswith("._") and "__MACOSX" not in mp.parts
    )
    kit4_schemas = {}
    kit4_vecs: Dict[str, Tuple[str, np.ndarray]] = {}
    kit4_aux: Dict[str, Dict[str, np.ndarray]] = {}
    print("\n=== KIT4 AgarCylinderPhantom .mat files ===")
    for mp in agar_mats:
        fmt, sch, arrs = inspect_mat_file(mp)
        rel = str(mp.relative_to(EXTRACT_DIR / "agar"))
        kit4_schemas[rel] = {"format": fmt, "keys": sch}
        print(f"  {rel} [{fmt}]: { {k: (v['shape'], v['dtype']) for k, v in sch.items()} }")
        if "AgarCylinderPhantom_" in mp.name and ("NoInc" in mp.name or "2Incs" in mp.name):
            kit4_aux[mp.name] = arrs
            # Prefer real/meas vector check
            vk, vv = extract_primary_voltage_vec(arrs)
            kit4_vecs[mp.name] = (vk, vv)
            print(f"    -> primary vec '{vk}': shape={vv.shape}, dtype={vv.dtype}, norm={np.linalg.norm(vv):.6g}")

    report["kit4"]["schemas"] = kit4_schemas
    # Compute KIT4 shifts if both NoInc and 2Incs present
    noinc_k = [k for k in kit4_vecs if "NoInc" in k]
    inc_k = [k for k in kit4_vecs if "2Incs" in k]
    if noinc_k and inc_k:
        vk0, v0 = kit4_vecs[noinc_k[0]]
        vk1, v1 = kit4_vecs[inc_k[0]]
        if v0.shape == v1.shape:
            rel_shift = float(np.linalg.norm(v1 - v0) / np.linalg.norm(v0))
            report["kit4"]["full_shift"] = {
                "ref_file": noinc_k[0],
                "inc_file": inc_k[0],
                "key_ref": vk0,
                "key_inc": vk1,
                "n_channels": int(v0.size),
                "norm_ref": float(np.linalg.norm(v0)),
                "norm_inc": float(np.linalg.norm(v1)),
                "norm_diff": float(np.linalg.norm(v1 - v0)),
                "rel_l2_shift": rel_shift,
                "rel_l2_shift_pct": rel_shift * 100.0,
            }
            print(f"  KIT4 FULL ({v0.size} ch) ||V_2Incs - V_NoInc|| / ||V_NoInc|| = {rel_shift*100:.4f}%")
        # Check whether Iel / MeasPattern / Uel arrays give us exact adjacent 208-ch slice
        kit4_arrs0 = kit4_aux[noinc_k[0]]
        kit4_arrs1 = kit4_aux[inc_k[0]]
        report["kit4"]["meas_keys_sample"] = {k: list(a.shape) for k, a in kit4_arrs0.items()}

    # Inspect KIT5 HeadPhantom .mat files (skip macOS AppleDouble ._ files & __MACOSX)
    head_mats = sorted(
        mp for mp in (EXTRACT_DIR / "head").rglob("*.mat")
        if not mp.name.startswith("._") and "__MACOSX" not in mp.parts
    )
    kit5_schemas = {}
    kit5_vecs: Dict[str, Tuple[str, np.ndarray]] = {}
    kit5_aux_first: Dict[str, np.ndarray] = {}
    print("\n=== KIT5 HeadPhantom .mat files ===")
    for mp in head_mats:
        fmt, sch, arrs = inspect_mat_file(mp)
        rel = str(mp.relative_to(EXTRACT_DIR / "head"))
        kit5_schemas[rel] = {"format": fmt, "keys": sch}
        print(f"  {rel} [{fmt}]: { {k: (v['shape'], v['dtype']) for k, v in sch.items()} }")
        if mp.name.startswith("3o"):
            if not kit5_aux_first:
                kit5_aux_first = arrs
            vk, vv = extract_primary_voltage_vec(arrs)
            kit5_vecs[mp.name] = (vk, vv)

    report["kit5"]["schemas"] = kit5_schemas
    report["kit5"]["n_mat_files"] = len(head_mats)

    # Save raw extracted voltage vectors to compact npz for inspection/refinement
    np.savez_compressed(
        OUT_DIR / "kit4_kit5_raw_vecs.npz",
        **{f"kit4__{k.replace('.mat','')}": v[1] for k, v in kit4_vecs.items()},
        **{f"kit5__{k.replace('.mat','')}": v[1] for k, v in kit5_vecs.items()},
    )
    # Also save any small metadata arrays (MeasPattern, CurrentPattern, etc.) from first KIT4/KIT5
    meta_save = {}
    if noinc_k:
        for k, a in kit4_aux[noinc_k[0]].items():
            if a.size <= 100_000 and k != kit4_vecs[noinc_k[0]][0]:
                meta_save[f"kit4_meta__{k.replace('/','_')}"] = a
    for k, a in kit5_aux_first.items():
        if a.size <= 100_000 and not any(k == vk for vk, _ in list(kit5_vecs.values())[:1]):
            meta_save[f"kit5_meta__{k.replace('/','_')}"] = a
    if meta_save:
        np.savez_compressed(OUT_DIR / "kit4_kit5_meta.npz", **meta_save)

    # Pairwise KIT5 analysis (grouping duplicate _1/_2 runs by averaging)
    def avg_runs(prefix: str) -> Tuple[np.ndarray | None, List[str]]:
        matched = sorted(k for k in kit5_vecs if k.startswith(prefix))
        if not matched:
            return None, []
        arrs = [kit5_vecs[k][1] for k in matched]
        return np.mean(np.stack(arrs, axis=0), axis=0), matched

    pairs = {}
    positions = ["Middle", "Back", "Front"]
    inc_types = ["SmallInc", "LargeInc"]
    print("\n=== KIT5 PAIRED CONTRAST & SKULL ATTENUATION (FULL CHANNEL SET) ===")
    for pos in positions:
        v_ns_0, f_ns_0 = avg_runs(f"3o{ {'Middle':10,'Back':20,'Front':30}[pos] }_")
        v_sk_0, f_sk_0 = avg_runs(f"3o{ {'Middle':13,'Back':23,'Front':33}[pos] }_")
        if v_ns_0 is None or v_sk_0 is None:
            print(f"  Missing NoInc pair for {pos}: ns={f_ns_0}, sk={f_sk_0}")
            continue
        pos_entry: Dict[str, Any] = {
            "files_NoSkull_NoInc": f_ns_0,
            "files_Skull_NoInc": f_sk_0,
            "n_channels": int(v_ns_0.size),
            "norm_NoInc_NoSkull": float(np.linalg.norm(v_ns_0)),
            "norm_NoInc_Skull": float(np.linalg.norm(v_sk_0)),
            "ratio_NoSkull_over_Skull_L2": float(np.linalg.norm(v_ns_0) / np.linalg.norm(v_sk_0)),
            "ratio_Skull_over_NoSkull_L2": float(np.linalg.norm(v_sk_0) / np.linalg.norm(v_ns_0)),
            "ratio_Skull_over_NoSkull_peak": float(np.max(np.abs(v_sk_0)) / np.max(np.abs(v_ns_0))),
            "inclusions": {},
        }
        print(f"  {pos}: ||NoSkull||={pos_entry['norm_NoInc_NoSkull']:.5g}, ||Skull||={pos_entry['norm_NoInc_Skull']:.5g}, "
              f"NoSkull/Skull={pos_entry['ratio_NoSkull_over_Skull_L2']:.3f}x, "
              f"Skull/NoSkull={pos_entry['ratio_Skull_over_NoSkull_L2']:.3f}x (peak={pos_entry['ratio_Skull_over_NoSkull_peak']:.3f}x)")
        for inc in inc_types:
            off_ns = {"Middle": 10, "Back": 20, "Front": 30}[pos] + (1 if inc == "SmallInc" else 2)
            off_sk = {"Middle": 13, "Back": 23, "Front": 33}[pos] + (1 if inc == "SmallInc" else 2)
            v_ns_i, f_ns_i = avg_runs(f"3o{off_ns}_")
            v_sk_i, f_sk_i = avg_runs(f"3o{off_sk}_")
            if v_ns_i is None or v_sk_i is None:
                continue
            dv_ns = float(np.linalg.norm(v_ns_i - v_ns_0))
            dv_sk = float(np.linalg.norm(v_sk_i - v_sk_0))
            rel_ns = dv_ns / float(np.linalg.norm(v_ns_0))
            rel_sk = dv_sk / float(np.linalg.norm(v_sk_0))
            inc_entry = {
                "files_NoSkull": f_ns_i,
                "files_Skull": f_sk_i,
                "dv_NoSkull_L2": dv_ns,
                "dv_Skull_L2": dv_sk,
                "rel_shift_NoSkull_pct": rel_ns * 100.0,
                "rel_shift_Skull_pct": rel_sk * 100.0,
                "ratio_dV_NoSkull_over_Skull": dv_ns / max(dv_sk, 1e-30),
                "ratio_rel_shift_NoSkull_over_Skull": rel_ns / max(rel_sk, 1e-30),
            }
            pos_entry["inclusions"][inc] = inc_entry
            print(f"    {inc:8s}: NoSkull={rel_ns*100:.4f}% | Skull={rel_sk*100:.4f}% | "
                  f"||dV_NS||/||dV_SK||={inc_entry['ratio_dV_NoSkull_over_Skull']:.3f}x | "
                  f"rel_NS/rel_SK={inc_entry['ratio_rel_shift_NoSkull_over_Skull']:.3f}x")
        pairs[pos] = pos_entry
    report["kit5"]["pairs_full"] = pairs

    # Also check duplicate run repeatability (noise floor in KIT5)
    dup_rep = {}
    for base_id in ["3o10", "3o11", "3o12", "3o13", "3o14", "3o15", "3o33", "3o34", "3o35"]:
        matched = sorted(k for k in kit5_vecs if k.startswith(base_id + "_"))
        if len(matched) == 2:
            a = kit5_vecs[matched[0]][1]
            b = kit5_vecs[matched[1]][1]
            diff = float(np.linalg.norm(a - b) / np.linalg.norm(0.5 * (a + b)))
            dup_rep[base_id] = {"files": matched, "rel_diff_pct": diff * 100.0}
    report["kit5"]["duplicate_repeatability"] = dup_rep
    if dup_rep:
        print("\n=== KIT5 DUPLICATE RUN REPEATABILITY ===")
        for k, v in dup_rep.items():
            print(f"  {k}: {v['rel_diff_pct']:.4f}%")

    (OUT_DIR / "kit4_kit5_inspect.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'kit4_kit5_inspect.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
