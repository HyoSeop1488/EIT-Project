#!/usr/bin/env python3
"""Stage 1C-B: Fetch fresh Zenodo API metadata, download 13 small open-licensed
target files (< 80 MB SI total) with checksum verification, and save a
Colab-reusable manifest_zenodo_selected.json.

Stdlib only. Zero execution of downloaded files.
"""
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

STAGE_DIR = "eit_audit/stage1c_ext"
DL_DIR = os.path.join(STAGE_DIR, "downloads")
MANIFEST_PATH = os.path.join(STAGE_DIR, "manifest_zenodo_selected.json")
USER_AGENT = "EIT-Project-Stage1CB/1.0 (read-only academic audit)"

MAX_SINGLE_BYTES = 100 * 1000 * 1000  # 100 MB SI hard cap per file
MAX_TOTAL_BYTES = 80 * 1000 * 1000    # 80 MB SI hard cap total

# Exact 13 target files to download now
TARGETS_NOW = [
    (24120439, "README.md", "Documentation: KIT4/KIT5 geometry, protocol, moderate contrast"),
    (24120439, "KIT4AgarCylinderTank_DataTracking.pdf", "Documentation: KIT4 agar cylinder phantom tracking"),
    (24120439, "KIT5HeadTank_DataTracking.pdf", "Documentation: KIT5 head phantom tracking"),
    (24120439, "AgarCylinderPhantom.zip", "Moderate-contrast agar cylinder EIT phantom data + ref"),
    (14833292, "Dataset_Description.pdf", "Documentation: Nolte fdEIT/tdEIT tank setup, N_el, Hz"),
    (14833292, "v0.pkl", "Empty/homogeneous reference frame (opcode-audited first)"),
    (14833292, "noise.pkl", "Measurement noise frames (opcode-audited first)"),
    (10986692, "EvaluationData_full.zip", "KTC 2023 v3 cylindrical tank benchmark + water ref"),
    (10986692, "Codes_Python.zip", "KTC 2023 Python FEM/solver reference (static read only)"),
    (1203914, "data_mat_files.zip", "FIPS 2D circular saline tank (38 .mat files)"),
    (1203914, "LoadData.m", "FIPS 2D tank data loading documentation (static read only)"),
    (16838, "Rods_arm_1981.xls", "Historic 1981 16-el human arm + saline mould reference"),
    (25520786, "Logs_from_peripheral_artery_EBI_PPG_ECG.zip", "Human peripheral artery EBI 50/100/500/1000 kHz + ECG/PPG"),
]

# Deferred Colab candidates (metadata recorded in manifest, NOT downloaded now)
DEFERRED_CANDIDATES = [
    (24120439, "HeadPhantom.zip", "Phase 3B Colab: KIT5 head phantom w/ & w/o resistive skull (ICH)"),
    (14833292, "pla_target.pkl", "Phase 3B Colab: Nolte PLA target fdEIT/tdEIT frames"),
    (14833292, "potato_target.pkl", "Phase 3B Colab: Nolte potato target fdEIT/tdEIT frames"),
    (18440110, None, "Phase 3B Colab: 16-el 49.984 kHz MAX30009+ADG706 EIT dataset (single zip > 1 GB)"),
    (3888381, "realistic_tet_mesh_6c.msh", "Phase 3B Colab: WWU DUNEuro 6-compartment realistic head FEM mesh"),
]


def api_get_json(url, timeout=30, retries=2):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            print(f"  API retry {attempt}/{retries} for {url}: {exc}", file=sys.stderr)
            if attempt < retries:
                time.sleep(2.0)
    raise last_err


def verify_checksum(path, expected_checksum_str):
    if not expected_checksum_str or ":" not in expected_checksum_str:
        algo, exp_val = "md5", ""
    else:
        algo, exp_val = expected_checksum_str.split(":", 1)
    h = hashlib.new(algo)
    sha256 = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(256 * 1024)
            if not chunk:
                break
            h.update(chunk)
            sha256.update(chunk)
            size += len(chunk)
    actual_val = h.hexdigest()
    ok = (not exp_val) or (actual_val.lower() == exp_val.lower())
    return size, algo, actual_val, sha256.hexdigest(), ok


def find_file_meta(rec, filename):
    files = rec.get("files", [])
    if filename is None:
        # Expect single file archive (e.g., 18440110)
        if len(files) == 1:
            return files[0]
        raise RuntimeError(f"Record {rec.get('id')} has {len(files)} files; filename must be specified")
    matches = [fi for fi in files if fi.get("key") == filename]
    if len(matches) != 1:
        raise RuntimeError(f"File '{filename}' not uniquely found in record {rec.get('id')} (found {len(matches)})")
    return matches[0]


def download_file(url, dest, expected_size, expected_checksum, retries=2):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    # Check cached file first
    if os.path.exists(dest):
        size, algo, actual_val, sha256, ok = verify_checksum(dest, expected_checksum)
        if size == expected_size and ok:
            return {
                "status": "OK",
                "cached": True,
                "actual_bytes": size,
                "checksum_algo": algo,
                "actual_checksum": f"{algo}:{actual_val}",
                "sha256": sha256,
                "size_match": True,
                "checksum_match": True,
            }
        else:
            print(f"  Cached file mismatch for {dest} (size={size} vs {expected_size}, checksum_ok={ok}); re-downloading.")

    last_err = None
    for attempt in range(1, retries + 1):
        tmp_dest = dest + ".part"
        t0 = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            algo, exp_val = expected_checksum.split(":", 1) if ":" in expected_checksum else ("md5", "")
            h = hashlib.new(algo)
            sha256 = hashlib.sha256()
            written = 0
            with urllib.request.urlopen(req, timeout=120) as resp:
                http_status = resp.status
                with open(tmp_dest, "wb") as out:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > MAX_SINGLE_BYTES:
                            raise RuntimeError(f"Aborted: exceeded {MAX_SINGLE_BYTES} B cap")
                        h.update(chunk)
                        sha256.update(chunk)
                        out.write(chunk)
            os.replace(tmp_dest, dest)
            elapsed = time.time() - t0
            actual_val = h.hexdigest()
            checksum_ok = (not exp_val) or (actual_val.lower() == exp_val.lower())
            size_ok = (written == expected_size)
            status = "OK" if (checksum_ok and size_ok) else "MISMATCH"
            return {
                "status": status,
                "cached": False,
                "http_status": http_status,
                "actual_bytes": written,
                "checksum_algo": algo,
                "actual_checksum": f"{algo}:{actual_val}",
                "sha256": sha256.hexdigest(),
                "size_match": size_ok,
                "checksum_match": checksum_ok,
                "elapsed_s": round(elapsed, 2),
                "attempt": attempt,
            }
        except Exception as exc:
            last_err = exc
            if os.path.exists(tmp_dest):
                os.remove(tmp_dest)
            print(f"  Download retry {attempt}/{retries} for {dest}: {exc}", file=sys.stderr)
            if attempt < retries:
                time.sleep(2.5)
    return {
        "status": "ERROR",
        "error": str(last_err),
    }


def main():
    record_ids = sorted({rid for rid, _, _ in TARGETS_NOW} | {rid for rid, _, _ in DEFERRED_CANDIDATES})
    records = {}
    print(f"Fetching fresh Zenodo metadata for {len(record_ids)} records: {record_ids}")
    for i, rid in enumerate(record_ids):
        url = f"https://zenodo.org/api/records/{rid}"
        records[rid] = api_get_json(url)
        md = records[rid].get("metadata", {})
        lic = (md.get("license") or {}).get("id", "UNKNOWN")
        acc = md.get("access_right", "UNKNOWN")
        print(f"  [{i+1}/{len(record_ids)}] Zenodo {rid}: access={acc}, license={lic}, files={len(records[rid].get('files', []))}")
        if i + 1 < len(record_ids):
            time.sleep(0.8)

    # Validate total download size BEFORE downloading anything
    total_expected = 0
    download_plan = []
    for rid, filename, role in TARGETS_NOW:
        rec = records[rid]
        md = rec.get("metadata", {})
        lic = (md.get("license") or {}).get("id", "UNKNOWN")
        acc = md.get("access_right", "UNKNOWN")
        if acc != "open":
            raise RuntimeError(f"Record {rid} access_right={acc} is not open")
        fi = find_file_meta(rec, filename)
        b = int(fi["size"])
        if b > MAX_SINGLE_BYTES:
            raise RuntimeError(f"{rid}/{filename} exceeds single file cap ({b} B)")
        total_expected += b
        download_plan.append((rid, rec, fi, role))

    if total_expected > MAX_TOTAL_BYTES:
        raise RuntimeError(f"Total expected {total_expected:,} B exceeds {MAX_TOTAL_BYTES:,} B cap!")

    print(f"\nValidated plan: {len(download_plan)} files, total expected {total_expected:,} B ({total_expected/1e6:.2f} MB SI)")

    downloaded_entries = []
    for idx, (rid, rec, fi, role) in enumerate(download_plan, 1):
        md = rec.get("metadata", {})
        filename = fi["key"]
        dl_url = fi["links"]["self"]
        exp_bytes = int(fi["size"])
        exp_checksum = fi.get("checksum", "")
        dest = os.path.join(DL_DIR, str(rid), filename)

        print(f"[{idx}/{len(download_plan)}] {rid}/{filename} ({exp_bytes:,} B)")
        res = download_file(dl_url, dest, exp_bytes, exp_checksum, retries=2)
        print(f"    -> {res['status']} cached={res.get('cached')} size_ok={res.get('size_match')} checksum_ok={res.get('checksum_match')}")

        downloaded_entries.append({
            "record_id": rid,
            "doi": rec.get("doi"),
            "title": md.get("title"),
            "license": (md.get("license") or {}).get("id", "UNKNOWN"),
            "filename": filename,
            "download_url": dl_url,
            "bytes": exp_bytes,
            "checksum": exp_checksum,
            "downloaded_now": True,
            "intended_role": role,
            "verification": res,
        })
        if not res.get("cached") and idx < len(download_plan):
            time.sleep(1.0)

    deferred_entries = []
    for rid, filename, role in DEFERRED_CANDIDATES:
        rec = records[rid]
        md = rec.get("metadata", {})
        fi = find_file_meta(rec, filename)
        deferred_entries.append({
            "record_id": rid,
            "doi": rec.get("doi"),
            "title": md.get("title"),
            "license": (md.get("license") or {}).get("id", "UNKNOWN"),
            "filename": fi["key"],
            "download_url": fi["links"]["self"],
            "bytes": int(fi["size"]),
            "checksum": fi.get("checksum", ""),
            "downloaded_now": False,
            "intended_role": role,
        })

    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "stage": "1C-B",
        "total_downloaded_now_bytes_si": sum(
            e["verification"].get("actual_bytes", 0) for e in downloaded_entries
        ),
        "total_downloaded_now_count": len(downloaded_entries),
        "verified_ok_count": sum(1 for e in downloaded_entries if e["verification"]["status"] == "OK"),
        "downloaded_now": downloaded_entries,
        "deferred_colab_candidates": deferred_entries,
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved manifest: {MANIFEST_PATH}")
    print(f"Verified OK: {manifest['verified_ok_count']}/{manifest['total_downloaded_now_count']} | Total bytes: {manifest['total_downloaded_now_bytes_si']:,} B ({manifest['total_downloaded_now_bytes_si']/1e6:.2f} MB SI)")
    if manifest["verified_ok_count"] != manifest["total_downloaded_now_count"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
