#!/usr/bin/env python3
"""Step 1: Fetch & MD5-verify selected Zenodo datasets (24120439, 14833292) for Stage 1C-C.

Stdlib only. Cross-checks manifest_zenodo_selected.json against live Zenodo API,
streams chunks to disk to keep RAM tiny, skips verified cached files, and checks MD5 + bytes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_DIR = Path("/content/EIT-Project")
STAGE_DIR = REPO_DIR / "eit_audit" / "stage1c_ext"
DL_DIR = STAGE_DIR / "downloads"
OUT_DIR = STAGE_DIR / "stage1c_c"
MANIFEST_PATH = STAGE_DIR / "manifest_zenodo_selected.json"

TARGETS = {
    24120439: {"README.md", "AgarCylinderPhantom.zip", "HeadPhantom.zip", "GettingStarted.pdf"},
    14833292: {"v0.pkl", "noise.pkl", "pla_target.pkl", "potato_target.pkl"},
}
SKIP_RECORDS = {3888381, 18440110}
USER_AGENT = "EIT-Project-Stage1C-C/1.0 (scientific dataset verification)"
CHUNK_SIZE = 1024 * 1024  # 1 MiB


def fetch_json(url: str, timeout: int = 30, retries: int = 2) -> dict:
    last_err = None
    for attempt in range(1, retries + 2):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            print(f"  [retry {attempt}] metadata fetch failed for {url}: {e}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed metadata fetch {url}: {last_err}")


def md5_and_size(path: Path) -> tuple[str, int]:
    h = hashlib.md5()
    n = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(CHUNK_SIZE)
            if not buf:
                break
            h.update(buf)
            n += len(buf)
    return f"md5:{h.hexdigest()}", n


def download_stream(url: str, dest: Path, expected_bytes: int, expected_md5: str,
                    timeout: int = 60, retries: int = 2) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        actual_md5, actual_bytes = md5_and_size(dest)
        if actual_bytes == expected_bytes and actual_md5 == expected_md5:
            return {
                "status": "OK",
                "cached": True,
                "actual_bytes": actual_bytes,
                "actual_checksum": actual_md5,
                "size_match": True,
                "checksum_match": True,
                "elapsed_s": 0.0,
            }
        print(f"  Existing {dest.name} mismatch ({actual_bytes} B, {actual_md5}); re-downloading.", flush=True)

    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(1, retries + 2):
        t0 = time.time()
        h = hashlib.md5()
        got = 0
        last_report = t0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
                http_status = getattr(resp, "status", 200)
                while True:
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    out.write(chunk)
                    h.update(chunk)
                    got += len(chunk)
                    now = time.time()
                    if expected_bytes > 20_000_000 and (now - last_report >= 10.0):
                        pct = 100.0 * got / max(expected_bytes, 1)
                        mb_s = (got / 1e6) / max(now - t0, 1e-6)
                        print(f"    {dest.name}: {got/1e6:.1f}/{expected_bytes/1e6:.1f} MB ({pct:.1f}%) @ {mb_s:.2f} MB/s", flush=True)
                        last_report = now
            actual_md5 = f"md5:{h.hexdigest()}"
            size_match = (got == expected_bytes)
            md5_match = (actual_md5 == expected_md5)
            elapsed = round(time.time() - t0, 2)
            if size_match and md5_match:
                os.replace(tmp, dest)
                return {
                    "status": "OK",
                    "cached": False,
                    "http_status": http_status,
                    "actual_bytes": got,
                    "actual_checksum": actual_md5,
                    "size_match": True,
                    "checksum_match": True,
                    "elapsed_s": elapsed,
                    "attempt": attempt,
                }
            else:
                print(f"  [attempt {attempt}] MISMATCH {dest.name}: got {got} B (exp {expected_bytes}), {actual_md5} (exp {expected_md5})", flush=True)
                last_err = RuntimeError("Checksum/size mismatch")
        except Exception as e:
            last_err = e
            print(f"  [attempt {attempt}] error downloading {dest.name}: {e}", flush=True)
            time.sleep(3 * attempt)
        finally:
            if tmp.exists() and not (dest.exists() and last_err is None):
                try:
                    tmp.unlink()
                except OSError:
                    pass

    return {
        "status": "MISMATCH",
        "cached": False,
        "error": str(last_err),
        "size_match": False,
        "checksum_match": False,
    }


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_index: dict[tuple[int, str], dict] = {}
    for bucket in ("downloaded_now", "deferred_colab_candidates"):
        for entry in manifest.get(bucket, []):
            manifest_index[(int(entry["record_id"]), entry["filename"])] = entry

    results = []
    total_bytes = 0

    for rec_id in (24120439, 14833292):
        api_url = f"https://zenodo.org/api/records/{rec_id}"
        print(f"\n=== Checking Zenodo API record {rec_id} ===", flush=True)
        rec = fetch_json(api_url)
        license_id = rec.get("metadata", {}).get("license", {}).get("id", "UNKNOWN")
        files = rec.get("files", [])
        print(f"Title: {rec.get('metadata', {}).get('title', 'UNKNOWN')}", flush=True)
        print(f"License: {license_id} | Live API files: {len(files)}", flush=True)

        for fobj in files:
            fname = fobj["key"]
            fsize = int(fobj["size"])
            fchk = fobj.get("checksum", "")
            furl = fobj["links"]["self"]
            # Download explicit targets + any small (<5 MB) doc PDFs in 24120439
            is_explicit = fname in TARGETS[rec_id]
            is_small_pdf_24120439 = (rec_id == 24120439 and fname.lower().endswith(".pdf") and fsize < 5_000_000)
            if not (is_explicit or is_small_pdf_24120439):
                print(f"  [skip] {fname} ({fsize/1e6:.2f} MB)", flush=True)
                continue

            m_entry = manifest_index.get((rec_id, fname))
            manifest_match = "NOT_IN_MANIFEST"
            if m_entry is not None:
                same_sz = int(m_entry["bytes"]) == fsize
                same_md5 = m_entry["checksum"] == fchk
                manifest_match = "MATCH" if (same_sz and same_md5) else f"DIFF(sz={same_sz},md5={same_md5})"

            dest = DL_DIR / str(rec_id) / fname
            print(f"  [fetch] {rec_id}/{fname} ({fsize/1e6:.3f} MB, manifest={manifest_match})", flush=True)
            ver = download_stream(furl, dest, fsize, fchk)
            print(f"    -> {ver['status']} | cached={ver['cached']} | elapsed={ver.get('elapsed_s', 0)}s | {ver.get('actual_checksum', '')}", flush=True)
            if ver["status"] == "OK":
                total_bytes += ver["actual_bytes"]

            results.append({
                "record_id": rec_id,
                "filename": fname,
                "license": license_id,
                "url": furl,
                "expected_bytes": fsize,
                "expected_checksum": fchk,
                "manifest_match": manifest_match,
                "local_path": str(dest),
                "verification": ver,
            })

    du = shutil.disk_usage("/content")
    summary = {
        "total_files": len(results),
        "ok_files": sum(1 for r in results if r["verification"]["status"] == "OK"),
        "total_bytes_si": total_bytes,
        "total_mb_si": round(total_bytes / 1e6, 3),
        "disk_free_gb": round(du.free / 1e9, 2),
        "files": results,
    }
    out_json = OUT_DIR / "fetch_stage1c_c_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== FETCH SUMMARY ===")
    print(f"OK: {summary['ok_files']}/{summary['total_files']} | Total: {summary['total_mb_si']:.3f} MB SI ({total_bytes:,} B) | /content free: {summary['disk_free_gb']} GB")
    return 0 if summary["ok_files"] == summary["total_files"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
