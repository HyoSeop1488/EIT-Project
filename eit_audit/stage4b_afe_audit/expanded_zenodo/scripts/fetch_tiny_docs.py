#!/usr/bin/env python3
"""Safely stream-download selected single files (<5 MB each, <20 MB total) into gitignored lit_cache/."""
from __future__ import annotations

import hashlib
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

CACHE_DIR = Path("eit_audit/stage4b_afe_audit/lit_cache/ext_4b")
MAX_FILE_BYTES = 5 * 1000 * 1000  # 5 MB SI hard guard
MAX_TOTAL_BYTES = 20 * 1000 * 1000  # 20 MB SI hard guard
USER_AGENT = "EIT-Project-Stage4B-Ext-Audit/1.0"

TARGETS = [
    ("14225438", "oki-aryawan/EIT-esp32-testing.zip", "EIT-esp32-testing.zip"),
    ("21359298", "EIT-DAQ-MATLAB-UI.zip", "EIT-DAQ-MATLAB-UI.zip"),
    ("18407993", "data_repository.rar", "data_repository.rar"),
    ("19934632", "Tissues_measurements.rar", "Tissues_measurements.rar"),
    ("19934632", "Tissues_measurements_EIE.rar", "Tissues_measurements_EIE.rar"),
    ("22213233", "146 - Hybrid Regularization for Faulty-Electrode Electrical Impedance Tomography in Hemorrhagic Stroke.pdf", "hybrid_reg_stroke.pdf"),
    ("22838716", "552 - Analog Demodulation for Electrical Impedance Tomography Using Rectification and Zero-Crossing Detection.pdf", "analog_demod_eit.pdf"),
    ("4013349", "Development of switching and measurement circuits for problems of electric impedance tomography.pdf", "switching_circuits_eit.pdf"),
    ("17530513", "NeuroImage2025.pdf", "zilberti_neuroimage2025.pdf"),
    ("14278696", "24 Battistel_poster_multifrequency.pdf", "battistel_mf_poster2024.pdf"),
    ("24091408", "alberto-battistel/joint_temporal_and_frequency_correlation_EIT_IWIS2026-v1.0.0.zip", "battistel_iwis2026.zip"),
    ("21376087", "README_v2.md", "delalande_README_v2.md"),
    ("23396773", "rohera-2026-human-tissue-cell-electrical-properties-v1.12.pdf", "rohera2026_v1.12.pdf"),
]


def get_expected_meta(rid: str, key: str) -> tuple[int, str]:
    import glob
    for p in glob.glob("eit_audit/stage4b_afe_audit/expanded_zenodo/raw_json/*.json"):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if p.endswith(f"E_target_{rid}.json"):
            for fm in d.get("summary", {}).get("files_meta", []):
                if fm["key"] == key:
                    return int(fm["size"]), fm.get("checksum", "")
        elif "hits" in d:
            for h in d["hits"]:
                if h["id"] == rid:
                    for fm in h.get("files_meta", []):
                        if fm["key"] == key:
                            return int(fm["size"]), fm.get("checksum", "")
    return -1, ""


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    results = []
    for rid, remote_key, local_name in TARGETS:
        exp_sz, exp_ck = get_expected_meta(rid, remote_key)
        if exp_sz > MAX_FILE_BYTES:
            print(f"SKIP {rid}/{remote_key}: size {exp_sz} > 5MB guard")
            continue
        if exp_sz > 0 and total + exp_sz > MAX_TOTAL_BYTES:
            print(f"SKIP {rid}/{remote_key}: would exceed 20MB total guard")
            continue
        url = f"https://zenodo.org/records/{rid}/files/{urllib.parse.quote(remote_key)}?download=1"
        dest_dir = CACHE_DIR / rid
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / local_name
        if dest.exists() and exp_sz > 0 and dest.stat().st_size == exp_sz:
            total += exp_sz
            print(f"CACHED {rid}/{local_name} ({exp_sz} B)")
            continue
        print(f"GET {rid}/{local_name} (exp {exp_sz} B)...")
        ok = False
        for attempt in range(1, 4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                h = hashlib.md5()
                n = 0
                with urllib.request.urlopen(req, timeout=45) as resp, open(dest, "wb") as out:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        n += len(chunk)
                        if n > MAX_FILE_BYTES:
                            raise RuntimeError(f"Aborted: exceeded 5MB guard ({n} B)")
                        out.write(chunk)
                        h.update(chunk)
                md5_got = f"md5:{h.hexdigest()}"
                ck_ok = (not exp_ck) or (md5_got == exp_ck)
                total += n
                results.append({"rid": rid, "file": local_name, "bytes": n, "md5_ok": ck_ok, "md5": md5_got})
                print(f"  OK {n} B md5_ok={ck_ok}")
                ok = True
                break
            except Exception as e:
                print(f"  WARN attempt {attempt}: {e}")
                if dest.exists():
                    dest.unlink()
        if not ok:
            results.append({"rid": rid, "file": local_name, "bytes": 0, "md5_ok": False, "error": "failed"})
    print(f"TOTAL NEW CACHE BYTES: {total} ({total/1e6:.3f} MB SI)")
    with open("eit_audit/stage4b_afe_audit/expanded_zenodo/logs/fetch_tiny_docs.json", "w") as f:
        json.dump({"total_bytes": total, "files": results}, f, indent=2)


if __name__ == "__main__":
    main()
