#!/usr/bin/env python3
"""Read-only Kaggle CLI metadata gap check for Stage 4B AFE Reference Audit.

Uses `kaggle search -t dataset --page-size 50 --format json` to avoid the
`datasets list` CAPPED_AT_20 truncation trap. Metadata-only (zero downloads).
Never reads or logs credentials.
"""
from __future__ import annotations

import csv
import json
import pathlib
import subprocess

ROOT = pathlib.Path(".")
OUT_DIR = ROOT / "eit_audit" / "stage4b_afe_audit"
RESULTS_DIR = OUT_DIR / "results"
LOGS_DIR = OUT_DIR / "logs"

QUERIES = [
    ("k1_ad5940", "AD5940"),
    ("k2_max30009", "MAX30009"),
    ("k3_fdeit", "fdEIT"),
    ("k4_mf_eit", "multi-frequency EIT"),
    ("k5_howland_bioz", "Howland bioimpedance"),
    ("k6_eit", "electrical impedance tomography"),
]


def load_known_slugs() -> set[str]:
    known: set[str] = set()
    for rel in [
        "eit_audit/stage1a_broad/all_dataset_slugs.json",
        "eit_audit/stage1a_broad/prev_slugs.json",
    ]:
        p = ROOT / rel
        if p.exists():
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                known.update(k.strip().lower() for k in obj.keys())
            elif isinstance(obj, list):
                known.update(str(k).strip().lower() for k in obj)
    return known


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    known = load_known_slugs()
    log_lines = [f"Known Stage 1A/1A-Broad Kaggle slugs loaded: {len(known)}"]
    seen: dict[str, dict] = {}
    qstats = {}

    for qname, qstr in QUERIES:
        cmd = [
            "kaggle", "search", "-t", "dataset",
            "--page-size", "50", "--format", "json", qstr,
        ]
        log_lines.append(f"\n--- QUERY {qname}: {qstr} ---")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
            if proc.returncode != 0:
                msg = (proc.stderr or proc.stdout).strip()[:400]
                log_lines.append(f"  RC={proc.returncode} ERR={msg}")
                qstats[qname] = {"query": qstr, "rc": proc.returncode, "error": msg}
                continue
            raw = proc.stdout.strip()
            items = json.loads(raw) if raw else []
            if isinstance(items, dict):
                # handle wrapped responses if any
                items = items.get("results") or items.get("datasets") or items.get("items") or []
            new_cnt = 0
            for it in items:
                slug = str(it.get("ref") or it.get("slug") or it.get("id") or "").strip()
                if not slug:
                    continue
                slug_l = slug.lower()
                in_prev = "YES" if slug_l in known else "NO_NEW"
                if in_prev == "NO_NEW":
                    new_cnt += 1
                title = str(it.get("title") or it.get("name") or "")
                pub_date = str(it.get("lastUpdated") or it.get("created") or it.get("updateTime") or "")
                lic = str(it.get("licenseName") or it.get("license") or "UNKNOWN")
                sz = str(it.get("totalBytes") or it.get("size") or "")
                if slug_l not in seen:
                    seen[slug_l] = {
                        "platform": "Kaggle",
                        "id": slug,
                        "doi": "",
                        "title": title,
                        "pub_date": pub_date,
                        "resource_type": "dataset",
                        "license": lic,
                        "access_right": "kaggle",
                        "n_files": "",
                        "total_bytes": sz,
                        "total_mb_si": "",
                        "file_names": "",
                        "in_stage1a_or_1c": in_prev,
                        "source_query": qname,
                        "keywords": "",
                        "description_snippet": str(it.get("subtitle") or "")[:300],
                    }
                else:
                    if qname not in seen[slug_l]["source_query"]:
                        seen[slug_l]["source_query"] += f";{qname}"
                log_lines.append(f"  [{in_prev}] {slug}: {title[:100]}")
            qstats[qname] = {"query": qstr, "returned": len(items), "new_vs_stage1a": new_cnt}
            log_lines.append(f"  => returned={len(items)}, new_vs_stage1a={new_cnt}")
        except Exception as e:
            log_lines.append(f"  EXC: {e!r}")
            qstats[qname] = {"query": qstr, "error": repr(e)}

    out_json = RESULTS_DIR / "kaggle_targeted_records.json"
    out_json.write_text(json.dumps({
        "query_stats": qstats,
        "unique_records_count": len(seen),
        "new_vs_stage1a_count": sum(1 for r in seen.values() if r["in_stage1a_or_1c"] == "NO_NEW"),
        "records": list(seen.values()),
    }, indent=2), encoding="utf-8")
    (LOGS_DIR / "kaggle_sweep.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"DONE: {len(seen)} unique Kaggle records ({sum(1 for r in seen.values() if r['in_stage1a_or_1c']=='NO_NEW')} new vs Stage 1A/1A-Broad).")
    for k, v in qstats.items():
        print(f"  {k}: returned={v.get('returned', 'ERR')}, new={v.get('new_vs_stage1a', v.get('error', '?'))}")


if __name__ == "__main__":
    main()
