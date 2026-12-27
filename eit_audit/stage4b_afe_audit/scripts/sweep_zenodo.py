#!/usr/bin/env python3
"""Read-only Zenodo REST API metadata sweep for Stage 4B AFE Reference Audit.

Fallback for missing `zenodo` CLI. Strictly read-only:
- Enforces public Zenodo API size <= 20 (server cap <= 25).
- Never downloads files > 5 MiB (skips 1.42 GB zips, HeadPhantom.zip, etc.).
- Compares discovered IDs against Stage 1C-A triaged_all.csv.
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(".")
OUT_DIR = ROOT / "eit_audit" / "stage4b_afe_audit"
RESULTS_DIR = OUT_DIR / "results"
LOGS_DIR = OUT_DIR / "logs"
CACHE_DIR = OUT_DIR / "lit_cache"

TARGET_IDS = ["5898565", "5040246", "18440110", "24120439", "14833292"]
QUERIES = [
    ("q1_ad5940_eit", '"AD5940" EIT'),
    ("q2_max30009_eit", '"MAX30009" EIT'),
    ("q3_adg_mux_eit", '"ADG1606" EIT OR "ADG706" EIT'),
    ("q4_howland_eit", '"Howland" "electrical impedance tomography"'),
    ("q5_mf_eit_hw", '"multi-frequency EIT" hardware OR AFE'),
    ("q6_cranial_phantom", '"cranial EIT" phantom "head"'),
]

MAX_SMALL_DOC_BYTES = 5 * 1024 * 1024  # 5 MiB hard cap for tiny docs/BOMs
SMALL_DOC_EXTS = {".md", ".txt", ".pdf", ".csv", ".bom", ".json", ".rtf"}
API_BASE = "https://zenodo.org/api/records"
UA = "EIT-Project-Stage4B-ReadOnlyAudit/1.0"


def strip_html(text: str | None) -> str:
    if not text:
        return ""
    s = re.sub(r"<[^>]+>", " ", text)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def http_get_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_small_file(url: str, dest: pathlib.Path, max_bytes: int = MAX_SMALL_DOC_BYTES) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return f"CACHED ({dest.stat().st_size} B)"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        return f"SKIPPED_TOO_LARGE (> {max_bytes} B)"
    dest.write_bytes(data)
    return f"DOWNLOADED ({len(data)} B)"


def load_known_zenodo_ids() -> set[str]:
    p = ROOT / "eit_audit" / "stage1c_ext" / "triaged_all.csv"
    known: set[str] = set()
    if p.exists():
        with p.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("platform") == "Zenodo":
                    known.add(str(row["id"]).strip())
    return known


def summarize_record(rec: dict, known_ids: set[str], source_query: str) -> dict:
    rid = str(rec.get("id", ""))
    meta = rec.get("metadata", {}) or {}
    lic = meta.get("license", {})
    lic_id = lic.get("id", "UNKNOWN") if isinstance(lic, dict) else str(lic)
    files = rec.get("files", []) or []
    total_bytes = sum(int(f.get("size", 0) or 0) for f in files)
    fnames = [str(f.get("key", "")) for f in files]
    desc = strip_html(meta.get("description", ""))
    desc_short = desc[:400] + ("..." if len(desc) > 400 else "")
    title = str(meta.get("title", rec.get("title", "")))
    kws = ", ".join(meta.get("keywords", []) or []) if isinstance(meta.get("keywords"), list) else ""
    rel_type = ""
    rt = meta.get("resource_type")
    if isinstance(rt, dict):
        rel_type = str(rt.get("type", ""))
    return {
        "platform": "Zenodo",
        "id": rid,
        "doi": str(rec.get("doi", meta.get("doi", ""))),
        "title": title,
        "pub_date": str(meta.get("publication_date", "")),
        "resource_type": rel_type,
        "license": lic_id,
        "access_right": str(meta.get("access_right", "")),
        "n_files": len(files),
        "total_bytes": total_bytes,
        "total_mb_si": round(total_bytes / 1e6, 3),
        "file_names": "; ".join(fnames[:10]) + (f"; ... (+{len(fnames)-10})" if len(fnames) > 10 else ""),
        "in_stage1c_ext": "YES" if rid in known_ids else "NO_NEW",
        "source_query": source_query,
        "keywords": kws[:200],
        "description_snippet": desc_short,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    known_ids = load_known_zenodo_ids()
    log_lines: list[str] = [
        f"Known Stage 1C-A Zenodo IDs loaded: {len(known_ids)}",
        f"API_BASE: {API_BASE}",
    ]

    target_full: dict[str, dict] = {}
    csv_rows: list[dict] = []
    seen_in_queries: dict[str, dict] = {}

    # 1. Inspect explicit target records
    for rid in TARGET_IDS:
        url = f"{API_BASE}/{rid}"
        log_lines.append(f"\n--- TARGET RECORD {rid} ({url}) ---")
        try:
            rec = http_get_json(url)
            files = rec.get("files", []) or []
            meta = rec.get("metadata", {}) or {}
            desc_clean = strip_html(meta.get("description", ""))
            lic = meta.get("license", {})
            lic_id = lic.get("id", "UNKNOWN") if isinstance(lic, dict) else str(lic)
            log_lines.append(f"title: {meta.get('title')}")
            log_lines.append(f"doi: {rec.get('doi')} | pub_date: {meta.get('publication_date')} | license: {lic_id} | access: {meta.get('access_right')}")
            log_lines.append(f"resource_type: {meta.get('resource_type')}")
            log_lines.append(f"n_files: {len(files)} | total_bytes: {sum(int(f.get('size',0)) for f in files)}")
            log_lines.append(f"description: {desc_clean[:2000]}")
            downloaded = []
            for f in files:
                key = str(f.get("key", ""))
                sz = int(f.get("size", 0) or 0)
                furl = (f.get("links") or {}).get("self", "")
                log_lines.append(f"  FILE: {key} ({sz} B = {sz/1e6:.3f} MB SI)")
                ext = pathlib.Path(key).suffix.lower()
                # Skip 24120439 and 14833292 docs already downloaded in stage1c_ext/downloads if present
                if rid in {"5898565", "5040246"} and ext in SMALL_DOC_EXTS and 0 < sz <= MAX_SMALL_DOC_BYTES and furl:
                    safe_name = f"zenodo_{rid}_{re.sub(r'[^A-Za-z0-9._-]', '_', key)}"
                    dest = CACHE_DIR / safe_name
                    status = download_small_file(furl, dest)
                    log_lines.append(f"    -> {status} ({safe_name})")
                    downloaded.append({"key": key, "bytes": sz, "status": status, "cached_as": safe_name})
                elif rid in {"5898565", "5040246"} and key.lower().endswith(".zip") and 0 < sz <= MAX_SMALL_DOC_BYTES and furl:
                    safe_name = f"zenodo_{rid}_{re.sub(r'[^A-Za-z0-9._-]', '_', key)}"
                    dest = CACHE_DIR / safe_name
                    status = download_small_file(furl, dest)
                    log_lines.append(f"    -> {status} ({safe_name})")
                    downloaded.append({"key": key, "bytes": sz, "status": status, "cached_as": safe_name})
                elif sz > MAX_SMALL_DOC_BYTES:
                    log_lines.append(f"    -> SKIPPED (> 5 MiB guard)")
            target_full[rid] = {
                "summary": summarize_record(rec, known_ids, "explicit_target"),
                "description_full": desc_clean,
                "creators": [c.get("name") for c in (meta.get("creators") or []) if isinstance(c, dict)],
                "files": [
                    {"key": f.get("key"), "size": f.get("size"), "checksum": f.get("checksum")}
                    for f in files
                ],
                "downloaded_small_docs": downloaded,
            }
            seen_in_queries[rid] = target_full[rid]["summary"]
        except Exception as e:
            log_lines.append(f"ERROR fetching {rid}: {e!r}")
        time.sleep(0.5)

    # 2. Targeted search queries (size=20 <= 25 server limit)
    query_stats = {}
    for qname, qstr in QUERIES:
        params = urllib.parse.urlencode({"q": qstr, "size": 20, "sort": "bestmatch"})
        url = f"{API_BASE}?{params}"
        log_lines.append(f"\n--- QUERY {qname}: {qstr} ---")
        try:
            data = http_get_json(url)
            hits_obj = data.get("hits", {}) or {}
            total = hits_obj.get("total", 0)
            hits = hits_obj.get("hits", []) or []
            new_cnt = 0
            q_ids = []
            for rec in hits:
                s = summarize_record(rec, known_ids, qname)
                rid = s["id"]
                q_ids.append(rid)
                if rid not in seen_in_queries:
                    seen_in_queries[rid] = s
                else:
                    if qname not in seen_in_queries[rid]["source_query"]:
                        seen_in_queries[rid]["source_query"] += f";{qname}"
                if s["in_stage1c_ext"] == "NO_NEW":
                    new_cnt += 1
                log_lines.append(
                    f"  [{s['in_stage1c_ext']}] {rid} ({s['pub_date']}, {s['license']}, {s['total_mb_si']} MB, {s['resource_type']}): {s['title'][:110]}"
                )
            query_stats[qname] = {"query": qstr, "total_reported": total, "returned": len(hits), "new_vs_stage1c": new_cnt, "ids": q_ids}
            log_lines.append(f"  => total_reported={total}, returned={len(hits)}, new_vs_stage1c={new_cnt}")
        except Exception as e:
            query_stats[qname] = {"query": qstr, "error": repr(e)}
            log_lines.append(f"  ERROR query {qname}: {e!r}")
        time.sleep(0.6)

    csv_rows = list(seen_in_queries.values())
    csv_path = RESULTS_DIR / "cli_dataset_gap_check.csv"
    fieldnames = [
        "platform", "id", "doi", "title", "pub_date", "resource_type",
        "license", "access_right", "n_files", "total_bytes", "total_mb_si",
        "file_names", "in_stage1c_ext", "source_query", "keywords", "description_snippet",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in csv_rows:
            w.writerow(row)

    out_json = RESULTS_DIR / "zenodo_targeted_records.json"
    out_json.write_text(json.dumps({
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": "public Zenodo REST API fallback (zenodo CLI not installed)",
        "target_records": target_full,
        "query_stats": query_stats,
        "unique_records_count": len(csv_rows),
        "new_vs_stage1c_count": sum(1 for r in csv_rows if r["in_stage1c_ext"] == "NO_NEW"),
    }, indent=2), encoding="utf-8")

    (LOGS_DIR / "zenodo_sweep.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"DONE: {len(csv_rows)} unique Zenodo records ({sum(1 for r in csv_rows if r['in_stage1c_ext']=='NO_NEW')} new vs Stage 1C-A).")
    for k, v in query_stats.items():
        print(f"  {k}: {v.get('returned', 'ERR')}/{v.get('total_reported', '?')} (new={v.get('new_vs_stage1c', '?')})")


if __name__ == "__main__":
    main()
