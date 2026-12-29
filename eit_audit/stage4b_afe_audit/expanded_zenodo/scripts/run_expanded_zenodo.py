#!/usr/bin/env python3
"""Stage 4B-Ext: Expanded paginated Zenodo REST API sweep (read-only GET only)."""
from __future__ import annotations

import csv
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE_URL = "https://zenodo.org/api/records"
OUT_DIR = Path("eit_audit/stage4b_afe_audit/expanded_zenodo")
RAW_DIR = OUT_DIR / "raw_json"
RES_DIR = OUT_DIR / "results"
LOG_DIR = OUT_DIR / "logs"

POLITE_DELAY_S = 0.65
TIMEOUT_S = 30
MAX_RETRIES = 3
MAX_FETCH_DEFAULT = 300
REQUEST_SIZE = 100  # Zenodo may cap unauthenticated size to 25; script detects actual returned page size.

USER_AGENT = "EIT-Project-Stage4B-Ext-Audit/1.0 (read-only metadata audit)"


def http_get_json(url: str) -> tuple[int, dict | list | None, str]:
    last_err = ""
    for attempt in range(1, MAX_RETRIES + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                status = resp.getcode()
                raw = resp.read().decode("utf-8", errors="replace")
                return status, json.loads(raw), ""
        except urllib.error.HTTPError as e:
            last_err = f"HTTPError {e.code}: {e.reason}"
            if e.code == 429 or 500 <= e.code < 600:
                wait = 2.0 * attempt
                if e.code == 429:
                    ra = e.headers.get("Retry-After")
                    if ra and ra.isdigit():
                        wait = max(wait, float(ra))
                time.sleep(wait)
                continue
            return e.code, None, last_err
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(1.5 * attempt)
    return 0, None, last_err


def build_url(params: dict[str, str | int]) -> str:
    return f"{BASE_URL}?{urllib.parse.urlencode(params)}"


def strip_html(text: str | None) -> str:
    if not text:
        return ""
    s = re.sub(r"<[^>]+>", " ", text)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def summarize_hit(h: dict) -> dict:
    md = h.get("metadata") or {}
    lic = md.get("license")
    lic_id = lic.get("id", "UNKNOWN") if isinstance(lic, dict) else (str(lic) if lic else "UNKNOWN")
    rt = md.get("resource_type") or {}
    rt_str = rt.get("type", "UNKNOWN")
    if rt.get("subtype"):
        rt_str = f"{rt_str}/{rt['subtype']}"
    files = h.get("files") or []
    total_bytes = sum(int(f.get("size") or 0) for f in files)
    filenames = [f.get("key") or f.get("filename") or "" for f in files]
    creators = [c.get("name", "") for c in (md.get("creators") or [])[:5]]
    desc = strip_html(md.get("description"))
    return {
        "id": str(h.get("id", "")),
        "conceptrecid": str(h.get("conceptrecid", "")),
        "doi": h.get("doi") or md.get("doi") or "",
        "conceptdoi": h.get("conceptdoi") or "",
        "title": (md.get("title") or "").strip(),
        "pub_date": md.get("publication_date") or "",
        "resource_type": rt_str,
        "access_right": md.get("access_right") or "UNKNOWN",
        "license": lic_id,
        "creators": creators,
        "n_files": len(files),
        "total_bytes": total_bytes,
        "total_mb_si": round(total_bytes / 1e6, 4),
        "filenames": filenames,
        "files_meta": [
            {
                "key": f.get("key") or "",
                "size": int(f.get("size") or 0),
                "checksum": f.get("checksum") or "",
                "self_url": ((f.get("links") or {}).get("self")) or "",
                "download_url": f"https://zenodo.org/records/{h.get('id')}/files/{urllib.parse.quote(f.get('key') or '')}?download=1",
            }
            for f in files
        ],
        "keywords": md.get("keywords") or [],
        "description_snippet": desc[:800],
        "description_full_len": len(desc),
        "html_url": (h.get("links") or {}).get("self_html") or f"https://zenodo.org/records/{h.get('id')}",
    }


def paginated_query(
    slug: str,
    group: str,
    query: str,
    sort: str = "bestmatch",
    max_fetch: int = MAX_FETCH_DEFAULT,
    extra_params: dict[str, str] | None = None,
) -> dict:
    all_hits: list[dict] = []
    seen_ids: set[str] = set()
    page = 1
    hits_total: int | None = None
    effective_page_size = REQUEST_SIZE
    last_status = 0
    error_msg = ""
    urls_called: list[str] = []
    truncated = False

    while len(all_hits) < max_fetch:
        params: dict[str, str | int] = {
            "q": query,
            "sort": sort,
            "size": effective_page_size,
            "page": page,
        }
        if extra_params:
            params.update(extra_params)
        url = build_url(params)
        urls_called.append(url)
        status, data, err = http_get_json(url)
        last_status = status

        # Handle Zenodo size>25 restriction cleanly on page 1
        if page == 1 and status == 400 and effective_page_size > 25:
            effective_page_size = 25
            time.sleep(POLITE_DELAY_S)
            continue

        if status != 200 or not isinstance(data, dict):
            error_msg = err or f"HTTP {status}"
            break

        hits_obj = data.get("hits") or {}
        if hits_total is None:
            hits_total = int(hits_obj.get("total") or 0)
        batch = hits_obj.get("hits") or []
        if not batch:
            break

        if page == 1 and len(batch) < effective_page_size and hits_total > len(batch):
            effective_page_size = len(batch)

        new_in_page = 0
        for h in batch:
            rid = str(h.get("id", ""))
            if rid and rid not in seen_ids:
                seen_ids.add(rid)
                all_hits.append(summarize_hit(h))
                new_in_page += 1

        if hits_total is not None and len(all_hits) >= hits_total:
            break
        if new_in_page == 0:
            break
        if len(all_hits) >= max_fetch:
            truncated = True
            break

        page += 1
        time.sleep(POLITE_DELAY_S)

    if hits_total is not None and len(all_hits) < hits_total:
        truncated = True

    record = {
        "slug": slug,
        "group": group,
        "query": query,
        "sort": sort,
        "method": "PUBLIC_REST_API",
        "requested_size": REQUEST_SIZE,
        "effective_page_size": effective_page_size,
        "hits_total": hits_total if hits_total is not None else -1,
        "fetched_count": len(all_hits),
        "pages_fetched": len(urls_called) if last_status == 200 else page,
        "truncated": truncated,
        "http_status": last_status,
        "error": error_msg,
        "urls_called": urls_called,
        "hits": all_hits,
    }
    raw_path = RAW_DIR / f"{slug}.json"
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    print(
        f"[{group}] {slug}: status={last_status} total={hits_total} "
        f"fetched={len(all_hits)} pages={record['pages_fetched']} "
        f"eff_sz={effective_page_size} trunc={truncated} err={error_msg}"
    )
    return record


def fetch_target_record(rid: str) -> dict:
    url = f"{BASE_URL}/{rid}"
    status, data, err = http_get_json(url)
    time.sleep(POLITE_DELAY_S)
    v_url = f"{BASE_URL}/{rid}/versions"
    v_status, v_data, v_err = http_get_json(v_url)
    time.sleep(POLITE_DELAY_S)

    summary = summarize_hit(data) if (status == 200 and isinstance(data, dict)) else {}
    full_desc = strip_html(((data or {}).get("metadata") or {}).get("description")) if isinstance(data, dict) else ""
    versions = []
    if v_status == 200 and isinstance(v_data, dict):
        for vh in (v_data.get("hits") or {}).get("hits") or []:
            vmd = vh.get("metadata") or {}
            versions.append(
                {
                    "id": str(vh.get("id", "")),
                    "version": vmd.get("version", ""),
                    "pub_date": vmd.get("publication_date", ""),
                    "doi": vh.get("doi", ""),
                }
            )
    out = {
        "record_id": rid,
        "http_status": status,
        "error": err,
        "versions_status": v_status,
        "versions_error": v_err,
        "versions": versions,
        "summary": summary,
        "description_full_text": full_desc,
    }
    with open(RAW_DIR / f"E_target_{rid}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(
        f"[E] target_{rid}: status={status} files={summary.get('n_files')} "
        f"mb={summary.get('total_mb_si')} versions={len(versions)} err={err}"
    )
    return out


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Sanity check Rule 5: date filter syntax and effective page size
    print("=== Step 1.0: Syntax & page-size sanity checks ===")
    sanity_unfilt = paginated_query(
        "sanity_eit_unfiltered",
        "SANITY",
        '"electrical impedance tomography"',
        sort="mostrecent",
        max_fetch=25,
    )
    time.sleep(POLITE_DELAY_S)
    sanity_pub = paginated_query(
        "sanity_date_pubdate",
        "SANITY",
        '"electrical impedance tomography" AND publication_date:[2024-01-01 TO 2026-12-31]',
        sort="mostrecent",
        max_fetch=25,
    )
    time.sleep(POLITE_DELAY_S)
    sanity_meta = paginated_query(
        "sanity_date_metadata_pubdate",
        "SANITY",
        '"electrical impedance tomography" AND metadata.publication_date:[2024-01-01 TO 2026-12-31]',
        sort="mostrecent",
        max_fetch=25,
    )
    time.sleep(POLITE_DELAY_S)

    if sanity_meta["hits_total"] > 0 and sanity_meta["hits_total"] >= sanity_pub["hits_total"]:
        b1_query = '"electrical impedance tomography" AND metadata.publication_date:[2024-01-01 TO 2026-12-31]'
        print(f"Chosen date filter syntax: metadata.publication_date (total={sanity_meta['hits_total']} vs pubdate={sanity_pub['hits_total']})")
    elif sanity_pub["hits_total"] > 0:
        b1_query = '"electrical impedance tomography" AND publication_date:[2024-01-01 TO 2026-12-31]'
        print(f"Chosen date filter syntax: publication_date (total={sanity_pub['hits_total']} vs metadata={sanity_meta['hits_total']})")
    else:
        b1_query = '"electrical impedance tomography"'
        print("WARNING: Both date filters returned 0; falling back to unfiltered mostrecent + client-side 2024-2026 filter!")

    queries = [
        # Group A — HV MUX, Low-Noise INA, SAR ADC & Active Electrodes for Option C
        ("A1_hv_mux", "A", '("ADG1406" OR "ADG5406" OR "TMUX6208" OR "ADG1206") AND (EIT OR impedance)', "bestmatch", 300),
        ("A2_ina_opamp", "A", '("AD8421" OR "INA849" OR "INA128" OR "OPA2810") AND (EIT OR "impedance tomography")', "bestmatch", 300),
        ("A3_adc_mcu", "A", '("MCP33131" OR "ADS8860" OR "LTC2387" OR "STM32H7") AND (EIT OR bioimpedance)', "bestmatch", 300),
        ("A4_active_el", "A", '"active electrode" AND "electrical impedance tomography"', "bestmatch", 300),
        ("A5_esp32_eit", "A", '"ESP32" AND "electrical impedance tomography"', "bestmatch", 300),
        # Group B — Recent 2024-2026 EIT Datasets & Post-KTC2023 Benchmarks
        ("B1_eit_2024_2026", "B", b1_query, "mostrecent", 300),
        ("B2_ktc_recent", "B", '"KTC2024" OR "KTC2025" OR "Kuopio Tomography Challenge"', "mostrecent", 300),
        ("B3_fdeit_mfeit", "B", '"fdEIT" OR "mfEIT" OR "frequency-difference EIT" OR "multi-frequency EIT"', "mostrecent", 300),
        ("B4_head_phantom", "B", '"head phantom" AND "electrical impedance tomography"', "mostrecent", 300),
        ("B5_brain_hem_stroke", "B", '("brain hemorrhage" OR "intracerebral hemorrhage" OR "stroke") AND ("impedance tomography" OR EIT)', "mostrecent", 300),
        # Group C — Missing Primary Pathology Dielectric Spectra (10/100 kHz)
        ("C1_gbm_dielectric", "C", '("glioblastoma" OR "glioma" OR "brain tumor") AND ("dielectric" OR "conductivity" OR "permittivity" OR "bioimpedance")', "bestmatch", 300),
        ("C2_edema_dielectric", "C", '("vasogenic edema" OR "cerebral edema" OR "brain edema") AND ("dielectric" OR "conductivity" OR "impedance")', "bestmatch", 300),
        ("C3_clot_dielectric", "C", '("clotted blood" OR "blood clot" OR "coagulation" OR "hematoma") AND ("dielectric" OR "permittivity" OR "impedance" OR "conductivity")', "bestmatch", 300),
        ("C4_cole_cole_head", "C", '"Cole-Cole" AND ("brain" OR "skull" OR "scalp" OR "tumor" OR "blood")', "bestmatch", 300),
        # Group D — 3D Semi-Rigid Helmet / Electrode Geometry / z_l(omega) Contact Impedance
        ("D1_contact_z", "D", '"contact impedance" AND ("electrical impedance tomography" OR EIT)', "mostrecent", 300),
        ("D2_helmet_ring_el", "D", '"electrode" AND ("3D printed" OR "helmet" OR "ring" OR "dual-ring" OR "staggered") AND ("electrical impedance tomography" OR EIT)', "mostrecent", 300),
    ]

    print("=== Step 1.1: Running 16 expanded paginated queries ===")
    pag_rows = []
    for s in (sanity_unfilt, sanity_pub, sanity_meta):
        pag_rows.append({k: s[k] for k in ("slug", "group", "query", "sort", "hits_total", "fetched_count", "pages_fetched", "effective_page_size", "truncated", "http_status", "method", "error")})

    for slug, group, q, sort, max_f in queries:
        rec = paginated_query(slug, group, q, sort=sort, max_fetch=max_f)
        pag_rows.append({k: rec[k] for k in ("slug", "group", "query", "sort", "hits_total", "fetched_count", "pages_fetched", "effective_page_size", "truncated", "http_status", "method", "error")})
        time.sleep(POLITE_DELAY_S)

    pag_csv = RES_DIR / "query_pagination_log.csv"
    with open(pag_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["slug", "group", "query", "sort", "hits_total", "fetched_count", "pages_fetched", "effective_page_size", "truncated", "http_status", "method", "error"])
        w.writeheader()
        w.writerows(pag_rows)

    print("=== Step 1.2: Deepening Group E target records ===")
    for rid in ("22838627", "14225438", "21359298", "23314454"):
        fetch_target_record(rid)

    print("DONE! Saved raw_json and query_pagination_log.csv.")


if __name__ == "__main__":
    main()
