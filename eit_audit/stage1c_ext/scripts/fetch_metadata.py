#!/usr/bin/env python3
"""Read-only metadata harvester for Zenodo and Hugging Face Hub (Stage 1C-A).

Uses Python stdlib urllib ONLY. Never reads credentials/tokens and never
downloads dataset payload files.
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = Path("eit_audit/stage1c_ext")
RAW_ZENODO = BASE / "raw_zenodo"
RAW_HF = BASE / "raw_hf"
LOGS = BASE / "logs"

USER_AGENT = "EIT-Project-Stage1CA-MetadataAudit/1.0 (read-only metadata research)"

ZENODO_QUERIES = [
    ("z01_eit", '"electrical impedance tomography"'),
    ("z02_eit_head", '"electrical impedance tomography" AND (head OR brain OR cranial OR stroke OR skull)'),
    ("z03_eit_phantom", '"electrical impedance tomography" AND (phantom OR tank OR saline OR reference)'),
    ("z04_eit_freq", '"electrical impedance tomography" AND (frequency OR multifrequency OR fdEIT OR mfEIT OR spectroscopic)'),
    ("z05_eit_electrode", '"electrical impedance tomography" AND (electrode OR 16 OR circular OR belt OR "contact impedance")'),
    ("z06_eit_tools", 'EIDORS OR pyEIT OR KTC2023 OR "Kuopio Tomography Challenge"'),
    ("z07_eit_abbrev", '"EIT" AND (phantom OR brain OR thorax OR limb OR extremity)'),
    ("z08_bioimpedance", '"bioimpedance" AND ("10 kHz" OR "100 kHz" OR "multi-frequency" OR motion OR artifact)'),
    ("z09_dielectric", '"dielectric properties" AND (brain OR skull OR tissue OR "Cole-Cole")'),
    ("z10_head_mesh", '(head OR brain) AND (FEM OR mesh OR segmentation) AND (skull AND CSF AND scalp)'),
]

HF_QUERIES = [
    ("hf01_eit_full", "electrical impedance tomography"),
    ("hf02_eit_abbr", "EIT"),
    ("hf03_fdeit", "fdEIT"),
    ("hf04_mfeit", "mfEIT"),
    ("hf05_eidors", "EIDORS"),
    ("hf06_ktc2023", "KTC2023"),
    ("hf07_bioimpedance", "bioimpedance"),
    ("hf08_eis", "electrical impedance spectroscopy"),
    ("hf09_cole_cole", "cole-cole"),
    ("hf10_dielectric_tissue", "dielectric tissue"),
    ("hf11_skull_csf_seg", "skull csf brain segmentation"),
    ("hf12_head_mesh_fem", "head mesh FEM"),
    ("hfs01_supp_impedance", "impedance"),
]


def http_get_json(url: str, timeout: int = 30, max_retries: int = 3):
    last_err = None
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                headers = {k.lower(): v for k, v in resp.headers.items()}
                return resp.status, headers, json.loads(raw), None
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
            last_err = f"HTTP {exc.code}: {body}"
            if exc.code == 429 or 500 <= exc.code < 600:
                reset = headers.get("x-ratelimit-reset")
                wait = 5.0 * attempt
                if exc.code == 429 and reset:
                    try:
                        delta = int(reset) - int(time.time()) + 2
                        if 0 < delta <= 90:
                            wait = float(delta)
                    except ValueError:
                        pass
                print(f"  [retry {attempt}/{max_retries}] {exc.code} -> sleeping {wait:.1f}s", flush=True)
                time.sleep(wait)
                continue
            return exc.code, headers, None, last_err
        except Exception as exc:
            last_err = repr(exc)
            print(f"  [retry {attempt}/{max_retries}] {last_err} -> sleeping {4.0 * attempt:.1f}s", flush=True)
            time.sleep(4.0 * attempt)
    return None, {}, None, last_err


def parse_next_link(link_header: str | None) -> str | None:
    if not link_header:
        return None
    for part in link_header.split(","):
        if 'rel="next"' in part:
            m = re.search(r"<([^>]+)>", part)
            if m:
                return m.group(1)
    return None


def respect_zenodo_ratelimit(headers: dict):
    rem = headers.get("x-ratelimit-remaining")
    reset = headers.get("x-ratelimit-reset")
    if rem is not None:
        try:
            rem_i = int(rem)
            if rem_i <= 3 and reset:
                wait = max(2.0, min(65.0, int(reset) - int(time.time()) + 2))
                print(f"  [zenodo rate-limit] remaining={rem_i}, sleeping {wait:.1f}s", flush=True)
                time.sleep(wait)
                return
        except ValueError:
            pass
    time.sleep(1.5)


def fetch_zenodo(max_pages: int = 4, page_size: int = 25):
    manifest = []
    for slug, query in ZENODO_QUERIES:
        all_hits = []
        pages_fetched = 0
        total_hits = None
        last_status = None
        last_error = None
        urls_called = []
        has_next = False
        for page in range(1, max_pages + 1):
            params = urllib.parse.urlencode({
                "q": query,
                "type": "dataset",
                "size": page_size,
                "page": page,
                "sort": "bestmatch",
            })
            url = f"https://zenodo.org/api/records?{params}"
            urls_called.append(url)
            status, headers, data, err = http_get_json(url)
            last_status = status
            if err or data is None:
                last_error = err
                break
            pages_fetched += 1
            hits_obj = data.get("hits", {})
            if total_hits is None:
                total_hits = hits_obj.get("total")
            page_hits = hits_obj.get("hits", [])
            all_hits.extend(page_hits)
            next_url = (data.get("links") or {}).get("next")
            has_next = bool(next_url)
            if not page_hits or not has_next:
                break
            if page < max_pages:
                respect_zenodo_ratelimit(headers)

        retrieved = len(all_hits)
        truncated = (total_hits is not None and retrieved < total_hits) or has_next
        out_path = RAW_ZENODO / f"{slug}.json"
        payload = {
            "slug": slug,
            "query": query,
            "type_filter": "dataset",
            "page_size": page_size,
            "max_pages": max_pages,
            "pages_fetched": pages_fetched,
            "urls_called": urls_called,
            "last_status": last_status,
            "error": last_error,
            "total_hits": total_hits,
            "retrieved": retrieved,
            "truncated": truncated,
            "has_next_after_cap": has_next,
            "hits": all_hits,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        entry = {k: v for k, v in payload.items() if k != "hits"}
        entry["file"] = str(out_path)
        manifest.append(entry)
        print(
            f"[ZENODO] {slug}: status={last_status} total={total_hits} "
            f"retrieved={retrieved} pages={pages_fetched} truncated={truncated} err={last_error}",
            flush=True,
        )
        time.sleep(1.5)

    (RAW_ZENODO / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def fetch_hf(max_pages: int = 3, limit: int = 100):
    manifest = []
    for slug, query in HF_QUERIES:
        all_rows = []
        pages_fetched = 0
        last_status = None
        last_error = None
        urls_called = []
        url = (
            "https://huggingface.co/api/datasets?"
            + urllib.parse.urlencode({"search": query, "limit": limit, "full": "true"})
        )
        has_next = False
        while url and pages_fetched < max_pages:
            urls_called.append(url)
            status, headers, data, err = http_get_json(url)
            last_status = status
            if err or not isinstance(data, list):
                last_error = err or f"unexpected payload type: {type(data).__name__}"
                break
            pages_fetched += 1
            all_rows.extend(data)
            next_url = parse_next_link(headers.get("link"))
            has_next = bool(next_url)
            url = next_url
            if url and pages_fetched < max_pages:
                time.sleep(0.7)

        retrieved = len(all_rows)
        truncated = has_next
        out_path = RAW_HF / f"{slug}.json"
        payload = {
            "slug": slug,
            "query": query,
            "limit": limit,
            "max_pages": max_pages,
            "pages_fetched": pages_fetched,
            "urls_called": urls_called,
            "last_status": last_status,
            "error": last_error,
            "retrieved": retrieved,
            "truncated": truncated,
            "has_next_after_cap": has_next,
            "rows": all_rows,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        entry = {k: v for k, v in payload.items() if k != "rows"}
        entry["file"] = str(out_path)
        manifest.append(entry)
        print(
            f"[HF] {slug}: status={last_status} retrieved={retrieved} "
            f"pages={pages_fetched} truncated={truncated} err={last_error}",
            flush=True,
        )
        time.sleep(0.6)

    (RAW_HF / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    RAW_ZENODO.mkdir(parents=True, exist_ok=True)
    RAW_HF.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    if target in ("all", "zenodo"):
        print("=== Fetching Zenodo (type=dataset, size=25, max_pages=4 -> cap 100) ===", flush=True)
        fetch_zenodo(max_pages=4, page_size=25)
    if target in ("all", "hf"):
        print("=== Fetching Hugging Face Hub (limit=100, full=true, max_pages=3 -> cap 300) ===", flush=True)
        fetch_hf(max_pages=3, limit=100)


if __name__ == "__main__":
    main()
