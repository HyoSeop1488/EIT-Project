#!/usr/bin/env python3
"""Extract untruncated descriptions & full file lists for top Zenodo candidates."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

TOP_IDS = [
    14833292,  # tdEIT + fdEIT phantom tank (Nolte 2025)
    24120439,  # KIT4 & KIT5 moderate-contrast agar + head phantom (Hamilton 2026)
    18440110,  # MAX30009 + ADG706 16-el 49.984 kHz (Deng 2026)
    1203914,   # 2D circular saline tank (Hauptmann 2017)
    1302331,   # Brain Haemorrhage Detection SVM EIT frames (McDermott 2018)
    10986692,  # KTC 2023 (v3)
    7192883,   # SpectraEIT-Kit experimental CSV (Thones 2023)
    8133612,   # ScioSpec 16-el watertank >125k samples (Thones 2023)
    20937062,  # BREIT multi-frequency 3D brain stroke EIT (2026)
    1313709,   # Neonate head mesh for EIT - coarse (Avery 2018)
    3888381,   # WWU DUNEuro 6-compartment realistic head FEM mesh (2020)
    25520786,  # Peripheral artery EBI 50/100/500/1000 kHz + ECG/PPG (2026)
    15671146,  # EIT Signal Quality 10 kHz / 50 kHz (Sagar 2025)
    16838,     # Human arm EIT + saline mould (Brown 1981/2009)
    19558489,  # US-guided EIT layered tissue phantom (Sagar 2026)
    4475417,   # Thorax-shaped tank 16-el (Kuutela 2021)
    10801591,  # Simulated EIT circular targets w/ noise & blur (2024)
    22873415,  # AnatoEIT synthetic benchmark (2026)
    24502396,  # SISMET epithelial EIS 1.3 Hz - 16.35 kHz (2021)
    1199523,   # UCLH Stroke EIT Dataset - Subjects (2017)
]


def strip_html(s: str | None) -> str:
    s = html.unescape(s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def main() -> None:
    seen: dict[int, dict] = {}
    for p in sorted(Path("eit_audit/stage1c_ext/raw_zenodo").glob("z*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for h in d.get("hits", []):
            rid = h.get("id")
            if rid in TOP_IDS and rid not in seen:
                seen[rid] = h

    out: list[str] = []
    for rid in TOP_IDS:
        h = seen.get(rid)
        if not h:
            continue
        m = h.get("metadata", {})
        files = h.get("files") or []
        tbytes = sum((f.get("size") or 0) for f in files)
        lic = (m.get("license") or {}).get("id", "UNKNOWN")
        creators = [c.get("name", "") for c in m.get("creators", [])]
        out.append(f"================ ZENODO {rid} ================")
        out.append(f"TITLE: {strip_html(m.get('title'))}")
        out.append(f"DOI: {h.get('doi')} | cDOI: {h.get('conceptdoi')} | PUB: {m.get('publication_date')}")
        out.append(f"CREATORS: {creators}")
        out.append(f"ACCESS: {m.get('access_right')} | LICENSE: {lic} | TYPE: {m.get('resource_type')}")
        out.append(
            f"TOTAL_FILES: {len(files)} | TOTAL_BYTES: {tbytes} "
            f"({tbytes / 1e6:.2f} MB SI / {tbytes / (1024**2):.2f} MiB)"
        )
        for f in files[:25]:
            out.append(f"  - {f.get('key')} : {f.get('size')} B | {f.get('checksum')}")
        if len(files) > 25:
            out.append(f"  ... (+{len(files) - 25} more files)")
        out.append("DESC:")
        out.append(strip_html(m.get("description")))
        out.append("")

    dest = Path("eit_audit/stage1c_ext/logs/zenodo_top20_full.txt")
    dest.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {len(seen)} full records to {dest}")


if __name__ == "__main__":
    main()
