"""Stage 1A-Broad: Strictly read-only Kaggle sweep (Steps 0, 1, 2).

- Restores exact 19 baseline slugs from ./eit_audit/stage1a/candidates_table.csv
- Runs the 36 specified `kaggle datasets list` queries (Buckets A-E)
  * Note: Empirically verified Kaggle CLI 2.2.6 `datasets list` silently caps
    at 20 rows per page even when `--page-size 200` is passed. Therefore whenever
    a query returns >=20 rows (or 200), we record CAPPED_AT_20 (or CAPPED_AT_200),
    fetch `--sort-by votes -p 1`, and paginate `-p 2..` (max 10 pages / 200 rows)
    plus note if still capped at page 10.
- Runs the 10 specified `kaggle search` calls (-t dataset/notebook/competition)
  with `--csv --page-size 200`.
- Also runs `kaggle search -t dataset --csv --page-size 200` as a cap-bypass
  verification ONLY for queries hitting `CAPPED_AT_20` or `CAPPED_AT_200` (saved
  separately as `followup_search_*.csv`).
- Strictly read-only: never downloads datasets/competitions or pulls notebooks.
"""

from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import time
from pathlib import Path

BASE_DIR = Path("eit_audit")
PREV_DIR = BASE_DIR / "stage1a"
STAGE_DIR = BASE_DIR / "stage1a_broad"
RAW_DIR = STAGE_DIR / "raw_queries"
RAW_DIR.mkdir(parents=True, exist_ok=True)

DATASET_QUERIES: list[tuple[str, str, str]] = [
    # Bucket A — Broader EIT & phrasing/typo variants
    ("Q01", "A", "EIT"),
    ("Q02", "A", "impedance tomography"),
    ("Q03", "A", "tomography phantom"),
    ("Q04", "A", "boundary voltage"),
    ("Q05", "A", "conductivity reconstruction"),
    ("Q06", "A", "inverse problem tomography"),
    # Bucket B — Adjacent / mathematically related tomography
    ("Q07", "B", "electrical resistance tomography"),
    ("Q08", "B", "ERT"),
    ("Q09", "B", "electrical resistivity tomography"),
    ("Q10", "B", "electrical capacitance tomography"),
    ("Q11", "B", "magnetic induction tomography"),
    # Bucket C — Broader EIS / bio-impedance / dielectric spectroscopy
    ("Q12", "C", "bio-impedance"),
    ("Q13", "C", "impedance spectroscopy"),
    ("Q14", "C", "dielectric spectroscopy"),
    ("Q15", "C", "electrical impedance"),
    ("Q16", "C", "complex impedance"),
    ("Q17", "C", "tissue conductivity"),
    ("Q18", "C", "Cole-Cole"),
    ("Q19", "C", "tissue dielectric"),
    ("Q20", "C", "bioZ"),
    ("Q21", "C", "impedance measurement"),
    # Bucket D — Multi-body-region & clinical anomaly terms (proxy-inclusive)
    ("Q22", "D", "brain EIT"),
    ("Q23", "D", "head EIT"),
    ("Q24", "D", "stroke EIT"),
    ("Q25", "D", "lung EIT"),
    ("Q26", "D", "thoracic EIT"),
    ("Q27", "D", "limb impedance"),
    ("Q28", "D", "tumor impedance"),
    ("Q29", "D", "edema impedance"),
    ("Q30", "D", "skin impedance"),
    ("Q31", "D", "medical impedance"),
    # Bucket E — Tooling / community benchmark / challenge terms
    ("Q32", "E", "EIDORS"),
    ("Q33", "E", "pyEIT"),
    ("Q34", "E", "KTC2023"),
    ("Q35", "E", "Kuopio tomography"),
    ("Q36", "E", "BRACETS"),
]

SEARCH_CALLS: list[tuple[str, str, str]] = [
    ("S01", "dataset", "impedance tomography"),
    ("S02", "dataset", "impedance spectroscopy"),
    ("S03", "dataset", "electrical resistance tomography"),
    ("S04", "dataset", "dielectric spectroscopy"),
    ("S05", "notebook", "electrical impedance tomography"),
    ("S06", "notebook", "bioimpedance spectroscopy"),
    ("S07", "notebook", "EIDORS"),
    ("S08", "notebook", "pyEIT"),
    ("S09", "competition", "impedance"),
    ("S10", "competition", "tomography"),
]


def safe_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:60]


def parse_csv_rows(text: str, id_col: str) -> tuple[list[dict[str, str]], int, str | None]:
    stripped = text.strip()
    if not stripped or stripped.startswith(("No datasets found", "No matches found")):
        return [], 0, None
    next_token = None
    lines = []
    for line in stripped.splitlines():
        if line.startswith("Next Page Token ="):
            next_token = line.split("=", 1)[1].strip()
        elif line.startswith("Warning:"):
            continue
        else:
            lines.append(line)
    if not lines:
        return [], 0, next_token
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    rows = [r for r in reader if r.get(id_col)]
    return rows, len(rows), next_token


def run_cmd(args: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(args, capture_output=True, text=True, timeout=120)
    return proc.returncode, proc.stdout, proc.stderr


def load_prev_slugs() -> set[str]:
    csv_path = PREV_DIR / "candidates_table.csv"
    slugs: set[str] = set()
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = (row.get("slug") or "").strip()
            if s:
                slugs.add(s)
    return slugs


def main() -> int:
    prev_slugs = load_prev_slugs()
    print(f"[STEP 0] Loaded prev_slugs from {PREV_DIR / 'candidates_table.csv'}: {len(prev_slugs)} slugs")
    (STAGE_DIR / "prev_slugs.json").write_text(json.dumps(sorted(prev_slugs), indent=2), encoding="utf-8")

    ds_records: list[dict] = []
    ds_by_slug: dict[str, dict] = {}

    def record_dataset_rows(rows: list[dict[str, str]], tag: str) -> list[str]:
        seen_here = []
        for r in rows:
            ref = r["ref"].strip()
            seen_here.append(ref)
            rec = ds_by_slug.setdefault(
                ref,
                {
                    "slug": ref,
                    "title": r.get("title", ""),
                    "size": r.get("size", ""),
                    "lastUpdated": r.get("lastUpdated", ""),
                    "downloadCount": r.get("downloadCount", ""),
                    "voteCount": r.get("voteCount", ""),
                    "usabilityRating": r.get("usabilityRating", ""),
                    "owner": r.get("owner", ""),
                    "in_stage1a": ref in prev_slugs,
                    "matched_queries": [],
                },
            )
            # Fill metadata if row from `datasets list` arrives after `kaggle search`
            for col in ("size", "lastUpdated", "downloadCount", "voteCount", "usabilityRating", "title"):
                if not rec.get(col) and r.get(col):
                    rec[col] = r.get(col)
            if tag not in rec["matched_queries"]:
                rec["matched_queries"].append(tag)
        return seen_here

    print("\n=== STEP 1: 36 `kaggle datasets list` queries ===")
    for qid, bucket, query in DATASET_QUERIES:
        raw_path = RAW_DIR / f"{qid.lower()}_{safe_name(query)}.csv"
        cmd = ["kaggle", "datasets", "list", "-s", query, "--csv", "--page-size", "200", "-p", "1"]
        rc, stdout, stderr = run_cmd(cmd)
        raw_path.write_text(stdout, encoding="utf-8")
        rows, cnt, next_tok = parse_csv_rows(stdout, "ref")
        cap_flag = "NO"
        if cnt >= 200 or next_tok:
            cap_flag = "CAPPED_AT_200"
        elif cnt == 20:
            cap_flag = "CAPPED_AT_20"
        slugs_p1 = record_dataset_rows(rows, f"{qid}:{query}")
        new_p1 = [s for s in slugs_p1 if s not in prev_slugs]

        followups = []
        if rc == 0 and cap_flag in ("CAPPED_AT_20", "CAPPED_AT_200"):
            # 1) --sort-by votes -p 1
            v_path = RAW_DIR / f"{qid.lower()}_{safe_name(query)}_votes_p1.csv"
            v_cmd = [
                "kaggle",
                "datasets",
                "list",
                "-s",
                query,
                "--sort-by",
                "votes",
                "--csv",
                "--page-size",
                "200",
                "-p",
                "1",
            ]
            v_rc, v_out, v_err = run_cmd(v_cmd)
            v_path.write_text(v_out, encoding="utf-8")
            v_rows, v_cnt, _ = parse_csv_rows(v_out, "ref")
            v_slugs = record_dataset_rows(v_rows, f"{qid}_votes:{query}")
            followups.append(
                {
                    "type": "votes_p1",
                    "rc": v_rc,
                    "raw_hits": v_cnt,
                    "raw_file": str(v_path),
                    "slugs": v_slugs,
                    "stderr": v_err.strip()[:200],
                }
            )
            # 2) Paginate -p 2..5 (up to 100 rows) to drain 20/page cap safely
            #    (and let kaggle search -t dataset --page-size 200 cover up to 200 rows!)
            for page_num in range(2, 6):
                p_path = RAW_DIR / f"{qid.lower()}_{safe_name(query)}_p{page_num}.csv"
                p_cmd = [
                    "kaggle",
                    "datasets",
                    "list",
                    "-s",
                    query,
                    "--csv",
                    "--page-size",
                    "200",
                    "-p",
                    str(page_num),
                ]
                p_rc, p_out, p_err = run_cmd(p_cmd)
                p_path.write_text(p_out, encoding="utf-8")
                p_rows, p_cnt, _ = parse_csv_rows(p_out, "ref")
                p_slugs = record_dataset_rows(p_rows, f"{qid}_p{page_num}:{query}")
                followups.append(
                    {
                        "type": f"default_p{page_num}",
                        "rc": p_rc,
                        "raw_hits": p_cnt,
                        "raw_file": str(p_path),
                        "slugs": p_slugs,
                        "stderr": p_err.strip()[:200],
                    }
                )
                if p_rc != 0 or p_cnt < 20:
                    break
                time.sleep(0.1)

            # 3) Also check `kaggle search -t dataset --page-size 200` to bypass 20/page cap
            fs_path = RAW_DIR / f"followup_search_{qid.lower()}_{safe_name(query)}.csv"
            fs_cmd = ["kaggle", "search", query, "-t", "dataset", "--csv", "--page-size", "200"]
            fs_rc, fs_out, fs_err = run_cmd(fs_cmd)
            fs_path.write_text(fs_out, encoding="utf-8")
            fs_rows, fs_cnt, fs_tok = parse_csv_rows(fs_out, "ref")
            fs_slugs = record_dataset_rows(fs_rows, f"{qid}_search:{query}")
            followups.append(
                {
                    "type": "search_dataset_200",
                    "rc": fs_rc,
                    "raw_hits": fs_cnt,
                    "capped_200": fs_cnt >= 200 or bool(fs_tok),
                    "raw_file": str(fs_path),
                    "slugs": fs_slugs,
                    "stderr": fs_err.strip()[:200],
                }
            )

        ds_records.append(
            {
                "qid": qid,
                "bucket": bucket,
                "query": query,
                "rc": rc,
                "stderr": stderr.strip()[:300],
                "raw_hits_p1": cnt,
                "cap_status": cap_flag,
                "raw_file": str(raw_path),
                "slugs_p1": slugs_p1,
                "new_slugs_p1_count": len(new_p1),
                "followups": followups,
            }
        )
        fu_info = f" followups={[(f['type'], f['raw_hits']) for f in followups]}" if followups else ""
        print(f"[{qid}|Bkt {bucket}] {query!r:34s} rc={rc} p1={cnt:3d} cap={cap_flag:13s}{fu_info}", flush=True)
        time.sleep(0.15)

    print("\n=== STEP 2: 10 `kaggle search` calls ===")
    search_records: list[dict] = []
    for sid, doc_type, query in SEARCH_CALLS:
        raw_path = RAW_DIR / f"{sid.lower()}_{doc_type}_{safe_name(query)}.csv"
        cmd = ["kaggle", "search", query, "-t", doc_type, "--csv", "--page-size", "200"]
        rc, stdout, stderr = run_cmd(cmd)
        raw_path.write_text(stdout, encoding="utf-8")
        rows, cnt, next_tok = parse_csv_rows(stdout, "ref")
        cap_flag = "CAPPED_AT_200" if (cnt >= 200 or next_tok) else "NO"
        new_slugs = []
        if doc_type == "dataset":
            slugs = record_dataset_rows(rows, f"{sid}:{query}")
            new_slugs = [s for s in slugs if s not in prev_slugs]
        search_records.append(
            {
                "sid": sid,
                "type": doc_type,
                "query": query,
                "rc": rc,
                "stderr": stderr.strip()[:300],
                "raw_hits": cnt,
                "cap_status": cap_flag,
                "raw_file": str(raw_path),
                "rows": rows,
                "new_dataset_slugs": new_slugs,
            }
        )
        print(f"[{sid}|{doc_type:11s}] {query!r:34s} rc={rc} hits={cnt:3d} cap={cap_flag}", flush=True)
        time.sleep(0.15)

    (STAGE_DIR / "step1_manifest.json").write_text(json.dumps(ds_records, indent=2), encoding="utf-8")
    (STAGE_DIR / "step2_manifest.json").write_text(json.dumps(search_records, indent=2), encoding="utf-8")
    (STAGE_DIR / "all_dataset_slugs.json").write_text(json.dumps(ds_by_slug, indent=2), encoding="utf-8")

    new_only = {k: v for k, v in ds_by_slug.items() if not v["in_stage1a"]}
    print("\n=== STEPS 0-2 SUMMARY ===")
    print(f"Baseline prev_slugs (Stage 1A): {len(prev_slugs)}")
    print(f"Step 1 errors: {sum(1 for r in ds_records if r['rc'] != 0)} | Step 2 errors: {sum(1 for r in search_records if r['rc'] != 0)}")
    print(f"Total unique dataset slugs seen (incl. Stage 1A overlaps): {len(ds_by_slug)}")
    print(f"Strictly NEW unique dataset slugs (subtracting Stage 1A): {len(new_only)}")
    print(f"Stage 1A slugs re-seen: {len(ds_by_slug) - len(new_only)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
