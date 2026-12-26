"""Stage 1A-Broad Step 3: Strictly read-only file-list + metadata audit.

Audits 25 plausible/ambiguous NEW dataset slugs (below the 30-slug cap).
Also performs a bounded 5-extra-page-token check on Stage 1A's
`yashanathaniel/asthma-respiratory-dataset` and fetches read-only
`kaggle kernels list` metadata (dates/votes, NO pull) for the Step 2
notebook queries.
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
PREV_RAW = BASE_DIR / "stage1a" / "raw_queries"
STAGE_DIR = BASE_DIR / "stage1a_broad"
RAW_DIR = STAGE_DIR / "raw_queries"
META_DIR = STAGE_DIR / "meta"
META_DIR.mkdir(parents=True, exist_ok=True)

AUDIT_SLUGS: list[str] = [
    # High-priority EIT / ERT / BRACETS / phantom / tomography
    "abdulhadsuyuf/bracets",
    "sphiaguo/eitlnet-train-datasets",
    "hungquangdang/eitl-data",
    "paulopinheiro/fem-simulation",
    "arnoldodiazramirez/damage-in-composite-laminates-using-ert",
    "robustus/4d-ert-monitoring",
    "alingold/continuous-wave-diffusive-tomography",
    "anieetorudofia/gnu-octave-microwave-imaging-lung-cancer-dataset",
    # EIS / Cole / impedance / skin / bio-impedance / BioZ
    "yutingpei/cole-dataset",
    "saideepaak/impedence",
    "saideepaak/infected-impedance",
    "shivansamala/skin-hydration-detection-dataset",
    "liuxx012/sport-activity-datasets-imu-and-bio-impedance",
    "qbread/biozip",
    "kavyadhyani/heartcycle-cardiac-physiology-dataset",
    "raditya0/mimic-perform-iii-af-and-non-af-dataset",
    "utkarshx27/impact-of-bmi-on-ios-measures",
    "ziya07/biosensing-multi-omics-dataset",
    "gowtha69/bovine-mastitis-and-severity-dataset",
    "sayanroy058/body-mass-index-detection",
    "freederiaresearch/adaptive-electrochemical-impedance-spectroscopy-e",
    "evanyeunglab26/electrochemical-cell-configuration-matrix",
    "wawawawawawa/eis-capacity",
    "willianoliveiragibin/research-progress-microwave",
    "baruch100/bat-data",
]


def safe_slug(slug: str) -> str:
    return slug.replace("/", "__")


def run_cmd(args: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(args, capture_output=True, text=True, timeout=120)
    return proc.returncode, proc.stdout, proc.stderr


def parse_files_csv(text: str) -> tuple[list[dict[str, str]], str | None]:
    next_tok = None
    lines = []
    for line in text.splitlines():
        if line.startswith("Next Page Token ="):
            next_tok = line.split("=", 1)[1].strip()
        elif line.startswith("Warning:"):
            continue
        elif line.strip():
            lines.append(line)
    if not lines:
        return [], next_tok
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    rows = [r for r in reader if r.get("name")]
    return rows, next_tok


def main() -> int:
    results = []
    print(f"=== AUDITING {len(AUDIT_SLUGS)} NEW SLUGS (cap=30) ===")
    for i, slug in enumerate(AUDIT_SLUGS, 1):
        ss = safe_slug(slug)
        # 1. File list (page 1, max 200)
        f_path = RAW_DIR / f"files_{ss}.txt"
        f_cmd = ["kaggle", "datasets", "files", slug, "--csv", "--page-size", "200"]
        f_rc, f_out, f_err = run_cmd(f_cmd)
        f_path.write_text(f_out if f_rc == 0 else f"RC={f_rc}\nSTDOUT:\n{f_out}\nSTDERR:\n{f_err}\n", encoding="utf-8")
        f_rows, next_tok = parse_files_csv(f_out) if f_rc == 0 else ([], None)
        truncated = bool(next_tok) or (len(f_rows) >= 200)

        # 2. Metadata JSON
        m_dir = META_DIR / ss
        m_dir.mkdir(parents=True, exist_ok=True)
        m_cmd = ["kaggle", "datasets", "metadata", slug, "-p", str(m_dir)]
        m_rc, m_out, m_err = run_cmd(m_cmd)
        meta_file = m_dir / "dataset-metadata.json"
        if m_rc != 0:
            (m_dir / "metadata_error.txt").write_text(f"RC={m_rc}\nSTDOUT:\n{m_out}\nSTDERR:\n{m_err}\n", encoding="utf-8")

        results.append(
            {
                "slug": slug,
                "files_rc": f_rc,
                "files_stderr": f_err.strip()[:200],
                "listed_file_count": len(f_rows),
                "files_truncated": truncated,
                "next_page_token_present": bool(next_tok),
                "files_path": str(f_path),
                "meta_rc": m_rc,
                "meta_stderr": m_err.strip()[:200],
                "meta_exists": meta_file.exists(),
                "meta_path": str(meta_file) if meta_file.exists() else "",
            }
        )
        print(
            f"[{i:02d}/{len(AUDIT_SLUGS)}] {slug:58s} files_rc={f_rc} n={len(f_rows):3d} trunc={str(truncated):5s} meta_rc={m_rc}",
            flush=True,
        )
        time.sleep(0.15)

    # 3. Bounded 5 extra page-token calls on Stage 1A's yashanathaniel/asthma-respiratory-dataset
    print("\n=== BOUNDED 5-PAGE SCAN: yashanathaniel/asthma-respiratory-dataset ===")
    asthma_p1 = PREV_RAW / "files_yashanathaniel__asthma-respiratory-dataset.txt"
    asthma_scan_log = []
    if asthma_p1.exists():
        p1_text = asthma_p1.read_text(encoding="utf-8", errors="replace")
        _, tok = parse_files_csv(p1_text)
        p1_rows, _ = parse_files_csv(p1_text)
        p1_exts: dict[str, int] = {}
        for r in p1_rows:
            ext = Path(r["name"]).suffix.lower() or "<none>"
            p1_exts[ext] = p1_exts.get(ext, 0) + 1
        asthma_scan_log.append({"page": 1, "source": str(asthma_p1), "count": len(p1_rows), "exts": p1_exts, "has_next": bool(tok)})
        for page_num in range(2, 7):  # max 5 extra calls
            if not tok:
                break
            cmd = ["kaggle", "datasets", "files", "yashanathaniel/asthma-respiratory-dataset", "--csv", "--page-size", "200", "--page-token", tok]
            rc, out, err = run_cmd(cmd)
            if rc != 0:
                asthma_scan_log.append({"page": page_num, "rc": rc, "stderr": err.strip()[:200]})
                break
            rows, tok = parse_files_csv(out)
            exts: dict[str, int] = {}
            non_wav = []
            for r in rows:
                ext = Path(r["name"]).suffix.lower() or "<none>"
                exts[ext] = exts.get(ext, 0) + 1
                if ext != ".wav":
                    non_wav.append((r["name"], r.get("size", "")))
            asthma_scan_log.append(
                {
                    "page": page_num,
                    "rc": rc,
                    "count": len(rows),
                    "exts": exts,
                    "first_file": rows[0]["name"] if rows else "",
                    "last_file": rows[-1]["name"] if rows else "",
                    "non_wav_sample": non_wav[:20],
                    "has_next": bool(tok),
                }
            )
            print(f"  page {page_num}: n={len(rows)} exts={exts} has_next={bool(tok)} first={rows[0]['name'] if rows else ''}", flush=True)
            if non_wav:
                print(f"    non-.wav found: {non_wav[:5]}", flush=True)
            time.sleep(0.15)
    (RAW_DIR / "files_yashanathaniel__asthma-respiratory-dataset_bounded5.json").write_text(
        json.dumps(asthma_scan_log, indent=2), encoding="utf-8"
    )

    # 4. Read-only `kaggle kernels list` metadata for Step 2 notebook queries (dates + votes, NO pull)
    print("\n=== READ-ONLY KERNELS LIST METADATA (NO PULL) ===")
    kernel_meta = {}
    for label, q in [("eit", "electrical impedance tomography"), ("pyeit", "pyEIT")]:
        cmd = ["kaggle", "kernels", "list", "-s", q, "--csv", "--page-size", "20"]
        rc, out, err = run_cmd(cmd)
        kp = RAW_DIR / f"kernels_meta_{label}.csv"
        kp.write_text(out, encoding="utf-8")
        kernel_meta[label] = {"rc": rc, "file": str(kp), "stderr": err.strip()[:200]}
        print(f"  kernels_list[{label}] rc={rc}:\n{out.strip()}", flush=True)

    # Also check kernels linked to top newly found EIT/ERT/BRACETS datasets (read-only list)
    for ds_slug in ["abdulhadsuyuf/bracets", "sphiaguo/eitlnet-train-datasets", "hungquangdang/eitl-data", "scaomath/eletrical-impedance-tomography-dataset", "eehernandez/eit-signal-reconstruction"]:
        ss = safe_slug(ds_slug)
        cmd = ["kaggle", "kernels", "list", "--dataset", ds_slug, "--csv", "--page-size", "20"]
        rc, out, err = run_cmd(cmd)
        kp = RAW_DIR / f"kernels_linked_{ss}.csv"
        kp.write_text(out, encoding="utf-8")
        print(f"  kernels_linked[{ds_slug}] rc={rc} lines={len(out.strip().splitlines())}", flush=True)

    (STAGE_DIR / "audit_manifest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== STEP 3 AUDIT COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
