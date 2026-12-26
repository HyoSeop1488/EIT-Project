#!/usr/bin/env python3
"""Deduplicate and triage all Stage 1C-A Zenodo + Hugging Face metadata records.

Reads raw JSON outputs ONLY. Performs zero network requests and zero payload downloads.
"""

from __future__ import annotations

import csv
import html
import json
import re
from collections import Counter
from pathlib import Path

BASE = Path("eit_audit/stage1c_ext")
RAW_ZENODO = BASE / "raw_zenodo"
RAW_HF = BASE / "raw_hf"

# Exact 10 Kaggle Tier B slugs (Stage 1A + 1A-Broad) for mirror detection
KAGGLE_TIER_B_MARKERS = {
    "eehernandez/eit-signal-reconstruction": ["itl-6k", "eehernandez"],
    "scaomath/eletrical-impedance-tomography-dataset": ["scaomath", "shuhao cao", "guo, cao"],
    "tarktunataalt/breast-tissue-impedance-measurements": ["jossinet", "breast tissue impedance"],
    "ukveteran/breast-tissue-data-set": ["breasttissue.xls", "ukveteran"],
    "paulopinheiro/fem-simulation": ["paulopinheiro", "ertforward.py"],
    "abdulhadsuyuf/bracets": ["bracets"],
    "liuxx012/sport-activity-datasets-imu-and-bio-impedance": ["imove", "liuxx012", "fitnessactivitydataset"],
    "saideepaak/impedence": ["saideepaak", "skin_impedance_infected"],
    "yutingpei/cole-dataset": ["yutingpei"],
    "arnoldodiazramirez/damage-in-composite-laminates-using-ert": ["10.1155/2023/1675867", "arnoldodiazramirez"],
}

# Explicit evidence-grounded classification of all 56 Zenodo dataset records
ZENODO_TRIAGE: dict[int, tuple[str, str, str, str, str, str, str]] = {
    # id: (tier, role_or_reason, freq, n_el, geom, empty_ref, contact_z)
    14833292: (
        "Tier B*",
        "Top-priority fdEIT + tdEIT tank dataset (v0.pkl=2.35 KB ref, noise.pkl=3.62 MB); freq/N_el inside PDF",
        "UNKNOWN (fdEIT stated; Hz in PDF)",
        "UNKNOWN (in PDF)",
        "Tank (exact shape UNKNOWN)",
        "YES (v0.pkl present; confirm in PDF)",
        "UNKNOWN",
    ),
    18440110: (
        "Tier B*",
        "Top-priority 16-el 49.984 kHz tdEIT (MAX30009+ADG706, 200k EIDORS sims + 79 real frames); single 1.42 GB zip",
        "49.984 kHz (single-freq)",
        "16",
        "UNKNOWN",
        "UNKNOWN (tdEIT stated)",
        "UNKNOWN",
    ),
    24120439: (
        "Tier B*",
        "Top-priority moderate-contrast KIT4 agar cylinder (12.5 MB) + KIT5 head phantom w/ & w/o skull (151 MB) + meshes",
        "UNKNOWN (in README/PDF)",
        "UNKNOWN (in README/PDF)",
        "2D cylinder/chest + 3D head",
        "UNKNOWN (in README/PDF)",
        "UNKNOWN",
    ),
    10986692: (
        "Tier B",
        "KTC 2023 v3 benchmark (6.24 MB): cylindrical tank, 5th training phantom water-only, adj meas, Python FEM",
        "UNKNOWN",
        "UNKNOWN (not in metadata)",
        "2D cylindrical tank",
        "YES (5th training phantom water-only)",
        "UNKNOWN",
    ),
    1203914: (
        "Tier B",
        "FIPS 2D circular saline tank (data_mat_files.zip=406 KB, 38 .mat, LoadData.m)",
        "UNKNOWN",
        "UNKNOWN",
        "2D circular flat tank",
        "UNKNOWN",
        "UNKNOWN",
    ),
    16838: (
        "Tier B",
        "Historic 16-el human arm EIT + saline mould ref (Rods_arm_1981.xls=19.5 KB, 104 adj pairs + reciprocal)",
        "UNKNOWN",
        "16",
        "Arm cross-section mould",
        "YES (uniform saline mould)",
        "UNKNOWN",
    ),
    25520786: (
        "Tier B",
        "Human peripheral artery EBI (arm/neck/wrist/leg) at 50/100/500/1000 kHz + ECG/PPG (34.9 MB, 1 volunteer)",
        "50, 100, 500, 1000 kHz",
        "UNKNOWN (non-EIT)",
        "5 arterial sites (non-tomographic)",
        "N/A (time-series)",
        "UNKNOWN",
    ),
    3888381: (
        "Tier B",
        "Phase 3B 6-compartment T1/T2-MRI realistic head FEM mesh (.msh=251 MB: scalp, skull compacta/spongiosa, CSF, GM, WM)",
        "N/A (mesh)",
        "N/A (74-ch EEG)",
        "3D realistic head (885k nodes)",
        "N/A",
        "N/A",
    ),
    1313709: (
        "Tier B",
        "Phase 3B coarse neonate EIT head mesh (18.3 MB tar.gz, EIT-team/Mesher)",
        "N/A (mesh)",
        "UNKNOWN",
        "3D neonate head",
        "N/A",
        "N/A",
    ),
    1302331: (
        "Tier B",
        "Brain haemorrhage binary SVM EIT study (head/brain/lesion STLs + phantom frames + EIDORS code, 484 MB)",
        "UNKNOWN",
        "UNKNOWN",
        "3D head model + phantom",
        "UNKNOWN",
        "UNKNOWN",
    ),
    20937062: (
        "Tier B",
        "BREIT multi-freq 3D brain stroke EIT (ISLES/IXI/UCLH derived meshes; 12.6 GB total, pat tar=121 MB)",
        "Multi-frequency (exact kHz UNKNOWN)",
        "UNKNOWN",
        "3D head",
        "UNKNOWN",
        "UNKNOWN",
    ),
    7192883: (
        "Tier B",
        "SpectraEIT-Kit experimental phantom CSVs (circle_petg.csv=9.2 MB, data_description.JSON=37 KB)",
        "UNKNOWN",
        "UNKNOWN",
        "Circular/square/triangle tank",
        "UNKNOWN",
        "UNKNOWN",
    ),
    8133612: (
        "Tier B",
        "ScioSpec 16-el saline watertank (>125k samples, adj+opp; 6.80 GB total)",
        "UNKNOWN",
        "16",
        "2D circular tank",
        "UNKNOWN",
        "UNKNOWN",
    ),
    4475417: (
        "Tier B",
        "Thorax-shaped 16-el tank EIT (1.72 MB zip, other-at license, incomplete docs)",
        "UNKNOWN",
        "16",
        "2D thorax tank",
        "UNKNOWN",
        "UNKNOWN",
    ),
    15671146: (
        "Tier B",
        "EIT signal quality & reconstruction metrics (10 kHz / 50 kHz CSVs + plots + code, 61.1 MB)",
        "10 kHz, 50 kHz",
        "UNKNOWN (16 implied by filename)",
        "UNKNOWN",
        "UNKNOWN",
        "UNKNOWN",
    ),
    17109971: (
        "Tier B",
        "16-el phantom gap/hollow NDE raw voltages + metrics (49.6 MB; non-bio NDE)",
        "UNKNOWN",
        "16",
        "2D/3D phantom",
        "UNKNOWN",
        "UNKNOWN",
    ),
    18988813: (
        "Tier B",
        "16-el phantom gap/hollow contrast study raw voltages CSV (33.0 MB; non-bio NDE)",
        "UNKNOWN",
        "16",
        "2D/3D phantom",
        "UNKNOWN",
        "UNKNOWN",
    ),
    19558489: (
        "Tier B",
        "US-guided EIT layered biological phantom (39.8 MB zip, JOEB 2026)",
        "UNKNOWN",
        "UNKNOWN",
        "Layered biological phantom",
        "UNKNOWN",
        "UNKNOWN",
    ),
    10801591: (
        "Tier B",
        "Simulated EIT circular targets w/ noise & blur (.mat/.h5, 115 MB, KTC2023-ABC1)",
        "UNKNOWN",
        "UNKNOWN",
        "2D circular",
        "UNKNOWN",
        "UNKNOWN",
    ),
    22873415: (
        "Tier B",
        "AnatoEIT synthetic 328-ch nonlinear FEM pulmonary benchmark (50.5 MB)",
        "UNKNOWN",
        "UNKNOWN (328-ch meas)",
        "3D pulmonary FEM",
        "UNKNOWN",
        "UNKNOWN",
    ),
    24502396: (
        "Tier B",
        "SISMET synthetic epithelial tissue EIS (42 freqs 1.3 Hz-16.35 kHz; overlaps 10-16.35 kHz; 2.45 GB)",
        "1.3 Hz - 16.35 kHz",
        "N/A (cell monolayer)",
        "Planar epithelial model",
        "N/A (clean+scattered pairs)",
        "N/A",
    ),
    4959200: (
        "Tier B",
        "Zubal 3D 21-tissue segmented head mesh (STL/mphtxt, 353 MB; dielectric txt is 1 GHz -> IGNORE for EIT)",
        "1 GHz (out of band; use mesh only)",
        "N/A (mesh)",
        "3D realistic head",
        "N/A",
        "N/A",
    ),
    24344555: (
        "Tier B",
        "Mayo LBNP human physiology: 16 subj w/ Sentec EIT + ScioSpec impedance analyzer (708 MB)",
        "UNKNOWN",
        "UNKNOWN",
        "Thorax/whole-body",
        "N/A",
        "UNKNOWN",
    ),
    4783547: (
        "Tier B",
        "EIT-team Load_data test files incl. MultiFreq_missingstart-BV.mat (927 KB; 7.07 GB total)",
        "Multi-frequency (exact Hz UNKNOWN)",
        "UNKNOWN",
        "UNKNOWN",
        "UNKNOWN",
        "UNKNOWN",
    ),
    1199523: (
        "Tier B",
        "UCLH Stroke EIT Subjects (clinical head EIT, 47.2 GB — too large for Stage 1C-B)",
        "UNKNOWN",
        "UNKNOWN",
        "3D human head",
        "UNKNOWN",
        "UNKNOWN",
    ),
    1215676: (
        "Tier B",
        "UCLH Stroke EIT Radiology BIDS/NIFTI companion (21.2 GB — Phase 3B reference only)",
        "N/A (radiology)",
        "N/A",
        "3D human head CT/MRI",
        "N/A",
        "N/A",
    ),
    4453756: (
        "Tier B",
        "Thorax lung/heart EIT EIDORS simulation + Semi-Siamese U-Net (572 MB)",
        "UNKNOWN",
        "UNKNOWN",
        "2D thorax",
        "UNKNOWN",
        "UNKNOWN",
    ),
    13847654: (
        "Tier B",
        "Porcine ALI 2D thorax EIT (Drager PulmoVista .bin, 771 MB)",
        "UNKNOWN",
        "UNKNOWN",
        "2D thorax (porcine)",
        "UNKNOWN",
        "UNKNOWN",
    ),
    838294: (
        "Tier B",
        "Human cardiac-related thorax EIT vs body position (147 MB)",
        "UNKNOWN",
        "UNKNOWN",
        "2D thorax",
        "UNKNOWN",
        "UNKNOWN",
    ),
    7796666: (
        "Tier B",
        "Human respiratory status EIT (.get files, 213 MB)",
        "UNKNOWN",
        "UNKNOWN",
        "2D thorax",
        "UNKNOWN",
        "UNKNOWN",
    ),
    10838421: (
        "Tier B",
        "ScioSpec 3D watertank 32/64-el (20.1 GB — 3D & very large)",
        "UNKNOWN",
        "32/64 (2 stages)",
        "3D tank",
        "UNKNOWN",
        "UNKNOWN",
    ),
    24820249: (
        "Tier B",
        "ML tissue-mimicking phantom permittivity measurements (1.19 MB; freq band UNKNOWN)",
        "UNKNOWN",
        "N/A",
        "Phantom liquid mixtures",
        "N/A",
        "N/A",
    ),
    # --- Excluded (with explicit factual reason) ---
    17475640: ("Excluded", "Restricted access (0 files); superseded by zenodo.25623948; BIA clinical tabular", "UNKNOWN", "N/A", "N/A", "N/A", "N/A"),
    18444815: ("Excluded", "Restricted access (0 files); wrist-worn hand-pose EIT", "UNKNOWN", "UNKNOWN", "Wrist", "UNKNOWN", "UNKNOWN"),
    18779564: ("Excluded", "Out-of-band microwave dielectric dataset (1-4 GHz only, femoral fracture)", "1-4 GHz", "N/A", "Bone/thigh", "N/A", "N/A"),
    20395829: ("Excluded", "Microwave breast phantom characterization (hydrogel/SEM/FTIR, out of EIT/10-100 kHz scope)", "UNKNOWN (microwave)", "N/A", "Breast phantom", "N/A", "N/A"),
    19496522: ("Excluded", "Non-scientific PDF book only (no numerical EIT/dielectric data)", "N/A", "N/A", "N/A", "N/A", "N/A"),
    5040246: ("Excluded", "LTspice schematic circuits (.asc) only; no measurement dataset", "N/A", "N/A", "N/A", "N/A", "N/A"),
    5898565: ("Excluded", "Hardware BOM/Gerber/EasyEDA schematics only (useful for Phase 4 HW, not data)", "N/A", "16 (filename)", "HW schematic", "N/A", "N/A"),
    17001321: ("Excluded", "Image-only RGB YOLO bounding boxes (40 PNG/JPG images, no raw voltage arrays)", "UNKNOWN", "UNKNOWN", "Breast images", "NO", "UNKNOWN"),
    14939011: ("Excluded", "Respiratory summary xlsx/txt + cc-by-nc-nd-4.0 (no-derivatives; no raw EIT frames)", "UNKNOWN", "UNKNOWN", "Thorax", "UNKNOWN", "UNKNOWN"),
    10888808: ("Excluded", "Planar skin graphene tattoo EIT (Sciospec EIT32; 3.24 GB; out-of-scope planar patch)", "UNKNOWN", "32", "Planar skin patch", "UNKNOWN", "UNKNOWN"),
    10726486: ("Excluded", "Cardiac catheter local impedance (ablation catheter in atria, non-belt, 2.32 GB)", "UNKNOWN", "Catheter", "Cardiac atria", "UNKNOWN", "UNKNOWN"),
    10727271: ("Excluded", "Cardiac myocardial scar 4-el Lasso patch simulation (14.6 kHz, 2.34 GB, non-belt)", "14.6 kHz", "4", "Planar myocardium", "UNKNOWN", "UNKNOWN"),
    1145751: ("Excluded", "Thorax 3D ECG-gated stroke volume EIT (32.7 GB; out-of-scope cardiac/thorax & huge)", "UNKNOWN", "UNKNOWN", "3D thorax", "UNKNOWN", "UNKNOWN"),
    575863: ("Excluded", "Porcine thorax EIT inverse models (.rar 27.1 GB; fwd models removed)", "UNKNOWN", "UNKNOWN", "3D porcine thorax", "UNKNOWN", "UNKNOWN"),
    20227136: ("Excluded", "Veterinary equine two-plane thoracic EIT (3.56 GB)", "UNKNOWN", "UNKNOWN", "Equine thorax", "UNKNOWN", "UNKNOWN"),
    14779514: ("Excluded", "Veterinary equine asthma EIT (.eit files, 9.34 GB)", "UNKNOWN", "UNKNOWN", "Equine thorax", "UNKNOWN", "UNKNOWN"),
    14779620: ("Excluded", "Marine dolphin/human in-water EIT (.eit, 114 MB, non-cranial/limb)", "UNKNOWN", "UNKNOWN", "Thorax", "UNKNOWN", "UNKNOWN"),
    260087: ("Excluded", "Agricultural plant/crop root SIP/EIT (non-biomedical)", "UNKNOWN", "UNKNOWN", "Plant root", "UNKNOWN", "UNKNOWN"),
    11085704: ("Excluded", "Agricultural plant root rhizotron sEIT (0.79 Hz-1 kHz, non-biomedical)", "0.79 Hz-1 kHz", "UNKNOWN", "Plant root", "UNKNOWN", "UNKNOWN"),
    14780503: ("Excluded", "Agricultural sugar beet/maize field-scale sEIT (non-biomedical)", "UNKNOWN", "UNKNOWN", "Plant root", "UNKNOWN", "UNKNOWN"),
    6908522: ("Excluded", "Geophysics karst limestone core percolation (non-biomedical ERT)", "UNKNOWN", "UNKNOWN", "Rock core", "UNKNOWN", "UNKNOWN"),
    21773393: ("Excluded", "Chemical engineering bubble-column two-phase flow EIT (5.71 GB, non-biomedical)", "UNKNOWN", "UNKNOWN", "Bubble column", "UNKNOWN", "UNKNOWN"),
    7005396: ("Excluded", "Soft robotics hydrogel tactile skin (7.27 GB, non-biomedical)", "UNKNOWN", "UNKNOWN", "Robotic skin", "UNKNOWN", "UNKNOWN"),
    23551711: ("Excluded", "Generic PDE inverse problem suite (IGNO, Darcy/Burgers/EIT, 1.01 GB, anonymized)", "UNKNOWN", "UNKNOWN", "Synthetic PDE", "UNKNOWN", "UNKNOWN"),
}


def strip_html(s: str | None) -> str:
    s = html.unescape(s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def detect_kaggle_mirror(text: str) -> str:
    low = text.lower()
    for slug, markers in KAGGLE_TIER_B_MARKERS.items():
        if any(m in low for m in markers):
            return slug
    return "NO"


def classify_hf(repo: str, r: dict, tree_info: dict | None) -> tuple[str, str]:
    gated = r.get("gated")
    desc = (r.get("description") or "").lower()
    if repo == "hongxi/eit_ct":
        return (
            "Tier B",
            "Parquet 16x16 float32 voltage + 128x128 image + 32x32 mask (5,569 samples, 62.1 MB); "
            "license/freq/empty-ref/description ALL UNKNOWN",
        )
    if repo == "cocoaholic/eitdataset":
        return ("Excluded", "Empty repository (0 files, tree=None, no README)")
    if repo == "g19-f/Group_15_impedance_images":
        return ("Excluded", "Image-only .tif files (216 images, 267 MB, no README, no license, no numerical arrays)")
    if repo == "haydar175/Plants-bioimpedance-stress":
        return ("Excluded", "Gated (manual approval) + non-human tomato stem bioimpedance")
    if gated:
        return ("Excluded", f"Gated ({gated}) + off-domain")
    rl = repo.lower()
    if "liion" in rl or "battery" in desc or "lithium-ion" in desc:
        return ("Excluded", "Li-ion battery impedance (off-domain)")
    if "robot" in desc or "lerobot" in desc or "impedancemimic" in rl or "dttd3" in rl:
        return ("Excluded", "Robotics impedance control (acronym/term collision)")
    if "insertion_impedance" in rl:
        return ("Excluded", "Mechanical insertion impedance / non-EIT")
    if "eit-1m" in rl or "eeg-image-text" in desc:
        return ("Excluded", "Acronym collision (EIT-1M = EEG-Image-Text)")
    if "eitl" in rl:
        return ("Excluded", "Acronym collision (EITL = Ear-in-the-Loop audio)")
    if "eitb" in rl or "eit-nlp" in rl or "eitnlp" in rl or "eitbar" in rl or "eitaa" in rl or "eit_tts" in rl:
        return ("Excluded", "NLP/audio/org acronym collision (EiTB/EIT-NLP/Eitaa/TTS)")
    if "cole" in rl:
        return ("Excluded", "Substring collision ('cole' / COLE benchmark / person name)")
    if "eitan" in rl or "eitoi" in rl or "eitri" in rl:
        return ("Excluded", "Username/substring collision ('eitan'/'eitoi'/'eitri')")
    return ("Excluded", "Unrelated substring collision")


def main() -> None:
    # --- Load & deduplicate Zenodo ---
    z_seen: dict[int, dict] = {}
    z_queries: dict[int, list[str]] = {}
    for p in sorted(RAW_ZENODO.glob("z*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        for h in data.get("hits", []):
            rid = h["id"]
            if rid not in z_seen:
                z_seen[rid] = h
                z_queries[rid] = [data["slug"]]
            elif data["slug"] not in z_queries[rid]:
                z_queries[rid].append(data["slug"])

    # --- Load & deduplicate HF ---
    hf_seen: dict[str, dict] = {}
    hf_queries: dict[str, list[str]] = {}
    for p in sorted(RAW_HF.glob("hf*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        for r in data.get("rows", []):
            rid = r["id"]
            if rid not in hf_seen:
                hf_seen[rid] = r
                hf_queries[rid] = [data["slug"]]
            elif data["slug"] not in hf_queries[rid]:
                hf_queries[rid].append(data["slug"])

    # Load inspected HF trees if available
    hf_trees: dict[str, dict] = {}
    trees_dir = RAW_HF / "trees"
    if trees_dir.exists():
        for tp in trees_dir.glob("*.json"):
            ti = json.loads(tp.read_text(encoding="utf-8"))
            hf_trees[ti["repo"]] = ti

    rows = []
    # Check missing Zenodo classifications
    unclassified_z = set(z_seen) - set(ZENODO_TRIAGE)
    if unclassified_z:
        raise RuntimeError(f"Unclassified Zenodo IDs: {sorted(unclassified_z)}")

    # Concept DOI duplicate check
    cdoi_counts = Counter(
        h.get("conceptdoi") for h in z_seen.values() if h.get("conceptdoi")
    )
    dup_cdois = {k: v for k, v in cdoi_counts.items() if v > 1}

    for rid, h in sorted(z_seen.items()):
        m = h.get("metadata", {})
        title = strip_html(m.get("title"))
        desc = strip_html(m.get("description"))
        lic = (m.get("license") or {}).get("id", "UNKNOWN")
        acc = m.get("access_right", "UNKNOWN")
        pub = m.get("publication_date", "")
        year = pub[:4] if pub else "UNKNOWN"
        files = h.get("files") or []
        tbytes = sum((f.get("size") or 0) for f in files)
        exts = ",".join(sorted({Path(f.get("key", "")).suffix.lower() or "(noext)" for f in files}))
        tier, note, freq, n_el, geom, empty_ref, contact_z = ZENODO_TRIAGE[rid]
        mirror = detect_kaggle_mirror(f"{title} {desc} {' '.join(f.get('key','') for f in files)}")
        rows.append({
            "platform": "Zenodo",
            "id": str(rid),
            "doi": h.get("doi") or "",
            "concept_doi": h.get("conceptdoi") or "",
            "title": title,
            "year": year,
            "pub_date": pub,
            "license": lic,
            "access": acc,
            "n_files": len(files),
            "total_bytes": tbytes,
            "total_mb_si": f"{tbytes / 1e6:.2f}",
            "total_mib": f"{tbytes / (1024**2):.2f}",
            "formats": exts,
            "freq": freq,
            "n_el": n_el,
            "geometry": geom,
            "empty_tank_ref": empty_ref,
            "contact_z": contact_z,
            "mirror_of_kaggle": mirror,
            "tier": tier,
            "queries": ",".join(z_queries[rid]),
            "notes": note,
        })

    for repo, r in sorted(hf_seen.items()):
        ti = hf_trees.get(repo)
        tier, note = classify_hf(repo, r, ti)
        tags = r.get("tags") or []
        lic_tags = [t.split(":", 1)[1] for t in tags if t.startswith("license:")]
        lic = ",".join(lic_tags) if lic_tags else "UNKNOWN"
        gated = r.get("gated")
        acc = "gated:" + str(gated) if gated else ("private" if r.get("private") else "open")
        created = r.get("createdAt") or ""
        year = created[:4] if created else "UNKNOWN"
        tbytes = 0
        nfiles = 0
        exts = ""
        if ti and isinstance(ti.get("tree"), list):
            fl = [x for x in ti["tree"] if x.get("type") == "file"]
            nfiles = len(fl)
            tbytes = sum((x.get("size") or 0) for x in fl)
            exts = ",".join(sorted({Path(x.get("path", "")).suffix.lower() or "(noext)" for x in fl}))
        desc = (r.get("description") or "")
        mirror = detect_kaggle_mirror(f"{repo} {desc}")
        rows.append({
            "platform": "HuggingFace",
            "id": repo,
            "doi": "",
            "concept_doi": "",
            "title": repo,
            "year": year,
            "pub_date": created[:10],
            "license": lic,
            "access": acc,
            "n_files": nfiles if ti else -1,
            "total_bytes": tbytes if ti else -1,
            "total_mb_si": f"{tbytes / 1e6:.2f}" if ti else "UNKNOWN",
            "total_mib": f"{tbytes / (1024**2):.2f}" if ti else "UNKNOWN",
            "formats": exts if ti else "UNKNOWN",
            "freq": "UNKNOWN",
            "n_el": "16? (shape [1,16,16]; protocol UNKNOWN)" if repo == "hongxi/eit_ct" else "UNKNOWN",
            "geometry": "UNKNOWN",
            "empty_tank_ref": "UNKNOWN",
            "contact_z": "UNKNOWN",
            "mirror_of_kaggle": mirror,
            "tier": tier,
            "queries": ",".join(hf_queries[repo]),
            "notes": note,
        })

    # Write CSVs
    fieldnames = list(rows[0].keys())
    with (BASE / "triaged_all.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    ab_rows = [x for x in rows if x["tier"] in ("Tier A", "Tier B*", "Tier B")]
    with (BASE / "tier_ab_candidates.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(ab_rows)

    # Counts summary
    z_rows = [x for x in rows if x["platform"] == "Zenodo"]
    h_rows = [x for x in rows if x["platform"] == "HuggingFace"]
    summary = {
        "total_unique": len(rows),
        "zenodo_unique": len(z_rows),
        "hf_unique": len(h_rows),
        "zenodo_duplicate_concept_dois": dup_cdois,
        "zenodo_tier_counts": dict(Counter(x["tier"] for x in z_rows)),
        "hf_tier_counts": dict(Counter(x["tier"] for x in h_rows)),
        "total_tier_counts": dict(Counter(x["tier"] for x in rows)),
        "kaggle_mirrors": [
            {"platform": x["platform"], "id": x["id"], "mirror": x["mirror_of_kaggle"]}
            for x in rows
            if x["mirror_of_kaggle"] != "NO"
        ],
        "hf_excluded_reasons": dict(Counter(x["notes"] for x in h_rows if x["tier"] == "Excluded")),
        "zenodo_excluded_reasons": dict(Counter(x["notes"] for x in z_rows if x["tier"] == "Excluded")),
    }
    (BASE / "summary_counts.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
