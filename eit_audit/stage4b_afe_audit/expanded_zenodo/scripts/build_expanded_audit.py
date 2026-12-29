#!/usr/bin/env python3
"""Build deduplicated zenodo_expanded_audit.csv and refined query_pagination_log.csv."""
from __future__ import annotations

import csv
import glob
import json
import re
from collections import Counter
from pathlib import Path

EXT_DIR = Path("eit_audit/stage4b_afe_audit/expanded_zenodo")
RAW_DIR = EXT_DIR / "raw_json"
RES_DIR = EXT_DIR / "results"
LOG_DIR = EXT_DIR / "logs"

# Hand-verified overrides based strictly on inspected metadata / tiny cached files
MANUAL_TRIAGE: dict[str, dict[str, str]] = {
    "18407993": {
        "triage": "NEW_TIER_A_DATA",
        "freq": "10, 50, 500, 1000 kHz",
        "n_el": "16 (104 adj pairs)",
        "empty_ref": "YES (CALI & Vacio)",
        "notes": "INSPECTED RAR (1.01 MB): real breast-shaped phantom tdEIT vs fdEIT CSVs (L0/L1, Carne inclusions at E6/E16); non-cranial, .rar archive",
    },
    "19934632": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "10-100 kHz (10 steps EIT) + 1 Hz-10 kHz (EIE)",
        "n_el": "16 (104 adj pairs)",
        "empty_ref": "YES (reference_material CSVs)",
        "notes": "INSPECTED RARs (0.46 MB data / 7.16 MB tot): real beef/chicken/pork EIT at 10-100 kHz (200mV-2V, 4 runs) + 41-freq EIE; non-cranial meat tissue",
    },
    "1199529": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "UNKNOWN (check GitHub)",
        "n_el": "UNKNOWN (check GitHub)",
        "empty_ref": "UNKNOWN",
        "notes": "UCLH Stroke EIT Dataset Part 1 (patients 1-14, 35.89 GB SI, Patient_13.zip=0 B); REAL human stroke data but >100 MB, Colab/selective pull only",
    },
    "1199630": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "UNKNOWN (check GitHub)",
        "n_el": "UNKNOWN (check GitHub)",
        "empty_ref": "UNKNOWN",
        "notes": "UCLH Stroke EIT Dataset Part 2 (patients 15-26, 31.22 GB SI, Patient_22.zip=0 B); REAL human stroke data but >100 MB, Colab/selective pull only",
    },
    "21359298": {
        "triage": "NEW_HIGH_HW_REF",
        "freq": "100 Hz-1 MHz (dual-DDS)",
        "n_el": "16-64 (MUX)",
        "empty_ref": "N/A (hardware/DAQ)",
        "notes": "INSPECTED MATLAB UI ZIP (0.19 MB) + BOM/schematics: CONFIRMED use_dual dual-DDS, Rsense=100 Ohm (50 brd3), Cdc=10uF, 74HC4067 (70 Ohm/45pF), Rload cal up to 10kOhm; 88.8 MB Vivado skipped",
    },
    "22838688": {
        "triage": "NEW_HIGH_HW_REF",
        "freq": "10-100 kHz (LTspice)",
        "n_el": "N/A (VCCS)",
        "empty_ref": "N/A (hardware)",
        "notes": "Seen Stage 4B; buffered TL072 Improved Howland (+/-9 V, 100 Ohm-3 kOhm, 750 pF)",
    },
    "22838627": {
        "triage": "NEW_HIGH_HW_REF",
        "freq": "47.3 kHz (single-freq)",
        "n_el": "16 (208 adj)",
        "empty_ref": "N/A (hardware)",
        "notes": "Seen Stage 4B; Group E: modified Howland 1 mA, ESP32 DAQ + GNU Octave EIDORS; single 25.96 MB PDF skipped (no BOM/SNR in metadata)",
    },
    "22838716": {
        "triage": "NEW_HIGH_HW_REF",
        "freq": "UNKNOWN (sim single-freq)",
        "n_el": "N/A (demod)",
        "empty_ref": "N/A (hardware)",
        "notes": "INSPECTED PDF (0.61 MB): AD826 precision rectifier + XOR zero-crossing demod sim; NOT simultaneous dual-tone 10+100 kHz",
    },
    "4013349": {
        "triage": "NEW_HIGH_HW_REF",
        "freq": "UNKNOWN (MicroCap 12 sim)",
        "n_el": "16 (seq MUX)",
        "empty_ref": "N/A (hardware)",
        "notes": "INSPECTED PDF (1.33 MB): generic 50 Ohm MUX (20 Ohm spread) into 100 Ohm||200 pF gives <=0.2% error; no HV MUX part numbers or 10.3 kOhm load",
    },
    "14225438": {
        "triage": "OUT_OF_SCOPE",
        "freq": "DC (digitalWrite HIGH/LOW)",
        "n_el": "8 (Wenner 15 ch)",
        "empty_ref": "NO",
        "notes": "INSPECTED ZIP (0.33 MB, static only): toy DC ESP32 GPIO + 2 kOhm resistor + analogRead sketch; NO AC, NO lock-in, NO MUX, NO isolation (downgraded from Stage 4B)",
    },
    "23314454": {
        "triage": "OUT_OF_SCOPE",
        "freq": "20-200 kHz (BIA)",
        "n_el": "N/A (whole-body BIA)",
        "empty_ref": "N/A",
        "notes": "Seen Stage 4B; Group E: single 62.25 MB Springer book PDF (ZERO raw CSVs inside), MAX30009 vs InBody770 n=46 non-tomographic",
    },
    "21376087": {
        "triage": "NEW_LIT_DIELECTRIC",
        "freq": "Cole-Cole 4-disp (IT'IS V5.0)",
        "n_el": "N/A (simulation)",
        "empty_ref": "N/A",
        "notes": "INSPECTED README_v2.md (9 KB): ships itis_v5_cole_cole_SI.csv (112 tissues, Gabriel 1996 + IT'IS V5.0) + Python 4-disp model; healthy tissues only (NO GBM/edema/clot)",
    },
    "17530513": {
        "triage": "OUT_OF_SCOPE",
        "freq": "50-700 MHz (MRI EPT)",
        "n_el": "N/A (MRI)",
        "empty_ref": "N/A",
        "notes": "INSPECTED PDF (2.43 MB): NeuroImage 2025 age-dependent brain WM/GM dispersion valid 50-700 MHz only (NOT 10/100 kHz)",
    },
    "23396773": {
        "triage": "OUT_OF_SCOPE",
        "freq": "Broadband review",
        "n_el": "N/A",
        "empty_ref": "N/A",
        "notes": "INSPECTED PDF (1.46 MB): self-published v1.12 review linked to commercial eMedica device (17 prior author articles); DO NOT use as independent primary dielectric source",
    },
    "22213233": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "Real static (single-freq sim)",
        "n_el": "UNKNOWN (E23 faulty)",
        "empty_ref": "N/A (2D sim)",
        "notes": "INSPECTED PDF (4.26 MB): 2D CEM hemorrhagic stroke sim (0.17 vs 0.67 S/m) with hybrid L1/L2 robust data fidelity for faulty E23; no real data or fdEIT",
    },
    "25663555": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "UNKNOWN",
        "n_el": "16",
        "empty_ref": "N/A (sim/tables)",
        "notes": "MSF-EIT (MIT, 38.55 MB, 2026-12-27): code/tables for displaced & detached electrodes + angle estimation from single ref frame; zip not downloaded",
    },
    "25590645": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "UNKNOWN",
        "n_el": "UNKNOWN",
        "empty_ref": "N/A (code/test)",
        "notes": "EIT-EAG (MIT, 73.06 MB, 2026-12-24): emulated electrode loss (3 mm rod); zip not downloaded",
    },
    "25648244": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "UNKNOWN",
        "n_el": "UNKNOWN",
        "empty_ref": "N/A (COMSOL sim)",
        "notes": "Forearm muscle fatigue PSO-CNN EIT (cc-by-4.0, 197.27 MB, 2026-12-26); >100 MB COMSOL sim, Colab-deferred",
    },
    "17829975": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "UNKNOWN",
        "n_el": "UNKNOWN",
        "empty_ref": "UNKNOWN",
        "notes": "Canine wrapped-around electrode belt (.eit files, 102.80 MB, cc-by-4.0, 2025-12-05); >100 MB, non-cranial thoracic",
    },
    "23239050": {
        "triage": "NEW_HIGH_HW_REF",
        "freq": "N/A (CEM solver)",
        "n_el": "N/A (CEM)",
        "empty_ref": "N/A (code)",
        "notes": "Chen/Deakin/Adler/Ledger/Lionheart (MIT, 1.54 MB, 2026-10-14): Robin-BC CEM reproducibility suite across DOLFINx/FreeFEM/NGSolve/EIDORS; gold-standard solver ref",
    },
    "24091408": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "1, 10, 100 kHz (sim)",
        "n_el": "16 (adj)",
        "empty_ref": "N/A (sim)",
        "notes": "INSPECTED ZIP (0.03 MB): Battistel IWIS 2026 joint temporal+frequency MF-EIT on 16-el disk using EITLab (24084811); 1/10/100 kHz linear toy sigma law",
    },
    "14278696": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "MF-EIT (poster)",
        "n_el": "UNKNOWN",
        "empty_ref": "N/A (sim)",
        "notes": "Battistel et al. EIT 2024 poster (0.30 MB): MF-EIT muscle/lung spectral retention",
    },
    "24084811": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "N/A (software)",
        "n_el": "Configurable",
        "empty_ref": "N/A (code)",
        "notes": "EITLab v0.1.0 Python framework (NGSolve/SciPy/CVXPY, 0.19 MB, cc-by-4.0)",
    },
    "23363416": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "N/A (software)",
        "n_el": "Configurable",
        "empty_ref": "N/A (code)",
        "notes": "eitkit v0.2.0 2D difference EIT Python toolkit (MIT, 3.77 MB)",
    },
    "14851906": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "Sciospec ISX-3",
        "n_el": "UNKNOWN",
        "empty_ref": "UNKNOWN",
        "notes": "imt-jku/EIT-Sciospec v1.0.0 (Apache-2.0, 20.58 MB): sample measurements + EIDORS interface",
    },
    "14932115": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "UNKNOWN (AMFEIT)",
        "n_el": "UNKNOWN",
        "empty_ref": "UNKNOWN",
        "notes": "PetriKuusela/AMFEIT v1.0 (GPL-3.0, 19.70 MB): amplitude-based EIT code & data",
    },
    "21628880": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "Multi-topic",
        "n_el": "N/A",
        "empty_ref": "N/A",
        "notes": "EIT 2026 Conference Proceedings PDF (47.97 MB, cc-by-4.0, Adler et al.); valuable literature archive, not downloaded (>5 MB)",
    },
    "22096067": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "N/A (software)",
        "n_el": "N/A",
        "empty_ref": "N/A",
        "notes": "EIT-ALIVE/eitprocessing v1.8.8 (Apache-2.0, 5.78 MB): thoracic EIT processing library",
    },
    "20466248": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "UNKNOWN (sim)",
        "n_el": "UNKNOWN",
        "empty_ref": "N/A (2D sim)",
        "notes": "Preprint: AI-enhanced EIT for neurocysticercosis (30 dB Gaussian noise, 2D slice, 0.55 MB)",
    },
    "24377614": {
        "triage": "OUT_OF_SCOPE",
        "freq": "N/A",
        "n_el": "N/A",
        "empty_ref": "N/A",
        "notes": "Empty Zenodo record (0 files, 0.0 MB) for KTC2023 conformal class sets",
    },
    "15974211": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "UNKNOWN",
        "n_el": "UNKNOWN",
        "empty_ref": "UNKNOWN",
        "notes": "Publication: thyroid gland EIT system (20 control + 20 goiter, 1.05 MB PDF)",
    },
    "21390027": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "N/A (code)",
        "n_el": "8",
        "empty_ref": "N/A",
        "notes": "Rotational EIT MATLAB code (GPL-3.0+, 0.19 MB)",
    },
    "15496572": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "N/A (sim code)",
        "n_el": "N/A",
        "empty_ref": "N/A",
        "notes": "3D anisotropic spherical EIT continuum MATLAB code (0.01 MB)",
    },
    "23049990": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "N/A (preprint)",
        "n_el": "M=1920",
        "empty_ref": "N/A",
        "notes": "Derivative-informed neural forward surrogates for EIT shape inversion (2.09 MB)",
    },
    "23228685": {
        "triage": "NEW_TIER_B_PROXY",
        "freq": "N/A (preprint)",
        "n_el": "N/A",
        "empty_ref": "N/A",
        "notes": "Hyperbolic-lattice discrete inverse conductance conditioning (2.02 MB)",
    },
    "23770735": {
        "triage": "OUT_OF_SCOPE",
        "freq": "UNKNOWN",
        "n_el": "N/A (margin probe)",
        "empty_ref": "N/A",
        "notes": "Non-commercial NC-ND preprint (23.45 MB): intraoperative margin probe, unreviewed preprint",
    },
    "24293812": {
        "triage": "OUT_OF_SCOPE",
        "freq": "N/A",
        "n_el": "N/A",
        "empty_ref": "N/A",
        "notes": "Thermodynamic bioheat/neurodegeneration addendum; no 10/100 kHz dielectric table",
    },
    "23574600": {
        "triage": "OUT_OF_SCOPE",
        "freq": "N/A (triboelectric)",
        "n_el": "N/A",
        "empty_ref": "N/A",
        "notes": "Triboelectric skin-textile blood-crust model; no bioimpedance 10/100 kHz data",
    },
}


def auto_note(r: dict) -> tuple[str, str]:
    t = r["title"].lower()
    if any(k in t for k in ("espnet2", "pipeline commissioning", "offshore", "moringa", "wastewater", "abattoir", "cow milk", "dyeing", "biodiesel", "arsenious", "inorganic acid", "colloid", "hydrosol", "lanthanum", "selenium", "ferric", "manganese", "chromium", "thorium", "lyophobic", "asphaltene", "lean 4", "hamzah", "puh theorem", "straiocd", "black hole", "oscillatory wavefunction", "user interface, not a central", "entropic noise", "post-darwinian", "psychegostaticeum", "warrick", "headway telehealth", "crossroads of development", "sugar industries", "kaolin clay", "olive oil", "whey valorization", "mango leaves", "chitosan", "zeta predict", "nanoparticles", "carbon fiber", "bigaan river", "sumcastec", "ni@au", "bk7/ag/ws2", "patch-antenna", "radar", "microwave ablation", "microwave coagulation", "microwave heating", "coaxial antenna", "coblation", "septoplasty", "plasma therapy", "leukemia", "hemocompatible", "radiofrequency nerve", "hematomas", "light radiation", "endocrine", "plaque remediation", "collectiveos", "bioconductor", "voice-context", "tms-eeg", "seq 699", "bubble flow", "bubble column", "resin transfer", "3d printed cellular", "iiot edge", "sixth sense", "alpha-omega", "sonic-sift", "blood vessel", "genetic disorders", "علوم پزشکی", "osteoporosis", "packed", "optomecánica", "theory of disease", "garcinia", "nanofluids", "turbulent convective", "thermal", "radon", "magnetic readings", "calderón", "calderon", "pressure mapping", "neuro", "thrombus+", "deep vein thrombosis", "color doppler", "endotoxin", "enables", "apnea", "peep", "cpap", "atelectasis", "ventilat", "pulmonary", "bladder", "neonatal", "thyroid", "flow-state", "vhpt", "anisotrop", "cation exchange")):
        return "OUT_OF_SCOPE", "Non-target topic/acronym/non-bioimpedance/non-cranial domain (auto-screened from title/metadata)"
    if "24th international conference" in t:
        return "NEW_TIER_B_PROXY", "EIT 2024 conference abstract/event archive (non-dataset)"
    if "electrical impedance tomography" in t or "bioimpedance" in t:
        return "NEW_TIER_B_PROXY", "General EIT/bioimpedance publication or software (not raw 10/100 kHz head data)"
    return "OUT_OF_SCOPE", "Out of scope for cranial 10/100 kHz fdEIT / Option C AFE (auto-screened)"


def main() -> None:
    with open(LOG_DIR / "prior_zenodo_ids.json", encoding="utf-8") as f:
        prior_map = json.load(f)["ids"]

    records: dict[str, dict] = {}
    for p in sorted(glob.glob(str(RAW_DIR / "[ABCD]*.json"))):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        for h in d["hits"]:
            rid = h["id"]
            if rid not in records:
                records[rid] = dict(h)
                records[rid]["queries"] = [d["slug"]]
                records[rid]["groups"] = [d["group"]]
            else:
                if d["slug"] not in records[rid]["queries"]:
                    records[rid]["queries"].append(d["slug"])
                if d["group"] not in records[rid]["groups"]:
                    records[rid]["groups"].append(d["group"])

    rows = []
    for rid, r in records.items():
        if rid in prior_map:
            srcs = prior_map[rid]
            if any(s.startswith("stage1c") for s in srcs):
                status_prior = "SEEN_STAGE1C"
            else:
                status_prior = "SEEN_STAGE4B"
        else:
            status_prior = "GENUINELY_NEW"

        if rid in MANUAL_TRIAGE:
            mt = MANUAL_TRIAGE[rid]
            triage = mt["triage"]
            freq = mt["freq"]
            n_el = mt["n_el"]
            empty_ref = mt["empty_ref"]
            notes = mt["notes"]
        elif status_prior != "GENUINELY_NEW":
            # Prior records keep concise reference tag
            triage = "PRIOR_REF"
            freq = "SEE_PRIOR_AUDIT"
            n_el = "SEE_PRIOR_AUDIT"
            empty_ref = "SEE_PRIOR_AUDIT"
            notes = "Already cataloged in prior Stage 1C / Stage 4B audit"
        else:
            triage, notes = auto_note(r)
            freq = "UNKNOWN"
            n_el = "UNKNOWN"
            empty_ref = "UNKNOWN"

        key_files = "; ".join(r["filenames"][:6])
        if len(r["filenames"]) > 6:
            key_files += f" (+{len(r['filenames'])-6} more)"
        rows.append({
            "query_group": ",".join(sorted(r["groups"])),
            "queries": ",".join(r["queries"]),
            "status_vs_prior": status_prior,
            "triage_class": triage,
            "record_id": rid,
            "concept_id": r.get("conceptrecid", ""),
            "doi": r.get("doi", ""),
            "pub_date": r.get("pub_date", ""),
            "license": r.get("license", "UNKNOWN"),
            "access_right": r.get("access_right", "UNKNOWN"),
            "resource_type": r.get("resource_type", "UNKNOWN"),
            "total_mb_si": r.get("total_mb_si", 0),
            "title": r.get("title", "")[:160],
            "key_files": key_files[:200],
            "freq_hz_or_khz": freq,
            "n_electrodes": n_el,
            "empty_ref": empty_ref,
            "notes": notes,
        })

    # Sort: GENUINELY_NEW high-priority first
    order = {
        "NEW_TIER_A_DATA": 0,
        "NEW_HIGH_HW_REF": 1,
        "NEW_LIT_DIELECTRIC": 2,
        "NEW_TIER_B_PROXY": 3,
        "PRIOR_REF": 4,
        "OUT_OF_SCOPE": 5,
    }
    rows.sort(key=lambda x: (order.get(x["triage_class"], 9), x["status_vs_prior"], -float(x["pub_date"][:4] or 0) if x["pub_date"][:4].isdigit() else 0, x["record_id"]))

    out_csv = RES_DIR / "zenodo_expanded_audit.csv"
    cols = [
        "query_group", "queries", "status_vs_prior", "triage_class",
        "record_id", "concept_id", "doi", "pub_date", "license",
        "access_right", "resource_type", "total_mb_si", "title",
        "key_files", "freq_hz_or_khz", "n_electrodes", "empty_ref", "notes",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # Refine query_pagination_log.csv with exact HTTP 200 pages vs total HTTP calls
    pag_rows = []
    for p in sorted(glob.glob(str(RAW_DIR / "[SABCD]*.json"))):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        urls = d.get("urls_called", [])
        http200_pages = sum(1 for u in urls if "size=25" in u)
        pag_rows.append({
            "slug": d["slug"],
            "group": d["group"],
            "query": d["query"],
            "sort": d["sort"],
            "hits_total": d["hits_total"],
            "fetched_count": d["fetched_count"],
            "pages_fetched": http200_pages,
            "total_http_calls_incl_size100_probe": len(urls),
            "effective_page_size": d["effective_page_size"],
            "truncated": d["truncated"],
            "http_status": d["http_status"],
            "method": d["method"],
            "error": d.get("error", ""),
        })
    with open(RES_DIR / "query_pagination_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pag_rows[0].keys()))
        w.writeheader()
        w.writerows(pag_rows)

    # Print exact summary stats
    print("Total unique records:", len(rows))
    print("By status_vs_prior:", dict(Counter(r["status_vs_prior"] for r in rows)))
    print("By triage_class (all):", dict(Counter(r["triage_class"] for r in rows)))
    print("By triage_class (GENUINELY_NEW only):", dict(Counter(r["triage_class"] for r in rows if r["status_vs_prior"] == "GENUINELY_NEW")))
    # Check duplicate concept_ids among GENUINELY_NEW non-OUT_OF_SCOPE
    cids = Counter(r["concept_id"] for r in rows if r["status_vs_prior"] == "GENUINELY_NEW" and r["triage_class"] != "OUT_OF_SCOPE" and r["concept_id"])
    dup_cids = {k: v for k, v in cids.items() if v > 1}
    print("Duplicate concept_ids among new relevant:", dup_cids)
    # List top NEW_TIER_A_DATA / NEW_HIGH_HW_REF / NEW_LIT_DIELECTRIC
    print("\n=== TOP NEW ACTIONABLE ===")
    for r in rows:
        if r["triage_class"] in ("NEW_TIER_A_DATA", "NEW_HIGH_HW_REF", "NEW_LIT_DIELECTRIC") and r["status_vs_prior"] == "GENUINELY_NEW":
            print(f"  [{r['triage_class']}] {r['record_id']} | {r['pub_date']} | {r['license']} | {r['total_mb_si']} MB | {r['title'][:75]}")


if __name__ == "__main__":
    main()
