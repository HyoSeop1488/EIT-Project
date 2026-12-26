"""Build Stage 1A-Broad verified CSV table and exact fact summary for the report.

Runs locally inside the sandbox; reads only saved CLI outputs and metadata JSONs.
"""

from __future__ import annotations

import csv
import io
import json
from collections import Counter
from pathlib import Path

BASE_DIR = Path("eit_audit")
STAGE_DIR = BASE_DIR / "stage1a_broad"
RAW_DIR = STAGE_DIR / "raw_queries"

TIER_B_SPECS: dict[str, dict[str, str]] = {
    "abdulhadsuyuf/bracets": {
        "modality": "Thoracic EIT + lung sound audio (hardware .eit + .wav)",
        "electrode_count": "UNVERIFIED (description empty)",
        "frequency_info": "UNVERIFIED (description empty)",
        "target_sample_type": "Chest / respiratory human subjects (BRACETS; folders 01..06+ seen on p1)",
        "labels": "UNVERIFIED (description empty; Sound/BELL filenames include PBL/PBR/AAL/AAR)",
        "evidence_notes": "Standalone BRACETS upload. Page-1 file list TRUNCATED at 200 files (57 .eit + 143 .wav); license=unknown; empty description. Out of cranial/extremity primary scope but real human .eit benchmark.",
    },
    "paulopinheiro/fem-simulation": {
        "modality": "Synthetic FEM ERT forward simulation (1D boundary voltages + conductivity maps)",
        "electrode_count": "16 (verbatim: '16 electrode simulation using the adjacent current injection protocol with adjacent voltage measurements')",
        "frequency_info": "UNVERIFIED (DC/single-freq ERT implied; contrast ratio 1:150-200, no Hz/kHz stated)",
        "target_sample_type": "Synthetic 128-element triangular FEM mesh (circular geometry UNVERIFIED until MeshNodes.csv/ERTForward.py opened)",
        "labels": "11,520 conductivity maps (Maps.csv, 128 elements/map) paired with 208 voltages/map (Voltages.csv) + ReferenceMaps/ReferenceVoltages",
        "evidence_notes": "13 files (NOT truncated), 94.8 MB uncompressed / 21.6 MB compressed. Exact 16-elec adjacent-adjacent 208-voltage vector + reference baseline + ERTForward.py. license=unknown.",
    },
    "liuxx012/sport-activity-datasets-imu-and-bio-impedance": {
        "modality": "Wearable BioZ/EIS + IMU time series (filenames: eis_imu_raw_data_*.csv)",
        "electrode_count": "UNVERIFIED (iMove wearable; electrode count not stated in metadata)",
        "frequency_info": "UNVERIFIED (not stated in metadata)",
        "target_sample_type": "Human extremity — arm and leg (10 volunteers, 5 days; PerCom 2024 iMove paper)",
        "labels": "6 fitness activities (Box, Biceps curl, Chest press, Shoulder & chest press, Arm hold & shoulder press, Arm opener); not Normal vs Anomaly",
        "evidence_notes": "Page-1 file list TRUNCATED at 200 files (199 .csv + 1 .txt). Real human arm/leg bio-impedance dataset, CC BY-NC 4.0. Verify raw CSV schema/freq/units in Stage 1B.",
    },
    "saideepaak/impedence": {
        "modality": "Simulated skin impedance time series",
        "electrode_count": "CONTRADICTION: description says '25-node electrode grid', filename says '8nodes' (skin_impedance_infected_region_8nodes.csv)",
        "frequency_info": "UNVERIFIED excitation/carrier (verbatim: 'Sampling Frequency: 2000 Hz (2 kHz)', 5 min, 600,000 samples)",
        "target_sample_type": "Simulated human skin (0-255 8-bit ADC scale; infections/lesions target)",
        "labels": "UNVERIFIED (description states designed for early detection of skin abnormalities; columns not listed)",
        "evidence_notes": "1 CSV (62.4 MB uncompressed / 14.5 MB compressed), CC0-1.0. Exact byte/filename/desc duplicate of saideepaak/infected-impedance (which has license=unknown). Low metadata rigor; verify in Stage 1B if needed.",
    },
    "yutingpei/cole-dataset": {
        "modality": "Synthetic 1D layered Cole-Cole complex impedance (noisy + noise-free)",
        "electrode_count": "N/A (1D horizontally stratified layered model, 3-6 layers)",
        "frequency_info": "20 log-spaced points from 0.001 Hz to 8192 Hz (below 10-100 kHz; overlaps kHz upper edge at 8.192 kHz)",
        "target_sample_type": "Synthetic geoelectric / induced polarization (non-biomedical; layer thicknesses 5-200 m)",
        "labels": "Continuous inversion parameters (rho, chargeability m, tau, exponent c, thickness h), valid-layer masks, noise levels (1%-3% Gaussian)",
        "evidence_notes": "5 files (NOT truncated), 66.7 KB uncompressed / 56.3 KB compressed, CC-BY-NC-SA-4.0. Non-biomedical geoelectric domain, included solely as tiny complex-impedance + noise/inversion benchmark.",
    },
    "arnoldodiazramirez/damage-in-composite-laminates-using-ert": {
        "modality": "Synthetic ERT electrical resistance variations (.xlsx)",
        "electrode_count": "UNVERIFIED (readme.rtf not opened)",
        "frequency_info": "UNVERIFIED (DC resistance implied by ERT; readme.rtf not opened)",
        "target_sample_type": "Synthetic composite laminates (non-biomedical structural health monitoring)",
        "labels": "Matrix cracking and delamination damage states (DOE files + _Noise.xlsx variants; exact labels UNVERIFIED)",
        "evidence_notes": "7 files (NOT truncated), 4.73 MB uncompressed / 3.01 MB compressed, license=unknown. DOI 10.1155/2023/1675867. Non-biomedical ERT proxy with explicit _Noise.xlsx files.",
    },
}

AUDITED_EXCLUDED: dict[str, tuple[str, str]] = {
    "robustus/4d-ert-monitoring": (
        "Excluded (Geophysics ERT)",
        "FLAGGED NON-BIOMEDICAL GEOPHYSICS ERT: 4D shallow-aquifer temperature monitoring via time-lapse borehole Electrical Resistivity Tomography (250 sims; X_dd.npy, X_grad.npy, X_train.npy, Y_train.npy; 1.59 GB uncompressed / 797 MB compressed; CC-BY-SA-4.0). Kept flagged separately per protocol for method-transfer awareness only.",
    ),
    "sphiaguo/eitlnet-train-datasets": (
        "Rejected",
        "Acronym collision: EITLNet = Effective Image Tampering Localization (ICASSP 2024), NOT EIT; p1 truncated at 195 .jpg + 5 .txt.",
    ),
    "hungquangdang/eitl-data": (
        "Rejected",
        "Acronym collision: EITL image tampering/forgery dataset (linked kernels: train EITLNet CASIA1; p1 truncated at .png/.tif/.jpg), NOT EIT.",
    ),
    "saideepaak/infected-impedance": (
        "Rejected",
        "Exact duplicate of saideepaak/impedence (identical archive 14,489,677 B, file skin_impedance_infected_region_8nodes.csv 62,447,228 B, and description), with license=unknown.",
    ),
    "alingold/continuous-wave-diffusive-tomography": (
        "Rejected",
        "Optical white-light diffusive microtomography (arXiv:2606.25183; poplar wood / fungal root / optical phantom), p1 truncated at 187 .png stacks; not electrical impedance.",
    ),
    "anieetorudofia/gnu-octave-microwave-imaging-lung-cancer-dataset": (
        "Rejected",
        "Synthetic Vivaldi microwave lung imaging delivered as 224x224 grayscale PNG images (2,000 stated; p1 truncated at 200 .png); no raw numerical arrays.",
    ),
    "shivansamala/skin-hydration-detection-dataset": (
        "Rejected",
        "Tabular skin-hydration summary (49 KB CSV) with single scalar Impedance/Capacitance/Conductance columns; no frequency sweeps or electrode arrays.",
    ),
    "qbread/biozip": (
        "Rejected",
        "Molecular dynamics files (.pdb, .dcd, .xml; kalp23/kalp31 peptides), unrelated to bioimpedance (matched 'bioZ' substring).",
    ),
    "kavyadhyani/heartcycle-cardiac-physiology-dataset": (
        "Rejected",
        "Cleaned tabular cardiac timing features (pep_mean, lvet_mean, HR, PPG/ECG summaries); description states simplified tabular format instead of raw ICG signal files.",
    ),
    "raditya0/mimic-perform-iii-af-and-non-af-dataset": (
        "Rejected",
        "MIMIC-III ICU bedside monitor waveforms (PPG, ECG, single-channel Respiration at 125 Hz; 35 subjects). Not EIT/multi-freq EIS; chest/cardiac domain (impedance carrier freq UNVERIFIED).",
    ),
    "utkarshx27/impact-of-bmi-on-ios-measures": (
        "Rejected",
        "Impulse oscillometry (IOS) measures pneumatic/acoustic airway resistance & reactance in children, NOT electrical impedance.",
    ),
    "ziya07/biosensing-multi-omics-dataset": (
        "Rejected",
        "Tabular electrochemical biosensor + multi-omics dataset (20,000 rows, 81 cols; scalar summary impedance/Rct features only, no sweeps/arrays).",
    ),
    "gowtha69/bovine-mastitis-and-severity-dataset": (
        "Rejected",
        "Synthetic veterinary bovine mastitis tabular dataset (Dairy_Health_55K.csv; conditional probability simulation), no raw EIT/EIS.",
    ),
    "sayanroy058/body-mass-index-detection": (
        "Rejected",
        "Pure clinical BIA/BMI tabular summary (741 rows; single scalar 'Bio Impudence (in Ohm)' column).",
    ),
    "freederiaresearch/adaptive-electrochemical-impedance-spectroscopy-e": (
        "Rejected",
        "Single markdown paper (research_output.md, 17.6 KB); no numerical data files.",
    ),
    "evanyeunglab26/electrochemical-cell-configuration-matrix": (
        "Rejected",
        "Electrochemical cell design requirements checklist CSV (9.3 KB) + README; no impedance measurement data.",
    ),
    "wawawawawawa/eis-capacity": (
        "Rejected",
        "Li-ion battery degradation EIS (mirror of Zenodo DOI 10.5281/zenodo.3633834; 100 .txt files, 468 MB); out-of-scope battery domain.",
    ),
    "willianoliveiragibin/research-progress-microwave": (
        "Rejected",
        "2.9 KB CSV summarizing a review paper on ceramic matrix composite microwave absorbers; no impedance data.",
    ),
    "baruch100/bat-data": (
        "Rejected",
        "NASA Li-ion battery cells B0005/6/7/18 (.mat, 0.1 Hz-5 kHz EIS); out-of-scope battery domain.",
    ),
}


def prefilter_reason(slug: str, title: str, queries: list[str]) -> str:
    s = slug.lower()
    t = title.lower()
    if all(q.startswith("Q18") for q in queries):
        return "Cole-Cole substring noise: matched 'cole' token only (Coleridge NLP, CoLeaf/RoCoLe, colegios, Coles, usernames, etc.); verified 0 EIT/EIS/impedance keywords."
    if s.startswith("aktaruzzaman/"):
        return "Unrelated EIT substring/acronym match (personal coursework/model uploads)."
    if s in ("new-york-state/nys-earned-income-tax-credit-eitc-claims", "worklets/us-local-income-tax-rates"):
        return "Finance/tax acronym collision (EITC/EIT tax credits)."
    if s in ("gpreda/birds-arent-real-on-twitter-either", "marcodena/mobile-phone-activity", "ocanaydin/italian-telecom-data-2013-1week", "jiraphataoksaetae/thai-construction-knowledge-starter-pack"):
        return "Unrelated domain matching 'EIT' substring/token (social/telecom/construction)."
    if s in (
        "ahmedhassan97/ertert",
        "akashkathole/ertghyjkl",
        "ayeswayam/dataset-erth",
        "balint46/hianyzo-ertekek-dataset",
        "bulbulyator227/erthquakes",
        "ertaberkyarma/roje-8-hangi-yuk-calisiyor-12v-dc",
        "ertizaabbas/animal-crossing-ertiza",
        "jaxmax/ertkkkkkkkkkkkkkkkk",
        "rajarathour/ertghjk",
        "rashedurzaman2h6wkq/ertytryy",
        "renad01/erth-saudi-culture-benchmark-dataset",
        "renad01/erth-saudi-culture-dataset",
        "rmarbun/world-happiness-report-2025",
        "sarojbhagat/ertrytyt",
        "shrivvert/last-mile-delivery-markov-synthetic-dataset",
        "tazprince/ertoiofof",
        "tushartalukder3/ertgrwegh",
        "wujun123/ertttrr",
        "yaswanthkasakani/ertyoisuxiushi",
        "yaswanthkasakani/ertyuidc",
    ):
        return "Unrelated 'ERT' substring/keyboard-mash/culture/earthquake/logistics collision."
    if any(k in s for k in ("battery", "pcoe", "lithium-carbon", "lithium-ion", "hydrogen-fuel-cell")):
        return "Battery/fuel-cell electrochemistry (Li-ion/EV/H2 EIS), out of biomedical EIT scope."
    if s in ("salikhussaini49/tcia-chest-ct", "florenciaagustina/coleta-dados-tomografia-computadorizada-peditrica"):
        return "Generic CT imaging dataset (tomografia computadorizada / chest CT), out of Stage 1A-Broad scope."
    if s in (
        "birdy654/eeg-brainwave-dataset-feeling-emotions",
        "cyberdeeplearning/open-eyes-eeg",
        "sepehrrezaei/eeg-rest-alz",
        "thngdngvn/openneuro-ds004504",
        "yosftag/open-nuro-dataset",
        "yuankunchen0001/driving-eeg-dataset-for-follow-and-against-dataset",
    ):
        return "EEG brainwave dataset (token/electrode-prep impedance mention only); not EIT/EIS."
    if s.startswith("colabsss/"):
        return "Non-biomedical synthetic demo dataset (relay/transmission-line/thermal/pollutant/motion/heavy-metal)."
    if s in (
        "lucasalex13/fault-in-electrical-power-systems",
        "luthfimuthathohirin/ai-datacenter-power-grid-smr-telemetry-2026",
        "luthfimuthathohirin/global-power-plants-clean-energy-database",
        "malaklahmidi1/moroccan-feeder-load-time-series-30-min-cleaned",
        "patricklford/what-about-the-wind",
        "yuanchunhong/grid-stability-assessment-dataset",
    ):
        return "Power-grid / wind-energy electrical engineering dataset; unrelated to biomedical EIT/EIS."
    if s == "javi2270784/gas-sensor-array-temperature-modulation":
        return "Chemical gas sensor array (non-biomedical)."
    if s == "temirowski/headphone-and-headphone-amplifier-specifications":
        return "Consumer audio headphone/amplifier specs (acoustic/audio impedance)."
    if s == "thirdparadigm/pyramidal-horn-antenna-full-wave-simulations":
        return "RF horn antenna full-wave EM simulation (non-biomedical)."
    if s == "sinointel/chinese-materials-science-open-intelligence":
        return "General inorganic materials science corpus (non-biomedical)."
    if s == "devdope/smart-greenhouse-climate-dataset":
        return "Agriculture/greenhouse climate tabular data."
    if s == "stealthtechnologies/animal-venom-toxin-proteins-uniprot-2026":
        return "Protein sequence bioinformatics (UniProt venom/toxins), unrelated to EIT/EIS."
    return f"Off-domain match on {queries[0]} (title: {title})."


def parse_files_stats(files_path: Path) -> tuple[int, int, str, bool]:
    text = files_path.read_text(encoding="utf-8", errors="replace")
    trunc = "Next Page Token =" in text
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith(("Next Page Token =", "Warning:"))]
    rows = list(csv.DictReader(io.StringIO("\n".join(lines)))) if lines else []
    trunc = trunc or len(rows) >= 200
    exts = Counter((Path(r["name"]).suffix.lower() or "<none>") for r in rows)
    ext_str = "; ".join(f"{k}:{v}" for k, v in sorted(exts.items()))
    total_bytes = sum(int(r["size"]) for r in rows if (r.get("size") or "").isdigit())
    return len(rows), total_bytes, ext_str, trunc


def main() -> int:
    prev_slugs = set(json.loads((STAGE_DIR / "prev_slugs.json").read_text()))
    all_ds = json.loads((STAGE_DIR / "all_dataset_slugs.json").read_text())
    audit_list = json.loads((STAGE_DIR / "audit_manifest.json").read_text())
    audit_map = {a["slug"]: a for a in audit_list}
    s1 = json.loads((STAGE_DIR / "step1_manifest.json").read_text())
    s2 = json.loads((STAGE_DIR / "step2_manifest.json").read_text())

    # Inspect extra file details for bracets and liuxx012
    bracets_rows = list(
        csv.DictReader(
            io.StringIO(
                "\n".join(
                    l
                    for l in (RAW_DIR / "files_abdulhadsuyuf__bracets.txt").read_text().splitlines()
                    if l.strip() and not l.startswith(("Next Page Token =", "Warning:"))
                )
            )
        )
    )
    eit_sizes = [int(r["size"]) for r in bracets_rows if r["name"].lower().endswith(".eit")]
    wav_sizes = [int(r["size"]) for r in bracets_rows if r["name"].lower().endswith(".wav")]

    liuxx_rows = list(
        csv.DictReader(
            io.StringIO(
                "\n".join(
                    l
                    for l in (RAW_DIR / "files_liuxx012__sport-activity-datasets-imu-and-bio-impedance.txt").read_text().splitlines()
                    if l.strip() and not l.startswith(("Next Page Token =", "Warning:"))
                )
            )
        )
    )
    liuxx_txt = [(r["name"], r["size"]) for r in liuxx_rows if not r["name"].lower().endswith(".csv")]

    # Compute exact first-seen NEW unique slug contribution per query (Step 1 + Step 2 dataset)
    seen_so_far = set(prev_slugs)
    coverage_step1 = []
    for rec in s1:
        all_q_slugs = list(rec["slugs_p1"])
        for fu in rec["followups"]:
            all_q_slugs.extend(fu["slugs"])
        uniq_q = set(all_q_slugs)
        new_vs_stage1a = uniq_q - prev_slugs
        first_seen_here = uniq_q - seen_so_far
        seen_so_far |= uniq_q
        fu_summary = ", ".join(f"{f['type']}:{f['raw_hits']}" for f in rec["followups"]) if rec["followups"] else "-"
        coverage_step1.append(
            {
                "qid": rec["qid"],
                "bucket": rec["bucket"],
                "query": rec["query"],
                "raw_hits_p1": rec["raw_hits_p1"],
                "cap_status": rec["cap_status"],
                "followups": fu_summary,
                "uniq_q_total": len(uniq_q),
                "new_vs_stage1a": len(new_vs_stage1a),
                "first_seen_new": len(first_seen_here),
                "raw_file": Path(rec["raw_file"]).name,
            }
        )

    coverage_step2 = []
    for rec in s2:
        first_seen_here = 0
        if rec["type"] == "dataset":
            uniq_q = {r["ref"] for r in rec["rows"]}
            first_seen_here = len(uniq_q - seen_so_far)
            seen_so_far |= uniq_q
        coverage_step2.append(
            {
                "sid": rec["sid"],
                "type": rec["type"],
                "query": rec["query"],
                "raw_hits": rec["raw_hits"],
                "cap_status": rec["cap_status"],
                "first_seen_new": first_seen_here if rec["type"] == "dataset" else "N/A",
                "raw_file": Path(rec["raw_file"]).name,
            }
        )

    # Build broad_candidates_table.csv (all 199 strictly NEW slugs)
    fieldnames = [
        "slug",
        "tier",
        "audit_status",
        "title",
        "matched_queries",
        "last_updated",
        "archive_size_bytes",
        "listed_uncompressed_bytes",
        "listed_file_count",
        "files_truncated",
        "file_extensions",
        "license",
        "usability_rating",
        "votes",
        "downloads",
        "modality",
        "electrode_count",
        "frequency_info",
        "target_sample_type",
        "labels",
        "evidence_notes",
    ]

    csv_rows = []
    tier_counts = Counter()
    for slug, rec in sorted(all_ds.items()):
        if slug in prev_slugs:
            continue
        queries = rec["matched_queries"]
        if slug in audit_map:
            a = audit_map[slug]
            m = json.loads(Path(a["meta_path"]).read_text(encoding="utf-8"))
            info = m.get("info", m)
            n_files, listed_bytes, ext_str, trunc = parse_files_stats(Path(a["files_path"]))
            lics = "; ".join(x.get("name", "") for x in info.get("licenses", [])) or "unknown"
            title = info.get("title") or rec.get("title", "")
            usability = info.get("usabilityRating") if info.get("usabilityRating") is not None else rec.get("usabilityRating", "")
            votes = info.get("totalVotes") if info.get("totalVotes") is not None else rec.get("voteCount", "")
            dls = info.get("totalDownloads") if info.get("totalDownloads") is not None else rec.get("downloadCount", "")
            upd = info.get("lastUpdated") or rec.get("lastUpdated", "")
            if slug in TIER_B_SPECS:
                tier = "Tier B"
                sp = TIER_B_SPECS[slug]
                modality, elec, freq, target, labels, notes = (
                    sp["modality"],
                    sp["electrode_count"],
                    sp["frequency_info"],
                    sp["target_sample_type"],
                    sp["labels"],
                    sp["evidence_notes"],
                )
            else:
                tier, notes = AUDITED_EXCLUDED[slug]
                modality, elec, freq, target, labels = "See evidence_notes", "UNVERIFIED", "UNVERIFIED", "See evidence_notes", "UNVERIFIED"
            row = {
                "slug": slug,
                "tier": tier,
                "audit_status": "AUDITED",
                "title": title,
                "matched_queries": "; ".join(queries),
                "last_updated": upd,
                "archive_size_bytes": rec.get("size", ""),
                "listed_uncompressed_bytes": str(listed_bytes),
                "listed_file_count": str(n_files),
                "files_truncated": "YES" if trunc else "NO",
                "file_extensions": ext_str,
                "license": lics,
                "usability_rating": str(usability),
                "votes": str(votes),
                "downloads": str(dls),
                "modality": modality,
                "electrode_count": elec,
                "frequency_info": freq,
                "target_sample_type": target,
                "labels": labels,
                "evidence_notes": notes,
            }
        else:
            tier = "Rejected"
            is_q18 = all(q.startswith("Q18") for q in queries)
            status = "PRE_FILTERED_Q18_NOISE" if is_q18 else "PRE_FILTERED_STEP3"
            row = {
                "slug": slug,
                "tier": tier,
                "audit_status": status,
                "title": rec.get("title", ""),
                "matched_queries": "; ".join(queries),
                "last_updated": rec.get("lastUpdated", ""),
                "archive_size_bytes": rec.get("size", ""),
                "listed_uncompressed_bytes": "N/A",
                "listed_file_count": "N/A",
                "files_truncated": "N/A",
                "file_extensions": "N/A",
                "license": "UNVERIFIED",
                "usability_rating": rec.get("usabilityRating", ""),
                "votes": rec.get("voteCount", ""),
                "downloads": rec.get("downloadCount", ""),
                "modality": "UNVERIFIED (pre-filtered)",
                "electrode_count": "UNVERIFIED",
                "frequency_info": "UNVERIFIED",
                "target_sample_type": "Non-target (see evidence_notes)",
                "labels": "UNVERIFIED",
                "evidence_notes": prefilter_reason(slug, rec.get("title", ""), queries),
            }
        tier_counts[(row["tier"], row["audit_status"])] += 1
        csv_rows.append(row)

    out_csv = STAGE_DIR / "broad_candidates_table.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    facts = {
        "prev_slugs_count": len(prev_slugs),
        "broad_total_seen": len(all_ds),
        "reseen_stage1a_count": len(prev_slugs & set(all_ds.keys())),
        "stage1a_only_count": len(prev_slugs - set(all_ds.keys())),
        "stage1a_only_slugs": sorted(prev_slugs - set(all_ds.keys())),
        "new_slugs_count": len(csv_rows),
        "combined_unique_slugs": len(prev_slugs | set(all_ds.keys())),
        "tier_breakdown": {f"{k[0]}|{k[1]}": v for k, v in sorted(tier_counts.items())},
        "bracets_p1_eit_count": len(eit_sizes),
        "bracets_p1_eit_bytes": sum(eit_sizes),
        "bracets_p1_eit_min_max": [min(eit_sizes), max(eit_sizes)] if eit_sizes else [],
        "bracets_p1_wav_count": len(wav_sizes),
        "bracets_p1_wav_bytes": sum(wav_sizes),
        "liuxx_p1_non_csv": liuxx_txt,
        "coverage_step1": coverage_step1,
        "coverage_step2": coverage_step2,
    }
    (STAGE_DIR / "report_facts.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")

    print(f"Wrote {out_csv} with {len(csv_rows)} rows")
    print("Tier breakdown:", facts["tier_breakdown"])
    print(f"Union Stage1A + Broad = {facts['combined_unique_slugs']} (prev={facts['prev_slugs_count']}, reseen={facts['reseen_stage1a_count']}, s1a_only={facts['stage1a_only_count']}, new={facts['new_slugs_count']})")
    print(f"BRACETS p1: {len(eit_sizes)} .eit ({sum(eit_sizes):,} B, min={min(eit_sizes):,}, max={max(eit_sizes):,}) + {len(wav_sizes)} .wav ({sum(wav_sizes):,} B)")
    print(f"liuxx012 non-csv on p1: {liuxx_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
