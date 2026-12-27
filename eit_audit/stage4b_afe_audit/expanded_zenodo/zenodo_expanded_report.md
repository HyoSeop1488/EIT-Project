# Stage 4B-Ext — Expanded Paginated Zenodo Sweep Report

**Date:** `2026-12-27`  
**Branch / Base Commit:** `feat/step3b-1` (`5c02e10`)  
**Scope:** Read-only expanded paginated Zenodo sweep + tiny open-file verification (`< 5 MB` each, `12.422 MB` SI total new cache inside gitignored `lit_cache/ext_4b/`). Zero edits to `src/`, `configs/`, `progress.md`, prior `stage4b_afe_audit_report.md`, `cli_dataset_gap_check.csv`, or any frozen `eit_audit/stage*/` archive. Zero Git writes.  
**Deliverables:** [`zenodo_expanded_audit.csv`](results/zenodo_expanded_audit.csv) | [`query_pagination_log.csv`](results/query_pagination_log.csv) | [`step0_env.txt`](logs/step0_env.txt) | [`prior_zenodo_ids.json`](logs/prior_zenodo_ids.json) | [`fetch_tiny_docs.json`](logs/fetch_tiny_docs.json).

---

## 1. Tools, Method & Pagination Proof

- **`zenodo` CLI availability:** `zenodo` was **not found on `PATH`** (checked both sandboxed and unsandboxed, plus standard `/usr/local/bin`, `/usr/bin`, `.venv_eit/bin`, `~/.local/bin`, `~/.cargo/bin`). Per task fallback specification, all calls used read-only GET requests against **`PUBLIC_REST_API` (`https://zenodo.org/api/records`)** with `0.65 s` polite delay (`0` auth tokens used or printed).
- **Date-filter & page-size sanity checks (Rule 5):**
  - `"electrical impedance tomography"` unfiltered (`mostrecent`): HTTP `200`, `hits_total = 176`.
  - `publication_date:[2024-01-01 TO 2026-12-31]`: HTTP `200`, `hits_total = 92`.
  - `metadata.publication_date:[2024-01-01 TO 2026-12-31]`: HTTP `200`, `hits_total = 92` (selected for `B1_eit_2024_2026`).
  - Unauthenticated `size=100` returned HTTP `400`; script automatically stepped down to **`effective_page_size = 25`** and paginated cleanly to completion.
- **Pagination totals (`16` queries, `query_pagination_log.csv`):** **All `16/16` queries returned HTTP `200` with `truncated = False` (100% of matching hits retrieved).**
  - Largest queries: `B1_eit_2024_2026` (`92/92`, `4` HTTP-200 pages), `C3_clot_dielectric` (`81/81`, `4` pages), `B5_brain_hem_stroke` (`24/24`, `1` page), `C1_gbm_dielectric` (`19/19`, `1` page), `C4_cole_cole_head` (`10/10`, `1` page).
  - **Zero-hit methodological note:** `A1_hv_mux`, `A2_ina_opamp`, `A3_adc_mcu`, and `D1_contact_z` returned **`0` hits** because Zenodo's search index covers metadata/title/description/keywords — **not** PDF/XLSX full text (e.g., `21359298` contains `AD8421`, `OPA2810`, and `LTC2387` inside its BOM spreadsheet, yet did not match `A2`/`A3`!).

---

## 2. Deduplication & Triage Summary

- **Prior Zenodo inventory:** **`65`** unique record IDs (`56` from Stage 1C + `9` Stage 4B-only; `0` concept-DOI overlaps between `GENUINELY_NEW` and Stage 1C).
- **Total unique records across Groups A–D:** **`230`**
  - **Seen previously:** **`31`** (`27` `SEEN_STAGE1C`, `4` `SEEN_STAGE4B`; of the 4 Stage 4B records, `3` were deepened in Group E and retained as `NEW_HIGH_HW_REF` references: `21359298`, `22838688`, `22838627`).
  - **`GENUINELY_NEW` vs prior `65`:** **`199`** (`0` duplicate concept IDs among non-`OUT_OF_SCOPE` new hits):

| Triage Class (`GENUINELY_NEW` only) | Count | Key Examples |
|---|---:|---|
| **`NEW_TIER_A_DATA`** | **`1`** | `18407993` (`1.01 MB`, `cc-by-4.0`, real tdEIT/fdEIT breast-phantom voltage CSVs w/ empty refs) |
| **`NEW_HIGH_HW_REF`** | **`3`** *(+3 Stage 4B deepened)* | `22838716` (`AD826` analog demod sim), `4013349` (MUX switching sim), `23239050` (Robin-BC CEM suite) |
| **`NEW_LIT_DIELECTRIC`** | **`1`** | `21376087` (`itis_v5_cole_cole_SI.csv`, `112` healthy tissues, IT'IS V5.0) |
| **`NEW_TIER_B_PROXY`** | **`29`** | `19934632` (`10–100 kHz` real tissue EIT), `1199529`/`1199630` (`UCLH Stroke` `67.1 GB`), `25663555` (`MSF-EIT`), `25590645` (`EIT-EAG`), `22213233` (faulty-el stroke sim), `24091408` (IWIS 2026 MF-EIT), `24084811` (`EITLab`), `23363416` (`eitkit`), `21628880` (`EIT 2026` proceedings) |
| **`OUT_OF_SCOPE`** | **`165`** | `14225438` (downgraded toy DC ESP32), `17530513` (`50–700 MHz` MRI EPT only), `23396773` (self-published eMedica review), water-treatment/colloid/ESPnet2/offshore collisions |

*Note:* Group E target `23314454` (`62.25 MB` single Springer book PDF, `ZERO` raw CSVs) was inspected separately via `/api/records/23314454` (`0` overlap with A–D queries).

---

## 3. Top Actionable Discoveries

### (a) Option C Hardware / AFE / Solver References (`NEW_HIGH_HW_REF` & Deepened Group E)
1. **`21359298` (`Farnham et al., 2025-12-02`, `cc-by-4.0`, `97.80 MB` total; `0.19 MB` MATLAB UI ZIP inspected statically — *major upgrade over Stage 4B*):**
   - `mfiles/set_dds.m` & `load_default_gui_params.m` **confirm hardware dual-DDS support (`use_dual`, `UI_SET_FREQ_1` + `UI_SET_FREQ_2`)** — validating simultaneous dual-tone architecture in a peer-reviewed open design!
   - `mfiles/get_circuit_parameters.m` documents exact AFE constants: `Rsense = 100 Ω` (`50 Ω` brd 3), `Cdc = 10 µF`, `16-bit` `ADC_FSV = 4.096 V`, `Rmux = 70 Ω`, `Cmux = 45 pF` (`74HC4067`), and an empirical **`R_load` calibration curve (`1/cf = 1.765 − 0.0005638 × Rload`) up to `10 kΩ`**. (Vivado `88.79 MB` ZIP & `.bit`/`.bin` bitstreams skipped.)
2. **`23239050` (`Chen, Deakin, Adler, Ledger, Lionheart, 2026-10-14`, `mit-license`, `1.54 MB`):** Companion reproducibility suite for implementing the **EIT CEM via Robin boundary conditions** across DOLFINx, FreeFEM, GetFEM, MFEM, and NGSolve — ideal gold-standard numerical cross-check for future `src/cem_2d.py` / 3D upgrades.
3. **`22838716` (`Silva, de Goes et al., 2026-09-28`, `cc-by-4.0`, `0.61 MB` PDF inspected):** `AD826` precision-rectifier + XOR zero-crossing analog demodulation simulation (companion to `22838688` & `22838627`). Single-frequency style — **does NOT replace coherent digital dual-tone I/Q lock-in** for simultaneous `10+100 kHz`.
4. **`4013349` (`Kucher et al., 2020-08-31`, `cc-by-4.0`, `1.33 MB` PDF inspected):** MicroCap 12 model of a generic `R_mux = 50 Ω` (`20 Ω` spread) switch into `100 Ω || 200 pF` showing `<= 0.2%` potential error; names no HV MUX IC and omits `10.3 kΩ` cranial contact loads.
5. **No new HV-MUX (`ADG1406`/`ADG5406`/`TMUX6208`) schematics found on Zenodo** — official manufacturer PDFs + LTspice simulation remain the required pre-PCB path.

### (b) `2024–2026` Real & Algorithmic EIT Datasets (`NEW_TIER_A_DATA` / `NEW_TIER_B_PROXY`)
1. **`18407993` (`Gutiérrez López et al., 2026-01-28`, `cc-by-4.0`, `1.01 MB` `.rar` inspected statically):** **16-el (`104` adj pairs)** real **tdEIT vs fdEIT** voltage CSVs (`10, 50, 500, 1000 kHz`, levels `L0/L1`, `CALI` & `Vacio` empty-tank refs, `Carne` carcinoma-simulating inclusions @ `E6`/`E16`). Non-cranial (breast-shaped phantom), `.rar` format, `10 kHz` vs `50/500/1000 kHz`. **Tiny (`1.01 MB`) — great optional real-data `fdEIT` reconstruction proxy!**
2. **`19934632` (`Vazquez-Nambo, Gutiérrez-Gnecchi, Yang, 2026-05-01`, `cc-by-4.0`, `0.46 MB` data RARs / `7.16 MB` total, inspected statically):** **16-el (`104` adj pairs)** real **beef, chicken, pork + `reference_material`** EIT measurements at **`10, 20, 30, 40, 50, 60, 70, 80, 90, 100 kHz`** (`1,040` rows/file; `200 mV, 400 mV, 1 V, 2 V`, 4 runs each) + `41`-freq `1 Hz–10 kHz` EIE! **Direct real `10/100 kHz` dispersive biological-tissue EIT check** (non-cranial meat tissue).
3. **`1199529` & `1199630` (`UCLH Stroke EIT Dataset`, `Avery et al., 2017-08-02`, `cc-by-4.0`, `35.89 GB + 31.22 GB` SI):** Real human stroke patient EIT dataset (`26` patients; note `Patient_13.zip` & `Patient_22.zip` are `0 B`). Far `> 100 MB` — **only consider selective 1–2 patient pull on Colab** after checking `EIT-team/Stroke_EIT_Dataset` metadata (`freq`, `n_el`, `empty_ref` `UNKNOWN` from Zenodo alone).
4. **High-value `2026` faulty/displaced-electrode algorithmic references (not downloaded, metadata logged):** `25663555` (`MSF-EIT`, `MIT`, `38.55 MB`, `16-el` displaced/detached electrodes + angle estimation from single ref frame), `25590645` (`EIT-EAG`, `MIT`, `73.06 MB`, emulated electrode loss), `22213233` (`Bassie et al., 2026`, `4.26 MB` PDF inspected: 2D CEM hemorrhagic stroke `0.17` vs `0.67 S/m`, hybrid `L1/L2` robust fidelity for faulty `E23` — sim-only, single-freq), and `24091408` (`Battistel et al., IWIS 2026`, `0.03 MB` inspected: `1/10/100 kHz` joint temporal-frequency MF-EIT on `EITLab`).

### (c) `10/100 kHz` Pathology Dielectric Spectra (Closing `lit_pathology` Gaps?)
- **`0` new open human `10/100 kHz` `GBM`, `vasogenic_edema`, or `clotted_blood` primary measurement datasets found on Zenodo.**
- **`21376087` (`Delalande & Tamagawa, 2026-07-15`, `cc-by-4.0` data / `MIT` code, `1.78 MB`; `README_v2.md` inspected):** Ships `itis_v5_cole_cole_SI.csv` (`112` healthy tissues, IT'IS V5.0 / Gabriel 1996 + Python 4-dispersion model) — excellent healthy-tissue cross-validation table, **NO pathology (`GBM`/`edema`/`clot`) entries**.
- **`17530513` (`Zilberti, NeuroImage 2025`, `2.43 MB` PDF inspected):** Valid at **`50–700 MHz` only** (MRI EPT) — **out of scope** for `10/100 kHz`.
- **`23396773` (`Rohera 2026 v1.12`, `1.46 MB` PDF inspected):** Self-published review tied to commercial `"eMedica"` device — **excluded** as independent primary literature.
- **`23770735` (`NC-ND`, `23.45 MB`), `24293812`, `23574600`:** Out of scope (margin probe / bioheat addendum / triboelectric blood crust).

---

## 4. Group E Deep-Dive Summary

| Record ID | Size (`total_mb_si`) | Inspection Method | Verified Technical Status | Action |
|---|---:|---|---|---|
| **`22838627`** | `25.96 MB` | Metadata + `/versions` only (PDF skipped) | **`16-el` adj (`208 ch`), modified Howland `1 mA`, single-freq `47.3 kHz`**, ESP32 + Octave EIDORS; no BOM/SNR in metadata. | Log as secondary ESP32 ref; no download needed. |
| **`14225438`** | `0.33 MB` | Safe ZIP static inspection (`0` unsafe, `0` exec) | **Toy DC 8-pin ESP32 Wenner demo** (`digitalWrite` + `2 kΩ` + `analogRead`); NO AC/lock-in/MUX/isolation. | **Downgrade to `OUT_OF_SCOPE`**. |
| **`21359298`** | `97.80 MB` | Metadata + `0.19 MB` MATLAB UI ZIP static check (`88.8 MB` Vivado skipped) | **Confirmed `use_dual` dual-DDS**, `Rsense=100 Ω`, `Cdc=10 µF`, `74HC4067` (`70 Ω/45 pF`), empirical `Rload` cal up to `10 kΩ`. | **Promote to #1 open hardware ref for Option C**. |
| **`23314454`** | `62.25 MB` | Metadata + `files[]` only (book PDF skipped) | Single Springer book PDF (`978-3-032-28829-5 (1).pdf`), **`0` raw CSVs**; `MAX30009` vs `InBody770` `20–200 kHz` whole-body BIA (`n=46`). | **Downgrade to `OUT_OF_SCOPE`**. |

---

## 5. Cache Verification & Hygiene

- **New cache (`lit_cache/ext_4b/`, gitignored via `.gitignore:56`):** `13/13` tiny files downloaded, **`100%` MD5-verified (`md5_ok=True`)**, total **`12.422 MB` SI** (`< 20 MB` cap; max single file `4.26 MB` `< 5 MB`).
- **Archive safety:** All `3` ZIPs passed path-traversal/symlink/size checks (`unsafe=[]`, `< 0.4 MB` uncompressed); RARs inspected safely via `unrar lb`/`unrar p` (zero extracted executables, zero downloaded code executed).

---

## 6. Clear Recommendation

**Decision: `ENOUGH TO LOCK #4B + WRITE KTI NOW` (with one optional tiny `< 2 MB` local real-data bonus).**

1. **No giant Colab dataset pull is blocking `#4B` or the KTI draft.** Stage 4B + `21359298` (`use_dual` dual-DDS + `10 kΩ` `Rload` cal) + `22838688` (buffered Howland) + `pathsens3d` already lock Option C cleanly (`G2a opp_unique_d8`, `±12..15 V` rails, simultaneous `10+100 kHz`, coherent I/Q lock-in).
2. **One tiny optional validation pull worth considering later (no Colab needed — already verified in cache `< 1.5 MB`!):** `18407993` (`1.01 MB` real `10/50/500/1000 kHz` breast-phantom `fdEIT`) and `19934632` (`0.46 MB` real `10–100 kHz` meat-tissue EIT) can serve as fast **optional real-data `fdEIT` sanity benchmarks** alongside Nolte `14833292` if desired in Phase 3C — **zero blockers**.
3. **Human `10/100 kHz` `GBM`/`edema`/`clot` dielectric gap remains genuinely closed in open Zenodo search** — cite `Rasool (2023)`/`Abboud (2021)`/`Yang (2016/2017)` honestly with their exact verified tags (`NEEDS_MANUAL_CITATION_CHECK` / `APPROX_DIGITIZED` / `PARAMETRIC_PLACEHOLDER`), plus optionally cross-check healthy tissues against `21376087` (`IT'IS V5.0`).
4. **Optional post-KTI Colab exploration only:** Selective 1–2 patient peek at `UCLH Stroke` (`1199529`/`1199630`, after checking linked GitHub docs) and `25663555` (`MSF-EIT` displaced-electrode angle estimation).
