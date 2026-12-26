# Stage 1C-A Report — Read-Only External Dataset Metadata Audit (Zenodo + Hugging Face Hub)

- **Date:** `2026-12-26` (`+07:00`)
- **Scope:** Metadata-only audit outside Kaggle (`Zenodo` + `Hugging Face Hub`) against the 4 priority gaps left after auditing `218` Kaggle datasets (`0` Tier A, `10` Tier B).
- **Strict Compliance:** Zero dataset payload files downloaded, zero account logins or token creation, zero secret/credential reads, zero package installs, zero edits to `stage1a..3a/`, `src/`, `configs/`, `notebooks/`, `.venv_eit/`, `configs/dielectric_params.json`, or `eit_audit/progress.md`. Zero Git operations executed.

---

## 1. Environment & Access Method Summary

Logged verbatim in `./eit_audit/stage1c_ext/logs/step0_env.txt`.

| Tool / Package | Status | Method Chosen |
|---|---|---|
| `zenodo` CLI | `NOT_FOUND` (`go` present at `/usr/bin/go`; `brew` absent) | **`PUBLIC_REST_API`** (`https://zenodo.org/api/records` via Python stdlib `urllib`) |
| `hf` / `huggingface-cli` | Stubs present in `~/.local/bin/`, **broken** (`ModuleNotFoundError: No module named 'huggingface_hub'` in both `.venv_eit` and system Python 3.15.3) | **`PUBLIC_REST_API`** (`https://huggingface.co/api/datasets` via Python stdlib `urllib`) |
| `.venv_eit/bin/python` | `Python 3.11.15`, `pandas 3.1.2`, `huggingface_hub: NOT_INSTALLED` | Used read-only for API scripts & CSV/JSON triage |
| System `python3` | `Python 3.15.3`, `huggingface_hub: NOT_INSTALLED` | Not mutated |

**Verified API Constraints (empirical probes before bulk run):**
- **Zenodo:** Unauthenticated requests enforce **`size <= 25`** (HTTP `400` returned for `size=100`: *"Page size cannot be greater than 25"*). Filter `type=dataset` works cleanly and exposes `hits.total`, `links.next`, and `X-RateLimit-Remaining`. Polite delay (`1.5 s`) + rate-limit header backoff applied.
- **Hugging Face Hub:** `search=<q>&limit=100&full=true` returns JSON arrays + optional `Link` cursor header (`rel="next"`). Tree/README inspection (`<= 64 KB` text cap) performed for the 4 plausible/ambiguous HF hits only.

---

## 2. Query Coverage & Pagination / Cap Verification Table

**Zero truncation across all 23 queries (10 Zenodo + 13 Hugging Face).** Raw JSON files saved in `./eit_audit/stage1c_ext/raw_zenodo/` and `./eit_audit/stage1c_ext/raw_hf/`.

### 2.1 Zenodo (`type=dataset`, `size=25`, `max_pages=4` -> cap `100`)

| Slug | Query | HTTP | `hits.total` | Retrieved | Pages | Truncated? |
|---|---|---:|---:|---:|---:|---|
| `z01_eit` | `"electrical impedance tomography"` | 200 | 41 | 41 | 2 | **NO** |
| `z02_eit_head` | `"electrical impedance tomography" AND (head OR brain OR cranial OR stroke OR skull)` | 200 | 7 | 7 | 1 | **NO** |
| `z03_eit_phantom` | `"electrical impedance tomography" AND (phantom OR tank OR saline OR reference)` | 200 | 12 | 12 | 1 | **NO** |
| `z04_eit_freq` | `"electrical impedance tomography" AND (frequency OR multifrequency OR fdEIT OR mfEIT OR spectroscopic)` | 200 | 4 | 4 | 1 | **NO** |
| `z05_eit_electrode` | `"electrical impedance tomography" AND (electrode OR 16 OR circular OR belt OR "contact impedance")` | 200 | 7 | 7 | 1 | **NO** |
| `z06_eit_tools` | `EIDORS OR pyEIT OR KTC2023 OR "Kuopio Tomography Challenge"` | 200 | 8 | 8 | 1 | **NO** |
| `z07_eit_abbrev` | `"EIT" AND (phantom OR brain OR thorax OR limb OR extremity)` | 200 | 15 | 15 | 1 | **NO** |
| `z08_bioimpedance` | `"bioimpedance" AND ("10 kHz" OR "100 kHz" OR "multi-frequency" OR motion OR artifact)` | 200 | 2 | 2 | 1 | **NO** |
| `z09_dielectric` | `"dielectric properties" AND (brain OR skull OR tissue OR "Cole-Cole")` | 200 | 5 | 5 | 1 | **NO** |
| `z10_head_mesh` | `(head OR brain) AND (FEM OR mesh OR segmentation) AND (skull AND CSF AND scalp)` | 200 | 1 | 1 | 1 | **NO** |

### 2.2 Hugging Face Hub (`limit=100`, `full=true`, `max_pages=3` -> cap `300`)

| Slug | Query | HTTP | Retrieved | Pages | `Link` next? | Truncated? |
|---|---|---:|---:|---:|---|---|
| `hf01_eit_full` | `electrical impedance tomography` | 200 | 0 | 1 | NO | **NO** |
| `hf02_eit_abbr` | `EIT` | 200 | 96 | 1 | NO | **NO** |
| `hf03_fdeit` | `fdEIT` | 200 | 0 | 1 | NO | **NO** |
| `hf04_mfeit` | `mfEIT` | 200 | 0 | 1 | NO | **NO** |
| `hf05_eidors` | `EIDORS` | 200 | 0 | 1 | NO | **NO** |
| `hf06_ktc2023` | `KTC2023` | 200 | 0 | 1 | NO | **NO** |
| `hf07_bioimpedance` | `bioimpedance` | 200 | 1 | 1 | NO | **NO** |
| `hf08_eis` | `electrical impedance spectroscopy` | 200 | 0 | 1 | NO | **NO** |
| `hf09_cole_cole` | `cole-cole` | 200 | 8 | 1 | NO | **NO** |
| `hf10_dielectric_tissue` | `dielectric tissue` | 200 | 0 | 1 | NO | **NO** |
| `hf11_skull_csf_seg` | `skull csf brain segmentation` | 200 | 0 | 1 | NO | **NO** |
| `hf12_head_mesh_fem` | `head mesh FEM` | 200 | 0 | 1 | NO | **NO** |
| `hfs01_supp_impedance` | `impedance` *(supplementary)* | 200 | 7 | 1 | NO | **NO** |

---

## 3. Deduplicated Counts & Exclusion Breakdown

Full CSVs: `./eit_audit/stage1c_ext/triaged_all.csv` (`168` rows) and `./eit_audit/stage1c_ext/tier_ab_candidates.csv` (`33` rows). Summary JSON: `./eit_audit/stage1c_ext/summary_counts.json`.

- **Total unique records:** **`168`** (`56` Zenodo + `112` Hugging Face Hub; `0` duplicate Zenodo `conceptdoi`s; `0` `MIRROR_OF_KAGGLE` matches against the 10 Kaggle Tier B slugs).
- **Tier A (strict metadata-verified):** **`0`** *(none explicitly state ALL of: 16-el circular + `10–100 kHz` + empty-tank ref + ground-truth labels/geometry + open license inside JSON metadata alone)*.
- **Tier B\* (top-priority Tier A prospects pending PDF/archive verification):** **`3`** (all Zenodo `cc-by-4.0`: `14833292`, `18440110`, `24120439`).
- **Tier B (proxy / mesh / benchmark / multi-freq BioZ):** **`30`** (`29` Zenodo + `1` Hugging Face `hongxi/eit_ct`).
- **Excluded:** **`135`** (`24` Zenodo + `111` Hugging Face Hub).

**Hugging Face Excluded (`111`):**
- `72` username/substring collisions (`eitan*`, `eitoi*`, `eitri*`)
- `17` NLP/audio/org acronym collisions (`EiTB`, `EIT-NLP`, `Eitaa`, `EIT_TTS`)
- `8` `'cole'` substring collisions (`COLE-public`, `COLE-Ricoh`, etc.)
- `3` robotics impedance control (`DTTD3_Impedance`, `ImpedanceMimic`, `trlc_tshirt_folding_impedance`)
- `2` `EIT-1M` (EEG-Image-Text acronym collision)
- `2` mechanical insertion impedance
- `2` gated + off-domain (`EitanSomething/*`, `Kppwdfgu1/*`)
- `1` gated (`manual`) + plant stem bioimpedance (`haydar175/Plants-bioimpedance-stress`)
- `1` `EITL` audio acronym collision
- `1` Li-ion battery impedance (`bsebench-org/indiana-liion-impedance-soc-2022-raw`)
- `1` empty repo (`cocoaholic/eitdataset`, `tree=None`, `0` files)
- `1` image-only `.tif` files (`g19-f/Group_15_impedance_images`, `216` images, `267 MB`, no README/license)

**Zenodo Excluded (`24`):**
- `4` non-biomedical plant/crop/karst ERT (`260087`, `11085704`, `14780503`, `6908522`)
- `3` industrial/robotics/generic PDE (`21773393` bubble column `5.71 GB`, `7005396` robotic skin `7.27 GB`, `23551711` IGNO PDE `1.01 GB`)
- `5` out-of-scope thorax/porcine/veterinary large or incomplete (`575863` `27.1 GB`, `1145751` `32.7 GB`, `14779514` equine `9.34 GB`, `20227136` equine `3.56 GB`, `14779620` dolphin `114 MB`)
- `2` restricted access / `0` files (`17475640` BIA clinical tabular, `18444815` wrist-worn hand-pose EIT)
- `2` cardiac catheter/patch non-belt (`10726486` `2.32 GB`, `10727271` 4-el Lasso `14.6 kHz` `2.34 GB`)
- `2` schematics/circuits only (`5040246` LTspice `.asc`, `5898565` 16-el BOM/Gerber — note useful for Phase 4 HW)
- `2` out-of-band microwave (`18779564` `1–4 GHz`, `20395829` microwave breast phantom)
- `1` planar skin tattoo patch EIT32 (`10888808` `3.24 GB`)
- `1` image-only RGB YOLO (`17001321`, `40` images, no raw voltages)
- `1` respiratory summary xlsx/txt + `cc-by-nc-nd-4.0` (`14939011`)
- `1` non-scientific PDF book (`19496522`)

*(Wait: counting above `4+3+5+2+2+2+2+1+1+1+1 = 24` exact!)*

---

## 4. Detailed Triage Table — Top 16 Priority Tier B\* / Tier B Candidates

All rows below have `MIRROR_OF_KAGGLE = NO`. `contact_z` is `UNKNOWN` unless explicitly noted (`N/A` for meshes). Sizes report SI (`MB`/`GB`) and binary (`MiB`/`GiB`).

| Tier | Platform / ID / DOI | Title (Year) | License / Access | Total Size (SI / Binary) | Formats | Freq | `N_el` | Empty-Tank Ref | Recommended Role & Caveats |
|---|---|---|---|---|---|---|---|---|---|
| **Tier B\*** | Zenodo `14833292`<br>`10.5281/zenodo.14833292` | *Time-Diff & Freq-Diff EIT Dataset from Tank Experiments* (`2025`) | `cc-by-4.0` / `open` | `1,094.20 MB` (`1,043.51 MiB`)<br>*(small files: `v0.pkl` 2.35 KB, `noise.pkl` 3.62 MB, PDF 5.13 MB)* | `.pdf`, `.pkl` | `UNKNOWN` (`fdEIT` stated; Hz in PDF) | `UNKNOWN` (in PDF) | **`YES`** (`v0.pkl` present; verify in PDF) | **#1 fdEIT prospect.** Verify `N_el`, freq band & pickle safety via PDF first. `pla_target.pkl` (497 MB) & `potato_target.pkl` (589 MB) wait for Stage 1C-B/Colab. |
| **Tier B\*** | Zenodo `24120439`<br>`10.5281/zenodo.24120439` | *Open EIT data from phantoms w/ moderate contrast (KIT4 & KIT5)* (`2026`) | `cc-by-4.0` / `open` | `210.63 MB` (`200.87 MiB`)<br>*(`AgarCylinderPhantom.zip` 12.48 MB, `HeadPhantom.zip` 151.38 MB, README 3.5 KB)* | `.md`, `.pdf`, `.xlsx`, `.zip` | `UNKNOWN` (in README/PDF) | `UNKNOWN` (in README/PDF) | `UNKNOWN` (in README/PDF) | **#1 Head + moderate-contrast phantom.** KIT5 head w/ & w/o resistive skull (ICH) + KIT4 agar cylinder + meshes & Jacobians. Check `README.md` + PDFs first! |
| **Tier B\*** | Zenodo `18440110`<br>`10.5281/zenodo.18440110` | *EIT dataset with MAX30009 and ADG706* (`2026`) | `cc-by-4.0` / `open` | `1,424.82 MB` (`1,358.81 MiB`)<br>*(single `.zip`)* | `.zip` | **`49.984 kHz`** (single-freq) | **`16`** | `UNKNOWN` (tdEIT stated) | **Strong 16-el `50 kHz` match** (200k EIDORS sims + 79 real frames, MAX30009 HW!). Single zip **`> 1 GB`** — defer to Colab/selective Phase 3B. |
| **Tier B** | Zenodo `10986692`<br>`10.5281/zenodo.10986692` | *Kuopio Tomography Challenge 2023 (KTC 2023, v3)* (`2024`) | `cc-by-4.0` / `open` | `6.24 MB` (`5.95 MiB`)<br>*(`EvaluationData_full.zip` 599 KB, `Codes_Python.zip` 3.20 MB)* | `.zip` (`.mat` inside) | `UNKNOWN` | `UNKNOWN` (not in metadata) | **`YES`** (5th train phantom = water-only) | Tiny, canonical real cylindrical tank benchmark w/ conductive/resistive inclusions + Python FEM solver. Ideal Stage 1C-B check. |
| **Tier B** | Zenodo `1203914`<br>`10.5281/zenodo.1203914` | *2D electrical impedance tomography dataset (FIPS)* (`2017`) | `cc-by-4.0` / `open` | `23.61 MB` (`22.52 MiB`)<br>*(`data_mat_files.zip` **406 KB**, `LoadData.m` 1.4 KB)* | `.m`, `.zip`, `(noext)` | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` | Tiny real 2D circular saline tank (38 `.mat` files, conductive & resistive targets). Exclude `target_photos.zip` (23.2 MB) if unneeded. |
| **Tier B** | Zenodo `16838`<br>`10.5281/zenodo.16838` | *EIT data of a human arm* (`2009`; 1981 rec.) | `cc-by-sa-4.0` / `open` | `7.55 MB` (`7.20 MiB`)<br>*(`Rods_arm_1981.xls` **19.5 KB**)* | `.pdf`, `.shtml`, `.xls` | `UNKNOWN` | **`16`** | **`YES`** (uniform saline mould) | Historic 16-el real human arm (104 adj pairs + reciprocal) w/ saline ref. Tiny single-subject sanity check only. |
| **Tier B** | Zenodo `25520786`<br>`10.5281/zenodo.25520786` | *Noninvasive EBI Recordings from Peripheral Arteries + ECG/PPG* (`2026`) | `cc-by-4.0` / `open` | `34.87 MB` (`33.26 MiB`) | `.zip` (`.txt` inside) | **`50, 100, 500, 1000 kHz`** | `UNKNOWN` (non-EIT) | `N/A` (time-series) | Real human arm/wrist/leg/neck multi-freq EBI (mag Ω + phase °, overlaps `50/100 kHz`), 1 volunteer. Great complement to `liuxx012`! |
| **Tier B** | Zenodo `3888381`<br>`10.5281/zenodo.3888381` | *WWU DUNEuro reference data set (EEG/MEG)* (`2020`) | `odc-by` / `open` | `1,199.99 MB` (`1,144.40 MiB`)<br>*(`realistic_tet_mesh_6c.msh` 250.95 MB)* | `.msh`, `.zip` | `N/A` (mesh) | `N/A` | `N/A` | **Best Phase 3B head mesh:** 6-compartment T1/T2-MRI Gmsh mesh (scalp, skull compacta/spongiosa, CSF, GM, WM; 885k nodes). |
| **Tier B** | Zenodo `1313709`<br>`10.5281/zenodo.1313709` | *Neonate head mesh for EIT - coarse* (`2018`) | `cc-by-4.0` / `open` | `18.31 MB` (`17.47 MiB`) | `.gz` (`.tar.gz`) | `N/A` (mesh) | `UNKNOWN` | `N/A` | Lightweight ready-made EIT head mesh (`EIT-team/Mesher`). Phase 3B geometry check. |
| **Tier B** | Zenodo `1302331`<br>`10.5281/zenodo.1302331` | *Brain Haemorrhage Detection SVM w/ EIT Frames* (`2018`) | `cc-by-4.0` / `open` | `484.05 MB` (`461.62 MiB`)<br>*(`ReadMe.rtf` 3.77 KB)* | `.rtf`, `.zip` | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` | Direct prior study on **binary brain haemorrhage detection** (head/brain/lesion STLs + phantom frames + EIDORS). |
| **Tier B** | Zenodo `20937062`<br>`10.5281/zenodo.20937062` | *BREIT: Multi-Frequency 3D EIT Brain Stroke* (`2026`) | `cc-by-4.0` / `open` | `12,611.70 MB` (`12,027.45 MiB`)<br>*(`breit-pkls-pat-v1.tar` 121.2 MB)* | `.tar`, `.txt` | `Multi-freq` (Hz `UNKNOWN`) | `UNKNOWN` | `UNKNOWN` | **`> 1 GB` total.** ISLES/IXI/UCLH derived tetrahedral head meshes + pretrained 3D mfEIT models. Phase 3B Colab only. |
| **Tier B** | Zenodo `7192883`<br>`10.5281/zenodo.7192883` | *Experimental EIT Data Set (SpectraEIT-Kit)* (`2023`) | `cc-by-4.0` / `open` | `50.25 MB` (`47.92 MiB`)<br>*(`circle_petg.csv` 9.23 MB, JSON 37 KB)* | `.csv`, `.json`, `.pdf` | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` | Small CSV tank phantom (circle/square/triangle PETG targets). |
| **Tier B** | Zenodo `8133612`<br>`10.5281/zenodo.8133612` | *Extensive 2D Watertank Objects (ScioSpec)* (`2023`) | `cc-by-4.0` / `open` | `6,795.46 MB` (`6,480.66 MiB`) | `.zip` | `UNKNOWN` | **`16`** | `UNKNOWN` | **`> 1 GB`.** >125k real 16-el saline tank samples (adj+opp). Colab only. |
| **Tier B** | Zenodo `4475417`<br>`10.5281/zenodo.4475417` | *Thorax shaped tank EIT* (`2021`) | **`other-at`** / `open` | `1.72 MB` (`1.64 MiB`) | `.zip` | `UNKNOWN` | **`16`** | `UNKNOWN` | Tiny 16-el tank; caveat: custom `other-at` license & incomplete docs. |
| **Tier B** | Zenodo `15671146`<br>`10.5281/zenodo.15671146` | *EIT Signal Quality & Recon Metrics* (`2025`) | `cc-by-4.0` / `open` | `61.08 MB` (`58.25 MiB`) | `.csv`, `.m`, `.py`, `.pdf`, imgs | **`10 kHz, 50 kHz`** | `UNKNOWN` (16 in filename) | `UNKNOWN` | Mostly plots/PDFs + tiny summary metric CSVs (PSNR/THD/SNR across 5 recon methods). |
| **Tier B** | HF `hongxi/eit_ct` | `hongxi/eit_ct` (`2025`) | **`UNKNOWN`** / `open` | `62.08 MB` (`59.21 MiB`) | `.parquet`, `.md` | `UNKNOWN` | `16?` (`[1,16,16]`) | `UNKNOWN` | Only non-empty EIT-named HF repo (5,569 rows: `voltage [1,16,16]`, `image [1,128,128]`, `mask [1,32,32]`). **No license, no README description, unknown provenance.** |

*Remaining 17 lower-priority Tier B Zenodo records (full details in `tier_ab_candidates.csv`):* `17109971` (49.6 MB, 16-el NDE), `18988813` (33.0 MB, 16-el NDE), `19558489` (39.8 MB, US-EIT layered tissue), `10801591` (115 MB, sim circular targets), `22873415` (50.5 MB, AnatoEIT 328-ch pulmonary), `24502396` (2.45 GB, SISMET epithelial EIS `1.3 Hz–16.35 kHz`), `4959200` (353 MB, Zubal 3D head mesh; ignore 1 GHz dielectric txt), `24344555` (708 MB, Mayo LBNP Sentec EIT + ScioSpec), `4783547` (7.07 GB, Load_data test incl. `MultiFreq_missingstart-BV.mat`), `1199523` (47.2 GB, UCLH Stroke Subjects), `1215676` (21.2 GB, UCLH Stroke Radiology), `4453756` (572 MB, thorax EIDORS sim), `13847654` (771 MB, porcine ALI), `838294` (147 MB, cardiac thorax), `7796666` (213 MB, respiratory `.get`), `10838421` (20.1 GB, 3D watertank 32/64-el), `24820249` (1.19 MB, ML phantom permittivity).

**Gap #3 Note (Verified Dielectric Tables `10–100 kHz`):** Neither Zenodo nor HF returned an open raw Gabriel/IT'IS `10–100 kHz` lookup table (`18779564` is `1–4 GHz` only; `4959200` is `1 GHz` only). Therefore `configs/dielectric_params.json`'s 12 dual-frequency slots must still be populated directly from peer-reviewed primary sources (e.g., Gabriel et al. 1996 / IT'IS Foundation database).

---

## 5. Stage 1C-B Recommendation (≤ 5 Small, Open-Licensed Files First)

Do **not** download any `> 1 GB` archive locally. For a fast, high-ROI **Stage 1C-B** inspection (~`26 MB` total, all `CC BY 4.0` / `CC BY-SA 4.0`), inspect these 5 targets first:

1. **Zenodo `24120439` (KIT4/KIT5, `cc-by-4.0`)** — `README.md` (`3.5 KB`), `KIT4AgarCylinderTank_DataTracking.pdf` (`123 KB`), `KIT5HeadTank_DataTracking.pdf` (`603 KB`), and `AgarCylinderPhantom.zip` (`12.48 MB`) — **`13.21 MB`**. *(Follow up with `HeadPhantom.zip` `151.38 MB` if README confirms clean moderate-contrast skull/ICH format!)*
2. **Zenodo `14833292` (fdEIT/tdEIT tank, `cc-by-4.0`)** — `Dataset_Description.pdf` (`5.13 MB`), `v0.pkl` (`2.35 KB`), and `noise.pkl` (`3.62 MB`) — **`8.75 MB`**. *(Read PDF first to verify `N_el`, frequencies, and pickle structure; use a restricted/safe inspection before loading `.pkl`!)*
3. **Zenodo `10986692` (KTC 2023 v3, `cc-by-4.0`)** — `EvaluationData_full.zip` (`599 KB`) + `Codes_Python.zip` (`3.20 MB`) — **`3.80 MB`**. *(Water-only reference confirmed.)*
4. **Zenodo `1203914` (FIPS 2D circular saline tank, `cc-by-4.0`)** — `data_mat_files.zip` (`406 KB`) + `LoadData.m` (`1.4 KB`) — **`0.41 MB`**.
5. **Choose ONE based on priority:**
   - **Real 16-el arm EIT w/ saline ref:** Zenodo `16838` `Rods_arm_1981.xls` (`19.5 KB`, `cc-by-sa-4.0`), **OR**
   - **Real human 50/100 kHz limb/artery EBI drift:** Zenodo `25520786` `Logs_from_peripheral_artery_EBI_PPG_ECG.zip` (`34.87 MB`, `cc-by-4.0`).

**Explicit Defer / Caution List:**
- **`> 1 GB` (Colab Phase 3B only if needed):** `18440110` (`1.42 GB`), `14833292` target `.pkl`s (`1.09 GB` total), `3888381` (`1.20 GB`; `.msh` alone is `251 MB`), `20937062` (`12.61 GB`), `24502396` (`2.45 GB`), `8133612` (`6.80 GB`), `4783547` (`7.07 GB`), `10838421` (`20.15 GB`), `1199523` (`47.16 GB`), `1215676` (`21.23 GB`).
- **Restricted / gated / unknown license:** Zenodo `17475640` (`restricted`), `18444815` (`restricted`), `4475417` (`other-at`), HF `haydar175/Plants-bioimpedance-stress` (`gated:manual`), HF `hongxi/eit_ct` (`UNKNOWN` license/provenance), HF `g19-f/Group_15_impedance_images` (`UNKNOWN` license).

---

## 6. Compliance Confirmation

- Zero dataset payload files downloaded (only JSON API metadata responses + 1 tiny `708 B` HF `README.md` inside `raw_hf/trees/hongxi__eit_ct.json`).
- Zero secrets, tokens, or credentials read (`~/.kaggle/credentials.json`, `~/.cache/huggingface/token`, etc.).
- Zero modifications to `stage1a/`, `stage1a_broad/`, `stage1b/`, `stage2a/`, `stage2b/`, `stage3a/`, `src/`, `configs/`, `notebooks/`, `.venv_eit/`, or `eit_audit/progress.md`.
- Zero Git commands executed.
