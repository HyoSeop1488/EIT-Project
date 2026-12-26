# Stage 1A-Broad Report — Wide Read-Only Kaggle Sweep (EIT / ERT / mfEIT / EIS / Dielectric)

- **Environment / CLI:** `LOCAL_MACHINE` | `Kaggle CLI 2.2.6` (run outside sandbox due to `~/.config/kaggle` read-only + network) | Python parsing inside sandbox.
- **Read-Only & Security Compliance:** Zero dataset/competition downloads, zero notebook pulls, zero `.ipynb` edits, zero package installs, zero secret/credential file reads. Stage 1A directory (`./eit_audit/stage1a/`) untouched.
- **Baseline Restored (Step 0):** Loaded exact `19` previously seen slugs from `./eit_audit/stage1a/candidates_table.csv` (`prev_slugs.json`).
- **Key CLI 2.2.6 Pagination Discovery:** `kaggle datasets list` silently ignores `--page-size 200` and caps at **20 rows/page** (`CAPPED_AT_20`). Empirical check on `"EIT"` returned 20 rows on page 1 and 1 hidden row (`abdulhadsuyuf/bracets`) on page 2. By contrast, `kaggle search -t dataset --page-size 200` **honors** larger page sizes (returned 21, 22, 23, 25, and 100 rows). Stage 1A was unaffected (max 10 hits/query). All 5 `CAPPED_AT_20` queries below were automatically followed with `--sort-by votes -p 1`, `-p 2..` pagination, and `kaggle search -t dataset --page-size 200`.

---

## 1. Coverage & Truncation Table

### Step 1 — 36 `kaggle datasets list` Queries (Buckets A–E)

All 36 calls returned `rc=0`. Column `First-Seen New` counts strictly NEW slugs (not in Stage 1A's 19 `prev_slugs` and not already counted in an earlier query row), so the column sums exactly to **`199`**. `New vs 1A` counts all slugs in that query absent from Stage 1A (may overlap across queries).

| ID | Bkt | Query | P1 Hits | Cap Status | Follow-ups (cap-bypass) | Uniq Total | New vs 1A | First-Seen New | Raw File (`raw_queries/`) |
|---|---|---|---:|---|---|---:|---:|---:|---|
| Q01 | A | `"EIT"` | 20 | `CAPPED_AT_20` | `votes_p1:20, default_p2:1, search_dataset_200:21` | 21 | 18 | 18 | `q01_eit.csv` |
| Q02 | A | `"impedance tomography"` | 4 | NO | - | 4 | 0 | 0 | `q02_impedance_tomography.csv` |
| Q03 | A | `"tomography phantom"` | 4 | NO | - | 4 | 3 | 3 | `q03_tomography_phantom.csv` |
| Q04 | A | `"boundary voltage"` | 7 | NO | - | 7 | 7 | 7 | `q04_boundary_voltage.csv` |
| Q05 | A | `"conductivity reconstruction"` | 2 | NO | - | 2 | 2 | 2 | `q05_conductivity_reconstruction.csv` |
| Q06 | A | `"inverse problem tomography"` | 0 | NO | - | 0 | 0 | 0 | `q06_inverse_problem_tomography.csv` |
| Q07 | B | `"electrical resistance tomography"` | 2 | NO | - | 2 | 2 | 2 | `q07_electrical_resistance_tomography.csv` |
| Q08 | B | `"ERT"` | 20 | `CAPPED_AT_20` | `votes_p1:20, default_p2:3, search_dataset_200:23` | 23 | 23 | 21 | `q08_ert.csv` |
| Q09 | B | `"electrical resistivity tomography"` | 1 | NO | - | 1 | 1 | 0 | `q09_electrical_resistivity_tomography.csv` |
| Q10 | B | `"electrical capacitance tomography"` | 0 | NO | - | 0 | 0 | 0 | `q10_electrical_capacitance_tomography.csv` |
| Q11 | B | `"magnetic induction tomography"` | 0 | NO | - | 0 | 0 | 0 | `q11_magnetic_induction_tomography.csv` |
| Q12 | C | `"bio-impedance"` | 2 | NO | - | 2 | 2 | 2 | `q12_bio_impedance.csv` |
| Q13 | C | `"impedance spectroscopy"` | 12 | NO | - | 12 | 9 | 8 | `q13_impedance_spectroscopy.csv` |
| Q14 | C | `"dielectric spectroscopy"` | 3 | NO | - | 3 | 0 | 0 | `q14_dielectric_spectroscopy.csv` |
| Q15 | C | `"electrical impedance"` | 20 | `CAPPED_AT_20` | `votes_p1:20, default_p2:2, search_dataset_200:22` | 22 | 11 | 11 | `q15_electrical_impedance.csv` |
| Q16 | C | `"complex impedance"` | 6 | NO | - | 6 | 6 | 4 | `q16_complex_impedance.csv` |
| Q17 | C | `"tissue conductivity"` | 2 | NO | - | 2 | 2 | 2 | `q17_tissue_conductivity.csv` |
| Q18 | C | `"Cole-Cole"` | 20 | `CAPPED_AT_20`* | `votes_p1:20, p2..p5:20 ea, search_dataset_200:100` | 103 | 102 | 100 | `q18_cole_cole.csv` |
| Q19 | C | `"tissue dielectric"` | 1 | NO | - | 1 | 1 | 1 | `q19_tissue_dielectric.csv` |
| Q20 | C | `"bioZ"` | 2 | NO | - | 2 | 1 | 1 | `q20_bioz.csv` |
| Q21 | C | `"impedance measurement"` | 20 | `CAPPED_AT_20` | `votes_p1:20, default_p2:5, search_dataset_200:25` | 25 | 18 | 8 | `q21_impedance_measurement.csv` |
| Q22 | D | `"brain EIT"` | 1 | NO | - | 1 | 1 | 0 | `q22_brain_eit.csv` |
| Q23 | D | `"head EIT"` | 0 | NO | - | 0 | 0 | 0 | `q23_head_eit.csv` |
| Q24 | D | `"stroke EIT"` | 0 | NO | - | 0 | 0 | 0 | `q24_stroke_eit.csv` |
| Q25 | D | `"lung EIT"` | 1 | NO | - | 1 | 0 | 0 | `q25_lung_eit.csv` |
| Q26 | D | `"thoracic EIT"` | 1 | NO | - | 1 | 0 | 0 | `q26_thoracic_eit.csv` |
| Q27 | D | `"limb impedance"` | 1 | NO | - | 1 | 1 | 1 | `q27_limb_impedance.csv` |
| Q28 | D | `"tumor impedance"` | 0 | NO | - | 0 | 0 | 0 | `q28_tumor_impedance.csv` |
| Q29 | D | `"edema impedance"` | 0 | NO | - | 0 | 0 | 0 | `q29_edema_impedance.csv` |
| Q30 | D | `"skin impedance"` | 8 | NO | - | 8 | 7 | 7 | `q30_skin_impedance.csv` |
| Q31 | D | `"medical impedance"` | 2 | NO | - | 2 | 1 | 1 | `q31_medical_impedance.csv` |
| Q32 | E | `"EIDORS"` | 0 | NO | - | 0 | 0 | 0 | `q32_eidors.csv` |
| Q33 | E | `"pyEIT"` | 0 | NO | - | 0 | 0 | 0 | `q33_pyeit.csv` |
| Q34 | E | `"KTC2023"` | 0 | NO | - | 0 | 0 | 0 | `q34_ktc2023.csv` |
| Q35 | E | `"Kuopio tomography"` | 0 | NO | - | 0 | 0 | 0 | `q35_kuopio_tomography.csv` |
| Q36 | E | `"BRACETS"` | 2 | NO | - | 2 | 1 | 0 | `q36_bracets.csv` |

*\*Note on Q18 (`"Cole-Cole"`): `datasets list` hit 20/page through `p5`; `kaggle search -t dataset --page-size 200` returned `100` rows with no `Next Page Token` (union = 103 unique slugs: 1 Stage 1A, 2 already seen in Q03/Q15, and 100 Q18-only slugs verified to have 0 EIT/EIS/impedance/tomography keywords — pure `"cole"` substring noise).*

### Step 2 — 10 `kaggle search` Calls (`--csv --page-size 200`)

All 10 calls returned `rc=0`. Zero dataset deltas vs Step 1 (`S01..S04` matched `Q02/Q13/Q07/Q14` identically in both directions).

| ID | Type | Query | Raw Hits | `CAPPED_AT_200` | First-Seen New | Raw File (`raw_queries/`) |
|---|---|---|---:|---|---|---|
| S01 | `dataset` | `"impedance tomography"` | 4 | NO | 0 | `s01_dataset_impedance_tomography.csv` |
| S02 | `dataset` | `"impedance spectroscopy"` | 12 | NO | 0 | `s02_dataset_impedance_spectroscopy.csv` |
| S03 | `dataset` | `"electrical resistance tomography"` | 2 | NO | 0 | `s03_dataset_electrical_resistance_tomography.csv` |
| S04 | `dataset` | `"dielectric spectroscopy"` | 3 | NO | 0 | `s04_dataset_dielectric_spectroscopy.csv` |
| S05 | `notebook` | `"electrical impedance tomography"` | 1 | NO | N/A | `s05_notebook_electrical_impedance_tomography.csv` |
| S06 | `notebook` | `"bioimpedance spectroscopy"` | 0 | NO | N/A | `s06_notebook_bioimpedance_spectroscopy.csv` |
| S07 | `notebook` | `"EIDORS"` | 0 | NO | N/A | `s07_notebook_eidors.csv` |
| S08 | `notebook` | `"pyEIT"` | 2 | NO | N/A | `s08_notebook_pyeit.csv` |
| S09 | `competition` | `"impedance"` | 0 | NO | N/A | `s09_competition_impedance.csv` |
| S10 | `competition` | `"tomography"` | 0 | NO | N/A | `s10_competition_tomography.csv` |

---

## 2. Notebooks & Competitions Signal Summary (No Code/Data Pulled)

Dates and linked-dataset checks were obtained read-only via `kaggle kernels list` (saved in `raw_queries/kernels_meta_*.csv` and `kernels_linked_*.csv`).

| Source | Ref / Slug | Title | Author / Owner | Votes | Last Run | Signal / Dataset Clue |
|---|---|---|---|---:|---|---|
| S05 + linked | `mpwolke/eletrical-impedance-tomography` | Eletrical Impedance Tomography | Marília Prata | 22 | `2023-01-30` | Linked to known Stage 1A dataset `scaomath/eletrical-impedance-tomography-dataset`. |
| linked | `scaomath/partial-differential-equation-augmented-eit-data` | Partial Differential Equation-augmented EIT data | Shuhao Cao | 12 | `2023-01-31` | Author's notebook on `scaomath/eletrical-impedance-tomography-dataset`. |
| linked | `eehernandez/eit-sample-loading` | EIT - Sample Loading | Eduin Hernandez | 1 | `2025-06-20` | Author's loader notebook for `eehernandez/eit-signal-reconstruction` (useful reference in Stage 1B). |
| linked | `hungquangdang/train-profact` / `hungdaqq1/train-eitlnet-casia1` | Train ProFact / train EITLNet CASIA1 | Hung Quang Dang / hungdaqq1 | 1 / 1 | `2024-09-21` / `2024-09-16` | Confirms `hungquangdang/eitl-data` is **image tampering localization** (CASIA1), NOT EIT. |
| S08 | `tina1472/transfertomesh` | TransferToMesh | tina | 0 | `2023-06-26` | Matches `pyEIT` query; attached datasets `UNVERIFIED` (not pulled). |
| S08 | `swapnonilsarkar/fork-of-fork-of-fork-of-notebook53c53f31cd-7f9efc` | Fork of Fork of Fork of notebook53c53f31cd  7f9efc | SWAPNONIL SARKAR | 0 | `2026-10-23` | Matches `pyEIT` query; attached datasets `UNVERIFIED` (not pulled). |
| S06, S07, S09, S10 | *(none)* | *(0 matches)* | - | - | - | Zero Kaggle notebooks for `bioimpedance spectroscopy`/`EIDORS`; zero Kaggle competitions for `impedance`/`tomography`. |

Linked-kernel checks for `abdulhadsuyuf/bracets` and `sphiaguo/eitlnet-train-datasets` returned `Not found` (0 public kernels).

---

## 3. NEW Categorized Dataset Candidates (199 Strictly NEW Slugs)

Full structured fields for all `199` NEW slugs are saved in `./eit_audit/stage1a_broad/broad_candidates_table.csv`.
**Stage 1A reference (not re-audited):** Stage 1A already cataloged `0` Tier A and `4` Tier B slugs: `eehernandez/eit-signal-reconstruction` (`3.23 GB`), `scaomath/eletrical-impedance-tomography-dataset` (`43.38 GB`), `tarktunataalt/breast-tissue-impedance-measurements` (`8.48 KB`), and `ukveteran/breast-tissue-data-set` (`29.62 KB`).

### NEW Tier A — Direct / High-Potential Candidates

**None found (0 datasets).** None of the 199 newly discovered Kaggle datasets provide raw 1D cranial/head or extremity/soft-tissue fdEIT boundary voltages (16-electrode circular belt, 10–100 kHz) or raw multi-frequency complex tissue EIS overlapping 10–100 kHz with Normal vs Anomaly labels.

### NEW Tier B — Expanded Proxy / Benchmark Candidates (6 datasets)

1. **`paulopinheiro/fem-simulation`** — *"FEM ERT forward Simulation"*
   - **Stats:** `lastUpdated`: `2022-04-10` | Archive: `21,610,064` B (`21.6 MB`) | Uncompressed: `94,774,875` B (`94.8 MB`, 13 files, NOT truncated) | License: `unknown` | Usability: `0.5882` | Votes: `1` | Downloads: `160`
   - **Files:** `ERTForward.py` (`8,847` B), `Voltages.csv` (`58,584,064` B), `Maps.csv` (`36,056,064` B), `TestVoltages.csv` (`20,804` B), `TestMaps.csv` (`51,204` B), `ReferenceVoltages.csv` (`5,408` B), `ReferenceTestVoltages.csv` (`5,408` B), `ReferenceMaps.csv` (`3,328` B), `ReferenceTestMaps.csv` (`13,312` B), `MeshNodes.csv` (`4,207` B), `MeshElements.csv` (`1,218` B), `TestMeshNodes.csv` (`15,019` B), `TestMeshElements.csv` (`5,992` B).
   - **Verified Metadata Quotes:** Modality: **Synthetic FEM ERT**. Electrode count: **16** (`"16 electrode simulation using the adjacent current injection protocol with adjacent voltage measurements"`). Size/labels: `"11520 simulations, 208 voltage measurements per map"`, `"128 elements per map"`, contrast ratio `"1:150-200"`. Frequency: **`UNVERIFIED`** (DC/single-freq ERT implied). Circular mesh geometry: **`UNVERIFIED`** until `MeshNodes.csv`/`ERTForward.py` are inspected.
   - **Proxy Value:** Smallest, cleanest exact **16-electrode adjacent-adjacent (208-measurement)** numerical boundary-voltage dataset on Kaggle, with reference baseline files and generator code.

2. **`abdulhadsuyuf/bracets`** — *"BRACETS"*
   - **Stats:** `lastUpdated`: `2026-11-08` | Archive: `4,826,689,400` B (`4.83 GB`) | Page-1 listed: `392,311,654` B (`392.3 MB`, **TRUNCATED** at 200 files) | License: `unknown` | Usability: `0.1176` | Votes: `0` | Downloads: `0`
   - **Files (page 1 only):** `57 .eit` files (`369,459,892` B; `5,313,120`–`9,768,132` B each, e.g. `BRACETS/Data/01/EIT/01_20210915103111.eit` `6,598,512` B) + `143 .wav` files (`22,851,762` B, e.g. `BRACETS/Data/01/Sound/BELL/01_01_PBL.wav` `160,046` B), spanning folders `01`..`06` on page 1.
   - **Verified Metadata:** Description is empty (`""`). Electrode count, excitation frequency, hardware format of `.eit`, and exact diagnostic labels are all **`UNVERIFIED`**.
   - **Proxy Value:** Standalone upload containing **real-human thoracic `.eit` binary recordings** (which were NOT visible across 1,200 `.wav` entries checked in Stage 1A's `yashanathaniel/asthma-respiratory-dataset`). Chest/respiratory is secondary scope and license is `unknown`, so inspect a single `.eit` file first in Stage 1B to test parser compatibility.

3. **`liuxx012/sport-activity-datasets-imu-and-bio-impedance`** — *"Sport Activity Datasets (IMU and bio-impedance"*
   - **Stats:** `lastUpdated`: `2024-12-16` | Archive: `47,410,570` B (`47.4 MB`) | Page-1 listed: `156,055,834` B (`156.1 MB`, **TRUNCATED** at 200 files) | License: `CC BY-NC 4.0` | Usability: `0.4375` | Votes: `0` | Downloads: `233`
   - **Files (page 1 only):** `199 .csv` (`FitnessActivityDataset/P0/day0/eis_imu_raw_data_arm_0.csv` `856,014` B, `leg_0_mo.csv` `965,118` B, ... through `P9/day4/`) + `1 .txt` (`FitnessActivityDataset/P6/luo.txt`, `0` B).
   - **Verified Metadata:** Human **extremity (arm and leg)** wearable bio-impedance + IMU time series (PerCom 2024, *iMove*, Liu et al. 2024; 10 volunteers, 5 days, 6 fitness activities). Electrode count, excitation frequency, and CSV columns (despite `eis_` filename prefix) are **`UNVERIFIED`**. Labels are fitness activities, not Normal vs Anomaly.
   - **Proxy Value:** Only **real human arm/leg BioZ/EIS** dataset found across all 218 Kaggle datasets — ideal for extremity motion-artifact/noise benchmarking.

4. **`saideepaak/impedence`** — *"Impedence"*
   - **Stats:** `lastUpdated`: `2026-03-15` | Archive: `14,489,677` B (`14.5 MB`) | Uncompressed: `62,447,228` B (`62.4 MB`, 1 file, NOT truncated) | License: `CC0-1.0` | Usability: `0.4118` | Votes: `0` | Downloads: `3`
   - **Files:** `skin_impedance_infected_region_8nodes.csv` (`62,447,228` B).
   - **Verified Metadata:** Simulated human skin impedance (`"5-minute recording"`, `"Sampling Frequency: 2000 Hz (2 kHz)"`, `"Total Samples: 600,000"`, `"Signal Range: 0–255 (8-bit ADC scale)"`, `"early detection of skin abnormalities such as infections or lesions"`). **Internal contradiction:** description states `"25-node electrode grid"` while filename says `8nodes`. Excitation frequency and column labels: **`UNVERIFIED`**.
   - **Proxy Value:** Low-priority synthetic skin-abnormality proxy (`CC0-1.0`). Duplicate `saideepaak/infected-impedance` (identical bytes/filename/desc, `unknown` license) excluded.

5. **`yutingpei/cole-dataset`** — *"Cole Dataset"*
   - **Stats:** `lastUpdated`: `2026-09-09` | Archive: `56,303` B (`56.3 KB`) | Uncompressed: `66,741` B (`66.7 KB`, 5 files, NOT truncated) | License: `CC-BY-NC-SA-4.0` | Usability: `0.4118` | Votes: `1` | Downloads: `13`
   - **Files:** `data/example/metadata.csv` (`2,070` B), `responses_preview.csv` (`10,034` B), `train.npz` (`40,237` B), `val.npz` (`7,164` B), `test.npz` (`7,236` B).
   - **Verified Metadata:** Synthetic 1D horizontally layered **Cole–Cole complex impedance** model (geoelectric / induced polarization, layers `5–200 m` — **non-biomedical**), `"20 logarithmically spaced frequency points between 0.001 and 8192 Hz"` (just below 10–100 kHz), noisy + noise-free responses with `"1%–3%"` Gaussian noise and ground-truth `(rho, m, tau, c, h)` parameters.
   - **Proxy Value:** Tiny (`56.3 KB`) complex-impedance + controlled-noise / Cole–Cole inversion benchmark (strictly methodological; geoelectric domain).

6. **`arnoldodiazramirez/damage-in-composite-laminates-using-ert`** — *"Damage in Composite Laminates using ERT"*
   - **Stats:** `lastUpdated`: `2022-11-30` | Archive: `3,011,054` B (`3.01 MB`) | Uncompressed: `4,727,600` B (`4.73 MB`, 7 files, NOT truncated) | License: `unknown` | Usability: `0.5294` | Votes: `0` | Downloads: `77`
   - **Files:** 6 `.xlsx` (`3var_DOE_*.xlsx`, `7var_DOE_*.xlsx`, `7var_DOE_04904s_Noise.xlsx`, `7var_DOE_0904s_Noise.xlsx`) + `readme.rtf` (`10,790` B).
   - **Verified Metadata:** Synthetic ERT electrical resistance variations for composite laminate cracking/delamination (DOI `10.1155/2023/1675867`). Non-biomedical SHM domain; electrode count, frequency, and column labels **`UNVERIFIED`** (`readme.rtf` not opened).
   - **Proxy Value:** Small ERT anomaly + `_Noise.xlsx` proxy benchmark.

### Pre-filtered / Excluded Summary (193 NEW Slugs; 0 Deferred — Audited 25 ≤ 30)

- **Flagged Non-Biomedical Geophysics / Soil-Aquifer ERT (1, audited — kept visible per protocol):**
  - `robustus/4d-ert-monitoring` — *"4D Temperature Monitoring with BEL"* (`797 MB` compressed / `1.59 GB` uncompressed, `CC-BY-SA-4.0`, 9 files: `X_dd.npy`, `X_grad.npy`, `X_train.npy`, `Y_train.npy`, `cell_xyz.npy`, `time.npy`, `.py`, `.txt`). Shallow-aquifer geothermal time-lapse borehole ERT (250 simulations). Non-biomedical; noted separately only for potential 4D difference-ERT method transfer.
- **Other Audited & Rejected (18):**
  - *Acronym collisions (`EITL` = Image Tampering Localization, ICASSP 2024):* `sphiaguo/eitlnet-train-datasets` (`67.7 GB`), `hungquangdang/eitl-data` (`2.17 GB`).
  - *Exact duplicate:* `saideepaak/infected-impedance` (identical bytes `14,489,677` / `62,447,228`, filename, and description as `saideepaak/impedence`; `unknown` license).
  - *Non-electrical / image-only tomography:* `alingold/continuous-wave-diffusive-tomography` (optical white-light microtomography, `arXiv:2606.25183`, p1 truncated at 187 `.png`), `anieetorudofia/gnu-octave-microwave-imaging-lung-cancer-dataset` (2,000 grayscale `224x224` PNG microwave lung images; no raw arrays).
  - *Li-ion battery EIS:* `wawawawawawa/eis-capacity` (Zenodo `3633834` mirror, 100 `.txt`), `baruch100/bat-data` (NASA `B0005/6/7/18` `.mat`, `0.1 Hz–5 kHz`).
  - *Tabular / scalar summaries, non-electrical, or papers only:* `shivansamala/skin-hydration-detection-dataset` (scalar CSV), `sayanroy058/body-mass-index-detection` (BMI/BIA scalar CSV), `kavyadhyani/heartcycle-cardiac-physiology-dataset` (derived cardiac timing CSV, no raw ICG), `raditya0/mimic-perform-iii-af-and-non-af-dataset` (MIMIC-III ICU 125 Hz ECG/PPG/Respiration waveforms; chest/cardiac domain, not EIT/EIS), `utkarshx27/impact-of-bmi-on-ios-measures` (pneumatic/acoustic impulse oscillometry), `ziya07/biosensing-multi-omics-dataset` (scalar biosensor + omics CSV), `gowtha69/bovine-mastitis-and-severity-dataset` (synthetic veterinary tabular), `qbread/biozip` (protein MD `.pdb`/`.dcd`), `freederiaresearch/adaptive-electrochemical-impedance-spectroscopy-e` (markdown paper only), `evanyeunglab26/electrochemical-cell-configuration-matrix` (design checklist CSV), `willianoliveiragibin/research-progress-microwave` (review summary CSV).
- **Pre-filtered in Step 3 before metadata fetch (`174` total = `74` non-Q18 + `100` Q18-only; individual 1-line reasons in `broad_candidates_table.csv`):**
  - `100` Q18 (`"Cole-Cole"`) substring noise matching `"cole"` only (Coleridge NLP, CoLeaf/RoCoLe, colegios, Coles, usernames) — verified `0` EIT/EIS/impedance/tomography keywords.
  - `20` unrelated `"ERT"` substring/keyboard-mash/culture/earthquake/logistics collisions.
  - `14` battery/fuel-cell electrochemistry (Li-ion, EV, NASA PCoE, PyBaMM, H₂ fuel cell).
  - `8` personal coursework/model uploads (`aktaruzzaman/*`) matching `"EIT"`.
  - `6` EEG brainwave datasets (OpenNeuro `ds004504`, Alzheimer's, driving, emotion) matching token/electrode-prep impedance mentions.
  - `6` non-biomedical `colabsss/*` synthetic demos (relay, transmission line, thermal, pollutant, motion, heavy metal).
  - `6` power-grid / wind-energy electrical engineering datasets.
  - `4` social/telecom/construction `"EIT"` collisions (`gpreda`, `marcodena`, `ocanaydin`, `jiraphataoksaetae`).
  - `2` finance/tax (`EITC`/income tax); `2` generic CT imaging (`tcia-chest-ct`, pediatric CT).
  - `6` singletons: agriculture/greenhouse (`devdope`), gas sensor (`javi2270784`), headphones (`temirowski`), inorganic materials (`sinointel`), UniProt venom proteins (`stealthtechnologies`), RF horn antenna (`thirdparadigm`).

### Bounded Follow-Up Check on Stage 1A's `yashanathaniel/asthma-respiratory-dataset`

Executed `5` extra `--page-token` calls (pages 2–6, `200` rows each; raw log: `raw_queries/files_yashanathaniel__asthma-respiratory-dataset_bounded5.json`). All **`1,200` files** across pages 1–6 are `.wav` audio (`Asthma Detection Dataset Version 2/...`), with `has_next=True` still active. Presence of BRACETS EIT files inside that `6.02 GB` archive therefore remains **`UNVERIFIED`**, and is superseded by the standalone `abdulhadsuyuf/bracets` upload.

---

## 4. Combined Kaggle Inventory (Stage 1A + Stage 1A-Broad)

- **Total unique Kaggle dataset slugs inspected across both passes:** **`218`** (`19` Stage 1A + `199` strictly new; `12` overlapped both passes, `7` appeared only in Stage 1A, `199` only in Stage 1A-Broad).
- **Combined Tier A:** **`0`**
- **Combined Tier B:** **`10`** (`4` from Stage 1A + `6` from Stage 1A-Broad)
- **Combined Excluded / Rejected:** **`208`** (including `1` flagged geophysics/soil ERT: `robustus/4d-ert-monitoring`).

### Updated Top 5 Recommended Slugs for Stage 1B Inspection

| Priority | Slug (Pass) | Compressed Archive Size | Sample File Size (Uncompressed) | Rationale |
|---:|---|---|---|---|
| 1 | `paulopinheiro/fem-simulation` *(Broad)* | `21.6 MB` (`21,610,064` B) | Entire dataset: `94.8 MB` (13 files; `ERTForward.py` `8.8 KB`, `ReferenceVoltages.csv` `5.4 KB`, `TestVoltages.csv` `20.8 KB`) | Best **16-electrode adjacent-current / adjacent-voltage (208-meas)** synthetic boundary-voltage dataset with reference baseline and generator script. Verify circular geometry in Stage 1B. |
| 2 | `eehernandez/eit-signal-reconstruction` *(1A)* | `3.23 GB` (`3,233,656,972` B) | `data/1022.1/labels.csv` `6.5 KB` + `voltage.csv` `592.3 MB` | Only **real experimental 16-electrode saline-phantom EIT** raw voltage dataset on Kaggle. Inspect single folder + note author's kernel `eehernandez/eit-sample-loading`. |
| 3 | `liuxx012/sport-activity-datasets-imu-and-bio-impedance` *(Broad)* | `47.4 MB` (`47,410,570` B) | Single CSV e.g. `eis_imu_raw_data_arm_0.csv` (`856 KB`) + `leg_0_mo.csv` (`965 KB`) | Only **real human extremity (arm & leg)** wearable BioZ/EIS time-series dataset (`CC BY-NC 4.0`). Inspect columns, units, and whether multi-frequency sweeps exist. |
| 4 | `abdulhadsuyuf/bracets` *(Broad)* | `4.83 GB` (`4,826,689,400` B) | Single `.eit` file e.g. `01_20210915103111.eit` (`6.6 MB`; smallest on p1 `5.3 MB`) | Real **human thoracic `.eit` hardware recordings**. Inspect 1 `.eit` file header/format to test readability (secondary anatomical scope; `unknown` license caveat). |
| 5 | `tarktunataalt/breast-tissue-impedance-measurements` *(1A)* | `8.48 KB` (`8,480` B) | `data.csv` `16.4 KB` | Cleanest biological EIS benchmark **explicitly overlapping 10–100 kHz** (`15.625, 31.25, 62.5 kHz`, 6 classes, `CC-BY-SA-4.0`, usability `1.0`). |

*(Secondary tiny optional checks also in Tier B: `yutingpei/cole-dataset` `56.3 KB` for synthetic Cole–Cole + 1–3% noise at `0.001–8192 Hz`; `arnoldodiazramirez/damage-in-composite-laminates-using-ert` `3.01 MB` for composite ERT + noise; `saideepaak/impedence` `14.5 MB` for simulated skin CSV with 8-vs-25-node discrepancy; `ukveteran/breast-tissue-data-set` `29.6 KB` `.xls` check; `scaomath/eletrical-impedance-tomography-dataset` `43.38 GB` — skip full archive, only `I_true...part1.h5` `43.7 MB` if desired.)*

---

## 5. Clear Verdict

**Proceed to Stage 1B on the updated Top-5 shortlist (single-file inspection first), AND plan immediately to go outward beyond Kaggle for primary Tier A data.**

This wide sweep across `218` unique Kaggle datasets (with `datasets list` 20/page cap bypass + cross-type `kaggle search` over datasets, notebooks, and competitions) strongly confirms that **Kaggle hosts ZERO Tier A cranial/head or extremity 10–100 kHz fdEIT (16-electrode circular belt) datasets**. However, Stage 1A-Broad materially strengthened our **Tier B proxy bench** (adding 16-electrode adjacent-protocol FEM ERT, real human arm/leg BioZ/EIS, and standalone human `.eit` recordings). Run lightweight Stage 1B schema/format checks on the Top 5 proxies, then source primary cranial/extremity fdEIT data from **external open-science repositories** (e.g., Zenodo, UCL/EIDORS, Kuopio KTC2023/KIT4, PhysioNet) and/or **controlled `pyEIT`/`EIDORS` 10–100 kHz forward simulation**.
