# Stage 1A Report — Kaggle CLI Verification & Read-Only EIT / mfEIT / EIS Dataset Discovery

## 1. Environment & Auth Gate Summary

- **ENVIRONMENT_TAG:** `LOCAL_MACHINE`
- **Working Directory (`pwd`):** `/home/hyo_seop1488/Documents/Programming/AI-ML_Engineer/EIT-Project`
- **Base Directory (`BASE_DIR`):** `./eit_audit` (Stage 1A artifacts in `./eit_audit/stage1a/`, handoff log at `./eit_audit/progress.md`)
- **Python Version:** `Python 3.15.3`
- **OS / Platform:** `Linux sandbox 7.3.10-300.fc45.x86_64 #1 SMP PREEMPT_DYNAMIC Sat Dec 19 19:48:28 UTC 2026 x86_64 GNU/Linux`
- **Kaggle Binary Path:** `/home/hyo_seop1488/.local/bin/kaggle`
- **Kaggle CLI Version:** `Kaggle CLI 2.2.6`
- **Sandbox Execution Note:** Standard sandboxed execution failed on `kaggle` import with `OSError: [Errno 30] Read-only file system: '/home/hyo_seop1488/.config/kaggle'` and lacked access to `~/.kaggle/` and network; `kaggle` commands were re-run outside the sandbox with user execution permissions. Local Python parsing of saved CSV/JSON outputs ran inside the sandbox.
- **Auth Existence Checks (YES/NO only; file contents never read):**
  - `~/.kaggle/credentials.json`: `YES`
  - `~/.kaggle/kaggle.json`: `NO`
  - `~/.kaggle/access_token`: `NO`
  - `KAGGLE_USERNAME`: `NO`
  - `KAGGLE_KEY`: `NO`
  - `KAGGLE_API_TOKEN`: `NO`
- **Verified CLI Flags (from `--help`):**
  - `kaggle datasets list`: `--sort-by` (`hottest`, `votes`, `updated`, `active`), `--file-type`, `--license`, `--tags`, `-s/--search`, `-m/--mine`, `--user`, `--page-size` (default `20`, max `200`), `--page-token`, `-p/--page`, `-v/--csv`, `--format` (`csv`, `table`, `json`), `--max-size`, `--min-size`.
  - `kaggle datasets files`: `[dataset]`, `-v/--csv`, `--format` (`csv`, `table`, `json`), `--page-token`, `--page-size` (default `20`, max `200`).
  - `kaggle datasets metadata`: `[dataset]`, `--update`, `-p/--path PATH`.
  - `kaggle search`: `query`, `-t/--type` (`competition`, `dataset`, `notebook`, `model`, `user`, `discussion`, `benchmark`), `-m/--mine`, `--sort-by` (`relevance`, `hotness`, `votes`, `dateCreated`, `dateUpdated`, `totalComments`, `lastViewed`), `--page-size` (default `20`, max `200`), `--page-token`, `-v/--csv`, `--format` (`csv`, `table`, `json`).
- **Smoke Test Result:** `kaggle datasets list -s "bioimpedance" --csv -p 1` — **PASS** (`rc=0`, returned `10` dataset rows).
- **Read-Only Compliance:** Zero `kaggle datasets download` commands executed; zero `.ipynb` files modified; zero packages installed or upgraded.

---

## 2. Query Coverage Table

All 12 `kaggle datasets list` calls used `--csv --page-size 200 -p 1` (default page size cap is `20`, max `200`). Supplementary `kaggle search` calls used `-t dataset --csv --page-size 200`. Every command returned `rc=0`. No query hit either the default 20-row cap or the 200-row cap, so `--sort-by votes` and `-p 2` follow-ups were not triggered.

| # | Command | Query | Raw Hits | Capped? (20 / 200) | Unique Relevant (Tier A+B) | Raw Output File |
|---|---|---|---|---|---|---|
| 1 | `datasets list` | `"electrical impedance tomography"` | 4 | NO / NO | 2 (`scaomath`, `eehernandez`) | `raw_queries/q01_electrical_impedance_tomography.csv` |
| 2 | `datasets list` | `"EIT phantom"` | 1 | NO / NO | 1 (`eehernandez`) | `raw_queries/q02_eit_phantom.csv` |
| 3 | `datasets list` | `"EIT boundary voltage"` | 0 (`No datasets found`) | NO / NO | 0 | `raw_queries/q03_eit_boundary_voltage.csv` |
| 4 | `datasets list` | `"multi-frequency EIT"` | 1 | NO / NO | 0 | `raw_queries/q04_multi_frequency_eit.csv` |
| 5 | `datasets list` | `"fdEIT"` | 0 (`No datasets found`) | NO / NO | 0 | `raw_queries/q05_fdeit.csv` |
| 6 | `datasets list` | `"bioimpedance spectroscopy"` | 0 (`No datasets found`) | NO / NO | 0 | `raw_queries/q06_bioimpedance_spectroscopy.csv` |
| 7 | `datasets list` | `"electrical impedance spectroscopy"` | 3 | NO / NO | 0 (3 inorganic nanomaterials) | `raw_queries/q07_electrical_impedance_spectroscopy.csv` |
| 8 | `datasets list` | `"bioimpedance"` | 10 | NO / NO | 0 | `raw_queries/q08_bioimpedance.csv` |
| 9 | `datasets list` | `"electrical impedance tissue"` | 2 | NO / NO | 2 (`tarktunataalt`, `ukveteran`) | `raw_queries/q09_electrical_impedance_tissue.csv` |
| 10 | `datasets list` | `"breast tissue impedance"` | 2 | NO / NO | 2 (`tarktunataalt`, `ukveteran`) | `raw_queries/q10_breast_tissue_impedance.csv` |
| 11 | `datasets list` | `"impedance anomaly"` | 1 | NO / NO | 0 (1 cybersecurity dataset) | `raw_queries/q11_impedance_anomaly.csv` |
| 12 | `datasets list` | `"bioimpedance dataset"` | 8 | NO / NO | 0 | `raw_queries/q12_bioimpedance_dataset.csv` |
| S1 | `search -t dataset` | `"electrical impedance tomography"` | 4 | NO / NO | 2 (exact match to q01; **delta = 0**) | `raw_queries/sup01_search_electrical_impedance_tomography.csv` |
| S2 | `search -t dataset` | `"bioimpedance spectroscopy"` | 0 (`No matches found`) | NO / NO | 0 (exact match to q06; **delta = 0**) | `raw_queries/sup02_search_bioimpedance_spectroscopy.csv` |

- **Total unique candidate slugs:** `19` (0 deferred; well below the 25-slug audit cap).
- **Pre-filtered before metadata fetch (Step 1):** `4` obviously off-domain slugs (1 cybersecurity/smart-device, 3 inorganic nanomaterials).
- **Audited via `datasets files` + `datasets metadata` (Step 2):** `15` plausible/ambiguous slugs (all `rc=0`).
- **Supplementary `kaggle search -t dataset` delta:** `0` missed datasets across both checked queries.

---

## 3. Categorized Candidates

Full structured fields are saved in `./eit_audit/stage1a/candidates_table.csv`.

### Tier A — Direct / High-Potential Candidates

**None found (0 datasets).** None of the 19 Kaggle datasets returned by the 12 queries and 2 supplementary `kaggle search -t dataset` checks meet Tier A criteria (cranial/extremity mode or raw 1D boundary mfEIT / raw multi-frequency complex EIS spectra overlapping 10–100 kHz with normal/anomaly or tissue labels).

### Tier B — Proxy / Benchmark Candidates (4 datasets)

1. **`eehernandez/eit-signal-reconstruction`** — *"ITL-6K"*
   - **Metadata / Stats:** `lastUpdated`: `2025-06-20 09:08:57.343000` | Archive size: `3,233,656,972` B (`3.23 GB` compressed) | License: `CC-BY-SA-4.0` | Usability: `0.8824` | Votes: `1` | Downloads: `55`
   - **Files (`TRUNCATED` on page 1):** `files_eehernandez__eit-signal-reconstruction.txt` returned `200` `.jpg` files (`data/1022.1/label_image/label0.jpg`..`label278.jpg`, `Next Page Token` present). A bounded 11-page read-only scan (`files_eehernandez__eit-signal-reconstruction_scan.txt`) verified `data/1022.1/labels.csv` (`6,527` B), `data/1022.1/voltage.csv` (`592,291,616` B / `592.3 MB`), and `723` `.jpg` each in `label_image/`, `label_vector/`, and `recording/` (remaining 7 folders not fully scanned).
   - **Verified Evidence (from `meta/eehernandez__eit-signal-reconstruction/dataset-metadata.json`):**
     - Modality: **EIT** (experimental saline-filled water container phantom).
     - Electrode count: **16** (verbatim: `"16-electrode Electrical Impedance Tomography (EIT) system"`, `"16 electrodes"`).
     - Frequency: **`UNVERIFIED`** excitation/carrier frequency (verbatim states `"sampled at 128 Hz, resulting in 2048 values per electrode"` — waveform sampling rate, not confirmed AC excitation frequency or multi-frequency).
     - Target/sample type: **Phantom** (4 circle-count configs across 8 folders `1022.1`..`1025.8`: 1 Large, 2 Small, 3 Small, 4 Small Circles).
     - Labels: `(x, y)` pixel coordinates in `labels.csv`, binary masks in `label_vector/`, and folder-level phantom config. No normal/empty-tank baseline class is documented (`UNVERIFIED`).
   - **Tier B Rationale:** Only experimental 16-electrode raw boundary voltage EIT dataset found on Kaggle; ideal for 16-electrode geometry/noise/pipeline benchmarking, but non-anatomical phantom with `UNVERIFIED` excitation frequency and no documented empty baseline.

2. **`scaomath/eletrical-impedance-tomography-dataset`** — *"Eletrical Impedance Tomography dataset"*
   - **Metadata / Stats:** `lastUpdated`: `2023-01-26 22:17:58.843000` | Archive size: `43,382,006,866` B (`43.38 GB` compressed) | License: `GNU Lesser General Public License 3.0` | Usability: `0.875` | Votes: `14` | Downloads: `519`
   - **Files (NOT truncated, 22 files, `51,062,499,391` B / `51.06 GB` uncompressed):** 12 `.h5` files (`50,531,834,968` B / `50.532 GB`: `I_true_num4_*_ell_part1..6.h5`, `43.7 MB`–`156.0 MB` each; `phi_bm10bp1_num4_*_freq20_ell_part1..6.h5`, `3.49 GB`–`12.46 GB` each) + 10 `.pt` pretrained model weights (`530,664,423` B / `0.531 GB`: `afno2d-paper.pt`, `deeponet-paper.pt`, `fno2d-base.pt`, `fno2d-big.pt`, `mwo-paper.pt`, `uit-*.pt`, `unet-*.pt`).
   - **Verified Evidence (from `meta/scaomath__eletrical-impedance-tomography-dataset/dataset-metadata.json`):**
     - Modality: **Synthetic PDE-based mfEIT** (verbatim: `"Partial differential equation-based augmented data for EIT problems"`, `"harmonic extensions using the difference between the Neumann-to-Dirichlet maps for signals of different frequencies as boundary values"`). Cites Guo, Cao & Chen (ICLR 2023) and Guo & Jiang (SISC 2021).
     - Electrode count: **`UNVERIFIED`** (not stated).
     - Frequency: Multi-frequency difference described (`"signals of different frequencies"`), but exact Hz/kHz range is **`UNVERIFIED`** (filename token `freq20` meaning `UNVERIFIED`).
     - Target/sample type: **Synthetic** (PDE inclusions; non-anatomical).
     - Labels: Inclusion index function (`I_true_*.h5`; `num4` in filenames — exact class/count semantics `UNVERIFIED`).
   - **Tier B Rationale:** Synthetic PDE frequency-difference NtD-map benchmark (`.h5`); very large archive (`43.38 GB`) and stores harmonic extensions rather than documented 1D 16-electrode boundary voltages.

3. **`tarktunataalt/breast-tissue-impedance-measurements`** — *"Breast Tissue Impedance Measurements"*
   - **Metadata / Stats:** `lastUpdated`: `2024-07-01 20:41:08.327000` | Archive size: `8,480` B (`8.48 KB` compressed) | License: `CC-BY-SA-4.0` | Usability: `1` | Votes: `72` | Downloads: `2498`
   - **Files (NOT truncated, 1 file):** `data.csv` (`16,361` B uncompressed).
   - **Verified Evidence (from `meta/tarktunataalt__breast-tissue-impedance-measurements/dataset-metadata.json`):**
     - Modality: **EIS** (summary spectral features; sourced from UCI Breast Tissue, Jossinet 2010).
     - Electrode count: **`UNVERIFIED`** (not stated; excised tissue measurement, not 16-electrode belt).
     - Frequency: **`15.625, 31.25, 62.5, 125, 250, 500, and 1000 KHz`** — **overlaps 10–100 kHz** (3 points inside band: `15.625`, `31.25`, `62.5 kHz`).
     - Target/sample type: **Breast tissue** (freshly excised, 106 instances; non-cranial, non-extremity biological tissue).
     - Labels: **6 classes** (`car` carcinoma, `fad` fibro-adenoma, `mas` mastopathy, `gla` glandular, `con` connective, `adi` adipose) — or 4 merged classes.
     - Caveat: Description lists 9 derived spectral features (`I0`, `PA500`, `HFS`, `DA`, `AREA`, `A/DA`, `MAX IP`, `DR`, `P`), not raw per-frequency `(R, Xc)` or `(|Z|, phase)` sweeps. Exact CSV columns remain `UNVERIFIED` until Stage 1B.
   - **Tier B Rationale:** Tiny, high-usability biological EIS benchmark overlapping 10–100 kHz with clean tissue labels; useful for spectral-feature baseline testing, not cranial/extremity fdEIT.

4. **`ukveteran/breast-tissue-data-set`** — *"Breast Tissue Data Set"*
   - **Metadata / Stats:** `lastUpdated`: `2020-06-06 10:49:49.350000` | Archive size: `29,622` B (`29.62 KB` compressed) | License: `unknown` | Usability: `0.1176` | Votes: `2` | Downloads: `122`
   - **Files (NOT truncated, 1 file):** `BreastTissue.xls` (`87,040` B uncompressed).
   - **Verified Evidence (from `meta/ukveteran__breast-tissue-data-set/dataset-metadata.json`):** Description is empty (`""`). Modality, electrode count, frequency, target/sample type, and labels are all **`UNVERIFIED`** from metadata alone.
   - **Tier B Rationale:** Low-metadata `.xls` (`87 KB`) suspect duplicate of UCI Breast Tissue; retained solely as a tiny secondary Stage 1B check to verify whether the Excel workbook holds raw per-frequency sheets absent from `tarktunataalt/breast-tissue-impedance-measurements`. Note `unknown` license.

### Rejected / Excluded (15 datasets)

*Audited in Step 2 (11 datasets):*
- `shasandeep27/respiratory-bioz-asthma-dataset` — Respiratory/chest-only pediatric asthma dataset (out of scope), single-frequency `150 kHz` (above 10–100 kHz), derived breath-timing/spectral-integral features in `.xlsx` (description references `breath_level_data.csv`).
- `yashanathaniel/asthma-respiratory-dataset` — Chest/respiratory-only Asthma vs Healthy dataset (out of scope, `6.02 GB`); page-1 listing `TRUNCATED` at 200 `.wav` files (presence of described BRACETS thoracic EIT files beyond page 1 is `UNVERIFIED`); Kaggle metadata license `CC0-1.0` conflicts with mixed source licenses in description.
- `soumyajitpodder124/measurement-of-bioimpedance-and-cole-model` — PDF paper only (`10.3934_biophy.2020025.pdf`), no numerical data files; also 2-electrode skin study at `1 Hz–5 kHz` (below 10–100 kHz).
- `soumyajitpodder124/review-of-applications-of-artificial-intelligence` — Review paper PDF (`10.3934_biophy.2026023.pdf`) plus 6 `.png` figures only; no raw numerical data files.
- `cameronmacpherson/ml-course-ku-3927220000-p002` — Blood metabolomics ML course dataset (`.csv`/`.xlsx`/`.ipynb`/`.pptx`/`.pdf`); bioimpedance only appears as a derived body-fat target variable.
- `anjalibhegam/multimodal-sports-injury-dataset` — Multimodal wearable athlete CSV; only bioimpedance-derived column is `hydration_level` (`%`), no raw voltages or impedance spectra.
- `ziya07/vocal-classification` — Speaking vs Singing CSV containing derived acoustic/vocal metrics (pitch, intensity, formants, speech rate) claimed as bioimpedance-based; no raw impedance spectra or frequencies.
- `scriptseeker/gallstone-prediction-from-bioimpedance-and-lab-data` — Abdominal/clinical gallstone tabular dataset (319 rows, body-composition BIA summary + labs); out of scope, no raw EIT/EIS arrays.
- `fatemehmohammadinia/gallstone-dataset` — Same Ankara abdominal/clinical gallstone UCI cohort (319 individuals; text also states `# Instances 320`); body-composition BIA summary + labs only.
- `xixama/gallstone-dataset-uci` — Same Ankara abdominal/clinical gallstone UCI cohort (description mixes BIA overview with pasted ultrasound/CT/MRCP columns); no raw EIT/EIS arrays.
- `yasserhessein/gallstone` — Same Ankara abdominal/clinical gallstone UCI cohort (Esen et al. 2024); body-composition BIA summary + labs only.

*Pre-filtered in Step 1 before metadata fetch (4 datasets):*
- `hariganeshk/smart-device-threat-detection-dataset` — Title `"Smart Device Threat Detection Dataset"` (matched `impedance anomaly`); cybersecurity/smart-device domain, unrelated to biomedical EIT/EIS.
- `muhammadwaseemashraf/zno-go-composite-dataset-for-ml` — Title `"ZnO-GO Composite Dataset for ML"` (matched `electrical impedance spectroscopy`); inorganic ZnO-GO composite nanomaterial, not biological tissue/EIT.
- `muhammadwaseemashraf/nickle-oxide-and-graphene-oxide-nanocomposites` — Title `"Nickle Oxide and Graphene Oxide nanocomposites"` (matched `electrical impedance spectroscopy`); inorganic nanocomposite material, not biological tissue/EIT.
- `muhammadwaseemashraf/anodic-aluminum-oxide-for-ml` — Title `"Anodic Aluminum Oxide for ML"` (matched `electrical impedance spectroscopy`); inorganic anodic aluminum oxide material, not biological tissue/EIT.

---

## 4. Unverified Gaps (Cannot Confirm Without Stage 1B File Inspection)

- **No Tier A datasets on Kaggle:** Cranial/head and extremity/soft-tissue fdEIT (10–100 kHz, 16-electrode belt) boundary voltage data are absent from Kaggle under all 12 queries and 2 `kaggle search` checks.
- **`eehernandez/eit-signal-reconstruction` (ITL-6K):**
  - Actual column headers, row shape, dtype, units (V vs mV vs ADC counts), current injection protocol (adjacent vs opposite vs trigonometric), and whether `voltage.csv` stores raw AC waveforms or demodulated amplitudes.
  - Excitation/carrier frequency (Hz/kHz) and single-frequency vs multi-frequency status (`128 Hz` in description is sampling rate).
  - Whether folders `1022.2`..`1025.8` contain matching `voltage.csv`/`labels.csv` files and total uncompressed size across all 8 folders (only `1022.1` was scanned).
  - Whether any empty-tank/homogeneous ("normal") baseline cycles exist.
- **`scaomath/eletrical-impedance-tomography-dataset`:**
  - HDF5 internal keys, array shapes, dtype, units, whether 1D NtD boundary data can be separated from 2D harmonic extensions, meaning of `freq20`/`bm10bp1`/`num4`/`rm*`, exact frequency values (if physical), and binary vs multi-inclusion label encoding in `I_true_*.h5`.
- **`tarktunataalt/breast-tissue-impedance-measurements`:**
  - Exact CSV column names, missing values, units, and confirmation of whether only 9 summary features are present (vs raw 7-frequency complex values).
- **`ukveteran/breast-tissue-data-set`:**
  - Entire workbook schema, sheet names (e.g., whether raw multi-frequency sheets exist), provenance, and license terms (`unknown` on Kaggle).
- **`yashanathaniel/asthma-respiratory-dataset` (Excluded):**
  - Whether BRACETS thoracic EIT signal files are actually included beyond page 1 (listing truncated at 200 `.wav` files).

---

## 5. Top 4 Recommended Slugs for Stage 1B Sample Inspection

| Priority | Slug | Exact Archive Size (Compressed) | Sample File Size (Uncompressed) | Evidence-Backed Rationale |
|---|---|---|---|---|
| 1 | `eehernandez/eit-signal-reconstruction` | `3,233,656,972` B (`3.23 GB`) | `data/1022.1/labels.csv`: `6,527` B; `data/1022.1/voltage.csv`: `592,291,616` B (`592.3 MB`) | Best Kaggle match for **16-electrode circular EIT** hardware geometry and real experimental boundary voltages with `(x, y)` inclusion labels. Inspect a single folder's CSVs first rather than downloading the full `3.23 GB` archive if single-file fetch is supported. |
| 2 | `tarktunataalt/breast-tissue-impedance-measurements` | `8,480` B (`8.48 KB`) | `data.csv`: `16,361` B (`16.4 KB`) | Cleanest, smallest biological EIS benchmark **overlapping 10–100 kHz** (`15.625, 31.25, 62.5 kHz`) with 6 labeled tissue classes and usability `1.0` (`CC-BY-SA-4.0`). Trivial download to inspect exact columns and baseline anomaly separability. |
| 3 | `ukveteran/breast-tissue-data-set` | `29,622` B (`29.62 KB`) | `BreastTissue.xls`: `87,040` B (`87.0 KB`) | Low-cost secondary check solely to verify if `.xls` contains raw per-frequency sheets missing from `tarktunataalt`'s CSV. Do not rely on it for redistribution unless license (`unknown`) is clarified via upstream UCI source. |
| 4 | `scaomath/eletrical-impedance-tomography-dataset` | `43,382,006,866` B (`43.38 GB`) | `I_true_num4_1000SPL_..._part1.h5`: `43,705,592` B (`43.7 MB`); `phi_bm10bp1_num4_1000SPL_freq20_ell_part1.h5`: `3,490,093,616` B (`3.49 GB`) | Synthetic PDE **frequency-difference NtD-map** reference. **Do NOT download the full `43.38 GB` archive** — inspect only `I_true...part1.h5` (and optionally `phi...part1.h5` in Colab) if single-file download is feasible. |

**Note:** Because **0 Tier A** cranial/extremity fdEIT datasets were found on Kaggle, Stage 1B should validate these proxy benchmarks while recognizing that primary cranial/extremity 10–100 kHz fdEIT data will likely require either external open-science repositories (outside Kaggle) or synthetic forward simulation in a later stage.
