# Stage 1C-B Report — Selective Small Open-Licensed Zenodo Download, Safety Audit & Colab-Ready Manifest

- **Date:** `2026-12-26` (`+07:00`)
- **Scope:** Download, checksum-verify, statically audit, and structurally inspect 13 small open-licensed (`cc-by-4.0` / `cc-by-sa-4.0`) Zenodo files (`61.07 MB` SI total, `< 80 MB` cap). No archives `> 100 MB` downloaded locally.
- **Compliance:** `.gitignore` patched **before** downloading; zero downloaded `.py`/`.m`/shell scripts executed; zero raw `pickle.load()` calls; zero package installs; zero Git add/commit/push operations; zero modifications to `stage1a..3a/`, `src/`, `configs/`, `notebooks/`, `.venv_eit/`, `configs/dielectric_params.json`, or `eit_audit/progress.md`; zero secrets read.
- **Colab-reusable manifest:** `./eit_audit/stage1c_ext/manifest_zenodo_selected.json` (contains exact Zenodo API URLs, byte sizes, MD5 checksums, licenses, and `downloaded_now` vs `deferred_colab_candidates` flags).

---

## 1. `.gitignore` Patch & `git check-ignore` Verification

```diff
diff --git a/.gitignore b/.gitignore
index b3d20e7..c653e04 100644
--- a/.gitignore
+++ b/.gitignore
@@ -18,6 +18,7 @@ __pycache__/
 
 # Large raw downloads, serialized Python objects & heavy artifacts
 eit_audit/stage1b/downloads/
+eit_audit/stage1c_ext/downloads/
 eit_audit/stage2b/results/eehernandez_plot_cache.npz
 *.pkl
 *.pickle
@@ -29,6 +30,14 @@ eit_audit/stage2b/results/eehernandez_plot_cache.npz
 *.pt
 *.pth
 *.onnx
+*.mat
+*.eit
+*.nii
+*.nii.gz
+*.msh
+*.vtk
+*.xls
+*.xlsx
 eit_audit/stage3a/smoke_out/
```

**`git check-ignore -v` verification** (logged in `./eit_audit/stage1c_ext/logs/stage1c_b_step0.txt`):
- `eit_audit/stage1c_ext/downloads/test.zip` → `.gitignore:21:eit_audit/stage1c_ext/downloads/`
- `test.mat` → `.gitignore:33:*.mat`
- `test.msh` → `.gitignore:37:*.msh`
- `test.xls` → `.gitignore:39:*.xls`

**Local tool check (no installs):** `pdftotext 26.08.0` and `pdfinfo` available; `numpy 2.4.6`, `scipy 1.17.1`, `pandas 3.1.2` available in `.venv_eit`; `pypdf`, `fitz`, `xlrd`, `openpyxl`, `h5py` are **`MISSING`** (handled cleanly via `SKIPPED_MISSING_*` without installs).

---

## 2. Download & Checksum Verification Table (`13/13 OK`)

All URLs, byte sizes, and MD5 checksums fetched live from `https://zenodo.org/api/records/{id}` via `./eit_audit/stage1c_ext/scripts/fetch_stage1c_b.py`. Total downloaded: **`61,065,551 B` (`61.07 MB` SI)**. Extracted footprint under `downloads/` (`du -sh`): `~272 MiB` (dominated by `25520786` extracted `.txt` = `197.06 MB` SI).

| Record ID | Filename | License | Bytes (SI) | Zenodo Checksum (MD5) | Status |
|---|---|---|---:|---|---|
| `24120439` | `README.md` | `cc-by-4.0` | `3,507` | `md5:a0059e5940ba71f45a689e93f3254f55` | `OK` |
| `24120439` | `KIT4AgarCylinderTank_DataTracking.pdf` | `cc-by-4.0` | `122,671` | `md5:a277413fa36f07876fd91278f7871454` | `OK` |
| `24120439` | `KIT5HeadTank_DataTracking.pdf` | `cc-by-4.0` | `602,985` | `md5:260cc02dbb66102ff350c176a882ec50` | `OK` |
| `24120439` | `AgarCylinderPhantom.zip` | `cc-by-4.0` | `12,482,688` | `md5:658694f69f64075b6fefec2e2c597131` | `OK` |
| `14833292` | `Dataset_Description.pdf` | `cc-by-4.0` | `5,132,610` | `md5:1de9bec9af37bb57c8181eb170d6abc2` | `OK` |
| `14833292` | `v0.pkl` | `cc-by-4.0` | `2,350` | `md5:78e8d6a4e4259c049ffa1bd0c9f59593` | `OK` |
| `14833292` | `noise.pkl` | `cc-by-4.0` | `3,619,766` | `md5:b293c66c73b3abb05355a7f9dc2d3396` | `OK` |
| `10986692` | `EvaluationData_full.zip` | `cc-by-4.0` | `599,040` | `md5:340d9751f62001b0cc0e1a869bd429a6` | `OK` |
| `10986692` | `Codes_Python.zip` | `cc-by-4.0` | `3,201,639` | `md5:aaf8ee2e9fb6c64e5ae6f5d18141e940` | `OK` |
| `1203914` | `data_mat_files.zip` | `cc-by-4.0` | `406,030` | `md5:ad9f03325cafc9aae8c0149927de8e06` | `OK` |
| `1203914` | `LoadData.m` | `cc-by-4.0` | `1,407` | `md5:e34ac0f68692beccea0138014296b025` | `OK` |
| `16838` | `Rods_arm_1981.xls` | `cc-by-sa-4.0` | `19,456` | `md5:565dee5217b844ef8dcdb4ada3212f1b` | `OK` |
| `25520786` | `Logs_from_peripheral_artery_EBI_PPG_ECG.zip` | `cc-by-4.0` | `34,871,402` | `md5:2783c345cee2941ece51d444a25571a2` | `OK` |

All 5 ZIP archives passed path-traversal (`..`, leading `/`), symlink, and `< 250 MB` uncompressed safety gates (`unsafe_members=[]` for all 5):
- `AgarCylinderPhantom.zip`: 26 members, `12.52 MB` SI (`1.00x`)
- `EvaluationData_full.zip`: 88 members, `0.60 MB` SI (`1.03x`)
- `Codes_Python.zip`: 66 members, `11.82 MB` SI (`3.71x`)
- `data_mat_files.zip`: 79 members, `0.39 MB` SI (`1.01x`)
- `Logs_from_peripheral_artery_EBI_PPG_ECG.zip`: 21 members, `197.06 MB` SI (`5.65x`)

---

## 3. Verified Per-Dataset Findings & Tier Upgrade Verdict

Full logs: `./eit_audit/stage1c_ext/logs/inspect_stage1c_b.txt` and `./eit_audit/stage1c_ext/logs/inspect_stage1c_b_deep.txt`.

| Record | Verdict | `N_el` & Geometry | Protocol | Freq (kHz) / `I` | Empty/Ref | Contact Z / Mesh | Contrast / Signal Shift | Quirks & `16×13=208` Compatibility |
|---|---|---|---|---|---|---|---|---|
| **`24120439` KIT4 Agar Cylinder** | **`PROMOTE_TO_TIER_A`** *(moderate-contrast 2D real phantom; freq `UNKNOWN` in PDF)* | `16` el (`w=2.5 cm, h=7 cm`), circular `r=14 cm` (from mesh) | `adjacent`, `skip-1/2/3`, `all against one` (`J` = `1264×1197`, i.e., `79×16`) | `UNKNOWN` in tracking PDF (`GettingStarted.pdf` not downloaded) | **`YES`** (`1o0_AgarCylinderPhantom_NoInc.mat`) | 2D fwd (`2815` nodes, `5258` el) + inv (`1197` nodes, `2264` el) + `J` (`0` NaN/Inf) | Bg `1.35 mS/cm` (`0.135 S/m`); `1o1`: small `3.05 mS/cm` (`2.26×`), large `0.67 mS/cm` (`0.50×`) | **Only 2 measurement files** (`NoInc`, `2Incs`). Measurement `.mat` files are **v7.3 HDF5** (`SKIPPED_MISSING_H5PY` locally; readable on Colab). MIT license on `ExampleCodes/`. Direct 208-ch extraction expected from `adjacent` slice (verify once read via `h5py`). |
| **`24120439` KIT5 Head Tank** *(PDF only; zip deferred)* | **`KEEP_TIER_B`** *(top Phase 3B 3D cranial phantom)* | `32` el (`r=0.5 cm`), 3D head-shaped phantom w/ & w/o resistive skull | `skip-1`, `skip-3`, `skip-6`, `non-uniform` | `UNKNOWN` in tracking PDF | **`YES`** (`NoInc` paired for Middle/Back/Front × NoSkull/Skull) | 3D fwd (`41,626`) + inv (`8,848`) + `J_HeadPhantom.mat` | Bg `4.00 mS/cm` (`0.40 S/m`), target `4.70 mS/cm` (**`1.175×`** moderate contrast!), `r=3/4 cm, h=5.4 cm` | **32-el 3D** — NOT directly compatible with `16×13=208` circular 2D input, but uniquely matches our low-contrast cranial edema + resistive-skull attenuation regime. |
| **`14833292` Nolte Tank** (`v0`, `noise`, PDF) | **`PROMOTE_TO_TIER_A`** *(tank fdEIT/tdEIT benchmark; `1/500 kHz` brackets target `10–100 kHz`, non-human potato/PLA target)* | `16` el, Plexiglas tank `Ø 19.5 cm × h 15 cm` (two 32-el rings at `5` & `10 cm`; 16 used) | `Adjacent` (**`208` ch exact!**) | tdEIT: **`1 kHz`**; fdEIT: **`1 kHz` & `500 kHz`**; **`I = 1 mA`** (Sciospec EIT32) | **`YES`** (`v0.pkl` = 100-frame avg; `noise.pkl` = 100 empty-tank frames) | `UNKNOWN` (`CEM` not stated) | Saline `5.37 S/m`; PLA `~0 S/m` (`1 cm Ø`); potato `0.165 S/m @ 1 kHz` → `2.25 S/m @ 500 kHz` (`1 cm Ø × 3 cm`) | **Exact `(208,)` `complex128` vector** + `64×64` GT image (`noise.pkl`) / `32×32` GT image (`pla`/`potato_target.pkl` per PDF, `13,717` frames × 11 runs each). Note `.pkl` format uses `pandas` DataFrame — apply allowlisted `RestrictedUnpickler` in Colab too. |
| **`10986692` KTC 2023 v3** | **`KEEP_TIER_B`** *(32-el cylindrical tank benchmark w/ water ref)* | `32` el, circular (`r=0.115 m` from `g`) | `Injref (32,76)`, `Mpat (32,31)` → `2,356` ch | `UNKNOWN` | **`YES`** (`ref.mat` water-only per level + TrainingData) | `z = 1e-6` (in `Mesh_dense.mat`, `3,766` nodes / `7,337` tri) | `0` NaN/Inf; eval `‖dV‖/‖ref‖` ranges `2.15%–30.00%` across levels 1–7 (`7.46%–12.98%` train) | **32-el `2,356`-ch** — NOT directly compatible with `16×13=208`, but very clean real tank dataset + `256×256` GT masks + Python FEM code (`KTCFwd.py`, `KTCMeshing.py` inspected statically only). |
| **`1203914` FIPS 2D Tank** | **`KEEP_TIER_B`** *(strong tiny 16-el real tank validation!)* | `16` el, 2D circular saline tank | `79` inj × `16` meas (`1:16 = adjacent`, `17:32 = skip1`, `33:48 = skip2`, `49:64 = skip3`, `65:79 = all_against1`) | `UNKNOWN` | **`YES`** (`datamat_1_0.mat`, check photos for exact target) | `UNKNOWN` (data only, no mesh) | `0` NaN/Inf across all 38 `.mat`; vs `datamat_1_0`: all-1264 shift `1.32%–86.54%` (med `11.63%`); **adj-208 shift `2.91%–82.32%` (med `25.07%`)** | **Exact `16×13 = 208` non-current-carrying adjacent subset verified** (`adj_mask.sum() == 208`). Note: `target_photos.zip` (`23.2 MB`) was skipped, so object positions/labels inside `datamat_*` are `UNKNOWN` until photos or docs are inspected. |
| **`16838` `Rods_arm_1981.xls`** | **`KEEP_TIER_B`** *(unparsed locally)* | `16` el (metadata; `UNKNOWN` in file) | `UNKNOWN` locally | `UNKNOWN` | `UNKNOWN` locally | `UNKNOWN` | `UNKNOWN` | `19,456 B`, valid OLE2/BIFF `.xls` magic (`d0cf11e0a1b11ae10000000000000000`). **`SKIPPED_MISSING_XLRD`**. |
| **`25520786` Peripheral Artery EBI** | **`KEEP_TIER_B`** *(multi-freq human noise/drift benchmark)* | Non-EIT 4-el/spot bioimpedance (3M 2228), 1 volunteer, 5 arterial sites | Simultaneous 4-freq lock-in (Zurich Instruments HF2IS + HF2TA) | **`50, 100, 500, 1000 kHz`** (`OSCS/0..7/FREQ` verified) | `N/A` (time-series) | `fs = 1798.93 Hz` (`~30.3–30.9 s`, `~55k` rows/file), `0` NaN/Inf | See Section 5 CV table (`0.035%–0.440%` limb vs `3.18%–3.96%` carotid) | **European comma decimals** (`0,0006`) + **no text column header line** after row 215 (215-line LabOne config block → 13 numeric columns). Column labels inferred from `OSCS` frequency order + monotonically decreasing `|Z|` + ECG/PPG ranges. |

*Note on `configs/dielectric_params.json`:* None of the inspected PDFs or READMEs report verified primary human tissue `(σ, ε_r)` constants at `10 kHz` and `100 kHz` (only agar/saline tank conductivities and potato conductivity at `1/500 kHz`). Therefore all **12 dual-frequency human tissue slots remain `null` (`UNVERIFIED_NEEDS_LITERATURE`)**.

---

## 4. Zenodo `14833292` `.pkl` Static Opcode Safety Audit & Noise Baseline

Static memo-aware `pickletools.genops` audit (before any deserialization):
- **`v0.pkl` (`2,350 B`, proto `5`):** `op_counts={'STACK_GLOBAL': 11, 'NEWOBJ': 1, 'REDUCE': 9, 'BUILD': 4}`, `has_ext=False`.
- **`noise.pkl` (`3,619,766 B`, proto `5`):** `op_counts={'STACK_GLOBAL': 11, 'NEWOBJ': 1, 'REDUCE': 312, 'BUILD': 106}`, `has_ext=False`.
- **Exact 11 unique globals in both files (zero `os`, `subprocess`, `posix`, `sys`, `eval`, `exec`, `getattr`, or custom classes):**
  - `('builtins', 'slice')`
  - `('numpy', 'dtype')`, `('numpy', 'ndarray')`, `('numpy.core.multiarray', '_reconstruct')`, `('numpy.core.numeric', '_frombuffer')`
  - `('pandas._libs.internals', '_unpickle_block')`, `('pandas.core.frame', 'DataFrame')`, `('pandas.core.indexes.base', 'Index')`, `('pandas.core.indexes.base', '_new_Index')`, `('pandas.core.indexes.range', 'RangeIndex')`, `('pandas.core.internals.managers', 'BlockManager')`
- **Safe deserialization verdict:** Strict 11-global allowlist `AllowlistedPandasUnpickler` succeeded with zero blocked calls. *(Note: initial strict NumPy-only allowlist stopped cleanly at the opcode gate as designed because the files serialize `pandas.DataFrame` objects.)*

**Verified contents & noise statistics:**
- `v0.pkl`: `DataFrame(208, 1)`, col `'v0'` (`float64`), `‖v0‖_2 = 0.0165718`, `0` zero channels.
- `noise.pkl`: `DataFrame(100, 2)`, cols `['images', 'voltages']`:
  - `images`: 100 × `(64, 64)` `float64`, `NaN=0`, `Inf=0`, range `[0, 1]` (2 unique values).
  - `voltages`: 100 × `(208,)` **`complex128`**, `NaN=0`, `Inf=0`, `|z| = [0.0001185, med=0.0003024, max=0.003136]`, `Re = [5.797e-5, 0.003081]`, `Im = [-5.509e-5, 0.0006487]`.
- **Discrepancy check (`v0` vs `mean(noise.voltages)`):** `‖mean(|V|) - v0‖ / ‖v0‖ = 1.893%` (`v0[:4]` matches `mean|V|[:4]` to ~`1e-6`, e.g. `0.002704` vs `0.002705`, indicating small tank drift/run offset between `v0` and `noise.pkl`, and `v0` stores magnitude `|V|` rather than `Re(V)`).
- **Empty-tank noise CV (Sciospec EIT32, 100 frames):**
  - Complex noise CV (`‖V - mean(V)‖ / ‖mean(V)‖`): **median `2.021%`**, mean `1.987%`, p95 `3.135%`, max `3.745%` (**`SNR_med = 33.89 dB`**); `‖std(V, axis=0)‖ / ‖mean(V)‖ = 2.114%`.
  - Magnitude CV vs `v0` (`‖|V| - v0‖ / ‖v0‖`): **median `2.757%`**, max `4.651%` (**`SNR_med = 31.19 dB`**).
  - Real-part CV vs `v0`: median `2.781%`, max `4.335%`.
  - **Key implication:** Real Sciospec tank noise in `14833292` sits right in our **`30–34 dB`** Stage 2B evaluation band (NOT `40–60 dB`!), explaining why testing Regime B noise-augmented models at `30 dB` is critical.

---

## 5. Zenodo `25520786` (`50 / 100 kHz` Human EBI) vs `liuxx012` Motion Benchmark

Source table: `./eit_audit/stage1c_ext/logs/zenodo_25520786_site_cv.csv` (`21` files, `0` NaN/Inf, `fs = 1798.93 Hz`, `~30.3–30.9 s` each, 1 resting volunteer). Column order inferred from `OSCS/0..7/FREQ` `[50, 100, 500, 1000 kHz]`, decreasing `|Z|` with frequency, and ECG/PPG ranges (no header row inside `.txt`).

| Site / Source | State | `n` files | `50 kHz` `|Z|` mean (Ω) | `50 kHz` `|Z|` CV% med (min–max) | `50 kHz` phase CV% med | `100 kHz` `|Z|` mean (Ω) | `100 kHz` `|Z|` CV% med (min–max) | `100 kHz` phase CV% med |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`brachial`** (arm) | Resting | 3 | `77.48` | **`0.0351%`** (`0.0241–0.0355`) | `0.0842%` | `63.82` | **`0.0482%`** (`0.0361–0.0506`) | `0.0475%` |
| **`radial`** (wrist) | Resting | 7 | `87.43` | **`0.0871%`** (`0.0497–0.3704`) | `0.4254%` | `82.02` | **`0.0876%`** (`0.0643–0.4430`) | `0.4862%` |
| **`tibial`** (leg) | Resting | 4 | `112.59` | **`0.1241%`** (`0.1208–0.1270`) | `0.1502%` | `103.58` | **`0.1227%`** (`0.1202–0.1239`) | `0.0995%` |
| **`ulnar`** (wrist) | Resting | 3 | `221.64` | **`0.4400%`** (`0.2324–0.4840`) | `0.5536%` | `184.11` | **`0.1498%`** (`0.1265–0.5071`) | `0.3890%` |
| **`carotid`** (neck) | Resting (high-Z / respiration / pulse) | 4 | `1,308.09` | **`3.9612%`** (`2.6136–8.6134`) | `2.2626%` | `931.24` | **`3.1802%`** (`2.1483–7.5535`) | `3.4564%` |
| **`liuxx012` leg** *(Stage 1B)* | Fitness activity | — | — | `0.91%` | — | — | — | — |
| **`liuxx012` arm** *(Stage 1B)* | Fitness activity | — | — | `2.90%` | — | — | — | — |

**Takeaway:** Resting limb electrodes (`brachial`/`radial`/`tibial`/`ulnar`) exhibit **`0.035%–0.440%`** CV (`~47–69 dB` effective SNR) — an order of magnitude quieter than `liuxx012`'s active-motion leg (`0.91%`) and arm (`2.90%`). Conversely, high-impedance neck/carotid recordings (`~931–1,308 Ω`) jump to **`3.18%–3.96%`** median CV (up to `8.61%`, `~21–30 dB`), bracketing `liuxx012`'s arm motion noise and giving a realistic upper bound for drift/respiration/contact-Z stress tests.

---

## 6. Go / No-Go Recommendation for Stage 1C-C / Colab Phase 3B

All deferred entries with exact URLs, byte sizes, and MD5 checksums are stored in `./eit_audit/stage1c_ext/manifest_zenodo_selected.json` (`deferred_colab_candidates`):

| Deferred File | Size (SI) | License | Verdict | Why |
|---|---:|---|---|---|
| **`24120439/HeadPhantom.zip`** | `151.38 MB` | `cc-by-4.0` | **GO (Colab #1 priority)** | Real **3D head phantom w/ & w/o resistive skull** at **`1.175×` moderate contrast** (`4.00 → 4.70 mS/cm`) + paired `NoInc` refs + meshes/Jacobians. Best real validation for skull attenuation (note 32-el 3D, requires `h5py`). |
| **`14833292/potato_target.pkl`** | `588.61 MB` | `cc-by-4.0` | **GO (Colab #2 priority)** | **`13,717` real 16-el adjacent complex fdEIT frames (`1 kHz` & `500 kHz`)** across `1,247` tank positions + GT images! Exact `208`-ch vector. Use allowlisted `RestrictedUnpickler`. |
| **`14833292/pla_target.pkl`** | `496.84 MB` | `cc-by-4.0` | **GO (Colab #3 priority)** | **`13,717` real 16-el adjacent complex tdEIT frames (`1 kHz`)** pairing cleanly with `potato_target.pkl` for tdEIT vs fdEIT benchmarking on the exact same tank/positions. |
| **`3888381/realistic_tet_mesh_6c.msh`** | `250.95 MB` | `odc-by` | **GO (Colab Phase 3B mesh)** | 6-compartment MRI-derived head mesh (scalp, skull compacta/spongiosa, CSF, GM, WM) for upgrading Stage 2A's 2-layer cranial proxy (once dual-freq dielectric constants are literature-verified). |
| **`18440110/EIT_dataset(MAX30009+ADG706).zip`** | `1,424.82 MB` | `cc-by-4.0` | **CONDITIONAL / LATER** | Great `16`-el `49.984 kHz` MAX30009 HW match, but single zip `> 1.4 GB` with only 79 real frames (+ 200k EIDORS sims). Pull in Colab only after `24120439` + `14833292` pipelines are validated. |

**Unresolved gap:** `configs/dielectric_params.json`'s 12 dual-frequency (`10 kHz / 100 kHz`) human tissue slots remain **`UNVERIFIED_NEEDS_LITERATURE`** and still require primary peer-reviewed references (e.g., Gabriel et al. 1996 / IT'IS Foundation database).

---

## 7. Git Safety Verification

Read-only `git status --short -uall` confirmed:
- Modified: `.gitignore`
- Untracked: metadata/scripts/logs/reports inside `eit_audit/stage1c_ext/` (`manifest_zenodo_selected.json`, `stage1c_ext_report.md`, `stage1c_b_report.md`, `raw_zenodo/`, `raw_hf/`, `scripts/`, `logs/`, CSV/JSON summaries).
- **Zero files inside `eit_audit/stage1c_ext/downloads/`** (and zero `.zip`, `.mat`, `.pkl`, `.xls`, `.msh` payloads) are visible to Git.
- No `git add`, `git commit`, or `git push` was executed.
