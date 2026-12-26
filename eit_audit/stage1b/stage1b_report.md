# Stage 1B Report — Pragmatic File-Level Inspection of Tier B Kaggle Proxies

- **Date / Environment:** `2026-12-25 19:05 +07:00` | `LOCAL_MACHINE` | `Kaggle CLI 2.2.6` (run outside sandbox) | Python inspection inside sandbox.
- **Compliance:** Zero secrets/credentials read; `ERTForward.py` inspected **statically as text only** (never executed); zero `.ipynb` modified; zero packages installed; `stage1a/` and `stage1a_broad/` untouched. No full `3.23 GB` `eehernandez` archive downloaded.

---

## 1. Environment, Download Flag, Disk & Library Summary

Logged verbatim in `./eit_audit/stage1b/logs/step0_env.txt`.

- **Free disk space (`df -h .`):** `41G` available (`142G` total, `99G` used, `71%` on `/dev/nvme0n1p5`).
- **Verified `kaggle datasets download` flags:** `-f/--file FILE_NAME` (**single-file download confirmed working** on `liuxx012` and `eehernandez`), `-p/--path PATH`, `-w/--wp`, `--unzip`, `-o/--force`, `-q/--quiet`.
- **Python libraries (no installs):** `numpy 2.5.5`, `pandas 3.1.1`, `scipy 1.18.1`, `matplotlib 3.11.2`, **`h5py: MISSING`** *(extra check: `sklearn: YES`, `torch: YES`, `openpyxl: NO`)*.
- **Stage 1B download disk usage (`./eit_audit/stage1b/downloads/`):** **`688,977,252` B (`657.06 MiB` / `688.98 MB` SI)** total:
  - `eehernandez/`: `592,298,143` B (`564.86 MiB`) — `labels.csv` (`6,527` B) + `voltage.csv` (`592,291,616` B); no leftover `.zip`/`.kaggle-partial`
  - `paulopinheiro/`: `94,774,875` B (`90.38 MiB`) — 13 extracted files (12 CSVs + `ERTForward.py`)
  - `liuxx012/`: `1,821,132` B (`1.74 MiB`) — 2 single CSVs (`856,014` B arm + `965,118` B leg)
  - `yutingpei/`: `66,741` B (`65.18 KiB`) — 5 extracted files
  - `tarktunataalt/`: `16,361` B (`15.98 KiB`) — `data.csv`

---

## 2. Verified File-Level Findings

### 2.1 `paulopinheiro/fem-simulation` — *Synthetic 16-Electrode Circular FEM ERT (`pyEIT`)*
Log: `./eit_audit/stage1b/logs/paulopinheiro_inspection.txt` | License: **`unknown`**

- **Static audit of `ERTForward.py` (231 lines, NOT executed):**
  - Imports `pyeit.mesh`, `pyeit.eit.fem.Forward`, `pyeit.eit.utils.eit_scan_lines` (plus `numpy`, `matplotlib.pyplot`, `pandas`).
  - **Geometry:** `mesh.layer_circle(n_el=16, n_layer=4)` (train) and `n_layer=8` (test) — **unit circular disk (`r = 1.0`)**. Electrode model (`CEM` vs `PEM` / contact impedance): **`UNVERIFIED`** (`Forward(mesh_obj, el_pos)` called with defaults; `pyeit` not installed locally).
  - **Protocol:** Adjacent current injection + adjacent voltage measurement (`el_dist=1, step=1, parser='std'`) -> **`208` measurements/frame** on BOTH meshes.
  - **Physics:** **Real-only scalar conductivity** (`perm`, background `1.0`, inclusion `150..200` — single-freq/DC ERT), zero added measurement noise.
  - **Extension ease to fdEIT:** **High** — clean 231-line `pyEIT` script; straightforward to rewrite into a fresh controlled simulator with 2-frequency complex conductivity, physiological contrast ratios (`0.5:1–5:1`), localized single/multi inclusions, balanced Normal rows, and realistic SNR noise (once `pyEIT` is installed in Colab/venv).
- **Verified CSV inventory (ALL 12 CSVs headerless, 0 NaN, 0 Inf):**
  - `MeshNodes.csv`: `(81, 2)` `float64`, bbox `[-1, 1]²`, boundary radius `1.0` (`std/mean = 3.40e-17`, 32 boundary nodes). `MeshElements.csv`: `(128, 3)` `int64` (0-based).
  - `TestMeshNodes.csv`: `(289, 2)` `float64`, boundary radius `1.0` (`std/mean = 4.16e-17`, 64 boundary nodes). `TestMeshElements.csv`: `(512, 3)` `int64` (0-based).
  - `ReferenceVoltages.csv`: `(208, 1)` `float64`, `[0.01236, 0.10539]`. `ReferenceTestVoltages.csv`: `(208, 1)` `float64`, `[0.01236, 0.09773]`.
  - `ReferenceMaps.csv`: `(128, 1)` all `1.0`. `ReferenceTestMaps.csv`: `(512, 1)` all `1.0`.
  - **`Voltages.csv`: `(11264, 208)`** & **`Maps.csv`: `(11264, 128)`** *(exact row count is **`11,264`**, NOT `11,520` as metadata claimed!)*.
  - `TestVoltages.csv`: `(4, 208)` & `TestMaps.csv`: `(4, 512)` — only 4 test cases (4/3/2/1 inclusions at `(±0.4, 0)`, `(0, ±0.5)`, `d=0.1`, `perm=150..200`); confirms mesh-independent `208`-vector boundary interface, NOT a statistical test split.
- **CRITICAL data-quality structure (`Maps.csv` block-by-block):**
  - **Only `270 / 11,264` (`2.4%`) rows are Normal (`V == ref`, `dV == 0`)**, ALL identical noiseless copies (only 1 unique Normal vector).
  - **All `10,994` anomalous rows are positive-only high contrast (`150:1` to `201:1`)**, far above biological soft-tissue/cranial contrast.
  - Block breakdown:
    - `B1` (`0..1535`, `1,536` rows): 3 random localized circles (`14` missed centroids -> Normal; `1,523` unique vectors; `||dV||_2 ∈ [0, 0.375]`).
    - `B2` (`1536..2815`, `1,280` rows): `128` identical repeats of `10` concentric centered disks (`d=0..0.9`; `256` Normal rows at `d=0, 0.1`).
    - `B3` (`2816..3583`, `768` rows): single-element sweeps (`128 × 6`).
    - `B4..B7` (`3584..9727`, `6,144` rows): scattered random elements (`16, 12, 8, 8` — note duplicate `8`-element block in `ERTForward.py`).
    - `B8` (`9728..11263`, `1,536` rows): **full-mesh uniform random noise** (all `128` elements in `[151, 201]`, `||dV||_2 ≈ 0.6750–0.6752`).
  - **Sector coverage:** `dV = V - ref` has 0 constant/zero columns; `B1..B7` centroids span all 4 quadrants (`2113 / 4321 / 2399 / 2153`, +8 on exact `360°` float boundary) and all 8 × 45° sectors (`1014–2587`).
  - **Verdict:** **DO NOT train blindly on raw `11,264` rows** (`B8` is full-mesh noise, `B4..B7` are scattered elements, `B2` has 128× duplicates, contrast is 150–200×, and Normal class lacks noise). Best used as a **verified `pyEIT` protocol template & sanity check**, NOT as final physiological training data.

### 2.2 `tarktunataalt/breast-tissue-impedance-measurements` — *UCI Derived Spectral Summary*
Log: `./eit_audit/stage1b/logs/tiny_eis_inspection.txt` | License: **`CC-BY-SA-4.0`**

- **`data.csv`:** `16,361` B, shape **`(106, 10)`**, 0 nulls, **1 exact duplicate row** (rows `59` and `60`, both `gla`, `I0=197.0`).
- **Verbatim columns:** `['Class', 'I0', 'PA500', 'HFS', 'DA', 'Area', 'A.DA', 'Max.IP', 'DR', 'P']` (`Class` = `str`, 9 numeric `float64`).
- **Exact class counts:** `adi=22`, `car=21`, `mas=18`, `gla=16`, `fad=15`, `con=14`.
- **Feature ranges (notable flags):** `I0` `[103, 2800]`, `PA500` `[0.0124, 0.3583]`, `HFS` **`[-0.0663, 0.4677]`**, `DA` `[19.65, 1063.44]`, `Area` `[70.43, 174480]`, `A.DA` `[1.60, 164.07]`, `Max.IP` `[7.97, 436.1]`, `DR` **`[-9.26, 977.55]`**, `P` `[124.98, 2896.58]`.
- **Candidate binary splits:** `car` vs rest (`21 / 85`), `car+fad+mas` vs `gla+con+adi` (`54 / 52`), parenchymal (`car+fad+mas+gla`) vs `con+adi` (`70 / 36`).
- **Verdict:** **9 derived Cole summary features** — NOT raw per-frequency `(R, Xc)` sweeps. Useful strictly as a fast **10-second biological impedance binary-separation sanity check** (remember to drop duplicate row `60`).

### 2.3 `yutingpei/cole-dataset` — *Synthetic Complex Cole–Cole + Controlled Noise*
Log: `./eit_audit/stage1b/logs/tiny_eis_inspection.txt` | License: **`CC-BY-NC-SA-4.0`**

- **Files (`66,741` B total):** `metadata.csv` `(120, 3)`, `responses_preview.csv` `(200, 6)`, `train.npz` (`96`), `val.npz` (`12`), `test.npz` (`12`). Zero nulls, zero duplicates, zero NaN/Inf.
- **Verbatim CSV headers:** `metadata.csv` = `['sample', 'n_layers', 'noise_fraction']`; `responses_preview.csv` = `['sample', 'frequency_hz', 'z_real', 'z_imag', 'n_layers', 'noise_fraction']`.
- **Verbatim `.npz` keys:** `['frequencies', 'z', 'z_clean', 'rho', 'm', 'tau', 'c', 'h', 'layer_mask', 'n_layers', 'noise_fraction']`.
  - `frequencies`: `(20,)` `float32`, log-spaced **`0.001 Hz` to `8192.0 Hz`** (just below 10–100 kHz).
  - `z` (noisy) & `z_clean` (clean): `(N, 20)` **`complex64`** (`Re, Im` Cartesian format).
  - `noise_fraction`: `float32` in `[0.0102, 0.0299]` (~1–3% noise).
  - Ground-truth layers (`n_layers ∈ {3,4,5,6}`): `rho`, `m`, `tau`, `c`, `h` `(N, 6)` `float32` + `layer_mask` `(N, 6)` `bool`.
- **Verdict:** Non-biomedical (geoelectric 1D layered earth), tiny (`120` total spectra), **cleanest ready-made `(z_clean, z_noisy)` benchmark** for testing complex-impedance denoising / Hankel-SVD robustness.

### 2.4 `liuxx012/sport-activity-datasets-imu-and-bio-impedance` — *Real Human Arm/Leg 100 kHz BioZ + IMU*
Log: `./eit_audit/stage1b/logs/liuxx012_inspection.txt` | License: **`CC BY-NC 4.0`**

- **Single files downloaded (`1.82 MB` total):**
  - `FitnessActivityDataset/P0/day0/eis_imu_raw_data_arm_0.csv` (`856,014` B): `(4246, 13)`, 0 nulls, 0 dupes, duration `212.25 s`.
  - `FitnessActivityDataset/P0/day0/eis_imu_raw_data_leg_0_mo.csv` (`965,118` B): `(4780, 13)`, 0 nulls, 0 dupes, duration `238.95 s`.
- **Verbatim headers (identical):** `['Unnamed: 0', 'timestamp', 'series', 'frequency', 'magnitude', 'phase', 'ax', 'ay', 'az', 'gx', 'gy', 'gz', 'label']` (`label` is `float64` in arm: `0..6`; `int64` in leg: `0..4`).
- **Sampling rate (verified from `timestamp`):** `median_dt = 0.050 s` -> **`fs ≈ 20.0 Hz`**. Note BioZ values repeat across consecutive rows (zero-order hold): effective unique BioZ update rate is **`17.16 Hz`** (arm, `3,642/4,246` updates) and **`16.74 Hz`** (leg, `4,001/4,780` updates).
- **BioZ / EIS columns:**
  - **`frequency`:** **constant `100000.0` Hz (`100 kHz`, upper edge of target 10–100 kHz band!)** (`std = 0.0` in both files; `series = 'series_a'` only — NOT a multi-frequency sweep inside these 2 CSVs).
  - **Arm:** `magnitude` `[846.13, 977.66]` (mean `916.81`, std `26.62`, **CV = `2.90%`**), `phase` `[-0.3194, -0.1590]` (all negative, mean `-0.1747`, std `0.00807`).
  - **Leg:** `magnitude` `[599.85, 628.50]` (mean `617.59`, std `5.63`, **CV = `0.91%`**), `phase` `[-0.2103, -0.1910]` (all negative, mean `-0.1990`, std `0.00361`).
  - Units of `magnitude`/`phase`: **`UNVERIFIED`** inside CSV (plausibly Ω and radians ≈ −10° to −11.4°).
- **Verdict:** **High-value real human extremity noise/motion-artifact benchmark!** Directly quantifies realistic 100 kHz limb impedance drift (`~0.9%–2.9%` CV under vigorous fitness motion) paired with 6-axis IMU.

### 2.5 `eehernandez/eit-signal-reconstruction` (ITL-6K, folder `1022.1`) — *Real 16-Electrode Saline Phantom Raw AC Waveforms*
Log: `./eit_audit/stage1b/logs/eit_1022_1_inspection.txt` | License: **`CC-BY-SA-4.0`**

*(Initial Gate 4C download stalled at `49 MB / 565 MB`; cancelled and resumed cleanly via Kaggle CLI partial state to `592,291,616` B, `rc=0`, intact.)*

- **`labels.csv` (`6,527` B):** **NO header!** `724` raw lines = **`723` numeric `(x_px, y_px)` pairs** (`x ∈ [364, 712]`, `y ∈ [170, 542]`, `20` duplicate `(x, y)` pairs, 0 nulls; bbox center `(538, 356)`, median radius `146.5 px` — circular moving target!) + **1 trailing non-numeric footer line: `['Unknown Circles:', '0']`**.
- **`voltage.csv` (`592,291,616` B / `564.85 MiB`):** **Block-structured with `# Counter:<k>` comment lines** (`# Counter:2` .. `# Counter:724`):
  - **Exact shape:** **`723` unique blocks** × **`16` electrode rows/block** × **`2,048` integer values/row** = **`11,568` data rows**, **`23,691,264` total finite values** (`0` NaN, `0` Inf, `0` non-numeric, `0` non-integer floats, `0` negative values).
  - **Exact alignment:** `blocks == labels.csv numeric rows == 723`, `data rows == 723 × 16 == 11,568` (**exact match** to metadata claims `"16 electrodes"`, `"2048 values per electrode"`).
- **Hardware waveform & data-quality findings:**
  - **Raw unipolar 12-bit ADC AC waveforms** (NOT demodulated 208-element boundary voltage vectors!): clean blocks sit strictly in **`[314, 4095]`** (midpoint/DC offset **`~2040–2046`**, sinusoidal period ~12–13 samples).
  - **Corrupted startup frame caught:** **ONLY Block 0 (`# Counter:2`)** exceeds `4095` (`348 / 32,768` samples up to **`30,053`**; `mean=2255.5, std=2236.0`). All other **722 blocks (`# Counter:3..724`)** have `0` values `> 4095`.
  - **ADC upper-rail clipping:** **`73,779 / 23,691,264` (`0.311%`)** cells saturate at `4095`.
  - **Clean Block 10 FFT (`fs = 128 Hz` *conditional on metadata*; excitation/carrier frequency = `UNVERIFIED`):** narrowband peak cluster at **`9.75–10.25 Hz` (bins 156–164)** across electrodes (`el7`/`el8` amp `7.3–7.8e5` vs `el0..el3` amp `1.9–2.4e5`). Exact carrier frequency and injection/switching protocol across the 2,048 samples remain **`UNVERIFIED`** (`128 Hz` cannot directly sample 10–100 kHz without mixing/heterodyning or lower excitation).
  - **Empty-tank baseline:** **NO empty-tank reference frame inside `1022.1`** (all 723 labels are valid circular-trajectory coordinates; zero `0`/`empty`/`baseline` rows).
- **Verdict:** Authentic **real 16-electrode circular hardware phantom** with exact `(x, y)` localization ground truth — great **secondary real-hardware validation / sector-localization proxy** once Block 0 is dropped, footer line skipped, and a clean feature extractor (e.g., RMS / Hilbert / band-power per electrode, or checking author's `eehernandez/eit-sample-loading` kernel) is applied.

### 2.6 Deferred Tier B Datasets (Not Downloaded in Stage 1B)
- `abdulhadsuyuf/bracets` (`4.83 GB`, unknown `.eit` binary format, empty desc, `unknown` license, thoracic scope).
- `scaomath/eletrical-impedance-tomography-dataset` (`43.38 GB`, PDE NtD-map, `h5py` missing locally).
- `ukveteran/breast-tissue-data-set` (`29.6 KB`, `.xls`, `unknown` license, empty desc; redundant with `tarktunataalt`).
- `saideepaak/impedence` (`14.5 MB`, synthetic skin CSV with `8nodes`-vs-`25-node` contradiction).
- `arnoldodiazramirez/damage-in-composite-laminates-using-ert` (`3.01 MB`, `.xlsx` SHM composite laminate ERT; `openpyxl` missing locally).

---

## 3. Pragmatic Method ↔ Data Fit Matrix

| Option | Datasets Used | Direct Strengths | Key Limitations / Caveats | License Notes |
|---|---|---|---|---|
| **(a) Single-freq / difference-EIT MVP** | `paulopinheiro` (subset `B1`) + `eehernandez` (`1022.1`, blocks `1..722`) | Fast start; `paulopinheiro` already has 16-elec adj-adj `208`-vector `dV`; `eehernandez` adds **real 16-elec phantom** `(x, y)` sector labels (`722` clean frames). | `paulopinheiro` raw `11,264` rows contain noise/dups + `150–200×` contrast + noiseless Normal; `eehernandez` is **raw AC waveforms** (no empty-tank ref, `UNVERIFIED` carrier/protocol, 0.31% clipping). | `paulopinheiro`: **`unknown`** (do NOT redistribute raw CSVs); `eehernandez`: `CC-BY-SA-4.0`. |
| **(b) Controlled `pyEIT` 2-freq fdEIT simulator *(Recommended Core)*** | Re-written clean script modeled on `ERTForward.py` (`pyEIT`) + noise calibrated from `liuxx012` / `yutingpei` | **Exact scope match:** 16-elec circular belt, physiological contrast (`0.5:1–5:1`), balanced Normal vs Anomaly + exact sector/quadrant labels, **true 2-frequency complex `σ(f1), σ(f2)` (10–100 kHz Cole–Cole tissue params)**, realistic noise + ablation splits, zero license blocker. | Requires installing `pyEIT` (Colab/venv) — synthetic until paired with physical phantom/real hardware check (`eehernandez` `1022.1`). | Self-generated (`pyEIT` MIT/BSD; double-check repo license before release). |
| **(c) Multi-freq tissue & noise realism checks** | `tarktunataalt` (`data.csv`, 105 deduped rows) + `yutingpei` (`120` complex spectra) + `liuxx012` (`P0/day0` arm+leg) | `tarktunataalt`: 10-sec biological impedance binary baseline; `yutingpei`: exact `(z_clean, z_noisy)` denoising test; `liuxx012`: **real human arm/leg 100 kHz CV (`0.9%–2.9%`)** under motion. | `tarktunataalt` is summary features only (no raw sweeps); `yutingpei` is geoelectric `≤ 8.192 kHz`; `liuxx012` is single-freq `100 kHz` (non-tomographic). | `CC-BY-SA-4.0` / `CC-BY-NC-SA-4.0` / `CC BY-NC 4.0` (non-commercial OK for research/MTIC). |

---

## 4. Concrete Recommended Next Step — Stage 2 (Fastest Path to MTIC 2027, KTI Deadline: Jan 9, 2027)

With **15 days remaining** (`2026-12-25` → `2027-01-09`), pursue a **clean 2-track MVP** rather than chasing nonexistent Kaggle Tier A files:

1. **Primary Track (Core Model + Metrics — Colab/venv with `pyEIT`):**
   - Build a clean, reproducible **16-electrode circular `pyEIT` fdEIT simulator** (extending `ERTForward.py`'s exact `layer_circle(16)` + `eit_scan_lines(16, 1)` `208`-measurement template) with:
     - **Balanced Normal vs Single-Anomaly** (plus optional small 2-inclusion test split) at **physiological contrast (`0.5:1–5:1`, complex `σ` at `f1 = 10 kHz`, `f2 = 100 kHz`)** for both **cranial-like** (low-conductivity skull ring + soft tissue) and **extremity-like** (homogeneous/fat-skin ring + soft tissue) 2D cross-sections.
     - **Mesh-independent holdout** (`n_layer=4` or `6` train → `n_layer=8` test, just like `paulopinheiro`'s clean idea!) + **noise injection calibrated directly from Stage 1B's real human `liuxx012` 100 kHz motion CV (`0.9%–2.9%`)** and `1–3%` Gaussian/complex sweeps (`yutingpei`).
   - Train a **lightweight TinyML-ready baseline** (e.g., Logistic Regression / Linear SVM → compact 1D-CNN / MLP) on `ΔV` (and `ΔV_fd = V(f2) - V(f1)`) for **(1) Binary Normal vs Anomaly (AUROC, F1, sensitivity/specificity vs SNR)** and **(2) 4-quadrant / 8-sector localization accuracy** (exportable size/MACs/latency).
2. **Real-Hardware Validation Track (fast, zero simulator self-validation bias):**
   - Use **`eehernandez` `1022.1`** (clean Blocks `1..722`, skipping corrupted Block 0 and footer `'Unknown Circles:,0'`; briefly inspect `eehernandez/eit-sample-loading` kernel first!) to verify sector localization on **real 16-electrode circular phantom hardware** (per-electrode RMS / 10 Hz DFT magnitude → 16-dim feature vector → angular sector regression/classification using `(x_px, y_px)` relative to tank center).
   - Optionally include a **1-paragraph supporting spectral sanity check** (`tarktunataalt` 105 deduped rows, stratified CV) + **complex denoising benchmark** (`yutingpei` `z_clean` vs `z_noisy`).

This locks a defensible, honest, end-to-end **method ↔ data** story for the Jan 9, 2027 KTI deadline without waiting on external downloads or unknown-license archives. *(External Zenodo/KTC2023/EIDORS sourcing can run later as a post-KTI / full-paper upgrade.)*
