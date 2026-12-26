# Stage 3A Report — Stage 2B Reconciliation, Dielectric Config Schema & Colab-Ready Modular Refactor

- **Date / Environment:** `2026-12-25` | `LOCAL_MACHINE` | Working dir: `/home/hyo_seop1488/Documents/Programming/AI-ML_Engineer/EIT-Project`
- **Compliance:** Zero modifications to `stage1a/`, `stage1a_broad/`, `stage1b/`, `stage2a/`, `stage2b/`, or `site-packages` (verified timestamps unchanged). No `git init`/`commit`/`push` executed. Zero secrets/tokens read. Zero packages installed or upgraded. Zero fabricated literature constants.

---

## 1. Environment & Repo Status

Log: `./eit_audit/stage3a/logs/step0_inspect.txt`

- **Git & Structure (before Phase 3A):** `git` binary present (`/usr/bin/git`); `.git/`: **NO**; `.gitignore`: **NO** (created in Phase 3A); `notebooks/`: **NO** (created in Phase 3A with new `notebooks/colab_runner.ipynb` only).
- **Python & Packages (`./.venv_eit/bin/python`):** `Python 3.11.15` | `pyeit==1.2.4` | `numpy==2.4.6` | `scipy==1.17.1` | `pandas==3.1.2` | `matplotlib==3.11.2` | `scikit-learn==1.9.1` | `torch: MISSING` | `yaml: MISSING`.
- **Prior Stage Directories (intact):**
  - `./eit_audit/stage1a` (`Dec 25 17:26`)
  - `./eit_audit/stage1a_broad` (`Dec 25 17:58`)
  - `./eit_audit/stage1b` (`Dec 25 19:08`)
  - `./eit_audit/stage2a` (`Dec 25 19:59`)
  - `./eit_audit/stage2b` (`Dec 25 20:24`)

---

## 2. Stage 2B Reconciliation

Script: `./eit_audit/stage3a/scripts/reconcile_stage2b.py` | Log: `./eit_audit/stage3a/logs/reconcile.txt` | Outputs: `./eit_audit/stage3a/results/stage2b_reconciliation.{json,csv}`, `./eit_audit/stage3a/results/cranial_kframe_recalibrated.csv`.

### 2.1 Root-Cause Diagnosis of Minor Discrepancies

| Item (`F1_dv_norm`, `40 dB`, `test_mesh`) | Stage 2B Sec 1/3/4 CSV | Stage 2B Sec 5 TinyML CSV (`fp32 / int8`) | Exact Root Cause (Proven by Re-Evaluation) |
|---|---:|---:|---|
| `extremity` Binary `MLP(32,16)` (`AUROC`) | `0.929475` | `0.916962 / 0.916956` | **Identical weights** (`binary_regB_models.pkl`); only test AWGN RNG seed differed (`344` vs `7142`). On seed `344`, `sklearn` vs folded `fp32` agree to **`|diff| = 1.11e-16`**. |
| `extremity` Sector8 `MLP(64,32)` (`Acc`) | `0.7625` | `0.7525 / 0.7500` | **Identical architecture & trained weights** (`MLP(64,32)`); only test AWGN RNG seed & array length differed (`3342` on `400` rows vs `7142` on `800` rows sliced to `400`). |
| `cranial` Sector8 `MLP(64,32)` (`Acc`) | `0.5425` | `0.5575 / 0.5600` | **Identical architecture & trained weights** (`MLP(64,32)`); only test AWGN RNG seed & array length differed (`13342` on `400` rows vs `7242` on `800` rows sliced to `400`). |

### 2.2 `cranial_kframe_averaging.csv` Scope & Threshold Recalibration

Confirmed directly from `stage2b/scripts/run_binary_benchmark.py` L151–165:
1. **`0.5915 → 0.8478` (`base=30 dB`, `K=1 → 64`) is OVERALL cranial AUROC** (`800` `test_mesh` rows: `400` Normal + `200` Edema + `200` Tumor), **NOT** tumor-only AUROC.
2. **Threshold origin:** `thr_c` used in Stage 2B's `cranial_kframe_averaging.csv` was `bundle["thr_spec95"]` (`0.77175`), calibrated on **`val @ 40 dB`** (NOT `val @ 30 dB`).

Diagnostic comparison (`cranial`, Regime B `F1_dv_norm` `LogReg`, `base=30 dB`):

| `K` | Eff. SNR (`rel %`) | Overall AUROC | Tumor-only AUROC | Edema-only AUROC | Locked `val@40dB` (Stage 2B) `Spec / Ede / Tum` | Locked `val@30dB` `Spec / Ede / Tum` | Recalibrated `val@effSNR` `Spec / Ede / Tum` |
|---:|---|---:|---:|---:|---|---|---|
| `1` | `30.00 dB` (`3.162%`) | `0.5915` | `0.6415` | `0.5414` | `0.7050 / 0.435 / 0.515` | `0.9500 / 0.085 / 0.135` | `0.9375 / 0.095 / 0.170` |
| `4` | `36.02 dB` (`1.581%`) | `0.6645` | `0.7582` | `0.5709` | `0.7975 / 0.245 / 0.570` | `1.0000 / 0.000 / 0.060` | `0.9625 / 0.055 / 0.305` |
| `16` | `42.04 dB` (`0.791%`) | `0.7255` | `0.8221` | `0.6288` | `0.9700 / 0.110 / 0.460` | `1.0000 / 0.000 / 0.030` | `0.9650 / 0.155 / 0.480` |
| **`64`** | **`48.06 dB` (`0.395%`)** | **`0.8478`** | **`0.9436`** | **`0.7520`** | `1.0000 / 0.060 / 0.530` | `1.0000 / 0.000 / 0.025` | **`0.9550 / 0.300 / 0.770`** |

*(Key insight: when the decision threshold is properly recalibrated on `val` at the effective SNR `48.06 dB`, `K=64` averaging achieves **`77.0%` tumor recall** and **`30.0%` edema recall** at `95.5%` specificity — still confirming subtle edema remains difficult behind skull, while tumor-only AUROC reaches **`0.9436`**.)*

### 2.3 `extremity` Binary `LogReg` Identity Check (`0.5825 → 0.5819`)

Confirmed verbatim from `run_localization_and_tinyml.py` L242: the Section 5 TinyML audit row `extremity binary LogReg` (`0.5825 → 0.5819`) uses **`F1_dv_norm (208d)`** (`bin_models["extremity"]["bin_LogReg_RegB_F1"]`), which collapses under mixed `+/−` extremity contrast. Side-by-side comparison on `binary_benchmark.csv` (`test_mesh @ 40 dB`, Regime B):

| Feature | Model | AUROC (`40 dB`) | F1 (`Spec≥0.95`) | Spec | Sens |
|---|---|---:|---:|---:|---:|
| `F0_norm` (`3d`) | `NormThreshold` | **`0.9347`** | `0.8821` | `0.9450` | `0.8325` |
| `F1_dv_norm` (`208d`) | `LogReg` | `0.6031` | `0.4175` | `0.9575` | `0.2750` |
| `F2_hankel_svd` (`32d`) | `LogReg` | **`0.8977`** | `0.8354` | `0.9650` | `0.7425` |
| `F1_dv_norm` (`208d`) | `MLP(32,16)` | **`0.9295`** | `0.8813` | `0.9750` | `0.8075` |

### 2.4 Locked Canonical Baseline Table (Anchored to Exact Saved `*_int8.npz` Bundles)

Use **these exact numbers** for tomorrow's supervisor meeting and future manuscript comparisons (all anchored to `eit_audit/stage2b/models/*_int8.npz` and canonical RNG seeds recorded in `configs/baseline_mvp.json`):

| Saved Bundle (`eit_audit/stage2b/models/`) | Mode | Task | Metric | Seed (`40 / 30 dB`) | `fp32` (`40 dB`) | **`int8` (`40 dB`)** | `Δ` (`40 dB`) | **`int8` (`30 dB`)** | `int8` Bytes | MACs |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `extremity_binary_MLP32_16_int8.npz` | `extremity` | Binary | AUROC | `7142 / 7242` | `0.91696` | **`0.91696`** | `-0.00001` | `0.76531` | `7,576` | `7,184` |
| `extremity_sector8_MLP64_32_int8.npz` | `extremity` | Sector8 | Acc | `7142 / 7242` | `0.75250` | **`0.75000`** | `-0.00250` | `0.47500` | `16,448` | `15,616` |
| `cranial_binary_MLP32_16_int8.npz` | `cranial` | Binary | AUROC | `7242 / 7342` | `0.76939` | **`0.76919`** | `-0.00020` | `0.61692` | `7,576` | `7,184` |
| `cranial_sector8_MLP64_32_int8.npz` | `cranial` | Sector8 | Acc | `7242 / 7342` | `0.55750` | **`0.56000`** | `+0.00250` | `0.32250` | `16,448` | `15,616` |

*(Combined Binary + Sector8 Flash per mode: **`24,024 B` (`23.5 KiB`)**, **`22,800` MACs/frame**.)*

---

## 3. Dielectric Config Status (`configs/dielectric_params.json`)

- **PDF-Verified Single-Range Values (`10–100 kHz`, verbatim):**
  - `compact_skull`: `σ = [0.0043, 0.018] S/m` (`nominal 0.010`), `ρ = [55, 230] Ω·m`
  - `csf`: `σ = [1.79, 1.81] S/m`, `ρ = 0.55 Ω·m`
  - `healthy_brain_white_matter`: `σ = [0.07, 0.15] S/m` (`nominal 0.107`), `ρ = 9.3 Ω·m`
  - `vasogenic_edema`: `σ = 0.118 S/m`, `ρ = 8.5 Ω·m`
  - `glioblastoma`: `σ = [0.250, 0.500] S/m`, `ρ = [2.0, 4.0] Ω·m`
- **Explicitly Tagged Stage 2A Assumptions:** `extremity_soft_tissue_proxy_S_m = 0.25` (`ASSUMED_SOFT_TISSUE_HOMOGENEOUS_PROXY`); `fd_sensitivity_placeholder` (`PARAMETRIC_PLACEHOLDER`).
- **Dual-Frequency Slots for Phase 3B (`f1 = 10,000 Hz`, `f2 = 100,000 Hz`):** All **12** tissues (`scalp`, `compact_skull`, `csf`, `white_matter`, `gray_matter`, `vasogenic_edema`, `glioblastoma`, `hemorrhage`, `muscle`, `fat`, `cortical_bone`, `blood`) have every numeric field (`sigma_f1`, `eps_r_f1`, `sigma_f2`, `eps_r_f2`, `source_citation`, `doi_or_db`) strictly set to **`null`** and `"status": "UNVERIFIED_NEEDS_LITERATURE"`. Zero values guessed.

---

## 4. Modular Refactor & Colab-Readiness Verification

### 4.1 Created Files
- `configs/baseline_mvp.json`, `configs/dielectric_params.json`
- `src/__init__.py`, `src/sim_pyeit.py`, `src/features.py`, `src/models.py`, `src/real_val.py`, `src/train_eval.py`
- `requirements-colab.txt`, `.gitignore`, `notebooks/colab_runner.ipynb`
- `eit_audit/stage3a/scripts/{reconcile_stage2b.py,verify_phase3a.py}`
- `eit_audit/stage3a/logs/{step0_inspect.txt,reconcile.txt,verify_phase3a.txt}`
- `eit_audit/stage3a/results/{stage2b_reconciliation.json,stage2b_reconciliation.csv,cranial_kframe_recalibrated.csv,phase3a_verification.json}`
- `eit_audit/stage3a/smoke_out/smoke_summary.json` *(gitignored)*

### 4.2 Verification Summary (`verify_phase3a.py`)

| Check | Status | Details |
|---|:---:|---|
| `src.sim_pyeit` | **PASS** | `CompatibleMeshCircle` produces `(208,)` finite `v0`; complex mesh preserves `.imag` (`max\|Im\|=0.010410`); complex `perm` on real-initialized mesh raises `TypeError` cleanly. |
| `src.features` | **PASS** | Exact dims `F0=3`, `F1=208`, `F2=32`, `F3=240`, `fd_complex=416`; finite on zero-norm (`dV=0`) and random inputs. |
| `src.train_eval --smoke` parity | **PASS** | Device `cpu` (`0.692s`); **`max \|diff\| = 3.75e-06`** (`< 1e-4` target; exact `0.0` on `sector8`, rounding-only on `AUROC`). |
| `src.real_val` | **PASS** | Mock snippet verified footer skip, 16-elec block RMS/DFT/sat, LS circle fit, and strided/contiguous CV splitters *(full 592 MB CSV streaming skipped for speed)*. |
| Static path & secret hygiene | **PASS** | `9` files scanned (`src/*.py`, `configs/*.json`, `colab_runner.ipynb`): `0` hardcoded `/home/hyo_seop1488` paths, `0` secret leaks. |
| `notebooks/colab_runner.ipynb` | **PASS** | Valid `nbformat=4` JSON; `4` code cells parsed cleanly via `ast.parse` (not executed locally). |
| `configs/dielectric_params.json` | **PASS** | All `12` dual-frequency tissue slots strictly `null` / `UNVERIFIED_NEEDS_LITERATURE`. |
| `.gitignore` safety | **PASS** | Excludes `.kaggle/`, credentials/tokens, `.venv_eit/`, `stage1b/downloads/`, archives, `*.pt/*.pth/*.onnx`, `smoke_out/`, and defaults `stage2a/data/*.npz` (`5.85 MB`) to Drive; keeps `configs/`, `src/`, `notebooks/colab_runner.ipynb`, `requirements-colab.txt`, `progress.md`, and `stage*_report.md` trackable. |

### 4.3 Exact Parity Diff Table (`src.train_eval --smoke` vs Stage 2B Canonical)

| Mode | Task | Metric | Smoke `40 dB` | Canon `40 dB` | `\|diff\|` | Smoke `30 dB` | Canon `30 dB` | `\|diff\|` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `extremity` | Binary | AUROC | `0.91696` | `0.91696` | `3.75e-06` | `0.76531` | `0.76531` | `2.50e-06` |
| `extremity` | Sector8 | Acc | `0.75000` | `0.75000` | `0.0` | `0.47500` | `0.47500` | `0.0` |
| `cranial` | Binary | AUROC | `0.76919` | `0.76919` | `3.75e-06` | `0.61692` | `0.61692` | `1.25e-06` |
| `cranial` | Sector8 | Acc | `0.56000` | `0.56000` | `0.0` | `0.32250` | `0.32250` | `0.0` |

### 4.4 Colab T4 Handoff Instructions
1. Review `.gitignore` and initialize/push GitHub repo **only when ready** (or copy `configs/`, `src/`, `notebooks/colab_runner.ipynb`, `requirements-colab.txt`, and `eit_audit/stage2a/data/` + `eit_audit/stage2b/models/` to Google Drive `MyDrive/EIT-Project/`).
2. Open `notebooks/colab_runner.ipynb` in Google Colab → **Runtime → T4 GPU**.
3. Run Cells 1–5 to mount Drive, install `pyeit==1.2.4` (`--no-deps`, preserving Colab's CUDA `torch`), and confirm parity via `python3 -m src.train_eval --smoke`.

---

## 5. Supervisor Meeting Ready Summary (Pak Ridwan — Dec 26, 2026)

- **Canonical TinyML Baseline (Reconciled, Mesh-Independent `n_layer=8 → 10`, Symmetric `int8`):**
  - **Extremity:** Binary `MLP(32,16)` AUROC **`0.917`** (`40 dB`) / `0.765` (`30 dB`); Sector-8 Acc **`0.750`** (`40 dB`).
  - **Cranial (2-layer skull+brain proxy; no scalp/CSF):** Binary `MLP(32,16)` AUROC **`0.769`** (`40 dB`) / `0.617` (`30 dB`); Sector-8 Acc **`0.560`** (`40 dB`).
  - **Footprint:** Combined Binary + Sector-8 **`23.5 KiB`** Flash (`24,024 B`, `22,800` MACs/frame, `|ΔAUROC| ≤ 0.0002`, `|ΔAcc| ≤ 0.0025` vs `fp32`).
- **Feature Ablation (Honest Verdict):** Normalized `208d` `ΔV` (`F1_dv_norm`, `0.0031 ms/frame`) is `~197×` faster and beats the discrete Hilbert-Hankel SVD proxy (`F2`, `0.6107 ms/frame`) with nonlinear `MLP`s. However, polarity-invariant `F2` rescues **linear** models under mixed `+/−` extremity contrast (`LogReg 0.898` vs `0.603`; `Ridge PE/R = 0.142`, `7.0°` median error).
- **Honest Physical Detection Limits:** Subtle **cranial edema (`0.118–0.160 S/m`, median `0.099%` behind skull)** remains below realistic noise floors without multi-frame averaging. With `K=64` coherent averaging at `30 dB` (effective `48.1 dB`), recalibrated `LogReg` achieves **`0.848` overall AUROC**, **`0.944` tumor-only AUROC** (`77.0%` recall @ `95.5%` spec), and **`0.752` edema-only AUROC** (`30.0%` recall).
- **Mandatory Hardware Design Constraints:** Independent per-electrode jitter (`±1.5°`) induces `9.3%–13.3%` baseline shift and collapses `F0_norm` AUROC to `0.56–0.58` (`FPR=1.00`), proving **rigid fixed-spacing belt indexing** is required. Global nominal cranial referencing collapses AUROC to `0.515` (`24.5%` shift), proving **subject-specific baseline or true dual-frequency `fdEIT`** is essential.
- **Real Hardware Proof (`eehernandez` `1022.1`, 722 clean blocks, non-leaky strided-20 CV):** `84.6%` quadrant-4, `77.0%` sector-8 (`93.2%` `±1` adjacent), **`9.76°` median angular error** *(no empty-tank ref, localization only; `fs=128 Hz` metadata conditional)*.
- **Colab-Ready Codebase:** Clean `src/`, `configs/`, `requirements-colab.txt`, `.gitignore`, and `notebooks/colab_runner.ipynb` verified with `max |diff| = 3.75e-06` parity against Stage 2B. All 12 dual-frequency (`10 kHz / 100 kHz`) tissue dielectric slots are explicitly held `UNVERIFIED_NEEDS_LITERATURE`.

**4 Focused Questions to Confirm with Pak Ridwan Tomorrow (Dec 26):**
1. **MTIC 2027 (due Jan 9, 2027) scope:** Lock the KTI manuscript on current verified Stage 2B/3A simulation + `1022.1` phantom results (honestly framing 2-layer PEM & `PARAMETRIC_PLACEHOLDER` as future work), or allocate time to add literature-verified dual-frequency `fdEIT` first?
2. **Preferred dielectric reference source:** Confirm using Gabriel et al. (1996) / IT'IS Foundation database values for the 12 tissue slots at `10 kHz` vs `100 kHz` (`σ`, `ε_r`) in `configs/dielectric_params.json`.
3. **Priority for Phase 3B (Colab):** Which upgrade matters most for our follow-up — (a) CEM contact impedance & 3-layer (scalp+skull+CSF+brain) head model, (b) anatomical CT/MRI-derived head meshes, or (c) dual-frequency complex `fdEIT`?
4. **Target MCU for hardware benchmark:** Confirm ESP32-S3 vs STM32 Cortex-M4 so we export the `23.5 KiB` `int8` C header arrays for real on-device latency measurement.
