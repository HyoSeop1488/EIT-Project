# EIT-Project

Portable frequency-difference Electrical Impedance Tomography (fdEIT) early triage pipeline using a 16-electrode circular belt (`22.5°` spacing) and TinyML `int8` inference.

## Scope (Stage 3A Baseline in `src/` & `configs/`)

- **Task:** Binary anomaly detection (`Normal` vs `Anomaly`) and coarse localization (`8` sectors / `4` quadrants). Pathology classification (e.g., tumor vs edema) is deferred to a later stage.
- **Priority modes:**
  1. `extremity` — homogeneous soft-tissue proxy (`0.25 S/m`, tagged `ASSUMED_SOFT_TISSUE_HOMOGENEOUS_PROXY`).
  2. `cranial` — 2-layer concentric skull + brain proxy (scalp and CSF omitted).
- **Target band:** `10–100 kHz` fdEIT. Single-range conductivity values in `configs/dielectric_params.json` are carried verbatim from the project plan.

## Current Status

- **`src/`, `configs/`, and `notebooks/`** still reflect the **Stage 3A** baseline (`adj_d1` 208-channel PEM, `23.5 KiB` `MLP int8` bundle).
- **`configs/dielectric_params.json`** still has all **12** dual-frequency (`10 kHz / 100 kHz`) tissue slots set to `null` (`UNVERIFIED_NEEDS_LITERATURE`).
- **Seven read-only exploration studies** (Stage 1C-C + six Stage 3B explorations) are checkpointed at commit `0a5e530` inside `eit_audit/` and have **not yet been promoted** into `src/`/`configs/` (`Step 3B-1`).

## Repository Layout

```text
configs/
  baseline_mvp.json          # Canonical Stage 2A/2B protocol, noise, seeds & int8 bundles
  dielectric_params.json     # Single-range values + 12 null dual-frequency slots
src/
  sim_pyeit.py               # pyEIT 1.2.4 NumPy 2.x wrapper, complex mesh init & generator
  features.py                # F0_norm, F1_dv_norm, F2_hankel_svd (32d proxy), F3_hybrid
  models.py                  # Lightweight baselines + pure-NumPy symmetric int8 PTQ
  real_val.py                # Streaming parser & CV splitters for real phantom data
  train_eval.py              # CPU/GPU-ready CLI runner (--smoke parity check)
notebooks/
  colab_runner.ipynb         # Google Colab T4 launcher
eit_audit/
  progress.md                # Portable stage handoff log (Stage 1A through Phase 3A)
  stage1a/, stage1a_broad/   # Read-only Kaggle discovery (218 unique slugs audited)
  stage1b/                   # File-level audit scripts, logs & report (raw downloads excluded)
  stage1c_ext/               # Zenodo/HF triage + Stage 1C-C KIT4/KIT5 & Nolte real tank audit
  stage2a/                   # Synthetic dataset scripts, manifest, logs & plots (.npz excluded)
  stage2b/                   # Benchmarks, ablations, plots, metrics & int8 MLP bundles
  stage3a/                   # Stage 2B reconciliation & Phase 3A verification artifacts
  stage3b_explore_physics/   # Excitation patterns, CSF shunting, belt slip & frontend probes
  stage3b_explore_ml/        # Radial shrinkage/GN, F2 ablation, rel-order & CircCNN_tiny
  stage3b_explore_cem/       # 2D CEM solver, z_l swings, scalp sweat & 4-layer head
  stage3b_explore_tinygn/    # Unclipped λ/NOSER, <=24 KiB TinyGN+CircCNN, scalp & jitter+z_k
  stage3b_explore_3d/        # WWU DUNEuro 3888381 6-comp MRI head & 3D FVM attenuation
  stage3b_explore_fdeit/     # 10/100 kHz primary-lit proposal & complex 2D CEM fdEIT
requirements-colab.txt       # Verified package pins (Python 3.11.15, pyeit==1.2.4)
```

## Exploration Checkpoint Summary (Commit `0a5e530`)

All seven reports below are read-only exploration archives (`src/` and `configs/` unchanged):

| Report | Focus | Key Verified Findings | Scope / Caveat |
|---|---|---|---|
| [`stage1c_c_report.md`](eit_audit/stage1c_ext/stage1c_c/stage1c_c_report.md) | Real tank/phantom data (Zenodo `24120439` KIT4/KIT5 & `14833292` Nolte) | KIT5 frontal `non-uniform` cuts skull attenuation (`6.94×`/`4.51×` vs `skip-1` `11.15×`/`7.00×`; `1.8–1.9×` larger skull-side shift). Nolte `14833292`: `pla` is real `|V|`, `potato` has `+155.7°` phase + `0.55–2.84×` gain (`p10–p90`) + `+3.0%` run jump; zero-shot `int8` MLP hits `0.8910` AUROC (`PLA` vs `mean(\|noise\|)`) and `0.498` S8 after `flip+180°` fix. | KIT4/KIT5 excitation freq is `UNKNOWN`; Nolte has no `500 kHz` noise (no `fdEIT` binary AUROC). |
| [`explore_physics_report.md`](eit_audit/stage3b_explore_physics/explore_physics_report.md) | 16-el patterns, 3-layer CSF proxy, elastic belt & frontend | `skip3_d4 (192 ch)` beats `adj_d1 (208 ch)` (`1.94×` shift, `8.95°` vs `17.73°`, S8 `0.695` vs `0.490`) and cuts belt distortion `19.4–23.2%` (cranial 2L; `20.1–33.8%` ext jitter/stretch, `6.0–6.6%` ext ellipse). Thin CSF still cuts signal `2.5–2.9×` (matched `n14`). Jitter aug (`±1.5°`, ext `adj-208`, `40 dB`) drops FPR `0.70 → 0.07` but collapses recall `0.71 → 0.17`. `α`-rescaling fixes `+3.0%` jump. | `pyeit` PEM only (no `z_l`), no scalp; `+155.7°` complex test is `PARAMETRIC_PLACEHOLDER`. |
| [`explore_ml_report.md`](eit_audit/stage3b_explore_ml/explore_ml_report.md) | Radial error (`PE/R`), `F2` ablation, `rel-order` & `CircCNN_tiny` | Excitation-relative `(m - ex_a) % 16` makes rotations exact `np.roll` (`err=0`). One-step `GN_Tikhonov_abs` fixes radial shrinkage (`r_bias 0.93–0.99`, med `PE/R 0.161` cranial `hybrid_full`). `F2` wins on linear `adj_d1` (`0.867`) but trails `F1_signed`/`F_abs` on `skip3_d4`. `CircCNN_tiny` uses `2.86 KiB` (`skip3_d4`, `max \|ΔAUROC\| = 0.0004` @ `40 dB`, `0.0005` @ `30 dB`). | 2D PEM 2-layer; `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`. |
| [`explore_cem_report.md`](eit_audit/stage3b_explore_cem/explore_cem_report.md) | 2D CEM solver, `z_l` swings, scalp sweat & 4-layer head | Verified saddle-point 2D CEM (`reciprocity 6.94e-15`, `adj J vs 4th-order FD 7.11e-8`). Loose-contact masking cuts error `2.2–3.3×` but leaves `0.08–0.14%` passive-shunt residual. `2×` sweat drifts `32.7–46.3%`. `skip5_d6` yields `5.5×` larger raw `‖ΔU‖` than `adj_d1` on 4-layer head. | 2D unit-depth slice (`h_z = 1 m`); single-range conductivities only. |
| [`explore_tinygn_report.md`](eit_audit/stage3b_explore_tinygn/explore_tinygn_report.md) | Unclipped `λ`/NOSER, `<=24 KiB` `TinyGN+CircCNN`, thin scalp & joint stress | Combined `TinyGN + CircCNN_tiny` fits in **`5.65 KiB`** (`skip5_d6`, `grid96_svd_k12`) or **`5.83 KiB`** (`hybrid_full`, `grid48_svd_k8`). Thin physiological scalp (`6.5–7.6 mm`) lifts `10 mm` tumor `skip5_d6` to `0.338%` (`+0.58 dB` vs `50 dB`). Jitter (`±0.25°`: `1.05–1.47%`) + `1-el 5×` `z_k` combine in quadrature (`0.998–0.999`). | `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`; 2D slice only. |
| [`stage3b_3d_report.md`](eit_audit/stage3b_explore_3d/stage3b_3d_report.md) | WWU DUNEuro `3888381` 6-comp MRI head & 3D FVM attenuation | `skip5_d6`/`opp_unique` lead `adj_d1` by `2.17–2.44×` (`T10_ctr`) / `2.34–2.64×` (`T20_ctr`) in 3D center. 3D axial spread cuts `20 mm` tumor `14.1–19.9×` (`0.0312–0.0605%` → **`64.4–70.1 dB`** @ `0 dB`, **`74.4–80.1 dB`** @ `+10 dB`) and coarse `10 mm` tumor (`5–9` vox) `20.6–88.9×` (`79.2–87.9 dB` @ `0 dB`; `T10_ctr` vol-norm `0.0066%`, `83.6 dB`). Setting B (`spong=0.025, GM=0.250`) cuts `10 mm` 2D shift `1.19–5.40×` (`skip5_d6`; `1.15–5.87×` all protocols). | Single 49 y male MRI (`odc-by`), `4.0 mm` FVM, `+Y/-Y` L/R chirality unverified; **`tdEIT` only**. |
| [`explore_fdeit_report.md`](eit_audit/stage3b_explore_fdeit/explore_fdeit_report.md) | Primary-lit `10/100 kHz` proposal & complex 2D CEM `fdEIT` | Proposal JSON ([`proposed_dielectric_params_verified.json`](eit_audit/stage3b_explore_fdeit/results/proposed_dielectric_params_verified.json)): 9 Gabriel (1996c)/IFAC App. C tissues verified (`11` raw Cole–Cole entries). Simultaneous `10/100 kHz` `c_i`-calibrated `fdEIT` (`skip5_d6`) suppresses `±0.25°` jitter **`84.9×`** (`flat_z`) / **`41.8×`** (`yang_z`); async `±0.50°` worsens to `2.924%` (`skip5_d6`). Clotted blood flips phase (`+110.4°`, `ΔΔU_fd,c 0.0944%`). `c_i` clears Nolte-modeled AFE mismatch (`159.8% → 1.19e-14%`). | **2D slice (`h_z = 1 m`) only; `fdEIT` 3D NOT tested.** `GBM*`/`edema*` remain parametric brackets. |

### Key Open Items & Caveats

- **Dielectric status:** `configs/dielectric_params.json` remains untouched (`12` dual-freq slots = `null`). `proposed_dielectric_params_verified.json` is a **proposal only**: `9` Gabriel (1996c)/IFAC App. C tissues are verified, `hemorrhage` is a fresh-blood vs clotted-blood bracket (parametric `ε_r`), and `glioblastoma`/`vasogenic_edema` remain `PARAMETRIC_PATHOLOGY_BRACKET` (`NEEDS_MANUAL_CITATION_CHECK`).
- **3D & `fdEIT` SNR margins (`-20·log10(rel_shift)`):**
  - `tdEIT` 3D `skip5_d6` (`3888381`, Setting A, `4.0 mm` FVM): `20 mm` tumor requires `64.4–70.1 dB` (`0 dB` margin) / `74.4–80.1 dB` (`+10 dB` margin); coarse `10 mm` tumor (`5–9` voxels) requires `79.2–87.9 dB` (`0 dB` margin).
  - `fdEIT` 2D `skip5_d6` (`ΔΔU_fd,c`, `thin_fine`, dB computed from unrounded CSV floats): `0.02–0.09%` (`60.9–74.0 dB` at `0 dB` / `70.9–84.0 dB` at `+10 dB`) spans dispersive `10–20 mm` cases (`0.0208%–0.0944%`, plus `20 mm` `hemorrhage_fresh` `0.0182%` ≈ `74.8 dB`, exact `60.5–74.8 dB` at `0 dB`). It does **not** cover weaker `10 mm` cases (`vasogenic_edema*` `0.0110%` ≈ `79.2 dB`, `flat_sig*` `0.0074%` ≈ `82.6 dB`, `nondisp*` `0.0078%` ≈ `82.1 dB`, `hemorrhage_fresh` `0.0038%` ≈ `88.3 dB` at `0 dB`) or `20 mm` `flat_sig*` (`0.0072%` ≈ `82.8 dB`) / `nondisp*` (`0.0084%` ≈ `81.5 dB`). **`fdEIT` 3D is NOT yet tested.**
- **MCU & hardware status:** `TinyGN + CircCNN_tiny` sizes (`5.65 KiB` / `5.83 KiB`), quantization, and desktop timings are `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, and `DESKTOP_CPU_TIMING_ONLY` — not measured on physical MCU Flash/SRAM. The **AFE reference audit (`#4B`) has NOT been performed** yet (no verified hardware SNR or safety specs are claimed).
- **Dataset caveats:** KIT4/KIT5 (`24120439`) excitation frequency is `UNKNOWN`; WWU DUNEuro (`3888381`) `+Y/-Y` left/right chirality is unverified without an MRI header.

## Canonical TinyML `int8` Baseline

Evaluated on mesh-independent `test_mesh` (`n_layer=10`, trained on `n_layer=8`) with `F1_dv_norm` (`208` adjacent channels) and canonical seeds from `configs/baseline_mvp.json` (source: `eit_audit/stage2b/results/tinyml_int8_audit.csv` and `eit_audit/stage3a/stage3a_report.md`):

| Bundle (`eit_audit/stage2b/models/`) | Mode | Task | Metric | `fp32` (`40 dB`) | `int8` (`40 dB`) | `int8` (`30 dB`) | Flash (`B`) | MACs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `extremity_binary_MLP32_16_int8.npz` | `extremity` | Binary | AUROC | `0.91696` | `0.91696` | `0.76531` | `7,576` | `7,184` |
| `extremity_sector8_MLP64_32_int8.npz` | `extremity` | Sector8 | Acc | `0.75250` | `0.75000` | `0.47500` | `16,448` | `15,616` |
| `cranial_binary_MLP32_16_int8.npz` | `cranial` | Binary | AUROC | `0.76939` | `0.76919` | `0.61692` | `7,576` | `7,184` |
| `cranial_sector8_MLP64_32_int8.npz` | `cranial` | Sector8 | Acc | `0.55750` | `0.56000` | `0.32250` | `16,448` | `15,616` |

Combined Binary + Sector8 footprint per mode: **`24,024 B` (`23.5 KiB`)**, **`22,800` MACs/frame** (`|ΔAUROC| <= 0.0002`, `|ΔAcc| <= 0.0025` vs `fp32` at `40 dB`; extremity binary rounds to `0.91696` in both, unrounded `Δ = -0.000006`).

### Key Verified Findings & Limitations

- **Feature ablation:** `F1_dv_norm` (`208d`) MLP outperforms the discrete Hilbert-Hankel + matrix-pencil proxy `F2_hankel_svd` (`32d`, *not* full 3D D-bar CGO) under noise; `F2` gives a strong linear baseline under mixed `+/−` extremity contrast where linear `F1` collapses.
- **Physical constraints:** Rigid fixed-spacing electrode indexing and subject-specific baseline referencing are mandatory (`±1.5°` independent jitter yields `F0_norm` `FPR = 1.00`; global nominal cranial ref drops `F1_dv_norm LogReg` AUROC to `0.5146`).
- **Frame averaging (`cranial`, `F1_dv_norm LogReg`, `base=30 dB`, `K=64` → eff. `48.06 dB`):** Overall AUROC rises `0.5915 → 0.8478`; recalibrated at `Spec = 0.955`, tumor-only AUROC is `0.9436` (`77.0%` recall) while subtle edema behind skull remains `0.7520` (`30.0%` recall).
- **Geometry & physics limitations (Stage 3A baseline):** 2D circular PEM forward model (no contact impedance, no 3D geometry); 2-layer cranial proxy omits scalp and CSF.
- **Unverified parameters & latency (Stage 3A baseline):** All 12 dual-frequency (`10 kHz / 100 kHz`) dielectric slots remain `null` (`UNVERIFIED_NEEDS_LITERATURE`), `fd_sensitivity_placeholder` is tagged `PARAMETRIC_PLACEHOLDER`, and MCU latency (`< 1.5 ms/frame`) is analytical only (unmeasured on hardware).

## Quickstart

### Local (Python 3.11)

```bash
python3.11 -m venv .venv_eit
source .venv_eit/bin/activate
pip install --no-deps pyeit==1.2.4
pip install numpy==2.4.6 scipy==1.17.1 pandas==3.1.2 matplotlib==3.11.2 scikit-learn==1.9.1
```

Generate the synthetic Stage 2A `.npz` datasets (gitignored, **`4.89 MB` SI** across 9 `.npz` files; **`5.85 MB` SI / `5.58 MiB`** including `manifest.csv` and `generation_metadata.json`) or copy them from Google Drive into `eit_audit/stage2a/data/`, then run the parity smoke test:

```bash
python3 eit_audit/stage2a/scripts/generate_eit_dataset.py
python3 -m src.train_eval \
  --config configs/baseline_mvp.json \
  --data-dir ./eit_audit/stage2a/data \
  --out-dir ./eit_audit/stage3a/smoke_out \
  --mode both --device auto --smoke
```

### Google Colab

Open [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb), switch runtime to **CPU Python 3** (sufficient for the `--smoke` parity check; note the notebook header still mentions **T4 GPU** for Phase 3C), sync the gitignored `eit_audit/stage2a/data/` directory via Google Drive (`eit_audit/stage2b/models/*_int8.npz` are already tracked in Git), and run the **4 code cells** (`pyeit==1.2.4` is installed with `--no-deps` to preserve Colab's native CUDA PyTorch).

## Collaborator Notes: Excluded Data, Licenses & Attribution

Intentionally excluded via `.gitignore` (not redistributed in this public repo):

- **Raw downloads & heavy binaries:** `eit_audit/stage1b/downloads/`, `eit_audit/stage1c_ext/downloads/`, `*.pkl`, `*.pickle`, `*.joblib`, `*.zip`, `*.tar*`, `*.h5`, `*.hdf5`, `*.pt`, `*.pth`, `*.onnx`, `*.mat`, `*.eit`, `*.nii`, `*.nii.gz`, `*.msh`, `*.vtk`, `*.xls`, `*.xlsx`, and `eit_audit/stage3a/smoke_out/`.
- **Generated / derived `.npz` arrays:** `eit_audit/stage2a/data/*.npz` (default to Google Drive), `eit_audit/stage2b/results/eehernandez_plot_cache.npz`, `eit_audit/stage1c_ext/stage1c_c/*.npz`, and `eit_audit/stage3b_explore_3d/results/duneuro_6c_vox2mm.npz` (`odc-by`).
- **Literature cache & third-party dumps:** `**/lit_cache/`, `eit_audit/**/*.pdf`, extracted paper text logs (`eit_audit/stage3b_explore_fdeit/logs/{gabriel_1996c,yang_2016,yang_2017,yang_2017_contact}.txt`), `eit_audit/stage1c_ext/stage1c_c/doc_*.txt`, `eit_audit/stage1c_ext/stage1c_c/kit_static_scripts_dump.txt`, and `eit_audit/stage1c_ext/stage1c_c/kit4_kit5_inspect.json`.
- **Secrets & environments:** `.kaggle/`, credential/key/env files, `.venv_eit/`, caches, `*.bak`, and `*.swp`.

Datasets audited or referenced in reports:

| Kaggle Slug | Usage in Reports | License Reported | Redistributed? |
|---|---|---|---|
| `paulopinheiro/fem-simulation` | Static read-only review of `ERTForward.py` only; CSVs unused | `unknown` | No |
| `eehernandez/eit-signal-reconstruction` (`1022.1`) | Real 16-electrode phantom validation metrics (`722` clean blocks) | `CC-BY-SA-4.0` | No |
| `liuxx012/sport-activity-datasets-imu-and-bio-impedance` | `100 kHz` human arm/leg CV noise calibration (`2.90%` / `0.91%`) | `CC BY-NC 4.0` | No |
| `tarktunataalt/breast-tissue-impedance-measurements` | Biological impedance summary proxy CV (`105` deduped rows) | `CC-BY-SA-4.0` | No |
| `yutingpei/cole-dataset` | Complex Cole-Cole denoising benchmark (`120` spectra) | `CC-BY-NC-SA-4.0` | No |

External Zenodo records referenced in Stage 1C-C / Stage 3B-Explore-3D (raw files excluded via `.gitignore`): `24120439` (`cc-by-4.0`, KIT4/KIT5), `14833292` (`cc-by-4.0`, Nolte tank), `3888381` (`odc-by`, WWU DUNEuro 6-compartment MRI head), plus Stage 1C-B records `10986692`, `1203914`, `25520786` (`cc-by-4.0`) and `16838` (`cc-by-sa-4.0`).

Forward modeling uses `pyeit==1.2.4` (BSD license; NumPy 2.x compatibility handled cleanly via `CompatibleMeshCircle` in `src/sim_pyeit.py`).

**Repository license:** No `LICENSE` file currently exists at the repo root (TBD).

## Next Steps

- **`Step 3B-1` (`feat/step3b-1` branch):** Promote the 9 verified Gabriel (1996c)/IFAC App. C tissues and dual-state `hemorrhage` bracket from `proposed_dielectric_params_verified.json` into `configs/dielectric_params.json` (keeping `glioblastoma`/`vasogenic_edema` flagged `NEEDS_MANUAL_CITATION_CHECK`), and integrate canonical `rel-order`, `skip5_d6`/`hybrid_full`, `c_i` calibration, and CEM helpers into `src/`.
- **`#4B` AFE Reference Audit:** Audit commercial AFE/MUX datasheets, SNR budgets (`lock-in` + `K`-frame averaging), simultaneous `10/100 kHz` excitation, `z_l` pre-scan, and patient safety limits.
- **Optional `fdEIT` 3D Check:** Run a non-Hermitian complex 3D solver on `3888381` to measure realistic 3D `fdEIT` attenuation/SNR margins.
- **Phase 3C (Colab T4):** Train PyTorch `CircCNN` / `ResNet1D` / `ComplexCNN` models with `c_i`-calibrated simultaneous `fdEIT` inputs, QAT, and `TinyGN` SVD compression.
- **Phase 4 (Bench & Hardware):** AFE bench testing, dispersive phantom acquisition with empty-tank references, sim-to-real fine-tuning, and C-header deployment to MCU.
