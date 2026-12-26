# EIT-Project

Portable frequency-difference Electrical Impedance Tomography (fdEIT) early triage pipeline using a 16-electrode circular belt (`22.5°` spacing) and TinyML `int8` inference.

## Scope

- **Task:** Binary anomaly detection (`Normal` vs `Anomaly`) and coarse localization (`8` sectors / `4` quadrants). Pathology classification (e.g., tumor vs edema) is deferred to a later stage.
- **Priority modes:**
  1. `extremity` — homogeneous soft-tissue proxy (`0.25 S/m`, tagged `ASSUMED_SOFT_TISSUE_HOMOGENEOUS_PROXY`).
  2. `cranial` — 2-layer concentric skull + brain proxy (scalp and CSF omitted).
- **Target band:** `10–100 kHz` fdEIT. Single-range conductivity values in `configs/dielectric_params.json` are carried verbatim from the project plan; all **12** dual-frequency (`10 kHz / 100 kHz`) tissue slots remain strictly `null` (`UNVERIFIED_NEEDS_LITERATURE`) pending peer-reviewed citations.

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
  stage2a/                   # Synthetic dataset scripts, manifest, logs & plots (.npz excluded)
  stage2b/                   # Benchmarks, ablations, plots, metrics & int8 MLP bundles
  stage3a/                   # Stage 2B reconciliation & Phase 3A verification artifacts
requirements-colab.txt       # Verified package pins (Python 3.11.15, pyeit==1.2.4)
```

## Canonical TinyML `int8` Baseline

Evaluated on mesh-independent `test_mesh` (`n_layer=10`, trained on `n_layer=8`) with `F1_dv_norm` (`208` adjacent channels) and canonical seeds from `configs/baseline_mvp.json` (source: `eit_audit/stage2b/results/tinyml_int8_audit.csv` and `eit_audit/stage3a/stage3a_report.md`):

| Bundle (`eit_audit/stage2b/models/`) | Mode | Task | Metric | `fp32` (`40 dB`) | `int8` (`40 dB`) | `int8` (`30 dB`) | Flash (`B`) | MACs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `extremity_binary_MLP32_16_int8.npz` | `extremity` | Binary | AUROC | `0.91696` | `0.91696` | `0.76531` | `7,576` | `7,184` |
| `extremity_sector8_MLP64_32_int8.npz` | `extremity` | Sector8 | Acc | `0.75250` | `0.75000` | `0.47500` | `16,448` | `15,616` |
| `cranial_binary_MLP32_16_int8.npz` | `cranial` | Binary | AUROC | `0.76939` | `0.76919` | `0.61692` | `7,576` | `7,184` |
| `cranial_sector8_MLP64_32_int8.npz` | `cranial` | Sector8 | Acc | `0.55750` | `0.56000` | `0.32250` | `16,448` | `15,616` |

Combined Binary + Sector8 footprint per mode: **`24,024 B` (`23.5 KiB`)**, **`22,800` MACs/frame** (`|ΔAUROC| <= 0.0002`, `|ΔAcc| <= 0.0025` vs `fp32` at `40 dB`).

### Key Verified Findings & Limitations

- **Feature ablation:** `F1_dv_norm` (`208d`) MLP outperforms the discrete Hilbert-Hankel + matrix-pencil proxy `F2_hankel_svd` (`32d`, *not* full 3D D-bar CGO) under noise; `F2` gives a strong linear baseline under mixed `+/−` extremity contrast where linear `F1` collapses.
- **Physical constraints:** Rigid fixed-spacing electrode indexing and subject-specific baseline referencing are mandatory (`±1.5°` independent jitter yields `FPR = 1.00`; global nominal cranial ref drops AUROC to `0.5146`).
- **Frame averaging (`cranial`, `base=30 dB`, `K=64` → eff. `48.06 dB`):** Overall AUROC rises `0.5915 → 0.8478`; recalibrated at `Spec = 0.955`, tumor-only AUROC is `0.9436` (`77.0%` recall) while subtle edema behind skull remains `0.7520` (`30.0%` recall).
- **Geometry & physics limitations:** 2D circular PEM forward model (no contact impedance, no 3D geometry); 2-layer cranial proxy omits scalp and CSF.
- **Unverified parameters & latency:** All 12 dual-frequency (`10 kHz / 100 kHz`) dielectric slots remain `null` (`UNVERIFIED_NEEDS_LITERATURE`), `fd_sensitivity_placeholder` is tagged `PARAMETRIC_PLACEHOLDER`, and MCU latency (`< 1.5 ms/frame`) is analytical only (unmeasured on hardware).

## Quickstart

### Local (Python 3.11)

```bash
python3.11 -m venv .venv_eit
source .venv_eit/bin/activate
pip install --no-deps pyeit==1.2.4
pip install numpy==2.4.6 scipy==1.17.1 pandas==3.1.2 matplotlib==3.11.2 scikit-learn==1.9.1
```

Generate the synthetic Stage 2A `.npz` datasets (gitignored, `~5.7 MB` total) or copy them from Google Drive into `eit_audit/stage2a/data/`, then run the parity smoke test:

```bash
python3 eit_audit/stage2a/scripts/generate_eit_dataset.py
python3 -m src.train_eval \
  --config configs/baseline_mvp.json \
  --data-dir ./eit_audit/stage2a/data \
  --out-dir ./eit_audit/stage3a/smoke_out \
  --mode both --device auto --smoke
```

### Google Colab (T4 GPU)

Open [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb), switch runtime to **T4 GPU**, sync `eit_audit/stage2a/data/` and `eit_audit/stage2b/models/` via Google Drive, and run Cells 1–5 (`pyeit==1.2.4` is installed with `--no-deps` to preserve Colab's native CUDA PyTorch).

## Excluded Data & Third-Party Attribution

Large archives, credentials, virtual environments, serialized pickles (`*.pkl`), generated `.npz` datasets (`eit_audit/stage2a/data/*.npz`), derived third-party plot caches (`eehernandez_plot_cache.npz`), and all raw Kaggle downloads (`eit_audit/stage1b/downloads/`) are excluded via `.gitignore` and **not redistributed** here.

Datasets audited or referenced in reports:

| Kaggle Slug | Usage in Reports | License Reported | Redistributed? |
|---|---|---|---|
| `paulopinheiro/fem-simulation` | Static read-only review of `ERTForward.py` only; CSVs unused | `unknown` | No |
| `eehernandez/eit-signal-reconstruction` (`1022.1`) | Real 16-electrode phantom validation metrics (`722` clean blocks) | `CC-BY-SA-4.0` | No |
| `liuxx012/sport-activity-datasets-imu-and-bio-impedance` | `100 kHz` human arm/leg CV noise calibration (`2.90%` / `0.91%`) | `CC BY-NC 4.0` | No |
| `tarktunataalt/breast-tissue-impedance-measurements` | Biological impedance summary proxy CV (`105` deduped rows) | `CC-BY-SA-4.0` | No |
| `yutingpei/cole-dataset` | Complex Cole-Cole denoising benchmark (`120` spectra) | `CC-BY-NC-SA-4.0` | No |

Forward modeling uses `pyeit==1.2.4` (BSD license; NumPy 2.x compatibility handled cleanly via `CompatibleMeshCircle` in `src/sim_pyeit.py`).

**Repository license:** TBD (not yet assigned).

## Next Steps

- **Phase 3B (Colab):** Populate the 12 dual-frequency slots in `configs/dielectric_params.json` from peer-reviewed literature (e.g., Gabriel et al. 1996 / IT'IS Foundation), add CEM contact impedance and multi-layer/anatomical cranial meshes, and run larger fdEIT sweeps.
- **Phase 3C (Colab GPU):** Train PyTorch `1D-CNN` / `ResNet1D` / `ComplexCNN` baselines against the `23.5 KiB` `int8` MLPs, followed by QAT and C-header export for MCU benchmarking.
