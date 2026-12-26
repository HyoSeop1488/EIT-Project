# EIT Project Audit — Portable Progress & Handoff Log

## 1. Last Updated & Current Stage
- **Last Updated:** 2026-12-25 21:10 +07:00
- **Environment Tag:** `LOCAL_MACHINE`
- **Working Directory:** `/home/hyo_seop1488/Documents/Programming/AI-ML_Engineer/EIT-Project`
- **BASE_DIR:** `./eit_audit`
- **Stage ID:** `Phase 3A` (preceded by `Stage 1A`, `1A-Broad`, `1B`, `2A`, `2B`: all DONE)
- **Status:** `DONE`

## 2. Locked Project Decisions
- **Task scope:** Binary anomaly detection first (Normal vs Anomaly + approximate sector); disease classification deferred.
- **Hardware geometry:** 16-electrode circular belt (`22.5°` spacing), rigid fixed-spacing indexing required (`±1.5°` independent jitter verified catastrophic).
- **Priority modes:** (1) Cranial / head (2-layer proxy; scalp & CSF omitted), (2) Extremity / soft tissue (`ASSUMED_SOFT_TISSUE_HOMOGENEOUS_PROXY`).
- **Excitation band:** fdEIT targeting `10–100 kHz`; all 12 dual-frequency slots in `configs/dielectric_params.json` remain strictly `null` (`UNVERIFIED_NEEDS_LITERATURE`) pending peer-reviewed citations.
- **Deadline:** MTIC 2027 KTI deadline **Jan 9, 2027** (15 days left). Supervisor meeting: **Dec 26, 2026** (Pak Ridwan).

## 3. Environment Status
- **Isolated venv:** `./.venv_eit` (`Python 3.11.15`; `pyeit 1.2.4`, `numpy 2.4.6`, `scipy 1.17.1`, `pandas 3.1.2`, `matplotlib 3.11.2`, `scikit-learn 1.9.1`; `torch: MISSING`, `yaml: MISSING`).
- **Git & Colab readiness:** `/usr/bin/git` present (no `.git/` yet); `.gitignore`, `requirements-colab.txt`, and `notebooks/colab_runner.ipynb` created (no `git init/commit/push` run).
- **Compliance:** Zero edits to `stage1a/`, `stage1a_broad/`, `stage1b/`, `stage2a/`, `stage2b/`, or `site-packages`. Zero secrets read. Zero packages installed.

## 4. Verified Artifacts & Paths
- `./eit_audit/progress.md` — This portable handoff log.
- `./eit_audit/stage3a/stage3a_report.md` — Reconciliation, dielectric config status, Colab verification & Dec 26 supervisor summary.
- `./configs/` — `baseline_mvp.json`, `dielectric_params.json`.
- `./src/` — `__init__.py`, `sim_pyeit.py`, `features.py`, `models.py`, `real_val.py`, `train_eval.py`.
- `./notebooks/colab_runner.ipynb`, `./requirements-colab.txt`, `./.gitignore`.
- `./eit_audit/stage3a/scripts/` — `reconcile_stage2b.py`, `verify_phase3a.py`.
- `./eit_audit/stage3a/results/` — `stage2b_reconciliation.{json,csv}`, `cranial_kframe_recalibrated.csv`, `phase3a_verification.json`.
- `./eit_audit/stage3a/logs/` — `step0_inspect.txt`, `reconcile.txt`, `verify_phase3a.txt`.
- Prior canonical inputs: `./eit_audit/stage2a/data/*.npz` (`5.85 MB`), `./eit_audit/stage2b/models/*_int8.npz`, `./eit_audit/stage2b/stage2b_report.md`.

## 5. Verified Findings vs. UNVERIFIED
- **Stage 2B reconciliation (`stage2b_reconciliation.json`):** All 3 minor discrepancies (`0.9295 vs 0.9170`, `0.7625 vs 0.7525`, `0.5425 vs 0.5575`) are **identical weights**, differing ONLY by test AWGN RNG seed (`|diff_fp32|=1.11e-16` on binary). `extremity Binary LogReg (0.5825→0.5819)` is confirmed `F1_dv_norm (208d)`.
- **Canonical `*_int8.npz` baseline (`configs/baseline_mvp.json` seeds):** Ext Binary `0.91696` (`40 dB`) / `0.76531` (`30 dB`); Ext Sector8 `0.75000` / `0.47500`; Cran Binary `0.76919` / `0.61692`; Cran Sector8 `0.56000` / `0.32250`. Combined Flash: **`24,024 B` (`23.5 KiB`)**, `22,800` MACs/frame.
- **Cranial `K=64` averaging (`cranial_kframe_recalibrated.csv`):** Stage 2B `0.5915→0.8478` is **overall** cranial AUROC (`thr_spec95` was from `val@40dB`). Recalibrated at effective `48.06 dB` (`Spec=0.955`): **tumor-only AUROC `0.9436` (`77.0%` recall)**, **edema-only AUROC `0.7520` (`30.0%` recall)**.
- **Phase 3A smoke/parity (`phase3a_verification.json`):** All 7 checks **PASS**; `python3 -m src.train_eval --smoke` matches Stage 2B canonical within **`max |diff| = 3.75e-06`**. Zero hardcoded paths/secrets; `colab_runner.ipynb` valid `nbformat=4` & `ast.parse` clean.
- **Real hardware (`stage2b_report.md`):** `eehernandez` `1022.1` (strided-20 non-leaky CV): `quad4=0.8456`, `sec8=0.7698` (`±1`: `0.9324`), med err `9.76°`.
- **UNVERIFIED / future work:** All 12 dual-frequency (`10 kHz / 100 kHz`) tissue constants (`UNVERIFIED_NEEDS_LITERATURE`), scalp/CSF layers, CEM contact Z, 3D geometry, on-MCU latency, and `eehernandez` carrier freq.

## 6. Exact Next Action
- **Supervisor meeting (Dec 26, 2026):** Present Section 5 of `stage3a_report.md` to Pak Ridwan and lock (1) MTIC 2027 manuscript scope (due Jan 9), (2) Gabriel/IT'IS dielectric source, (3) Phase 3B Colab priority, and (4) target MCU (ESP32-S3 vs STM32). Then sync repo/Drive for Colab T4 Phase 3B/3C.
