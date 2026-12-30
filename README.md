# EIT-Project

Portable frequency-difference Electrical Impedance Tomography (fdEIT) early triage pipeline using a 16-electrode circular belt (`22.5°` spacing) and TinyML `int8` inference.

## Scope (Promoted Core on `main` & Backward-Compatible Stage 3A Baseline)

- **Task:** Binary anomaly detection (`Normal` vs `Anomaly`) and coarse localization (`8` sectors / `4` quadrants), plus `2-class` (`Clot` vs `Conductive`) vs `3-class` (`GBM↔Edema` overlap under `Rasool 2023`) exploration in Phase 3C.
- **Priority modes:**
  1. `cranial` — 2-layer Stage 3A proxy (`src/sim_pyeit.py`), 4-layer complex 2D CEM (`src/cem_2d.py`), and 6-compartment 3D FVM-CEM (`src/fvm3d_cem.py`, WWU DUNEuro `3888381`).
  2. `extremity` — homogeneous soft-tissue proxy (`0.25 S/m`, tagged `ASSUMED_SOFT_TISSUE_HOMOGENEOUS_PROXY`).
- **Target band:** `10–100 kHz` simultaneous dual-frequency fdEIT (`c_i`-calibrated).

## Current Status (`main @ 07cc14f`, unpushed vs `origin/main @ 774a54b`)

- **Branch status:** `feat/step3b-1` (`8b40774`, pushed to `origin/feat/step3b-1`) is merged into `main` via `66cf1d0` (synced at `cd2e924`), and `exp/ring-2cls-ablation` (`40d02f6`) is **merged locally into `main @ 07cc14f`** (adding opt-in `B1_w15` & `W3a_wn_q95_max` for `ring_g2a`, `AUDIT.md`, `demo_outputs/` updates, and `_eval_planar_dataset` fix + `symtable` guard; **not yet pushed** to `origin/main @ 774a54b`).
- **Stage 3A backward compatibility:** `src.train_eval --smoke` (`adj_d1` 208-channel PEM, `23.5 KiB` `MLP int8` bundle) remains preserved (`max |diff| = 3.75e-06`).
- **Dielectrics (`configs/dielectric_params.json`, schema `1.1`):** Preserves PDF single-range constants verbatim; populates `8` `VERIFIED_PRIMARY_LITERATURE` (`Gabriel 1996c` / `IFAC App. C`), `1` `scalp` (`muscle` proxy), `1` `hemorrhage` fresh/clotted bracket (clotted `ε_r=5000.0` `PARAMETRIC_PLACEHOLDER`), and `2` pathology slots (`vasogenic_edema`, `glioblastoma`) kept `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK`.
- **Promoted physics & TinyML core:** `src/protocols.py`, `src/cem_2d.py` (`23239050` Robin-BC `25/25 ALL_PASS`), `src/tinygn.py` (`s_col_ref` / `s_col_floor_frac` blind-spot guards), `src/features.py` calibration helpers (incl. opt-in `compute_rho_perp_2d`), `src/fvm3d_cem.py` (complex-symmetric `A=A^T`, `MW-Born`, optional `numba`), `src/robust_pperp.py` (default `"ens_r32"`, threshold-gated `z_l(ω)`, dynamic `e0` masking, `rank1_detrend` with `allow_blind_batch_svd` guard), and `src/circ_cnn_shared.py` (pure-NumPy `SharedEquivCircCNN`, `fit_null_thresholds`, `fit_w3a_wn_q95_max_threshold`, `evaluate_threshold_diagnostics`, `audit_zero_and_white_noise_fpr`). Local tests: **`54/54 OK`** (`unittest discover -s tests -q`).
- **Full history & live status:** See [`eit_audit/progress.md`](eit_audit/progress.md).

## Repository Layout

```text
configs/
  baseline_mvp.json            # Canonical Stage 2A/2B protocol, noise, seeds & int8 bundles
  dielectric_params.json       # Schema 1.1: PDF single-range + 10/100 kHz cited/proxy/flagged slots
src/
  sim_pyeit.py                 # pyEIT 1.2.4 NumPy 2.x wrapper, complex mesh init & generator
  features.py                  # F0_norm, F1_dv_norm, F2_hankel_svd (32d proxy), F3_hybrid, c_i cal
  models.py                    # Lightweight baselines + pure-NumPy symmetric int8 PTQ
  real_val.py                  # Streaming parser & CV splitters for real phantom data
  train_eval.py                # CPU/GPU-ready CLI runner (--smoke parity check)
  protocols.py                 # 8 protocols (adj_d1, skip5_d6, opp_unique_d8, hybrid_*), rel-order
  cem_2d.py                    # Real float64 & complex128 2D CEM (h_z=1.0 m), 4th-order FD check
  tinygn.py                    # Unclipped Tikhonov/NOSER TinyGN (s_col_ref guard), TinyCircular1DCNN
  fvm3d_cem.py                 # Complex-symmetric 3D FVM-CEM, MW-Born, optional numba
  robust_pperp.py              # ens_r32 default P⊥, gated z_l(ω), e0 mask, Huber IRLS, rank1_detrend guard
  circ_cnn_shared.py           # Pure-NumPy SharedEquivCircCNN, shape_max95 cal & zero/WN FPR audit
tests/
  test_step3d_modules.py       # Synthetic 3D FVM-CEM, MW-Born & robust P⊥ checks (11 tests)
  test_tinygn_scol_guard.py    # Backward compat, validation & blind-spot guard checks (4 tests)
  test_robust_pperp_rank1_guard.py # rank1_detrend blind-SVD warning/block checks (6 tests)
  test_circ_cnn_shared.py      # SharedEquivCircCNN, calibration & zero/WN FPR audit (14 tests)
notebooks/
  colab_runner.ipynb           # Google Colab launcher (CPU for checks/FVM, T4 GPU for Phase 3C)
eit_audit/
  progress.md                  # Portable stage handoff log (Stage 1A through 07cc14f)
  stage1a/, stage1a_broad/     # Read-only Kaggle discovery (218 unique slugs audited)
  stage1b/                     # File-level audit scripts, logs & report (raw downloads excluded)
  stage1c_ext/                 # Zenodo/HF triage + Stage 1C-C KIT4/KIT5 & Nolte real tank audit
  stage2a/                     # Synthetic dataset scripts, manifest, logs & plots (.npz excluded)
  stage2b/                     # Benchmarks, ablations, plots, metrics & int8 MLP bundles
  stage3a/                     # Stage 2B reconciliation & Phase 3A verification artifacts
  stage3b_1/                   # Step 3B-1 promotion verification report & logs (ec1d2e1)
  stage3b_explore_physics/     # Excitation patterns, CSF shunting, belt slip & frontend probes
  stage3b_explore_ml/          # Radial shrinkage/GN, F2 ablation, rel-order & CircCNN_tiny
  stage3b_explore_cem/         # 2D CEM solver, z_l swings, scalp sweat & 4-layer head
  stage3b_explore_tinygn/      # Unclipped λ/NOSER, <=24 KiB TinyGN+CircCNN, scalp & jitter+z_k
  stage3b_explore_3d/          # WWU DUNEuro 3888381 6-comp MRI head & 3D FVM attenuation
  stage3b_explore_fdeit/       # 10/100 kHz primary-lit proposal & complex 2D CEM fdEIT
  stage3b_explore_fdeit3d/     # Complex 3D FVM fdEIT, G1 vs G2a/G2b & yang_z jitter (8a95122)
  stage3b_explore_comp3d/      # Protocol Pareto, z_l observability & real-stacked P⊥ (d0ce228)
  stage3b_explore_lit_pathology/ # Primary-lit audit: Rasool, Abboud, Lok, Yang 2016 (bc33c47)
  stage3b_explore_pathsens3d/  # 3D FVM pathology sensitivity & phase clustering (5c02e10)
  stage4b_afe_audit/           # #4B AFE reference audit & paginated Zenodo sweep (9fb8456)
  stage3c_cross_subj_loc3d/    # Cross-subject P⊥ proxy & 8-sector coverage (92b8594)
  stage3c_real_fdeit_check/    # Zero-download real fdEIT sanity check: 18407993/19934632 (80d7a6f)
  stage3c_loc_stress/          # Non-template loc stress, MW-Born & drift audit (8b31f7e)
  stage3d_solver_diel_verify/  # 23239050 Robin-BC CEM & 21376087 IT'IS V5.0 parity (2a16c1d)
  stage3d_robust_pperp_faults/ # Ensemble P⊥, gated z_l, e0 faults & additive drift (71a1a66)
  stage3c_phase3c_3d_tinyml/   # 3888381 parity gate, MW-Born 4k/800 & TinyML int8_sim (cae6cce)
  stage3d_real_kit4_kit5_val/  # KIT4/KIT5 (24120439) tank validation & NOSER catch (dd7a25d)
  stage3d_real_nolte_fdeit_val/ # Nolte (14833292) potato_target complex fdEIT val (34f0a84)
  stage3d_multi_anatomy_bias_audit/ # Opsi B: 2D multi-anatomy shape-bias audit (005b9e1)
  stage3d_opsiC_pperp_spec_cal_circcnn/ # Opsi C: Ens_M_*, shape_max95_Mval & CircCNN_shared (68bb7e0)
  stage3d_multi_anatomy_3d_fvm_check/ # 5.0 mm multi-anatomy 3D FVM check & matched P⊥ (cb3ac82)
  stage3d_h0_r32_spec_diag/    # H0_r32 @ 78 dB inverted low-norm bias diagnostic (af0f01a)
  stage3d_low_norm_bias_fix/   # Balanced BCE & white-noise null-anchor ablation (552e9c6)
requirements-colab.txt         # Verified package pins (Python 3.11.15, pyeit==1.2.4)
```

## Current Verified Status (`main`, merged from `feat/step3b-1`)

Anchored verbatim to [`eit_audit/progress.md`](eit_audit/progress.md):

| Area / Report | Commit | Key Verified Findings | Scope / Caveat |
|---|---|---|---|
| [`stage3b_1_report.md`](eit_audit/stage3b_1/stage3b_1_report.md) | `ec1d2e1` | Promoted `configs/dielectric_params.json` (`schema 1.1`) + `protocols`/`cem_2d`/`tinygn`/`features` extensions; `--smoke` `max \|diff\| = 3.75e-06`. | 2D slice (`h_z=1 m`); `vasogenic_edema`/`glioblastoma` `NEEDS_MANUAL_CITATION_CHECK`; clotted `ε_r=5000.0` `PARAMETRIC_PLACEHOLDER`. |
| [`stage3d_solver_diel_verify_report.md`](eit_audit/stage3d_solver_diel_verify/stage3d_solver_diel_verify_report.md) | `2a16c1d` | `src/cem_2d.py` vs Zenodo `23239050` Robin-BC CEM **`25/25 ALL_PASS`** (`1e-15..1e-12`, `p=0.992`, `C^H` bug `86.0%/95.7%`); `IT'IS V5.0` (`21376087`) `10` matched healthy tissues `\|Δσ\|<=0.001615%`, `\|Δε_r\|<=0.003566%` (**`NO_CONFIG_CHANGE_NEEDED`**). | `Scalp=Skin (Dry)` trap (`46.1–100.1×` below skull); `Dura` omitted; `3` pathology slots absent from `IT'IS V5.0`. |
| [`stage3b_fdeit3d_report.md`](eit_audit/stage3b_explore_fdeit3d/stage3b_fdeit3d_report.md), [`stage3b_comp3d_report.md`](eit_audit/stage3b_explore_comp3d/stage3b_comp3d_report.md) | `8a95122`, `d0ce228` | Complex-symmetric 3D FVM on `3888381`; `G2a opp_unique_d8` (`96 ch`, `DR=17.1 dB`) Pareto winner; real-stacked `P⊥` beats complex-Hermitian by `+7.57–34.70 pp`; `G2b adj_d1` fails jitter (`±0.25°: 0.461%`, `16.61%` `P⊥` ret). | Single 49 y male MRI (`3888381`, `+Y/-Y chirality UNVERIFIED`); `D1`-matched `P⊥` drops to `SAR 0.44–0.54` on `D2`. |
| [`lit_pathology_report.md`](eit_audit/stage3b_explore_lit_pathology/lit_pathology_report.md), [`stage3b_pathsens3d_report.md`](eit_audit/stage3b_explore_pathsens3d/stage3b_pathsens3d_report.md) | `bc33c47`, `5c02e10` | `Abboud (2021)` `0.118 S/m` is `140 Hz`; `Rasool (2023)` `200 kHz` (`σ=0.353±0.133 S/m`); `Yang (2016)` `Fig 4` `APPROX_DIGITIZED` (`Ω·cm→Ω·mm` bug, `0.671×` rabbit WM). 3D FVM `pathsens3d`: `hem_clot_yang16_cd_wmscaled` (`G2a 30 ctr`: `−2.50 dB`, `SNR₀p=70.87 dB`, `−19.17°`); `GBM WM-match` `SNR₀p=82.86 dB`. | `APPROX_DIGITIZED` / `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET`, `PARAMETRIC_MIXING_BRACKET`, `NEEDS_MANUAL_CITATION_CHECK`; phase separates retracted clot (`−19°..−63°`), NOT fresh blood vs `GBM` vs moderate/high edema (`−3.55°..−5.22°`). |
| [`stage3c_loc_stress_report.md`](eit_audit/stage3c_loc_stress/stage3c_loc_stress_report.md), [`stage3d_robust_pperp_faults_report.md`](eit_audit/stage3d_robust_pperp_faults/stage3d_robust_pperp_faults_report.md) | `8b31f7e`, `71a1a66` | Locked **`DUAL_MODE_OPP8_SCREEN_SKIP5_LOC`** on `G2a`; `MW-Born rel 0.115–0.187`; `ens_r32` keeps `midp_r40` `54.1%/55.6%` (`ens_r48` `37.7%/39.4%`); threshold-gated `z_l` (`±5%→3.32–4.59`, `±2%→8.30–11.47`); `masked_e0_pperp` `5.39–5.56` (`100–1000×`); `rank1_detrend` holds `smooth_dipole_drift` `0.943→0.939`. | `2-class` (`97.3–98.1%`) vs `3-class` (`68.2–72.3%`, `GBM 24.6% / 75.2%→Edema`); `G2b OOD actual_spec=0.357`; `LogReg` `8-class` overfit gap `+15.0..+34.8 pp`. |
| Promoted core (`src/fvm3d_cem.py`, `src/robust_pperp.py`, `src/tinygn.py` guards) | `693fe8f`, `efb1c7b`, `209b77d` | `fvm3d_cem` + `robust_pperp` (`2,206` lines), `s_col_ref`/`s_col_floor_frac` blind-spot guards (`unmasked=1.000×`, `masked_unfloored=2.1731×`, `s_col_ref=0.0818×`, `floor_0.25=0.5598×`), and `rank1_detrend` `allow_blind_batch_svd` guard + `UserWarning` (`21/21 OK` at `209b77d`). | Local `numba==0.68.1` (`HAS_NUMBA: True`) verified; `3888381` + `numba` parity closed in Phase 3C Step 0 (`43.4×`, `0.00000%`). |
| [`stage3c_phase3c_3d_tinyml_report.md`](eit_audit/stage3c_phase3c_3d_tinyml/stage3c_phase3c_3d_tinyml_report.md) | `cae6cce` | Step 0 parity `ALL_PASS` (`numba 43.4×`, `0.00000%`); `MW-Born 4,000/800` + exact NL `test_ID=64`/`OOD=36` (`75 dB`, `ens_r32`, `N_MC=30`): `MLP_qat` (`ID AUROC 0.995/0.998`, `S8 0.791/0.838`, `15.77/21.05 KiB`), `CircCNN_tiny_qat` (`0.991/0.995`, `S8 0.723/0.713`, **`2.24 KiB`**), `TinyGN+CircCNN_tiny` (**`6.47/8.72 KiB`**); `2-cls 0.983–1.000`, `3-cls 0.713–0.741`; `rank1_detrend` recovery; `masked_e0_pperp Sec8=1.000`. | `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`; single-anatomy `3888381`; **`OOD` actual `Spec = 0.827–0.880`** (`LogReg 0.669–0.692`) vs `0.95` target; `test` enforces `r_min_deep=8.0 mm` vs `0.0` in `train`/`val`. |
| [`stage3c_real_fdeit_report.md`](eit_audit/stage3c_real_fdeit_check/stage3c_real_fdeit_report.md) | `80d7a6f` | `18407993` (`DF rep 0.683% / 43.31 dB`; `L0↔L1 td SAR 0.81–1.14` vs `fdC 1.56–2.26`); `19934632` (`run01` jump `15.65–197.59%`, `100 kHz r2–4 raw med 29.48 dB` / `det. z 38.43 dB`, `1°` ceiling `45.95 dB`, `mean_r=+0.740/+0.830` vs white `0.135`). | `NON_CLINICAL_PHANTOM`; `18407993` `MAGNITUDE_ONLY`/`MISSING_100KHZ`; `19934632` `TINY_N` (`p/N=2.17–5.78`); **`~21–45 dB` below `#4B G2a` `Cons K=64* +10 dB` (`64.55–74.80 dB`)**. |
| [`stage3d_real_kit4_kit5_val_report.md`](eit_audit/stage3d_real_kit4_kit5_val/stage3d_real_kit4_kit5_val_report.md) | `dd7a25d` | Zenodo `24120439` (`KIT4/KIT5`): `src.cem_2d` `V_ref +0.99949/+0.99878`, `src.fvm3d_cem +0.99578` (`PE 10.12 mm`, `S8=1.000`); `KIT5` repeat `59.29–68.39 dB` pair (`mean_r=−0.006`); wide-pattern recip (`3.83×`/`6.70–8.85×`) & skull (`11.15×→6.94×`); `masked_e0 p=0.0 11.33 mm` vs `NOSER 63×→116×` blind-spot blow-up. | `NON_CLINICAL_PHANTOM`, `EXCITATION_FREQ_UNKNOWN`, real `float64` only; `TinyGN k=12` requires `λ_rel >= 10` (`KIT4 full @ 0.01: cos=0.1766`); `KIT5 full_2048 = 25.97 KiB > 24 KiB`. |
| [`stage3d_real_nolte_fdeit_val_report.md`](eit_audit/stage3d_real_nolte_fdeit_val/stage3d_real_nolte_fdeit_val_report.md) | `34f0a84` | Zenodo `14833292` (`potato_target.pkl`, `592.23 MB` SI, streaming `pickletools` `0` suspicious globals): `r=+0.992600`, `voltage_diff=(V1−V500)/V500` (excluded), `H5_hat` recip `123.04%→1.54%`, stale `c_A 14.95%/73.97°` vs fresh `c_B 1.27%/4.85°`, phase ablation `4.29°` vs `22.38°` (`5.2×`), `TinyGN k=12` `λ_rel>=10` `cos=0.961–0.992` (`4.41 KiB`), `masked_e0_NOSER_frozen_scol` `S8=0.750` (`0.04×`). | `NON_CLINICAL_PHANTOM`, `1/500 kHz`, `NO_500KHZ_EMPTY_TANK_NOISE`, `SURROGATE_TANK_MESH_APPROX`; **`c_i` freshness mandatory** (`rank1_detrend` alone leaves `75.26°` multi-ch jump). |
| [`stage3d_multi_anatomy_bias_audit_report.md`](eit_audit/stage3d_multi_anatomy_bias_audit/stage3d_multi_anatomy_bias_audit_report.md) | `005b9e1` | `Opsi B` (`2D_4LAYER_CEM_HZ_1M`, exact NL): `CircCNN_tiny` (`Regime M`, `3.25 KiB`, `25.8k` MACs `bin+s8`) Pareto win (`PE/R 1.25–2.89×` lower vs `MLP`, `OOD_thick 2-cls 0.993–1.000`, `2.08–3.13×` tighter `Regime S` gap); caught `rank1_detrend` `cal_frames=None` lesion-dipole trap (`AUROC 1.000→0.827/0.853`). | `2D_4LAYER_CEM_HZ_1M`; `unshared bin+s8+2cls = 38.2k` MACs; `75 dB OOD_thick` fixed-`H0 P⊥` `Spec 0.821–0.909`. |
| [`stage3d_opsiC_pperp_spec_cal_circcnn_report.md`](eit_audit/stage3d_opsiC_pperp_spec_cal_circcnn/stage3d_opsiC_pperp_spec_cal_circcnn_report.md) | `68bb7e0` | `Opsi C` (`2D_4LAYER_CEM_HZ_1M`): `Ens_M_*` + `shape_max95_Mval` hit `75 dB` `Spec>=0.95` across all 4 splits; **`CircCNN_shared_H8`** (`1.49 KiB` 3h / `1.64 KiB` 4h, `13.6k/14.9k` MACs, `int8_sim |ΔSec8|<=0.00438`); disjoint `cal_frames K=8/16/32` restores `rank1_detrend` (`|cos|=0.9949–0.9990`, `bal2=1.000`). | `2D_4LAYER_CEM_HZ_1M`; `68 dB` `shape_max95_Mval` `−1.9..−2.4 pp` recall cost; `H0_r24` matched-`P⊥` flipped `60 dB` to `skip5_d6`. |
| [`stage3d_multi_anatomy_3d_fvm_check_report.md`](eit_audit/stage3d_multi_anatomy_3d_fvm_check/stage3d_multi_anatomy_3d_fvm_check_report.md) | `cb3ac82` | `3D_PARAMETRIC_4LAYER_FVM_CEM` `5.0 mm` (`44` heads, `fallback=0`): `CircCNN_shared_H8` (`1.64 KiB` 4h, `14.9k` MACs, `2.53×` tighter `skip5 Sec8` gap vs `MLP_budgeted`); matched `Ens_M_r32` parity (`opp8` matches/beats `skip5` on `Sec8`); `shape_max95_Mval` `71 dB` recall **`skip5 0.809–0.984` vs `opp8 0.587–0.768`** (`OPP8_PRIMARY_SKIP5_CONFIRM` / `DUAL_MODE` retained); guarded `rank1_detrend` `cal_K16` recovery. | `VOXEL_SPACING_5.0MM`, `3888381_MSH_NOT_PRESENT_LOCALLY`, `2-class` only; `H0_r32 @ 78 dB` `ID Spec=0.1875/0.0850` (root-caused in `af0f01a`); `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`. |
| [`src/circ_cnn_shared.py`](src/circ_cnn_shared.py) & [`stage3d_h0_r32_spec_diag_report.md`](eit_audit/stage3d_h0_r32_spec_diag/stage3d_h0_r32_spec_diag_report.md), [`stage3d_low_norm_bias_fix_report.md`](eit_audit/stage3d_low_norm_bias_fix/stage3d_low_norm_bias_fix_report.md) | `6e1456a`, `af0f01a`, `552e9c6`, `fb7e09e` | Promoted pure-NumPy `SharedEquivCircCNN`, `fit_null_thresholds`, `evaluate_threshold_diagnostics` (`6e1456a`); root-caused `H0_r32 @ 78 dB` inverted low-norm bias (`logit(0)=+1.9977/+3.2467`, `wnFPR=0.970/1.000`, `Ens_M_r32` latent `prob_zero=0.77950/0.65369`, `wnFPR=0.640/0.850`; `af0f01a`); verified `src/circ_cnn_shared.py:838` already uses `1:1` balanced BCE (`3:1` imbalance=`0%`), `C4/C5` `OOD_thick` tradeoff (`bal2 −4.05..−4.31 pp`, `Rc_s −6.83..−11.42 pp`; `552e9c6`); added **`audit_zero_and_white_noise_fpr(...)`** (`fb7e09e`, **`35/35 OK`**). | `H0_r32` diagnostic-only; keep `C0` defaults (`pos_wb` balanced, `normalize_l2=False`) + pair `Ens_M_r32` & `shape_max95_Mval` with `audit_zero_and_white_noise_fpr(...)`; `3888381_MSH_NOT_PRESENT_LOCALLY`; runtime energy-floor gate `NOT_YET_TESTED`. |

### Key Open Caveats

- **Anatomical & dielectric scope:** Single 49 y male MRI (`3888381`, `+Y/-Y chirality UNVERIFIED`); parametric 3D FVM check is `3D_PARAMETRIC_4LAYER_FVM_CEM` / `VOXEL_SPACING_5.0MM` (`3888381_MSH_NOT_PRESENT_LOCALLY`); `vasogenic_edema` and `glioblastoma` remain `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK`; `Yang (2016)` clotted `ε_r` is `APPROX_DIGITIZED` / `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET` (`configs/` retains `5000.0` `PARAMETRIC_PLACEHOLDER`).
- **Task, bias & model caveats:** `2-class` (`Clot` vs `Conductive`) separates cleanly while `3-class` (`GBM↔Edema` overlap under `Rasool 2023`) degrades; `TinyGN k=12` requires `λ_rel >= 10` and masked `NOSER` (`p > 0`) requires `s_col_ref` / `p=0.0`; `rank1_detrend` requires `u_axis` or disjoint `cal_frames` (`allow_blind_batch_svd=False`); **`H0_r32` is diagnostic-only** (`78 dB` inverted low-norm bias), and **`Ens_M_r32` retains latent zero-input bias** (`prob_zero=0.77950/0.65369`, `wnFPR=0.640/0.850`) — always pair with `audit_zero_and_white_noise_fpr(...)` (`C0` default kept; `StandardScaler` trades `OOD_thick` `bal2`/`Rc_s`).
- **Real-data & SNR boundaries:** `18407993`, `19934632`, `24120439`, and `14833292` are `NON_CLINICAL_PHANTOM` datasets (`c_i` freshness mandatory after restart/re-seat); **`K=64*` is an ideal white-noise lower bound** (disproven by `19934632` correlated drift `mean_r=+0.740/+0.830`).
- **MCU status:** All sizes, quantization evaluations, and timings are `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, and `DESKTOP_CPU_TIMING_ONLY` — physical MCU measurement is `NOT_YET_TESTED`.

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

Generate the synthetic Stage 2A `.npz` datasets (gitignored, **`4.89 MB` SI** across 9 `.npz` files; **`5.85 MB` SI / `5.58 MiB`** including `manifest.csv` and `generation_metadata.json`) or copy them from Google Drive into `eit_audit/stage2a/data/`, then run the local unit suite (**`54/54 OK`**) and Stage 3A parity smoke test (optional `numba==0.68.1` is verified locally with `numpy==2.4.6`, `HAS_NUMBA: True`, alongside pure-SciPy fallback):

```bash
./.venv_eit/bin/python -m unittest discover -s tests -v
python3 eit_audit/stage2a/scripts/generate_eit_dataset.py
python3 -m src.train_eval \
  --config configs/baseline_mvp.json \
  --data-dir ./eit_audit/stage2a/data \
  --out-dir ./eit_audit/stage3a/smoke_out \
  --mode both --device auto --smoke
```

### Google Colab

Open [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb), choose **CPU Python 3** (sufficient for Stage 3A `--smoke`, `Step 3B-1` / `Stage 3D` checks, and 3D FVM runs) or **T4 GPU** (for Phase 3C PyTorch training & QAT), leave `USE_DRIVE = False` (or mount Drive for cached `.npz` / `3888381` `.msh`), and run the **5 code cells** (`pyeit==1.2.4` is installed with `--no-deps` to preserve Colab's native CUDA PyTorch).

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

External Zenodo records referenced across audits (raw files excluded via `.gitignore`): `24120439` (`cc-by-4.0`, KIT4/KIT5), `14833292` (`cc-by-4.0`, Nolte tank), `3888381` (`odc-by`, WWU DUNEuro 6-compartment MRI head), `23239050` (`mit-license`, Robin-BC CEM suite), `21376087` (`cc-by-4.0`, `IT'IS V5.0` Cole–Cole CSV), `18407993` (`cc-by-4.0`, breast phantom `fdEIT`), `19934632` (`cc-by-4.0`, `10–100 kHz` tissue EIT), plus Stage 1C-B records `10986692`, `1203914`, `25520786` (`cc-by-4.0`) and `16838` (`cc-by-sa-4.0`).

Forward modeling uses `pyeit==1.2.4` (BSD license; NumPy 2.x compatibility handled cleanly via `CompatibleMeshCircle` in `src/sim_pyeit.py`).

**Repository license:** No `LICENSE` file currently exists at the repo root (TBD).

## Next Steps (Pure-EIT Priorities)

- **Merged locally to `main` (`07cc14f`, unpushed vs `origin/main @ 774a54b`):** `feat/step3b-1` (`8b40774`) integrated via `66cf1d0` (synced at `cd2e924`), followed by Gate 0 alignment (`8e010af`, `774a54b`) and `exp/ring-2cls-ablation` (`40d02f6`, opt-in `B1_w15` & `W3a_wn_q95_max`, `AUDIT.md`, `_eval_planar_dataset` fix + `symtable` guard, **`54/54 OK`**). Legacy defaults remain preserved (`max|Δ| = 0.000000`).
- **Optional runtime guard & real-MRI follow-ups:** Evaluate a runtime energy-floor gate (`||P⊥ x||_2` vs calibrated `σ_white`, currently `NOT_YET_TESTED`) and multi-subject real MRI 3D validation beyond `3888381` (`3888381_MSH_NOT_PRESENT_LOCALLY`).
- **Repository governance:** Choose a root `LICENSE` (`TBD`).
