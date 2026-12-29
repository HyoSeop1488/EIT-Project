# Stage 3C-Loc-Stress Report — Non-Template Randomized Localization, Realistic σ Spread, Multi-Draw P⊥ Transfer & Correlated-Drift Audit

> **Scope & Mandatory Caveat Labels:** single 49 y male MRI (`Zenodo 3888381`, `odc-by`, `4.0 mm` FVM), `+Y/-Y chirality UNVERIFIED`, `APPROX_DIGITIZED` (Yang 2016 rabbit *ex vivo* `37 °C`), `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET` (Yang 2017 `0.67134×` WM), `PARAMETRIC_MIXING_BRACKET` (edema `0.118–0.50 S/m`), `NEEDS_MANUAL_CITATION_CHECK` (Rasool 2023 `200 kHz` GBM & human `10/100 kHz` pathology tables), `single-anatomy parametric cross-subject proxies` (`D2_spongiosa`, `skull_0.5x/2.0x`, `ring_z_plus4mm`), and `K=64* ideal white-noise lower bound` (`-18.06 dB`, omits `1/f` drift, motion, and physiological correlation).

## Executive Verdict (Exp D): **`DUAL_MODE_OPP8_SCREEN_SKIP5_LOC`**

G2a skip5 improves non-template ID@75dB S8 by +8.9 pp over G2a opp8 while equal-time 70dB opp8 K=2 edge is only -5.3 pp; use opp8 for fast screening and skip5 for targeted localization.

## 1. Step 0 Parity & Geselowitz Born/Adjoint Verification

- **Mesh MD5:** `247d5f512295fb4fd8fe66031ba059fc` (`PASS`); **Cached RNG draw #0 check:** `rel_diff = 0.000e+00` (`PASS`).
- **Parity anchors (`<= 0.00008%` max rel diff):** `G2a opp8 30ctr hem_clot_yang16_cd_wmscaled`: `fdC_sub = 0.033321%`, `ret = 85.849%`, `nl_tang_0.25 J_pos_plus_zprop = 0.00052446%`, `ADC DR = 17.107 dB`.
- **Adjoint sensitivity vs exact nonlinear `30 mm center` (`G2a opp8`):**
  - `hem_clot_yang16_cd_wmscaled`: `S_lin` `cos=+0.9967, rel=0.385, mag=0.620×`; `faceBorn` `cos=+0.9980, rel=0.291, mag=0.714×`; **`MW-Born`** `cos=+0.9981, rel=0.115, mag=0.901×`.
  - `gbm_rasool_solid_flat_er15`: `S_lin` `cos=+0.9864, rel=1.821, mag=2.800×`; `faceBorn` `cos=+0.9906, rel=1.303, mag=2.287×`; **`MW-Born`** `cos=+0.9897, rel=0.187, mag=0.870×`.
  - `edema_moderate_030_flat`: `S_lin` `cos=+0.9890, rel=1.313, mag=2.293×`; `faceBorn` `cos=+0.9922, rel=0.937, mag=1.921×`; **`MW-Born`** `cos=+0.9938, rel=0.133, mag=0.920×`.

## 2. Exp A — Multi-Draw (`n_jitter=5`) Cross-Subject P⊥ & D1-Tuned Soft Shrinkage

- Executed conditions: `['D1_matched', 'D2_spongiosa', 'skull_0.5x', 'skull_2.0x', 'ring_z_plus4mm']` × `n_jitter=5` (`cal_mode=subj_ci`).
- Solver hygiene: `new_solves=144`, `fallback_tol_count=0`, `max_rel_res=9.99e-11`, `elapsed=1639.8 s`.

| Config | Perturbation | Projector (`eff_rank`) | `D1` SAR mean±SD | `D2` SAR mean±SD | `skull_0.5x` SAR mean±SD | `skull_2.0x` SAR mean±SD | `ring_z+4mm` SAR mean±SD |
|---|---|---:|---:|---:|---:|---:|---:|
| `G2a opp_unique_d8` | `nl_tang_0.25` | `J_pz_svd_r16` (`16.0`) | 3.99±0.56 | 3.95±0.60 | 3.18±0.63 | 3.73±0.88 | 2.52±0.54 |
| `G2a opp_unique_d8` | `nl_tang_0.25` | `J_pz_svd_r24` (`24.0`) | 7.87±1.06 | 7.58±0.85 | 4.66±1.24 | 5.66±1.24 | 2.92±0.48 |
| `G2a opp_unique_d8` | `nl_tang_0.25` | `J_pz_svd_r32` (`32.0`) | 17.53±3.22 | 15.79±3.62 | 5.77±2.15 | 7.62±2.36 | 3.63±0.51 |
| `G2a opp_unique_d8` | `nl_tang_0.25` | `J_pos_all_r32` (`32.0`) | 38.70±16.92 | 28.88±13.83 | 5.50±2.13 | 8.00±2.68 | 3.23±0.56 |
| `G2a opp_unique_d8` | `nl_tang_0.25` | `J_pos_plus_zprop` (`48.0`) | 56.90±20.69 | 36.16±13.80 | 6.27±2.67 | 9.45±3.58 | 4.74±0.68 |
| `G2a opp_unique_d8` | `nl_tang_0.25` | `soft_d1_e99` (`28.6`) | 10.04±1.04 | 9.61±1.23 | 5.16±1.69 | 6.65±1.80 | 3.52±0.49 |
| `G2a opp_unique_d8` | `nl_tang_0.25` | `soft_d1_e995` (`32.7`) | 14.63±1.71 | 13.56±2.20 | 5.65±2.06 | 7.66±2.33 | 3.87±0.52 |
| `G2a skip5_d6` | `nl_tang_0.25` | `J_pz_svd_r16` (`16.0`) | 3.61±0.50 | 3.57±0.53 | 2.89±0.59 | 3.30±0.76 | 2.26±0.47 |
| `G2a skip5_d6` | `nl_tang_0.25` | `J_pz_svd_r24` (`24.0`) | 7.27±0.85 | 7.00±0.73 | 4.18±1.07 | 5.15±1.32 | 2.63±0.43 |
| `G2a skip5_d6` | `nl_tang_0.25` | `J_pz_svd_r32` (`32.0`) | 16.27±2.04 | 14.63±2.95 | 5.15±1.85 | 6.72±2.08 | 3.23±0.39 |
| `G2a skip5_d6` | `nl_tang_0.25` | `J_pos_all_r32` (`32.0`) | 34.30±14.25 | 26.05±12.37 | 4.95±1.89 | 7.10±2.39 | 2.90±0.46 |
| `G2a skip5_d6` | `nl_tang_0.25` | `J_pos_plus_zprop` (`48.0`) | 51.33±18.26 | 32.80±12.64 | 5.69±2.37 | 8.41±3.11 | 4.34±0.56 |
| `G2a skip5_d6` | `nl_tang_0.25` | `soft_d1_e99` (`28.6`) | 9.07±0.88 | 8.69±1.08 | 4.64±1.48 | 5.92±1.63 | 3.19±0.41 |
| `G2a skip5_d6` | `nl_tang_0.25` | `soft_d1_e995` (`32.6`) | 13.25±1.43 | 12.29±1.93 | 5.09±1.81 | 6.81±2.09 | 3.52±0.44 |
| `G2b opp_unique_d8` | `nl_tang_0.25` | `J_pz_svd_r16` (`16.0`) | 3.15±0.61 | 3.18±0.65 | 1.68±0.51 | 2.97±0.49 | 2.14±0.63 |
| `G2b opp_unique_d8` | `nl_tang_0.25` | `J_pz_svd_r24` (`24.0`) | 7.66±2.18 | 7.51±2.23 | 2.07±0.78 | 4.80±0.75 | 2.78±1.09 |
| `G2b opp_unique_d8` | `nl_tang_0.25` | `J_pz_svd_r32` (`32.0`) | 16.91±3.16 | 14.46±3.34 | 2.22±0.84 | 5.87±0.35 | 3.25±1.29 |
| `G2b opp_unique_d8` | `nl_tang_0.25` | `J_pos_all_r32` (`32.0`) | 37.41±18.60 | 20.49±8.34 | 2.14±0.79 | 5.73±0.37 | 2.99±1.22 |
| `G2b opp_unique_d8` | `nl_tang_0.25` | `J_pos_plus_zprop` (`48.0`) | 44.09±17.49 | 23.35±7.95 | 2.29±0.88 | 6.25±0.37 | 3.70±1.78 |
| `G2b opp_unique_d8` | `nl_tang_0.25` | `soft_d1_e99` (`21.2`) | 5.27±0.73 | 5.25±0.75 | 1.96±0.69 | 4.16±0.39 | 2.70±0.97 |
| `G2b opp_unique_d8` | `nl_tang_0.25` | `soft_d1_e995` (`25.7`) | 7.55±1.15 | 7.36±1.19 | 2.08±0.76 | 4.88±0.42 | 2.97±1.15 |
| `G2a opp_unique_d8` | `nl_axial_0.5` | `J_pz_svd_r16` (`16.0`) | 4.30±0.94 | 4.30±0.92 | 3.59±1.22 | 3.73±0.77 | 1.82±0.28 |
| `G2a opp_unique_d8` | `nl_axial_0.5` | `J_pz_svd_r24` (`24.0`) | 8.37±1.61 | 8.38±1.67 | 4.83±1.74 | 5.77±1.81 | 2.09±0.34 |
| `G2a opp_unique_d8` | `nl_axial_0.5` | `J_pz_svd_r32` (`32.0`) | 15.77±3.58 | 15.33±3.47 | 6.16±2.56 | 7.15±3.16 | 2.56±0.39 |
| `G2a opp_unique_d8` | `nl_axial_0.5` | `J_pos_all_r32` (`32.0`) | 26.37±7.17 | 21.55±3.28 | 5.82±1.76 | 7.41±3.61 | 2.29±0.32 |
| `G2a opp_unique_d8` | `nl_axial_0.5` | `J_pos_plus_zprop` (`48.0`) | 39.12±9.19 | 28.23±5.07 | 7.37±3.55 | 8.59±4.23 | 3.28±0.44 |
| `G2a opp_unique_d8` | `nl_axial_0.5` | `soft_d1_e99` (`28.6`) | 10.24±1.67 | 10.04±1.66 | 5.64±2.19 | 6.27±2.03 | 2.47±0.33 |
| `G2a opp_unique_d8` | `nl_axial_0.5` | `soft_d1_e995` (`32.7`) | 14.34±2.04 | 13.75±2.12 | 6.27±2.61 | 7.10±2.71 | 2.69±0.36 |
| `G2a skip5_d6` | `nl_axial_0.5` | `J_pz_svd_r16` (`16.0`) | 4.06±1.06 | 4.07±1.03 | 3.32±1.19 | 3.47±0.84 | 1.67±0.28 |
| `G2a skip5_d6` | `nl_axial_0.5` | `J_pz_svd_r24` (`24.0`) | 7.70±1.37 | 7.66±1.50 | 4.33±1.35 | 5.33±2.06 | 1.92±0.29 |
| `G2a skip5_d6` | `nl_axial_0.5` | `J_pz_svd_r32` (`32.0`) | 13.61±3.00 | 13.24±2.90 | 5.43±2.07 | 6.36±2.85 | 2.33±0.34 |
| `G2a skip5_d6` | `nl_axial_0.5` | `J_pos_all_r32` (`32.0`) | 23.56±6.36 | 19.01±2.79 | 5.26±1.61 | 6.65±3.16 | 2.09±0.27 |
| `G2a skip5_d6` | `nl_axial_0.5` | `J_pos_plus_zprop` (`48.0`) | 35.22±8.42 | 24.81±3.92 | 6.51±2.79 | 7.71±3.67 | 2.97±0.39 |
| `G2a skip5_d6` | `nl_axial_0.5` | `soft_d1_e99` (`28.6`) | 9.16±1.44 | 8.96±1.48 | 5.02±1.76 | 5.63±1.87 | 2.26±0.29 |
| `G2a skip5_d6` | `nl_axial_0.5` | `soft_d1_e995` (`32.6`) | 12.89±1.70 | 12.31±1.84 | 5.56±2.09 | 6.38±2.43 | 2.46±0.30 |
| `G2b opp_unique_d8` | `nl_axial_0.5` | `J_pz_svd_r16` (`16.0`) | 4.08±0.76 | 3.99±0.76 | 1.39±1.64 | 3.19±0.78 | 1.46±0.58 |
| `G2b opp_unique_d8` | `nl_axial_0.5` | `J_pz_svd_r24` (`24.0`) | 9.34±3.38 | 8.67±3.19 | 1.80±2.58 | 4.61±1.41 | 1.82±0.90 |
| `G2b opp_unique_d8` | `nl_axial_0.5` | `J_pz_svd_r32` (`32.0`) | 17.26±4.53 | 12.70±3.09 | 1.87±2.70 | 5.25±1.65 | 2.02±0.91 |
| `G2b opp_unique_d8` | `nl_axial_0.5` | `J_pos_all_r32` (`32.0`) | 30.95±11.87 | 19.03±11.06 | 1.90±2.80 | 5.19±1.67 | 1.71±0.73 |
| `G2b opp_unique_d8` | `nl_axial_0.5` | `J_pos_plus_zprop` (`48.0`) | 44.85±20.64 | 22.96±14.93 | 2.08±3.14 | 5.66±2.00 | 2.20±0.82 |
| `G2b opp_unique_d8` | `nl_axial_0.5` | `soft_d1_e99` (`21.2`) | 5.63±1.21 | 5.48±1.21 | 1.61±2.14 | 3.88±0.95 | 1.72±0.71 |
| `G2b opp_unique_d8` | `nl_axial_0.5` | `soft_d1_e995` (`25.7`) | 8.38±1.96 | 7.84±2.03 | 1.78±2.53 | 4.54±1.29 | 1.87±0.81 |

![Exp A](plots/expA_multidraw_pperp_errorbars.png)

## 3. Exp B — Non-Template `train/val/test_ID/test_OOD` Generalization Audit

- Splits (`born_mode=mw_born` for train/val; **EXACT nonlinear 3D FVM** for test sets): `train=800`, `val=200`, `test_ID=36`, `test_OOD=18`, `null_ID=10` NL jitter draws, `null_OOD=30` NL jitter draws, `n_mc_test=40`.
- Solver hygiene: `new_solves=108`, `fallback_tol_count=0`, `max_rel_res=1.00e-10`, `elapsed=899.3 s`.

- Chance baselines: `sector8 = 12.5%`, `quad4 = 25.0%`, `3-class = 33.3%`, `2-class = 50.0%`.

### 3.1 `train / val / test_ID / test_OOD` @ `75 dB` (`K=1`, `tier=all`)

| Config | Split | AUROC | R@Spec95 | Sec8 | Sec8±1 | Quad4 | MAE (°) | rMAE (mm) | 2-cls bal (raw) | 3-cls bal |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G2a_opp_unique_d8` | `train` | 0.930 | 0.776 | 72.2% | 86.9% | 78.1% | 16.2° | 6.0 | 99.0% (100.0%) | 79.5% |
| `G2a_opp_unique_d8` | `val` | 0.921 | 0.720 | 53.0% | 77.7% | 65.7% | 18.2° | 6.9 | 100.0% (100.0%) | 83.5% |
| `G2a_opp_unique_d8` | `test_ID` | 0.951 | 0.839 | 52.4% | 84.7% | 70.0% | 13.6° | 4.9 | 97.3% (99.1%) | 68.2% |
| `G2a_opp_unique_d8` | `test_OOD` | 0.843 | 0.786 | 52.9% | 79.3% | 66.1% | 22.2° | 5.8 | 98.1% (99.2%) | 78.9% |
| `G2a_skip5_d6` | `train` | 0.951 | 0.834 | 99.8% | 99.8% | 99.8% | 12.2° | 4.5 | 98.3% (100.0%) | 78.6% |
| `G2a_skip5_d6` | `val` | 0.935 | 0.785 | 65.1% | 84.3% | 74.1% | 12.2° | 5.9 | 99.3% (100.0%) | 79.5% |
| `G2a_skip5_d6` | `test_ID` | 0.959 | 0.865 | 61.3% | 86.5% | 75.1% | 10.5° | 5.1 | 98.1% (99.0%) | 70.9% |
| `G2a_skip5_d6` | `test_OOD` | 0.846 | 0.807 | 54.4% | 78.3% | 64.9% | 15.5° | 6.3 | 98.1% (99.8%) | 80.7% |
| `G2b_opp_unique_d8` | `train` | 0.967 | 0.890 | 75.8% | 89.0% | 80.7% | 11.5° | 5.9 | 99.5% (100.0%) | 82.0% |
| `G2b_opp_unique_d8` | `val` | 0.965 | 0.910 | 60.8% | 84.3% | 73.5% | 11.2° | 6.1 | 99.3% (100.0%) | 84.0% |
| `G2b_opp_unique_d8` | `test_ID` | 0.979 | 0.926 | 62.8% | 86.9% | 81.2% | 12.1° | 4.9 | 98.0% (99.8%) | 72.3% |
| `G2b_opp_unique_d8` | `test_OOD` | 0.621 | 0.892 | 55.8% | 76.9% | 66.4% | 18.1° | 6.6 | 99.9% (99.8%) | 81.9% |

### 3.2 Difficulty Breakdown (`deep/small` vs `mid/periph`) & Equal-Time `70 dB` (`test_ID`)

| Config | Condition | Tier | AUROC | Sec8 | Sec8±1 | MAE (°) | 2-cls bal | 3-cls bal |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `G2a_opp_unique_d8` | `K1_75dB` | `deep_small` | 0.903 | 38.1% | 70.3% | 30.0° | 94.7% | 74.4% |
| `G2a_opp_unique_d8` | `K1_75dB` | `mid_periph` | 1.000 | 66.7% | 99.0% | 7.6° | 100.0% | 61.9% |
| `G2a_opp_unique_d8` | `eqtime70_opp8_K2` | `all` | 0.919 | 46.7% | 78.5% | 15.8° | 97.4% | 69.2% |
| `G2a_opp_unique_d8` | `K64_ideal_lb_from60` | `all` | 0.983 | 56.0% | 87.2% | 12.7° | 98.4% | 65.6% |
| `G2a_skip5_d6` | `K1_75dB` | `deep_small` | 0.917 | 38.6% | 73.3% | 23.2° | 96.2% | 72.5% |
| `G2a_skip5_d6` | `K1_75dB` | `mid_periph` | 1.000 | 83.9% | 99.6% | 6.3° | 100.0% | 69.3% |
| `G2a_skip5_d6` | `eqtime70_skip5_K1` | `all` | 0.889 | 52.0% | 80.1% | 15.9° | 97.3% | 73.5% |
| `G2a_skip5_d6` | `K64_ideal_lb_from60` | `all` | 0.986 | 66.5% | 89.4% | 11.2° | 97.9% | 69.9% |
| `G2b_opp_unique_d8` | `K1_75dB` | `deep_small` | 0.959 | 45.4% | 76.2% | 27.7° | 95.9% | 71.0% |
| `G2b_opp_unique_d8` | `K1_75dB` | `mid_periph` | 1.000 | 80.1% | 97.5% | 6.5° | 100.0% | 73.6% |
| `G2b_opp_unique_d8` | `eqtime70_opp8_K2` | `all` | 0.957 | 56.3% | 82.5% | 11.3° | 97.6% | 71.0% |
| `G2b_opp_unique_d8` | `K64_ideal_lb_from60` | `all` | 0.992 | 65.4% | 89.8% | 9.7° | 97.9% | 70.4% |

![Exp B Curves](plots/expB_non_template_loc_curves.png)
![Exp B Splits](plots/expB_train_val_id_ood_and_subtypes.png)

## 4. Exp C — Correlated Common-Mode Drift & `1°` Phase Quantization (`test_ID` @ `75 dB`)

| Config | Ablation | AUROC | Sec8 | Sec8±1 | 2-cls bal | 3-cls bal |
|---|---|---:|---:|---:|---:|---:|
| `G2a_opp_unique_d8` | `corr_rho0.0_raw` | 0.951 | 52.5% | 85.3% | 97.7% | 67.3% |
| `G2a_opp_unique_d8` | `corr_rho0.5_raw` | 0.861 | 52.4% | 85.6% | 93.8% | 65.6% |
| `G2a_opp_unique_d8` | `corr_rho0.5_cm_rem` | 0.981 | 56.4% | 88.7% | 98.4% | 66.9% |
| `G2a_opp_unique_d8` | `corr_rho0.8_raw` | 0.826 | 51.7% | 84.9% | 91.0% | 64.9% |
| `G2a_opp_unique_d8` | `corr_rho0.8_cm_rem` | 0.998 | 59.4% | 92.0% | 99.5% | 68.9% |
| `G2a_opp_unique_d8` | `phase_quant_1deg` | 0.485 | 51.0% | 79.7% | 95.6% | 71.4% |
| `G2a_skip5_d6` | `corr_rho0.0_raw` | 0.959 | 64.0% | 86.5% | 97.3% | 70.1% |
| `G2a_skip5_d6` | `corr_rho0.5_raw` | 0.832 | 63.6% | 87.2% | 92.4% | 68.9% |
| `G2a_skip5_d6` | `corr_rho0.5_cm_rem` | 0.981 | 64.8% | 89.2% | 98.0% | 69.4% |
| `G2a_skip5_d6` | `corr_rho0.8_raw` | 0.812 | 63.4% | 87.3% | 89.1% | 68.1% |
| `G2a_skip5_d6` | `corr_rho0.8_cm_rem` | 0.998 | 67.7% | 93.8% | 99.8% | 69.7% |
| `G2a_skip5_d6` | `phase_quant_1deg` | 0.679 | 19.8% | 55.1% | 37.9% | 34.4% |
| `G2b_opp_unique_d8` | `corr_rho0.0_raw` | 0.976 | 64.2% | 87.3% | 98.4% | 73.2% |
| `G2b_opp_unique_d8` | `corr_rho0.5_raw` | 0.908 | 61.7% | 84.1% | 97.1% | 71.1% |
| `G2b_opp_unique_d8` | `corr_rho0.5_cm_rem` | 0.991 | 64.9% | 89.4% | 99.2% | 70.6% |
| `G2b_opp_unique_d8` | `corr_rho0.8_raw` | 0.881 | 61.6% | 84.7% | 96.2% | 70.6% |
| `G2b_opp_unique_d8` | `corr_rho0.8_cm_rem` | 0.998 | 67.8% | 92.8% | 100.0% | 71.7% |
| `G2b_opp_unique_d8` | `phase_quant_1deg` | 0.617 | 54.9% | 80.1% | 74.8% | 47.5% |

> **Note on `CM-rem` variance scaling:** Under fixed marginal variance `σ²`, `n_j = σ(√ρ·g₀ + √(1−ρ)·g_j)` places fraction `ρ` of total noise power into the common mode `g₀`. Per-frame mean subtraction (`CM-rem`) eliminates `g₀` identically, leaving `(1−ρ)·σ²` uncorrelated power (`−3.0 dB` @ `ρ=0.5`, `−7.0 dB` @ `ρ=0.8`), which explains why `CM-rem` exceeds the `ρ=0` curve. In real hardware with additive correlated drift on top of white noise, `CM-rem` recovers back toward (not above) the white-noise baseline.

![Exp C](plots/expC_correlated_drift_and_decision.png)

## 5. Exp D — Final Firmware Protocol Decision Scorecard

| Metric | `G2a opp_unique_d8` | `G2a skip5_d6` | `G2b opp_unique_d8` |
|---|---:|---:|---:|
| Channels / `T_frame` (`T_int=2 ms`) | 96 / 211.2 ms | 192 / 422.4 ms | 96 / 211.2 ms |
| `ADC DR` (`100 kHz`) | 17.11 dB | 21.93 dB | 31.91 dB |
| `D1` `tang ±0.25°` SAR mean±SD | 56.90±20.69 | 51.33±18.26 | 44.09±17.49 |
| MM `tang ±0.25°` SAR min / med (of cond means) | 4.74 / 7.86 | 4.34 / 7.05 | 2.29 / 4.97 |
| MM `ax ±0.5 mm` SAR min / med (of cond means) | 3.28 / 7.98 | 2.97 / 7.11 | 2.08 / 3.93 |
| `test_ID @ 75 dB` `AUROC` / `R@Spec95` | 0.951 / 0.839 | 0.959 / 0.865 | 0.979 / 0.926 |
| `test_ID @ 75 dB` `deep/small` `S8` / `MAE` | 38.1% / 30.0° | 38.6% / 23.2° | 45.4% / 27.7° |
| `test_ID @ 75 dB` `mid/periph` `S8` / `MAE` | 66.7% / 7.6° | 83.9% / 6.3° | 80.1% / 6.5° |
| `test_OOD @ 75 dB` `AUROC` / `S8` / `MAE` | 0.843 / 52.9% / 22.2° | 0.846 / 54.4% / 15.5° | 0.621 / 55.8% / 18.1° |
| Equal-time `70 dB` `S8` / `MAE` (`ID`) | 46.7% / 15.8° | 52.0% / 15.9° | 56.3% / 11.3° |
| `2-class` / `3-class` bal acc (`ID @ 75 dB`) | 97.3% / 68.2% | 98.1% / 70.9% | 98.0% / 72.3% |
| Drift `ρ=0.8` `raw` / `CM-rem` `AUROC` (`75 dB`) | 0.826 / 0.998 | 0.812 / 0.998 | 0.881 / 0.998 |
| `1°` phase-quant `AUROC` / `S8` (`75 dB`) | 0.485 / 51.0% | 0.679 / 19.8% | 0.617 / 54.9% |

**Verdict:** `DUAL_MODE_OPP8_SCREEN_SKIP5_LOC` — G2a skip5 improves non-template ID@75dB S8 by +8.9 pp over G2a opp8 while equal-time 70dB opp8 K=2 edge is only -5.3 pp; use opp8 for fast screening and skip5 for targeted localization.

## 6. Artifacts & Verification

- Plots (`4` PNGs, `0.747 MB` SI total): `expA_multidraw_pperp_errorbars.png` (145.2 KiB), `expB_non_template_loc_curves.png` (306.4 KiB), `expB_train_val_id_ood_and_subtypes.png` (143.8 KiB), `expC_correlated_drift_and_decision.png` (133.5 KiB)
- Note: zero edits made to `src/`, `configs/`, `notebooks/`, `README.md`, `AGENTS.md`, `eit_audit/progress.md`, or prior `eit_audit/stage*/` archives. No `git commit`/`git push`.
