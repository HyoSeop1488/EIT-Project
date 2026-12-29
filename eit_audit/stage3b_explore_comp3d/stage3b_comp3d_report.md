# Stage 3B-Explore-Comp3D Report

**Status:** `STAGE3B_EXPLORE_COMP3D` (read-only exploration; `src/`, `configs/`, `notebooks/`, and prior `eit_audit/stage*/` archives untouched)
**Mesh / Model:** Zenodo `3888381` (`realistic_tet_mesh_6c.msh`, `odc-by`, single 49 y male MRI, `4.0 mm` 3D FVM-CEM, `60,222` active voxels, `ssor_cocg_fast(w=1.55)` `complex128`, `A = A^T`, `rel_res <= 1e-10`)
**Dielectrics:** `configs/dielectric_params.json` (`schema 1.1`, `10/100 kHz`, `D1` default: `scalp` = `muscle` proxy, `spongiosa = compact_skull`, `D2` = `bone_cancellous`, `yang_z` = `1.0 cm²` area assumption)
**Verified Caveat Labels:** `+Y/-Y` chirality `UNVERIFIED`; `GBM*_disp` and `vasogenic_edema*` `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK`; `hemorrhage.clotted_blood_yang2016` `ε_r=5000.0` `PARAMETRIC_PLACEHOLDER` (`σ=0.07942 S/m`, Yang 2016/2017).

---

## 1. Exp A — Numerator/Denominator Decomposition, ADC Dynamic Range & Missing Jitter Audit

Exact parity verified vs `stage3b_explore_fdeit3d/results/exp2_electrode_geometries.csv`:
- `G2b adj_d1` `20 mm center GBM*_disp`: **`0.028521%`**
- `G1 skip5_d6` `20 mm center GBM*_disp`: **`0.003585%`**

### 1.1 Raw Numerator, Denominator & ADC Dynamic Range (`20 mm center GBM*_disp`)

| Geom | Protocol | ‖U₂‖ | min|U₂| | max|U₂| | ADC DR (dB) | ‖ΔU₂‖ | ‖ΔΔU_fdC‖ | fdC (%) | SNR₀ (dB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | adj_d1 | 98.05 | 0.206 | 22.168 | 40.6 | 1.570e-02 | 1.681e-03 | 0.00171 | 95.32 |
| G1 | skip5_d6 | 231.02 | 2.096 | 37.629 | 25.1 | 8.881e-02 | 8.281e-03 | 0.00358 | 88.91 |
| G1 | opp_unique_d8 | 161.64 | 3.744 | 35.676 | 19.6 | 7.013e-02 | 6.458e-03 | 0.00400 | 87.97 |
| G1 | hybrid_full | 260.36 | 0.206 | 48.267 | 47.4 | 6.419e-02 | 6.273e-03 | 0.00241 | 92.36 |
| G2a | adj_d1 | 58.60 | 0.006 | 10.621 | 65.6 | 2.651e-02 | 3.486e-03 | 0.00595 | 84.51 |
| G2a | skip5_d6 | 177.73 | 2.175 | 27.164 | 21.9 | 8.930e-02 | 8.818e-03 | 0.00496 | 86.09 |
| G2a | opp_unique_d8 | 124.19 | 3.555 | 25.480 | 17.1 | 7.055e-02 | 6.923e-03 | 0.00557 | 85.08 |
| G2a | hybrid_full | 194.50 | 0.006 | 37.454 | 76.6 | 6.849e-02 | 7.240e-03 | 0.00372 | 88.58 |
| G2b | adj_d1 | 54.10 | 0.054 | 12.337 | 47.1 | 5.746e-02 | 1.543e-02 | 0.02852 | 70.90 |
| G2b | skip5_d6 | 130.71 | 0.254 | 20.697 | 38.2 | 8.821e-02 | 9.046e-03 | 0.00692 | 83.20 |
| G2b | opp_unique_d8 | 91.54 | 0.425 | 16.748 | 31.9 | 6.969e-02 | 7.145e-03 | 0.00780 | 82.15 |
| G2b | hybrid_full | 143.46 | 0.054 | 29.416 | 54.7 | 8.536e-02 | 1.678e-02 | 0.01169 | 78.64 |

### 1.2 Adjoint vs Nonlinear Jitter Cross-Check (max relative `fdC` error across ±0.25/0.50° & ±0.5/1.0 mm, draw #0)

| Geom | adj_d1 max err (%) | skip5_d6 max err (%) | opp_unique_d8 max err (%) |
| --- | ---: | ---: | ---: |
| G1 | 0.74 | 0.73 | 0.76 |
| G2a | 2.65 | 3.83 | 3.90 |
| G2b | 0.83 | 11.85 | 8.57 |

### 1.3 Key Jitter & Contact Fault Pareto (`yang_z`, `n=40` draws jitter / nonlinear 3D contact)

| Geom | Protocol | Condition | Lvl | fdC (%) | td100 (%) | SAR g30c | SAR h30c | SAR h30f | DR (dB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | adj_d1 | tangential_sim | 0.25 | 0.06798 | 1.804 | 0.08 | 0.18 | 0.55 | 40.6 |
| G1 | skip5_d6 | tangential_sim | 0.25 | 0.05242 | 1.368 | 0.22 | 0.57 | 1.07 | 25.1 |
| G1 | opp_unique_d8 | tangential_sim | 0.25 | 0.05264 | 1.381 | 0.24 | 0.64 | 1.09 | 19.6 |
| G1 | adj_d1 | axial_sim | 0.50 | 0.05094 | 0.260 | 0.11 | 0.24 | 0.73 | 40.6 |
| G1 | skip5_d6 | axial_sim | 0.50 | 0.03724 | 0.194 | 0.31 | 0.81 | 1.51 | 25.1 |
| G1 | opp_unique_d8 | axial_sim | 0.50 | 0.03753 | 0.199 | 0.34 | 0.90 | 1.53 | 19.6 |
| G1 | adj_d1 | 1el_5x_100k_only | 5.00 | 0.31518 | 0.315 | 0.02 | 0.04 | 0.12 | 40.6 |
| G1 | skip5_d6 | 1el_5x_100k_only | 5.00 | 0.18097 | 0.181 | 0.06 | 0.17 | 0.31 | 25.1 |
| G1 | opp_unique_d8 | 1el_5x_100k_only | 5.00 | 0.18178 | 0.182 | 0.07 | 0.19 | 0.32 | 19.6 |
| G1 | adj_d1 | unif_0.5x_sweat | 0.50 | 0.48637 | 0.895 | 0.01 | 0.03 | 0.08 | 40.6 |
| G1 | skip5_d6 | unif_0.5x_sweat | 0.50 | 0.26690 | 0.483 | 0.04 | 0.11 | 0.21 | 25.1 |
| G1 | opp_unique_d8 | unif_0.5x_sweat | 0.50 | 0.27226 | 0.493 | 0.05 | 0.12 | 0.21 | 19.6 |
| G2a | adj_d1 | tangential_sim | 0.25 | 0.09153 | 1.679 | 0.27 | 0.41 | 0.77 | 65.6 |
| G2a | skip5_d6 | tangential_sim | 0.25 | 0.03596 | 1.136 | 0.44 | 1.09 | 1.93 | 21.9 |
| G2a | opp_unique_d8 | tangential_sim | 0.25 | 0.03640 | 1.141 | 0.49 | 1.22 | 1.96 | 17.1 |
| G2a | adj_d1 | axial_sim | 0.50 | 0.13873 | 2.195 | 0.18 | 0.27 | 0.51 | 65.6 |
| G2a | skip5_d6 | axial_sim | 0.50 | 0.03510 | 0.974 | 0.46 | 1.12 | 1.97 | 21.9 |
| G2a | opp_unique_d8 | axial_sim | 0.50 | 0.03553 | 0.990 | 0.51 | 1.25 | 2.01 | 17.1 |
| G2a | adj_d1 | 1el_5x_100k_only | 5.00 | 0.09950 | 0.100 | 0.25 | 0.38 | 0.71 | 65.6 |
| G2a | skip5_d6 | 1el_5x_100k_only | 5.00 | 0.05609 | 0.056 | 0.28 | 0.70 | 1.24 | 21.9 |
| G2a | opp_unique_d8 | 1el_5x_100k_only | 5.00 | 0.05649 | 0.056 | 0.32 | 0.79 | 1.26 | 17.1 |
| G2a | adj_d1 | unif_0.5x_sweat | 0.50 | 0.36452 | 0.722 | 0.07 | 0.10 | 0.19 | 65.6 |
| G2a | skip5_d6 | unif_0.5x_sweat | 0.50 | 0.22286 | 0.439 | 0.07 | 0.18 | 0.31 | 21.9 |
| G2a | opp_unique_d8 | unif_0.5x_sweat | 0.50 | 0.22652 | 0.446 | 0.08 | 0.20 | 0.31 | 17.1 |
| G2b | adj_d1 | tangential_sim | 0.25 | 0.46051 | 1.259 | 0.27 | 0.20 | 0.25 | 47.1 |
| G2b | skip5_d6 | tangential_sim | 0.25 | 0.10868 | 1.122 | 0.21 | 0.49 | 0.79 | 38.2 |
| G2b | opp_unique_d8 | tangential_sim | 0.25 | 0.08193 | 1.122 | 0.31 | 0.73 | 1.08 | 31.9 |
| G2b | adj_d1 | axial_sim | 0.50 | 0.90600 | 2.484 | 0.14 | 0.10 | 0.13 | 47.1 |
| G2b | skip5_d6 | axial_sim | 0.50 | 0.15632 | 1.346 | 0.14 | 0.34 | 0.55 | 38.2 |
| G2b | opp_unique_d8 | axial_sim | 0.50 | 0.08551 | 1.371 | 0.30 | 0.70 | 1.03 | 31.9 |
| G2b | adj_d1 | 1el_5x_100k_only | 5.00 | 0.09469 | 0.095 | 1.30 | 0.98 | 1.21 | 47.1 |
| G2b | skip5_d6 | 1el_5x_100k_only | 5.00 | 0.04648 | 0.046 | 0.49 | 1.14 | 1.84 | 38.2 |
| G2b | opp_unique_d8 | 1el_5x_100k_only | 5.00 | 0.04750 | 0.047 | 0.54 | 1.26 | 1.86 | 31.9 |
| G2b | adj_d1 | unif_0.5x_sweat | 0.50 | 0.43798 | 0.812 | 0.28 | 0.21 | 0.26 | 47.1 |
| G2b | skip5_d6 | unif_0.5x_sweat | 0.50 | 0.25655 | 0.498 | 0.09 | 0.21 | 0.33 | 38.2 |
| G2b | opp_unique_d8 | unif_0.5x_sweat | 0.50 | 0.26025 | 0.507 | 0.10 | 0.23 | 0.34 | 31.9 |

![Exp A Pareto](plots/expA_pareto_snr_vs_sar.png)

---

## 2. Exp B — `z_l(ω)` Observability & Online Compensation

### 2.1 Exact Analytic `J_zl = ∂U/∂z_l` Condition Number (`z_nom * ∂U/∂z_l`, `16` columns)

| Geom | Protocol | 10k 4-wire | 10k +drive | 100k 4-wire | 100k +drive | 100k full120 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| G1 | adj_d1 | 3.62 | 11379.93 | 4.02 | 1115.66 | 1.49 |
| G1 | skip5_d6 | 3.27 | 4968.75 | 3.30 | 413.97 | 1.49 |
| G1 | opp_unique_d8 | 3.15 | 7786.08 | 3.18 | 644.94 | 1.49 |
| G2a | adj_d1 | 9.55 | 14664.69 | 6.57 | 1761.62 | 1.49 |
| G2a | skip5_d6 | 9.31 | 9472.28 | 6.26 | 904.85 | 1.49 |
| G2a | opp_unique_d8 | 9.19 | 18110.69 | 6.12 | 1665.68 | 1.49 |
| G2b | adj_d1 | 17.08 | 16603.68 | 15.06 | 1554.82 | 1.48 |
| G2b | skip5_d6 | 16.79 | 11375.69 | 13.01 | 1045.46 | 1.48 |
| G2b | opp_unique_d8 | 16.90 | 35557.35 | 13.18 | 2917.10 | 1.48 |

### 2.2 Online `z_l(ω)` Compensation & Jitter Decoupling (`skip5_d6`)

| Geom | Condition | Mode | ẑ err% | fdC (%) | Supp (×) | Ret h30 (%) | flat_z ref% |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G1 | unif_0.5x_sweat | uncompensated | 0 | 0.26690 | 1.0 | 100.0 | — |
| G1 | unif_0.5x_sweat | blind_ls_4wire | — | 0.00772 | 34.6 | 96.2 | — |
| G1 | unif_0.5x_sweat | blind_ls_4w_plus_drive | — | 0.06762 | 3.9 | 99.7 | — |
| G1 | unif_0.5x_sweat | model_ci_zhat | 0 | 0.00000 | 26281634154488.4 | 100.0 | — |
| G1 | unif_0.5x_sweat | model_ci_zhat | 2 | 0.01118 | 23.9 | 100.0 | — |
| G1 | unif_0.5x_sweat | model_ci_zhat | 5 | 0.02795 | 9.6 | 100.0 | — |
| G1 | unif_0.5x_sweat | model_ci_zhat | 10 | 0.05589 | 4.8 | 100.0 | — |
| G1 | unif_0.5x_sweat | model_ci_zhat | 20 | 0.11180 | 2.4 | 100.0 | — |
| G1 | 1el_5x_100k_only | uncompensated | 0 | 0.18097 | 1.0 | 100.0 | — |
| G1 | 1el_5x_100k_only | blind_ls_4wire | — | 0.00642 | 28.2 | 96.2 | — |
| G1 | 1el_5x_100k_only | blind_ls_4w_plus_drive | — | 0.37710 | 0.5 | 99.7 | — |
| G1 | 1el_5x_100k_only | model_ci_zhat | 0 | 0.00000 | 18138440665530.3 | 100.0 | — |
| G1 | 1el_5x_100k_only | model_ci_zhat | 2 | 0.00978 | 18.5 | 100.0 | — |
| G1 | 1el_5x_100k_only | model_ci_zhat | 5 | 0.02444 | 7.4 | 100.0 | — |
| G1 | 1el_5x_100k_only | model_ci_zhat | 10 | 0.04889 | 3.7 | 100.0 | — |
| G1 | 1el_5x_100k_only | model_ci_zhat | 20 | 0.09778 | 1.9 | 100.0 | — |
| G1 | jit_tang_0.25_d0 | uncompensated | 0 | 0.05901 | 1.0 | 100.0 | 0.01674 |
| G1 | jit_tang_0.25_d0 | blind_ls_4wire | — | 0.30729 | 0.2 | 96.2 | 0.01674 |
| G1 | jit_tang_0.25_d0 | blind_ls_4w_plus_drive | — | 0.10247 | 0.6 | 99.7 | 0.01674 |
| G1 | jit_axial_0.5_d0 | uncompensated | 0 | 0.02891 | 1.0 | 100.0 | 0.00646 |
| G1 | jit_axial_0.5_d0 | blind_ls_4wire | — | 0.02749 | 1.1 | 96.2 | 0.00646 |
| G1 | jit_axial_0.5_d0 | blind_ls_4w_plus_drive | — | 0.02926 | 1.0 | 99.7 | 0.00646 |
| G2a | unif_0.5x_sweat | uncompensated | 0 | 0.22286 | 1.0 | 100.0 | — |
| G2a | unif_0.5x_sweat | blind_ls_4wire | — | 0.00610 | 36.5 | 91.2 | — |
| G2a | unif_0.5x_sweat | blind_ls_4w_plus_drive | — | 0.06840 | 3.3 | 99.5 | — |
| G2a | unif_0.5x_sweat | model_ci_zhat | 0 | 0.00000 | 21029271351653.5 | 100.0 | — |
| G2a | unif_0.5x_sweat | model_ci_zhat | 2 | 0.00835 | 26.7 | 100.0 | — |
| G2a | unif_0.5x_sweat | model_ci_zhat | 5 | 0.02088 | 10.7 | 100.0 | — |
| G2a | unif_0.5x_sweat | model_ci_zhat | 10 | 0.04175 | 5.3 | 100.0 | — |
| G2a | unif_0.5x_sweat | model_ci_zhat | 20 | 0.08351 | 2.7 | 100.0 | — |
| G2a | 1el_5x_100k_only | uncompensated | 0 | 0.05609 | 1.0 | 100.0 | — |
| G2a | 1el_5x_100k_only | blind_ls_4wire | — | 0.00031 | 182.7 | 91.2 | — |
| G2a | 1el_5x_100k_only | blind_ls_4w_plus_drive | — | 0.12040 | 0.5 | 99.5 | — |
| G2a | 1el_5x_100k_only | model_ci_zhat | 0 | 0.00000 | 5263072701549.0 | 100.0 | — |
| G2a | 1el_5x_100k_only | model_ci_zhat | 2 | 0.00754 | 7.4 | 100.0 | — |
| G2a | 1el_5x_100k_only | model_ci_zhat | 5 | 0.01884 | 3.0 | 100.0 | — |
| G2a | 1el_5x_100k_only | model_ci_zhat | 10 | 0.03769 | 1.5 | 100.0 | — |
| G2a | 1el_5x_100k_only | model_ci_zhat | 20 | 0.07537 | 0.7 | 100.0 | — |
| G2a | jit_tang_0.25_d0 | uncompensated | 0 | 0.03653 | 1.0 | 100.0 | 0.01411 |
| G2a | jit_tang_0.25_d0 | blind_ls_4wire | — | 0.13435 | 0.3 | 91.2 | 0.01411 |
| G2a | jit_tang_0.25_d0 | blind_ls_4w_plus_drive | — | 0.08266 | 0.4 | 99.5 | 0.01411 |
| G2a | jit_axial_0.5_d0 | uncompensated | 0 | 0.01520 | 1.0 | 100.0 | 0.01005 |
| G2a | jit_axial_0.5_d0 | blind_ls_4wire | — | 0.05057 | 0.3 | 91.2 | 0.01005 |
| G2a | jit_axial_0.5_d0 | blind_ls_4w_plus_drive | — | 0.05060 | 0.3 | 99.5 | 0.01005 |
| G2b | unif_0.5x_sweat | uncompensated | 0 | 0.25655 | 1.0 | 100.0 | — |
| G2b | unif_0.5x_sweat | blind_ls_4wire | — | 0.00894 | 28.7 | 89.2 | — |
| G2b | unif_0.5x_sweat | blind_ls_4w_plus_drive | — | 0.06025 | 4.3 | 98.4 | — |
| G2b | unif_0.5x_sweat | model_ci_zhat | 0 | 0.00000 | 25955324845982.4 | 100.0 | — |
| G2b | unif_0.5x_sweat | model_ci_zhat | 2 | 0.00994 | 25.8 | 100.0 | — |
| G2b | unif_0.5x_sweat | model_ci_zhat | 5 | 0.02485 | 10.3 | 100.0 | — |
| G2b | unif_0.5x_sweat | model_ci_zhat | 10 | 0.04967 | 5.2 | 100.0 | — |
| G2b | unif_0.5x_sweat | model_ci_zhat | 20 | 0.09926 | 2.6 | 100.0 | — |
| G2b | 1el_5x_100k_only | uncompensated | 0 | 0.04648 | 1.0 | 100.0 | — |
| G2b | 1el_5x_100k_only | blind_ls_4wire | — | 0.00412 | 11.3 | 89.2 | — |
| G2b | 1el_5x_100k_only | blind_ls_4w_plus_drive | — | 0.10326 | 0.5 | 98.4 | — |
| G2b | 1el_5x_100k_only | model_ci_zhat | 0 | 0.00000 | 4238800785516.1 | 100.0 | — |
| G2b | 1el_5x_100k_only | model_ci_zhat | 2 | 0.00910 | 5.1 | 100.0 | — |
| G2b | 1el_5x_100k_only | model_ci_zhat | 5 | 0.02275 | 2.0 | 100.0 | — |
| G2b | 1el_5x_100k_only | model_ci_zhat | 10 | 0.04551 | 1.0 | 100.0 | — |
| G2b | 1el_5x_100k_only | model_ci_zhat | 20 | 0.09107 | 0.5 | 100.0 | — |
| G2b | jit_tang_0.25_d0 | uncompensated | 0 | 0.11372 | 1.0 | 100.0 | 0.06291 |
| G2b | jit_tang_0.25_d0 | blind_ls_4wire | — | 0.23484 | 0.5 | 89.2 | 0.06291 |
| G2b | jit_tang_0.25_d0 | blind_ls_4w_plus_drive | — | 0.17599 | 0.6 | 98.4 | 0.06291 |
| G2b | jit_axial_0.5_d0 | uncompensated | 0 | 0.09740 | 1.0 | 100.0 | 0.05120 |
| G2b | jit_axial_0.5_d0 | blind_ls_4wire | — | 0.07198 | 1.4 | 89.2 | 0.05120 |
| G2b | jit_axial_0.5_d0 | blind_ls_4w_plus_drive | — | 0.04335 | 2.2 | 98.4 | 0.05120 |

![Exp B Compensation](plots/expB_zl_compensation_curves.png)

---

## 3. Exp C — Nuisance-Subspace Projection (`P⊥ = I - Q Qᵀ`, Nonlinear Validation)

All `P⊥` evaluations below use **true nonlinear 3D perturbed solves** (`n=3` draws per core jitter level, plus `±1.50°` nonlinear mismatch, nonlinear contact faults, and `D2` spongiosa mismatch).

### 3.1 Real-Stacked `[Re; Im]` vs Complex-Hermitian `P⊥` Diagnostic (`30 mm hem_clot† ctr`, `J_pos_all`)

| Geom | Protocol | rank_R | Real-stacked ret% | Complex-Herm ret% |
| --- | --- | ---: | ---: | ---: |
| G1 | adj_d1 | 32 | 97.2 | 89.6 |
| G1 | skip5_d6 | 32 | 93.9 | 78.2 |
| G1 | opp_unique_d8 | 32 | 93.5 | 75.7 |
| G2a | adj_d1 | 32 | 94.4 | 78.1 |
| G2a | skip5_d6 | 32 | 87.9 | 71.2 |
| G2a | opp_unique_d8 | 32 | 86.8 | 65.2 |
| G2b | adj_d1 | 32 | 86.9 | 52.2 |
| G2b | skip5_d6 | 32 | 93.9 | 72.2 |
| G2b | opp_unique_d8 | 32 | 92.8 | 65.6 |

### 3.2 Nonlinear Artifact Suppression & Projected SAR (`skip5_d6` & `opp_unique_d8`)

| Geom | Protocol | Condition | Projector | r | fdC_p (%) | Supp (×) | SAR h30c | SAR g30c | SAR_td h30c |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | skip5_d6 | nl_tang_0.25 | none | 0 | 0.05901 | 1.0 | 0.51 | 0.19 | 0.03 |
| G1 | skip5_d6 | nl_axial_0.5 | none | 0 | 0.03416 | 1.0 | 0.88 | 0.33 | 0.24 |
| G1 | skip5_d6 | nl_tang_1.50_mm | none | 0 | 0.34029 | 1.0 | 0.09 | 0.03 | 0.00 |
| G1 | skip5_d6 | unif_0.5x_sweat | none | 0 | 0.26690 | 1.0 | 0.11 | 0.04 | 0.09 |
| G1 | skip5_d6 | D2_spongiosa_mm | none | 0 | 0.11943 | 1.0 | 0.25 | 0.10 | 0.02 |
| G1 | skip5_d6 | nl_tang_0.25 | J_z_prop_r16 | 16 | 0.04524 | 1.3 | 0.65 | 0.24 | 0.04 |
| G1 | skip5_d6 | nl_axial_0.5 | J_z_prop_r16 | 16 | 0.02489 | 1.4 | 1.19 | 0.44 | 0.31 |
| G1 | skip5_d6 | nl_tang_1.50_mm | J_z_prop_r16 | 16 | 0.25078 | 1.4 | 0.12 | 0.04 | 0.01 |
| G1 | skip5_d6 | unif_0.5x_sweat | J_z_prop_r16 | 16 | 0.05656 | 4.7 | 0.52 | 0.19 | 3.09 |
| G1 | skip5_d6 | D2_spongiosa_mm | J_z_prop_r16 | 16 | 0.11317 | 1.1 | 0.26 | 0.10 | 0.02 |
| G1 | skip5_d6 | nl_tang_0.25 | J_pos_all_r32 | 32 | 0.00062 | 94.4 | 45.17 | 16.00 | 9.55 |
| G1 | skip5_d6 | nl_axial_0.5 | J_pos_all_r32 | 32 | 0.00048 | 71.6 | 59.14 | 20.95 | 8.35 |
| G1 | skip5_d6 | nl_tang_1.50_mm | J_pos_all_r32 | 32 | 0.01830 | 18.6 | 1.54 | 0.55 | 0.26 |
| G1 | skip5_d6 | unif_0.5x_sweat | J_pos_all_r32 | 32 | 0.17504 | 1.5 | 0.16 | 0.06 | 0.13 |
| G1 | skip5_d6 | D2_spongiosa_mm | J_pos_all_r32 | 32 | 0.07279 | 1.6 | 0.39 | 0.14 | 0.06 |
| G1 | skip5_d6 | nl_tang_0.25 | J_pos_plus_zprop | 48 | 0.00051 | 116.0 | 50.13 | 17.48 | 17.43 |
| G1 | skip5_d6 | nl_axial_0.5 | J_pos_plus_zprop | 48 | 0.00036 | 95.9 | 71.60 | 24.97 | 14.75 |
| G1 | skip5_d6 | nl_tang_1.50_mm | J_pos_plus_zprop | 48 | 0.01507 | 22.6 | 1.69 | 0.59 | 0.49 |
| G1 | skip5_d6 | unif_0.5x_sweat | J_pos_plus_zprop | 48 | 0.04413 | 6.0 | 0.58 | 0.20 | 2.15 |
| G1 | skip5_d6 | D2_spongiosa_mm | J_pos_plus_zprop | 48 | 0.05534 | 2.2 | 0.46 | 0.16 | 0.09 |
| G1 | skip5_d6 | nl_tang_0.25 | J_pos_plus_z_r32 | 32 | 0.00322 | 18.3 | 9.07 | 3.24 | 10.31 |
| G1 | skip5_d6 | nl_axial_0.5 | J_pos_plus_z_r32 | 32 | 0.00530 | 6.4 | 5.52 | 1.97 | 8.09 |
| G1 | skip5_d6 | nl_tang_1.50_mm | J_pos_plus_z_r32 | 32 | 0.03570 | 9.5 | 0.82 | 0.29 | 0.29 |
| G1 | skip5_d6 | unif_0.5x_sweat | J_pos_plus_z_r32 | 32 | 0.14472 | 1.8 | 0.20 | 0.07 | 0.14 |
| G1 | skip5_d6 | D2_spongiosa_mm | J_pos_plus_z_r32 | 32 | 0.07748 | 1.5 | 0.38 | 0.13 | 0.06 |
| G1 | skip5_d6 | nl_tang_0.25 | J_pos_plus_z_r48 | 48 | 0.00074 | 79.7 | 37.65 | 12.76 | 17.43 |
| G1 | skip5_d6 | nl_axial_0.5 | J_pos_plus_z_r48 | 48 | 0.00120 | 28.5 | 23.30 | 7.90 | 14.75 |
| G1 | skip5_d6 | nl_tang_1.50_mm | J_pos_plus_z_r48 | 48 | 0.01264 | 26.9 | 2.21 | 0.75 | 0.49 |
| G1 | skip5_d6 | unif_0.5x_sweat | J_pos_plus_z_r48 | 48 | 0.09705 | 2.8 | 0.29 | 0.10 | 2.15 |
| G1 | skip5_d6 | D2_spongiosa_mm | J_pos_plus_z_r48 | 48 | 0.05763 | 2.1 | 0.48 | 0.16 | 0.09 |
| G1 | opp_unique_d8 | nl_tang_0.25 | none | 0 | 0.05966 | 1.0 | 0.57 | 0.21 | 0.03 |
| G1 | opp_unique_d8 | nl_axial_0.5 | none | 0 | 0.03416 | 1.0 | 0.99 | 0.37 | 0.26 |
| G1 | opp_unique_d8 | nl_tang_1.50_mm | none | 0 | 0.34471 | 1.0 | 0.10 | 0.04 | 0.01 |
| G1 | opp_unique_d8 | unif_0.5x_sweat | none | 0 | 0.27226 | 1.0 | 0.12 | 0.05 | 0.10 |
| G1 | opp_unique_d8 | D2_spongiosa_mm | none | 0 | 0.12023 | 1.0 | 0.28 | 0.11 | 0.02 |
| G1 | opp_unique_d8 | nl_tang_0.25 | J_z_prop_r16 | 16 | 0.04554 | 1.3 | 0.73 | 0.27 | 0.05 |
| G1 | opp_unique_d8 | nl_axial_0.5 | J_z_prop_r16 | 16 | 0.02504 | 1.4 | 1.33 | 0.49 | 0.33 |
| G1 | opp_unique_d8 | nl_tang_1.50_mm | J_z_prop_r16 | 16 | 0.25285 | 1.4 | 0.13 | 0.05 | 0.01 |
| G1 | opp_unique_d8 | unif_0.5x_sweat | J_z_prop_r16 | 16 | 0.05748 | 4.7 | 0.58 | 0.21 | 3.41 |
| G1 | opp_unique_d8 | D2_spongiosa_mm | J_z_prop_r16 | 16 | 0.11412 | 1.1 | 0.29 | 0.11 | 0.02 |
| G1 | opp_unique_d8 | nl_tang_0.25 | J_pos_all_r32 | 32 | 0.00063 | 94.9 | 50.34 | 17.50 | 10.74 |
| G1 | opp_unique_d8 | nl_axial_0.5 | J_pos_all_r32 | 32 | 0.00048 | 71.5 | 66.27 | 23.04 | 9.25 |
| G1 | opp_unique_d8 | nl_tang_1.50_mm | J_pos_all_r32 | 32 | 0.01847 | 18.7 | 1.71 | 0.60 | 0.29 |
| G1 | opp_unique_d8 | unif_0.5x_sweat | J_pos_all_r32 | 32 | 0.17885 | 1.5 | 0.18 | 0.06 | 0.14 |
| G1 | opp_unique_d8 | D2_spongiosa_mm | J_pos_all_r32 | 32 | 0.07240 | 1.7 | 0.44 | 0.15 | 0.06 |
| G1 | opp_unique_d8 | nl_tang_0.25 | J_pos_plus_zprop | 48 | 0.00051 | 116.8 | 54.82 | 18.32 | 15.24 |
| G1 | opp_unique_d8 | nl_axial_0.5 | J_pos_plus_zprop | 48 | 0.00035 | 97.2 | 79.61 | 26.60 | 14.84 |
| G1 | opp_unique_d8 | nl_tang_1.50_mm | J_pos_plus_zprop | 48 | 0.01517 | 22.7 | 1.85 | 0.62 | 0.43 |
| G1 | opp_unique_d8 | unif_0.5x_sweat | J_pos_plus_zprop | 48 | 0.04487 | 6.1 | 0.62 | 0.21 | 2.02 |
| G1 | opp_unique_d8 | D2_spongiosa_mm | J_pos_plus_zprop | 48 | 0.05497 | 2.2 | 0.51 | 0.17 | 0.08 |
| G1 | opp_unique_d8 | nl_tang_0.25 | J_pos_plus_z_r32 | 32 | 0.00332 | 18.0 | 9.94 | 3.49 | 11.94 |
| G1 | opp_unique_d8 | nl_axial_0.5 | J_pos_plus_z_r32 | 32 | 0.00522 | 6.5 | 6.32 | 2.22 | 9.09 |
| G1 | opp_unique_d8 | nl_tang_1.50_mm | J_pos_plus_z_r32 | 32 | 0.03642 | 9.5 | 0.91 | 0.32 | 0.32 |
| G1 | opp_unique_d8 | unif_0.5x_sweat | J_pos_plus_z_r32 | 32 | 0.14943 | 1.8 | 0.22 | 0.08 | 0.15 |
| G1 | opp_unique_d8 | D2_spongiosa_mm | J_pos_plus_z_r32 | 32 | 0.07747 | 1.6 | 0.43 | 0.15 | 0.06 |
| G1 | opp_unique_d8 | nl_tang_0.25 | J_pos_plus_z_r48 | 48 | 0.00089 | 67.3 | 35.23 | 11.65 | 15.24 |
| G1 | opp_unique_d8 | nl_axial_0.5 | J_pos_plus_z_r48 | 48 | 0.00133 | 25.8 | 23.54 | 7.79 | 14.84 |
| G1 | opp_unique_d8 | nl_tang_1.50_mm | J_pos_plus_z_r48 | 48 | 0.01309 | 26.3 | 2.39 | 0.79 | 0.43 |
| G1 | opp_unique_d8 | unif_0.5x_sweat | J_pos_plus_z_r48 | 48 | 0.09767 | 2.8 | 0.32 | 0.11 | 2.02 |
| G1 | opp_unique_d8 | D2_spongiosa_mm | J_pos_plus_z_r48 | 48 | 0.05757 | 2.1 | 0.54 | 0.18 | 0.08 |
| G2a | skip5_d6 | nl_tang_0.25 | none | 0 | 0.03653 | 1.0 | 1.08 | 0.44 | 0.05 |
| G2a | skip5_d6 | nl_axial_0.5 | none | 0 | 0.03048 | 1.0 | 1.29 | 0.52 | 0.06 |
| G2a | skip5_d6 | nl_tang_1.50_mm | none | 0 | 0.19435 | 1.0 | 0.20 | 0.08 | 0.01 |
| G2a | skip5_d6 | unif_0.5x_sweat | none | 0 | 0.22286 | 1.0 | 0.18 | 0.07 | 0.14 |
| G2a | skip5_d6 | D2_spongiosa_mm | none | 0 | 0.12302 | 1.0 | 0.32 | 0.13 | 0.02 |
| G2a | skip5_d6 | nl_tang_0.25 | J_z_prop_r16 | 16 | 0.02025 | 1.8 | 1.86 | 0.73 | 0.08 |
| G2a | skip5_d6 | nl_axial_0.5 | J_z_prop_r16 | 16 | 0.02169 | 1.4 | 1.74 | 0.68 | 0.07 |
| G2a | skip5_d6 | nl_tang_1.50_mm | J_z_prop_r16 | 16 | 0.11655 | 1.7 | 0.32 | 0.13 | 0.01 |
| G2a | skip5_d6 | unif_0.5x_sweat | J_z_prop_r16 | 16 | 0.06197 | 3.6 | 0.61 | 0.24 | 4.47 |
| G2a | skip5_d6 | D2_spongiosa_mm | J_z_prop_r16 | 16 | 0.10788 | 1.1 | 0.35 | 0.14 | 0.03 |
| G2a | skip5_d6 | nl_tang_0.25 | J_pos_all_r32 | 32 | 0.00081 | 45.2 | 42.75 | 17.33 | 22.14 |
| G2a | skip5_d6 | nl_axial_0.5 | J_pos_all_r32 | 32 | 0.00109 | 27.9 | 31.61 | 12.82 | 19.39 |
| G2a | skip5_d6 | nl_tang_1.50_mm | J_pos_all_r32 | 32 | 0.02022 | 9.6 | 1.71 | 0.69 | 0.58 |
| G2a | skip5_d6 | unif_0.5x_sweat | J_pos_all_r32 | 32 | 0.13391 | 1.7 | 0.26 | 0.10 | 0.50 |
| G2a | skip5_d6 | D2_spongiosa_mm | J_pos_all_r32 | 32 | 0.09129 | 1.3 | 0.38 | 0.15 | 0.07 |
| G2a | skip5_d6 | nl_tang_0.25 | J_pos_plus_zprop | 48 | 0.00052 | 70.3 | 62.85 | 24.26 | 26.51 |
| G2a | skip5_d6 | nl_axial_0.5 | J_pos_plus_zprop | 48 | 0.00066 | 46.4 | 49.68 | 19.18 | 18.76 |
| G2a | skip5_d6 | nl_tang_1.50_mm | J_pos_plus_zprop | 48 | 0.01538 | 12.6 | 2.12 | 0.82 | 0.64 |
| G2a | skip5_d6 | unif_0.5x_sweat | J_pos_plus_zprop | 48 | 0.03446 | 6.5 | 0.95 | 0.37 | 3.38 |
| G2a | skip5_d6 | D2_spongiosa_mm | J_pos_plus_zprop | 48 | 0.07461 | 1.6 | 0.44 | 0.17 | 0.10 |
| G2a | skip5_d6 | nl_tang_0.25 | J_pos_plus_z_r32 | 32 | 0.00339 | 10.8 | 10.25 | 4.09 | 22.91 |
| G2a | skip5_d6 | nl_axial_0.5 | J_pos_plus_z_r32 | 32 | 0.00313 | 9.7 | 11.11 | 4.44 | 19.62 |
| G2a | skip5_d6 | nl_tang_1.50_mm | J_pos_plus_z_r32 | 32 | 0.03121 | 6.2 | 1.11 | 0.44 | 0.58 |
| G2a | skip5_d6 | unif_0.5x_sweat | J_pos_plus_z_r32 | 32 | 0.12167 | 1.8 | 0.29 | 0.11 | 0.50 |
| G2a | skip5_d6 | D2_spongiosa_mm | J_pos_plus_z_r32 | 32 | 0.08582 | 1.4 | 0.41 | 0.16 | 0.07 |
| G2a | skip5_d6 | nl_tang_0.25 | J_pos_plus_z_r48 | 48 | 0.00066 | 55.0 | 49.95 | 19.91 | 26.51 |
| G2a | skip5_d6 | nl_axial_0.5 | J_pos_plus_z_r48 | 48 | 0.00098 | 31.2 | 33.98 | 13.54 | 18.76 |
| G2a | skip5_d6 | nl_tang_1.50_mm | J_pos_plus_z_r48 | 48 | 0.01509 | 12.9 | 2.20 | 0.88 | 0.64 |
| G2a | skip5_d6 | unif_0.5x_sweat | J_pos_plus_z_r48 | 48 | 0.07499 | 3.0 | 0.44 | 0.18 | 3.38 |
| G2a | skip5_d6 | D2_spongiosa_mm | J_pos_plus_z_r48 | 48 | 0.06869 | 1.8 | 0.48 | 0.19 | 0.10 |
| G2a | opp_unique_d8 | nl_tang_0.25 | none | 0 | 0.03708 | 1.0 | 1.20 | 0.49 | 0.05 |
| G2a | opp_unique_d8 | nl_axial_0.5 | none | 0 | 0.03077 | 1.0 | 1.44 | 0.58 | 0.06 |
| G2a | opp_unique_d8 | nl_tang_1.50_mm | none | 0 | 0.19734 | 1.0 | 0.23 | 0.09 | 0.01 |
| G2a | opp_unique_d8 | unif_0.5x_sweat | none | 0 | 0.22652 | 1.0 | 0.20 | 0.08 | 0.15 |
| G2a | opp_unique_d8 | D2_spongiosa_mm | none | 0 | 0.12373 | 1.0 | 0.36 | 0.15 | 0.03 |
| G2a | opp_unique_d8 | nl_tang_0.25 | J_z_prop_r16 | 16 | 0.02102 | 1.8 | 2.02 | 0.78 | 0.09 |
| G2a | opp_unique_d8 | nl_axial_0.5 | J_z_prop_r16 | 16 | 0.02203 | 1.4 | 1.93 | 0.75 | 0.08 |
| G2a | opp_unique_d8 | nl_tang_1.50_mm | J_z_prop_r16 | 16 | 0.12061 | 1.6 | 0.35 | 0.14 | 0.01 |
| G2a | opp_unique_d8 | unif_0.5x_sweat | J_z_prop_r16 | 16 | 0.06283 | 3.6 | 0.68 | 0.26 | 4.93 |
| G2a | opp_unique_d8 | D2_spongiosa_mm | J_z_prop_r16 | 16 | 0.10916 | 1.1 | 0.39 | 0.15 | 0.04 |
| G2a | opp_unique_d8 | nl_tang_0.25 | J_pos_all_r32 | 32 | 0.00082 | 45.1 | 46.92 | 18.83 | 22.24 |
| G2a | opp_unique_d8 | nl_axial_0.5 | J_pos_all_r32 | 32 | 0.00110 | 27.9 | 35.04 | 14.06 | 23.04 |
| G2a | opp_unique_d8 | nl_tang_1.50_mm | J_pos_all_r32 | 32 | 0.02077 | 9.5 | 1.86 | 0.75 | 0.58 |
| G2a | opp_unique_d8 | unif_0.5x_sweat | J_pos_all_r32 | 32 | 0.13925 | 1.6 | 0.28 | 0.11 | 0.45 |
| G2a | opp_unique_d8 | D2_spongiosa_mm | J_pos_all_r32 | 32 | 0.09210 | 1.3 | 0.42 | 0.17 | 0.07 |
| G2a | opp_unique_d8 | nl_tang_0.25 | J_pos_plus_zprop | 48 | 0.00052 | 70.7 | 68.26 | 25.61 | 28.19 |
| G2a | opp_unique_d8 | nl_axial_0.5 | J_pos_plus_zprop | 48 | 0.00065 | 47.2 | 54.94 | 20.61 | 20.17 |
| G2a | opp_unique_d8 | nl_tang_1.50_mm | J_pos_plus_zprop | 48 | 0.01580 | 12.5 | 2.27 | 0.85 | 0.64 |
| G2a | opp_unique_d8 | unif_0.5x_sweat | J_pos_plus_zprop | 48 | 0.03406 | 6.7 | 1.05 | 0.39 | 3.33 |
| G2a | opp_unique_d8 | D2_spongiosa_mm | J_pos_plus_zprop | 48 | 0.07495 | 1.7 | 0.48 | 0.18 | 0.10 |
| G2a | opp_unique_d8 | nl_tang_0.25 | J_pos_plus_z_r32 | 32 | 0.00352 | 10.5 | 11.05 | 4.39 | 23.00 |
| G2a | opp_unique_d8 | nl_axial_0.5 | J_pos_plus_z_r32 | 32 | 0.00316 | 9.7 | 12.30 | 4.88 | 23.27 |
| G2a | opp_unique_d8 | nl_tang_1.50_mm | J_pos_plus_z_r32 | 32 | 0.03258 | 6.1 | 1.19 | 0.47 | 0.58 |
| G2a | opp_unique_d8 | unif_0.5x_sweat | J_pos_plus_z_r32 | 32 | 0.12699 | 1.8 | 0.31 | 0.12 | 0.45 |
| G2a | opp_unique_d8 | D2_spongiosa_mm | J_pos_plus_z_r32 | 32 | 0.08697 | 1.4 | 0.45 | 0.18 | 0.07 |
| G2a | opp_unique_d8 | nl_tang_0.25 | J_pos_plus_z_r48 | 48 | 0.00065 | 57.4 | 56.86 | 22.31 | 28.19 |
| G2a | opp_unique_d8 | nl_axial_0.5 | J_pos_plus_z_r48 | 48 | 0.00117 | 26.4 | 31.51 | 12.37 | 20.17 |
| G2a | opp_unique_d8 | nl_tang_1.50_mm | J_pos_plus_z_r48 | 48 | 0.01413 | 14.0 | 2.60 | 1.02 | 0.64 |
| G2a | opp_unique_d8 | unif_0.5x_sweat | J_pos_plus_z_r48 | 48 | 0.07816 | 2.9 | 0.47 | 0.18 | 3.33 |
| G2a | opp_unique_d8 | D2_spongiosa_mm | J_pos_plus_z_r48 | 48 | 0.06958 | 1.8 | 0.53 | 0.21 | 0.10 |
| G2b | skip5_d6 | nl_tang_0.25 | none | 0 | 0.11372 | 1.0 | 0.47 | 0.20 | 0.07 |
| G2b | skip5_d6 | nl_axial_0.5 | none | 0 | 0.18512 | 1.0 | 0.29 | 0.12 | 0.06 |
| G2b | skip5_d6 | nl_tang_1.50_mm | none | 0 | 0.72298 | 1.0 | 0.07 | 0.03 | 0.01 |
| G2b | skip5_d6 | unif_0.5x_sweat | none | 0 | 0.25655 | 1.0 | 0.21 | 0.09 | 0.16 |
| G2b | skip5_d6 | D2_spongiosa_mm | none | 0 | 0.18682 | 1.0 | 0.28 | 0.12 | 0.03 |
| G2b | skip5_d6 | nl_tang_0.25 | J_z_prop_r16 | 16 | 0.08202 | 1.4 | 0.62 | 0.25 | 0.10 |
| G2b | skip5_d6 | nl_axial_0.5 | J_z_prop_r16 | 16 | 0.18102 | 1.0 | 0.28 | 0.11 | 0.07 |
| G2b | skip5_d6 | nl_tang_1.50_mm | J_z_prop_r16 | 16 | 0.52663 | 1.4 | 0.10 | 0.04 | 0.02 |
| G2b | skip5_d6 | unif_0.5x_sweat | J_z_prop_r16 | 16 | 0.07289 | 3.5 | 0.69 | 0.28 | 4.62 |
| G2b | skip5_d6 | D2_spongiosa_mm | J_z_prop_r16 | 16 | 0.16398 | 1.1 | 0.31 | 0.13 | 0.03 |
| G2b | skip5_d6 | nl_tang_0.25 | J_pos_all_r32 | 32 | 0.00157 | 72.5 | 31.76 | 11.72 | 22.46 |
| G2b | skip5_d6 | nl_axial_0.5 | J_pos_all_r32 | 32 | 0.00129 | 143.7 | 38.66 | 14.27 | 20.57 |
| G2b | skip5_d6 | nl_tang_1.50_mm | J_pos_all_r32 | 32 | 0.10939 | 6.6 | 0.46 | 0.17 | 0.59 |
| G2b | skip5_d6 | unif_0.5x_sweat | J_pos_all_r32 | 32 | 0.15948 | 1.6 | 0.31 | 0.12 | 0.60 |
| G2b | skip5_d6 | D2_spongiosa_mm | J_pos_all_r32 | 32 | 0.11795 | 1.6 | 0.42 | 0.16 | 0.06 |
| G2b | skip5_d6 | nl_tang_0.25 | J_pos_plus_zprop | 48 | 0.00124 | 92.0 | 38.18 | 14.41 | 39.16 |
| G2b | skip5_d6 | nl_axial_0.5 | J_pos_plus_zprop | 48 | 0.00075 | 246.1 | 62.76 | 23.69 | 25.54 |
| G2b | skip5_d6 | nl_tang_1.50_mm | J_pos_plus_zprop | 48 | 0.06083 | 11.9 | 0.78 | 0.29 | 1.04 |
| G2b | skip5_d6 | unif_0.5x_sweat | J_pos_plus_zprop | 48 | 0.04676 | 5.5 | 1.01 | 0.38 | 5.56 |
| G2b | skip5_d6 | D2_spongiosa_mm | J_pos_plus_zprop | 48 | 0.09749 | 1.9 | 0.48 | 0.18 | 0.12 |
| G2b | skip5_d6 | nl_tang_0.25 | J_pos_plus_z_r32 | 32 | 0.00403 | 28.2 | 12.48 | 4.76 | 22.13 |
| G2b | skip5_d6 | nl_axial_0.5 | J_pos_plus_z_r32 | 32 | 0.00334 | 55.4 | 15.06 | 5.75 | 20.50 |
| G2b | skip5_d6 | nl_tang_1.50_mm | J_pos_plus_z_r32 | 32 | 0.06798 | 10.6 | 0.74 | 0.28 | 0.59 |
| G2b | skip5_d6 | unif_0.5x_sweat | J_pos_plus_z_r32 | 32 | 0.13022 | 2.0 | 0.39 | 0.15 | 0.60 |
| G2b | skip5_d6 | D2_spongiosa_mm | J_pos_plus_z_r32 | 32 | 0.12403 | 1.5 | 0.41 | 0.15 | 0.06 |
| G2b | skip5_d6 | nl_tang_0.25 | J_pos_plus_z_r48 | 48 | 0.00106 | 107.7 | 45.44 | 16.47 | 39.16 |
| G2b | skip5_d6 | nl_axial_0.5 | J_pos_plus_z_r48 | 48 | 0.00115 | 160.9 | 41.70 | 15.12 | 25.54 |
| G2b | skip5_d6 | nl_tang_1.50_mm | J_pos_plus_z_r48 | 48 | 0.04289 | 16.9 | 1.12 | 0.41 | 1.04 |
| G2b | skip5_d6 | unif_0.5x_sweat | J_pos_plus_z_r48 | 48 | 0.08153 | 3.1 | 0.59 | 0.21 | 5.56 |
| G2b | skip5_d6 | D2_spongiosa_mm | J_pos_plus_z_r48 | 48 | 0.11177 | 1.7 | 0.43 | 0.16 | 0.12 |
| G2b | opp_unique_d8 | nl_tang_0.25 | none | 0 | 0.07690 | 1.0 | 0.78 | 0.33 | 0.08 |
| G2b | opp_unique_d8 | nl_axial_0.5 | none | 0 | 0.10593 | 1.0 | 0.56 | 0.24 | 0.06 |
| G2b | opp_unique_d8 | nl_tang_1.50_mm | none | 0 | 0.63496 | 1.0 | 0.09 | 0.04 | 0.01 |
| G2b | opp_unique_d8 | unif_0.5x_sweat | none | 0 | 0.26025 | 1.0 | 0.23 | 0.10 | 0.18 |
| G2b | opp_unique_d8 | D2_spongiosa_mm | none | 0 | 0.16344 | 1.0 | 0.37 | 0.16 | 0.03 |
| G2b | opp_unique_d8 | nl_tang_0.25 | J_z_prop_r16 | 16 | 0.05030 | 1.5 | 1.12 | 0.46 | 0.11 |
| G2b | opp_unique_d8 | nl_axial_0.5 | J_z_prop_r16 | 16 | 0.09618 | 1.1 | 0.59 | 0.24 | 0.07 |
| G2b | opp_unique_d8 | nl_tang_1.50_mm | J_z_prop_r16 | 16 | 0.42076 | 1.5 | 0.13 | 0.05 | 0.02 |
| G2b | opp_unique_d8 | unif_0.5x_sweat | J_z_prop_r16 | 16 | 0.07125 | 3.7 | 0.79 | 0.32 | 5.12 |
| G2b | opp_unique_d8 | D2_spongiosa_mm | J_z_prop_r16 | 16 | 0.13757 | 1.2 | 0.41 | 0.17 | 0.04 |
| G2b | opp_unique_d8 | nl_tang_0.25 | J_pos_all_r32 | 32 | 0.00154 | 49.8 | 35.94 | 12.61 | 22.54 |
| G2b | opp_unique_d8 | nl_axial_0.5 | J_pos_all_r32 | 32 | 0.00130 | 81.4 | 42.63 | 14.95 | 24.93 |
| G2b | opp_unique_d8 | nl_tang_1.50_mm | J_pos_all_r32 | 32 | 0.10789 | 5.9 | 0.51 | 0.18 | 0.59 |
| G2b | opp_unique_d8 | unif_0.5x_sweat | J_pos_all_r32 | 32 | 0.16310 | 1.6 | 0.34 | 0.12 | 0.59 |
| G2b | opp_unique_d8 | D2_spongiosa_mm | J_pos_all_r32 | 32 | 0.11619 | 1.4 | 0.48 | 0.17 | 0.06 |
| G2b | opp_unique_d8 | nl_tang_0.25 | J_pos_plus_zprop | 48 | 0.00123 | 62.6 | 42.73 | 15.32 | 42.08 |
| G2b | opp_unique_d8 | nl_axial_0.5 | J_pos_plus_zprop | 48 | 0.00074 | 143.3 | 70.94 | 25.43 | 33.73 |
| G2b | opp_unique_d8 | nl_tang_1.50_mm | J_pos_plus_zprop | 48 | 0.06041 | 10.5 | 0.87 | 0.31 | 0.98 |
| G2b | opp_unique_d8 | unif_0.5x_sweat | J_pos_plus_zprop | 48 | 0.04887 | 5.3 | 1.07 | 0.38 | 5.82 |
| G2b | opp_unique_d8 | D2_spongiosa_mm | J_pos_plus_zprop | 48 | 0.09738 | 1.7 | 0.54 | 0.19 | 0.11 |
| G2b | opp_unique_d8 | nl_tang_0.25 | J_pos_plus_z_r32 | 32 | 0.00540 | 14.2 | 10.41 | 3.83 | 22.26 |
| G2b | opp_unique_d8 | nl_axial_0.5 | J_pos_plus_z_r32 | 32 | 0.00361 | 29.3 | 15.57 | 5.72 | 24.92 |
| G2b | opp_unique_d8 | nl_tang_1.50_mm | J_pos_plus_z_r32 | 32 | 0.06530 | 9.7 | 0.86 | 0.32 | 0.59 |
| G2b | opp_unique_d8 | unif_0.5x_sweat | J_pos_plus_z_r32 | 32 | 0.13186 | 2.0 | 0.43 | 0.16 | 0.59 |
| G2b | opp_unique_d8 | D2_spongiosa_mm | J_pos_plus_z_r32 | 32 | 0.12586 | 1.3 | 0.45 | 0.16 | 0.06 |
| G2b | opp_unique_d8 | nl_tang_0.25 | J_pos_plus_z_r48 | 48 | 0.00104 | 73.8 | 50.25 | 17.50 | 42.08 |
| G2b | opp_unique_d8 | nl_axial_0.5 | J_pos_plus_z_r48 | 48 | 0.00111 | 95.6 | 47.26 | 16.46 | 33.73 |
| G2b | opp_unique_d8 | nl_tang_1.50_mm | J_pos_plus_z_r48 | 48 | 0.04209 | 15.1 | 1.24 | 0.43 | 0.98 |
| G2b | opp_unique_d8 | unif_0.5x_sweat | J_pos_plus_z_r48 | 48 | 0.08357 | 3.1 | 0.63 | 0.22 | 5.82 |
| G2b | opp_unique_d8 | D2_spongiosa_mm | J_pos_plus_z_r48 | 48 | 0.10953 | 1.5 | 0.48 | 0.17 | 0.11 |

![Exp C Projection](plots/expC_nuisance_projection_tradeoff.png)

---

## 4. Exp D — Final Head-to-Head `#4B` Architecture Summary (`30 mm center`)

| Geom | Proto | Comp | Target | Clean% | Proj% | Ret% | SNR₀p | K=16 | K=64 | SAR±.25° | SAR±.5mm | td±.25° | td±.5mm | DR |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | skip5_d6 | none | hem_clot_30ctr | 0.0301 | 0.0301 | 100.0 | 70.4 | 58.4 | 52.4 | 0.51 | 0.88 | 0.03 | 0.24 | 25.1 |
| G1 | skip5_d6 | none | gbm_disp_30ctr | 0.0114 | 0.0114 | 100.0 | 78.9 | 66.8 | 60.8 | 0.19 | 0.33 | 0.09 | 0.72 | 25.1 |
| G1 | skip5_d6 | J_pos_all_r32 | hem_clot_30ctr | 0.0301 | 0.0282 | 93.9 | 71.0 | 58.9 | 52.9 | 45.17 | 59.14 | 9.55 | 8.35 | 25.1 |
| G1 | skip5_d6 | J_pos_all_r32 | gbm_disp_30ctr | 0.0114 | 0.0100 | 88.0 | 80.0 | 68.0 | 61.9 | 16.00 | 20.95 | 26.91 | 23.53 | 25.1 |
| G1 | skip5_d6 | J_pos_plus_zprop | hem_clot_30ctr | 0.0301 | 0.0255 | 84.8 | 71.9 | 59.8 | 53.8 | 50.13 | 71.60 | 17.43 | 14.75 | 25.1 |
| G1 | skip5_d6 | J_pos_plus_zprop | gbm_disp_30ctr | 0.0114 | 0.0089 | 78.3 | 81.0 | 69.0 | 63.0 | 17.48 | 24.97 | 38.89 | 32.89 | 25.1 |
| G1 | opp_unique_d8 | none | hem_clot_30ctr | 0.0339 | 0.0339 | 100.0 | 69.4 | 57.4 | 51.3 | 0.57 | 0.99 | 0.03 | 0.26 | 19.6 |
| G1 | opp_unique_d8 | none | gbm_disp_30ctr | 0.0127 | 0.0127 | 100.0 | 77.9 | 65.9 | 59.9 | 0.21 | 0.37 | 0.10 | 0.80 | 19.6 |
| G1 | opp_unique_d8 | J_pos_all_r32 | hem_clot_30ctr | 0.0339 | 0.0317 | 93.5 | 70.0 | 57.9 | 51.9 | 50.34 | 66.27 | 10.74 | 9.25 | 19.6 |
| G1 | opp_unique_d8 | J_pos_all_r32 | gbm_disp_30ctr | 0.0127 | 0.0110 | 86.8 | 79.2 | 67.1 | 61.1 | 17.50 | 23.04 | 29.99 | 25.82 | 19.6 |
| G1 | opp_unique_d8 | J_pos_plus_zprop | hem_clot_30ctr | 0.0339 | 0.0280 | 82.6 | 71.1 | 59.0 | 53.0 | 54.82 | 79.61 | 15.24 | 14.84 | 19.6 |
| G1 | opp_unique_d8 | J_pos_plus_zprop | gbm_disp_30ctr | 0.0127 | 0.0094 | 73.8 | 80.6 | 68.5 | 62.5 | 18.32 | 26.60 | 21.13 | 20.57 | 19.6 |
| G2a | adj_d1 | none | hem_clot_30ctr | 0.0375 | 0.0375 | 100.0 | 68.5 | 56.5 | 50.5 | 0.52 | 0.24 | 0.03 | 0.02 | 65.6 |
| G2a | adj_d1 | none | gbm_disp_30ctr | 0.0245 | 0.0245 | 100.0 | 72.2 | 60.2 | 54.2 | 0.34 | 0.16 | 0.10 | 0.08 | 65.6 |
| G2a | skip5_d6 | none | hem_clot_30ctr | 0.0393 | 0.0393 | 100.0 | 68.1 | 56.1 | 50.0 | 1.08 | 1.29 | 0.05 | 0.06 | 21.9 |
| G2a | skip5_d6 | none | gbm_disp_30ctr | 0.0160 | 0.0160 | 100.0 | 75.9 | 63.9 | 57.9 | 0.44 | 0.52 | 0.14 | 0.17 | 21.9 |
| G2a | opp_unique_d8 | none | hem_clot_30ctr | 0.0444 | 0.0444 | 100.0 | 67.0 | 55.0 | 49.0 | 1.20 | 1.44 | 0.05 | 0.06 | 17.1 |
| G2a | opp_unique_d8 | none | gbm_disp_30ctr | 0.0180 | 0.0180 | 100.0 | 74.9 | 62.9 | 56.8 | 0.49 | 0.58 | 0.16 | 0.19 | 17.1 |
| G2a | opp_unique_d8 | J_pos_plus_zprop | hem_clot_30ctr | 0.0444 | 0.0358 | 80.6 | 68.9 | 56.9 | 50.9 | 68.26 | 54.94 | 28.19 | 20.17 | 17.1 |
| G2a | opp_unique_d8 | J_pos_plus_zprop | gbm_disp_30ctr | 0.0180 | 0.0134 | 74.7 | 77.4 | 65.4 | 59.4 | 25.61 | 20.61 | 37.54 | 26.85 | 17.1 |
| G2b | adj_d1 | none | hem_clot_30ctr | 0.0929 | 0.0929 | 100.0 | 60.6 | 48.6 | 42.6 | 0.13 | 0.09 | 0.10 | 0.05 | 47.1 |
| G2b | adj_d1 | none | gbm_disp_30ctr | 0.1227 | 0.1227 | 100.0 | 58.2 | 46.2 | 40.2 | 0.18 | 0.12 | 0.34 | 0.17 | 47.1 |
| G2b | adj_d1 | J_pos_plus_zprop | hem_clot_30ctr | 0.0929 | 0.0615 | 66.2 | 64.2 | 52.2 | 46.2 | 41.23 | 61.08 | 28.78 | 13.10 | 47.1 |
| G2b | adj_d1 | J_pos_plus_zprop | gbm_disp_30ctr | 0.1227 | 0.0204 | 16.6 | 73.8 | 61.8 | 55.8 | 13.66 | 20.24 | 61.30 | 27.89 | 47.1 |
| G2b | skip5_d6 | none | hem_clot_30ctr | 0.0531 | 0.0531 | 100.0 | 65.5 | 53.5 | 47.4 | 0.47 | 0.29 | 0.07 | 0.06 | 38.2 |
| G2b | skip5_d6 | none | gbm_disp_30ctr | 0.0226 | 0.0226 | 100.0 | 72.9 | 60.9 | 54.8 | 0.20 | 0.12 | 0.21 | 0.17 | 38.2 |
| G2b | skip5_d6 | J_pos_plus_zprop | hem_clot_30ctr | 0.0531 | 0.0472 | 89.0 | 66.5 | 54.5 | 48.5 | 38.18 | 62.76 | 39.16 | 25.54 | 38.2 |
| G2b | skip5_d6 | J_pos_plus_zprop | gbm_disp_30ctr | 0.0226 | 0.0178 | 78.7 | 75.0 | 62.9 | 56.9 | 14.41 | 23.69 | 106.13 | 69.22 | 38.2 |
| G2b | opp_unique_d8 | none | hem_clot_30ctr | 0.0598 | 0.0598 | 100.0 | 64.5 | 52.4 | 46.4 | 0.78 | 0.56 | 0.08 | 0.06 | 31.9 |
| G2b | opp_unique_d8 | none | gbm_disp_30ctr | 0.0255 | 0.0255 | 100.0 | 71.9 | 59.8 | 53.8 | 0.33 | 0.24 | 0.24 | 0.19 | 31.9 |
| G2b | opp_unique_d8 | J_pos_plus_zprop | hem_clot_30ctr | 0.0598 | 0.0525 | 87.7 | 65.6 | 53.6 | 47.5 | 42.73 | 70.94 | 42.08 | 33.73 | 31.9 |
| G2b | opp_unique_d8 | J_pos_plus_zprop | gbm_disp_30ctr | 0.0255 | 0.0188 | 73.8 | 74.5 | 62.5 | 56.5 | 15.32 | 25.43 | 106.78 | 85.60 | 31.9 |

![Exp D Matrix](plots/expD_final_architecture_matrix.png)

---

## 5. Backing Files & Reproducibility

- Scripts: `scripts/comp3d_common.py`, `scripts/step1_expA_pareto.py`, `scripts/step2_expB_zl.py`, `scripts/step3_expC_projection.py`, `scripts/step4_plots_report.py`
- Results: `results/expA_signal_decomp.csv`, `results/expA_adjoint_vs_nl.csv`, `results/expA_protocol_pareto.csv`, `results/expB_zl_observability.json`, `results/expB_zl_compensation.csv`, `results/expC_nuisance_projection.csv`, `results/expC_lesion_retention.csv`, `results/expC_real_vs_complex_proj_check.json`, `results/expD_summary_matrix.csv`, `results/stage3b_comp3d_metrics.json`
- Plots (`0.635 MiB` total, `<= 4` PNGs, `dpi=150`): `plots/expA_pareto_snr_vs_sar.png`, `plots/expB_zl_compensation_curves.png`, `plots/expC_nuisance_projection_tradeoff.png`, `plots/expD_final_architecture_matrix.png`
- `SEED = 42`; zero edits to `src/`, `configs/`, `notebooks/`, `README.md`, `AGENTS.md`, `eit_audit/progress.md`, or prior `eit_audit/stage*/` archives.
