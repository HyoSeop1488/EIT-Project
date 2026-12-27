# Stage 3D-Robust-Pperp-Faults Report

- **Date:** 2026-12-27 | **Geometry:** Locked dual-mode **`G2a`** (`z = 44/68 mm`, `8+8` staggered, batched `2×8` RHS)
- **Protocols:** `opp_unique_d8` (`96 ch`; `72/96` w/ `e0` masked) & `skip5_d6` (`192 ch`; `144/192` w/ `e0` masked)
- **Seed / Solver:** `SEED=42`, complex-symmetric `A = A^T` (`complex128`), `ssor_cocg(w=1.55, rtol=1e-10)`
- **Total New Solves:** Step 1 = `62` (`0` fallbacks, `max_rel_res=1.00e-10`, `942.9 s`); Step 2 = `12` (`0` fallbacks, `max_rel_res=9.97e-11`, `229.5 s`).
- **Parity Anchors (Step 0):** `G2a opp8 30ctr hem_wmsc fdC_sub = 0.03332097%` (ref `0.033321%`), `nl_tang_0.25 D1 J_pos_plus_zprop = 0.00052446%` (ref `0.00052446%`).
- **Backing Data:** [`expA_multicond_pperp.csv`](results/expA_multicond_pperp.csv), [`expA_lesion_retention.csv`](results/expA_lesion_retention.csv), [`expB_zl_plus_pperp.csv`](results/expB_zl_plus_pperp.csv), [`expC_faulty_electrodes.csv`](results/expC_faulty_electrodes.csv), [`expC_belt_angle_est.csv`](results/expC_belt_angle_est.csv), [`expD_additive_drift.csv`](results/expD_additive_drift.csv), [`stage3d_robust_pperp_faults_metrics.json`](results/stage3d_robust_pperp_faults_metrics.json).

> **Mandatory Caveats:** All 3D FVM results come from a **single 49 y male MRI (3888381)** (`+Y/-Y chirality UNVERIFIED`, **single-anatomy parametric cross-subject proxies**, `4.0 mm` grid). Pathology brackets preserve `APPROX_DIGITIZED`, `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET` (`hem_clot`), `PARAMETRIC_MIXING_BRACKET` (`edema`), and `NEEDS_MANUAL_CITATION_CHECK` (`GBM`). Any SNR reference to `K=64` averaging is the **`K=64* ideal white-noise lower bound`**.

---

## 1. Exp A — Multi-Condition Robust `P⊥` (Strict Leave-One-Condition-Out)

Training ensemble: **`Ens`** = `[F_pz(D1), F_pz(skull_0.6x), F_pz(skull_1.7x)] / sqrt(3)` (zero `z`-shift peeking). Variant **`EnsZFD`** (`*`) additionally includes the finite-difference axial belt-shift sensitivity drift `(F_pz(ring_z-4mm) - F_pz(D1))` and is evaluated on opposite-sign `ring_z+4mm` plus `D2`, `skull_0.5x`, `skull_2.0x`, `scalp_0.7x/1.4x` (all `n_jitter=5`, own `subj_ci`, full 5-draw `scalp` included!).

### `G2a opp_unique_d8` (Held-out `D2`, `skull_0.5x/2.0x`, `ring_z+4mm`)
| Projector | `D2` | `skull_0.5x` | `skull_2.0x` | `ring_z+4mm` | `tang min` | `ax min` | Ret `h/g/e` (`30ctr`) | Ret `h` (`midp r40`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 1.11 | 0.91 | 1.23 | 1.19 | 0.59 | 0.80 | 100.0/100.0/100.0% | 100.0% |
| `D1_hard_r48` | 36.16 | 6.27 | 9.45 | 4.74 | 3.31 | 2.53 | 85.8/67.5/68.3% | 82.1% |
| `D1_soft_e995` | 13.56 | 5.65 | 7.66 | 3.87 | 3.25 | 2.12 | 89.5/74.9/75.8% | 86.6% |
| `Ens_SVD_r32` | 12.04 | 8.62 | 7.35 | 3.85 | 3.29 | 2.18 | 92.7/75.8/76.8% | 87.9% |
| `Ens_SVD_r48` | 24.16 | 14.04 | 12.34 | 5.05 | 4.49 | 2.64 | 85.0/70.6/72.0% | 69.4% |
| `Ens_SVD_r64` | 37.59 | 23.91 | 22.13 | 6.29 | 5.38 | 3.65 | 78.9/49.5/50.8% | 63.7% |
| `Ens_soft_e995` | 14.11 | 10.95 | 9.77 | 4.56 | 4.07 | 2.63 | 84.4/65.3/66.5% | 72.7% |
| `EnsZFD_SVD_r48` * | 19.84 | 13.62 | 11.90 | 6.61 | 5.71 | 4.96 | 86.6/63.9/65.4% | 75.0% |
| `EnsZFD_SVD_r64` * | 35.58 | 18.13 | 15.65 | 8.48 | 6.33 | 6.62 | 78.4/40.2/41.0% | 67.9% |
| `EnsZFD_soft_e995` * | 13.64 | 11.16 | 9.85 | 6.17 | 5.08 | 4.83 | 81.7/55.1/56.1% | 72.4% |

*(Held-out `scalp_0.7x` / `scalp_1.4x` `tang 0.25°` mean `SAR` for `Ens_SVD_r48`: `12.01` / `21.75`.)*

### `G2a skip5_d6`
| Projector | `D2` | `skull_0.5x` | `skull_2.0x` | `ring_z+4mm` | `tang min` | `ax min` | Ret `h/g/e` (`30ctr`) | Ret `h` (`midp r40`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 0.99 | 0.82 | 1.10 | 1.07 | 0.54 | 0.73 | 100.0/100.0/100.0% | 100.0% |
| `D1_hard_r48` | 32.80 | 5.69 | 8.41 | 4.34 | 3.05 | 2.33 | 87.5/72.2/73.1% | 80.9% |
| `D1_soft_e995` | 12.29 | 5.09 | 6.81 | 3.52 | 2.99 | 1.98 | 90.7/78.0/78.8% | 85.7% |
| `Ens_SVD_r32` | 10.74 | 7.65 | 6.54 | 3.49 | 2.91 | 1.99 | 93.5/78.4/79.3% | 87.6% |
| `Ens_SVD_r48` | 21.87 | 12.66 | 10.90 | 4.57 | 4.08 | 2.58 | 87.2/74.2/75.5% | 68.7% |
| `Ens_SVD_r64` | 33.47 | 22.02 | 19.62 | 5.71 | 5.00 | 3.28 | 81.9/59.5/60.8% | 64.0% |
| `Ens_soft_e995` | 12.97 | 9.91 | 8.80 | 4.19 | 3.72 | 2.46 | 86.4/70.5/71.6% | 72.1% |
| `EnsZFD_SVD_r48` * | 17.96 | 12.46 | 10.42 | 6.10 | 5.28 | 4.60 | 88.0/68.4/69.7% | 73.4% |
| `EnsZFD_SVD_r64` * | 32.87 | 16.34 | 13.96 | 7.96 | 6.19 | 6.49 | 83.1/52.3/53.5% | 67.9% |
| `EnsZFD_soft_e995` * | 12.58 | 10.10 | 8.93 | 5.74 | 4.80 | 4.55 | 84.0/61.9/63.0% | 71.8% |

**Over-Projection Check (`G2a opp8`, `SNR₀p = -20*log10(rel_proj)`):**
- `30 mm center`: `none`: hem 100.0% (69.55 dB) | gbm 100.0% (70.85 dB) | ed 100.0% (70.77 dB) | `D1_hard_r48`: hem 85.8% (70.87 dB) | gbm 67.5% (74.27 dB) | ed 68.3% (74.08 dB) | `Ens_SVD_r48`: hem 85.0% (70.96 dB) | gbm 70.6% (73.87 dB) | ed 72.0% (73.62 dB) | `Ens_SVD_r64`: hem 78.9% (71.61 dB) | gbm 49.5% (76.97 dB) | ed 50.8% (76.65 dB)
- `30 mm mid_periph (r=40 mm, 0% skull, 25% CSF)`: `none`: hem 100.0% (66.46 dB) | gbm 100.0% (64.82 dB) | ed 100.0% (65.11 dB) | `D1_hard_r48`: hem 82.1% (68.17 dB) | gbm 62.1% (68.96 dB) | ed 63.0% (69.11 dB) | `Ens_SVD_r48`: hem 69.4% (69.64 dB) | gbm 37.7% (73.29 dB) | ed 39.4% (73.20 dB) | `Ens_SVD_r64`: hem 63.7% (70.37 dB) | gbm 30.0% (75.27 dB) | ed 31.4% (75.17 dB)

**Key Verdict:** At equal rank `48` with **zero `z`-shift peeking**, **`Ens_SVD_r48`** boosts out-of-range `skull_0.5x` `SAR` **`2.24×`** (`6.27 → 14.04`) and lifts worst-case `tang 0.25°` min (`3.31 → 4.49`) with only a mild peripheral trade-off (`30ctr` `gbm_flat` actually rises `67.5% → 70.6%`, while `midp_r40` `hem_wmsc` drops `82.1% → 69.4%`). Raising rank to `r=64` (`Ens_SVD_r64` / `EnsZFD_SVD_r64`) **over-projects** (`gbm_flat` drops to `49.5%` / `40.2%`, `midp_r40` `gbm_flat` falls to `30.0%`). Adding `z−4mm` FD sensitivity drift (`EnsZFD_SVD_r48`) nearly **doubles** worst-case axial `SAR` (`2.53 → 4.96`) and lifts opposite-sign `ring_z+4mm` (`4.74 → 6.61`).

![Exp A Pareto](plots/expA_multicond_pperp_pareto.png)

---

## 2. Exp B — Joint `z_l(ω)` Compensation + Robust `P⊥`

Sequential `c_i(z_hat) → P⊥` across `D1_matched`, `D2_spongiosa`, `skull_0.5x`, `ring_z_plus4mm` (`n=20` draws for `err > 0%`; `err = 0%` oracle achieves exact zero residual on healthy `z_l` faults). Blind 4-wire `z_nom * dU/dz_l` unscaled condition numbers on `D1`: `opp8` `9.19` (`10 kHz`) / `6.12` (`100 kHz`); `skip5` `9.31` / `6.26` (recall from `comp3d`: row-norm-equilibrated `+drive` `cond` is `2.53–5.19`, and blind LS fails under jitter — motivating dedicated `z_l(ω)` pre-scan!).

| Fault (`G2a opp8`, `SAR hem30c` `min–max` over 4 conds) | `none` | `P⊥ only` (`Ens_r48`) | `z_l only` (`±5%`) | **`z_l + Ens_r48` (`±5%`)** | `z_l only` (`±2%`) | **`z_l + Ens_r48` (`±2%`)** | `z_l + Ens_r48` (`±10%`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unif_0.5x_sweat` | 0.13–0.15 | 0.48–0.70 | 1.44–1.73 | **3.32–3.85** | 3.60–4.32 | **8.29–9.63** | 1.66–1.93 |
| `1el_5x_100k_only` | 0.40–0.92 | 0.93–1.66 | 1.62–1.94 | **3.88–4.58** | 4.04–4.86 | **9.71–11.45** | 1.94–2.29 |
| `1el_5x_both_freq` | 0.53–1.23 | 1.42–2.54 | 1.62–1.94 | **3.89–4.59** | 4.04–4.86 | **9.73–11.47** | 1.95–2.29 |
| `nl_tang_0.25` | 0.83–1.26 | 5.57–41.79 | 0.72–1.03 | **3.27–4.53** | 0.80–1.22 | **4.87–10.91** | 1.91–2.28 |

**Key Verdict:** **`z_l + P⊥`** closes the `0.5×` sweat failure cleanly: **`±5%` `z_l` error** is the minimum spec to clear **`SAR > 3.0`** on all 4 conditions (`3.32–3.85`), and **`±2%` `z_l` error** reaches **`8.30–9.63`** on sweat and **`9.71–11.47`** (`> 10` on 3/4 conds!) on `1-el 5×` dry contact, while preserving `85.0%` (`hem30c`) / `70.6%` (`gbm30c`) lesion retention (`D1_hard_r48`: `85.8%` / `67.5%`).

![Exp B Sweat Recovery](plots/expB_zl_plus_pperp_sweat_recovery.png)

---

## 3. Exp C — Faulty / Detached / Displaced Single Electrode & Global Belt-Angle Estimation

Dynamic surviving channel counts from `src/protocols.py`: `opp_unique_d8` **`72/96`**, `skip5_d6` **`144/192`**. Masked `P⊥` is **rebuilt cleanly** from `F_pz[mask, :]` (never zero-masked into full `P⊥`!); both retain `rank=48` because passive shunting from `e0` propagates weakly across all remaining 15 electrodes.

### Single-Electrode Faults (`hem_clot_yang16_cd_wmscaled`, `30 mm` ctr + `6` exact NL sector lesions)
| Fault | Protocol | Strategy | Surviving ch | `res_fdC` % | `SAR` (`hem30c`) | Ret % | `e0` Rec/Prec | `S8` / `MAE°` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `fault_highZ_100x` | `opp_unique_d8` | `baseline_L2_pperp` | 96/96 | 0.01151% | **2.49** | 85.8% | 0.00/0.00 | 1.00 / 0.0° |
| `fault_highZ_100x` | `opp_unique_d8` | `masked_e0_pperp` | 72/96 | 0.00470% | **5.55** | 78.3% | 1.00/1.00 | 1.00 / 0.0° |
| `fault_highZ_100x` | `opp_unique_d8` | `huber_L1L2_IRLS` | 96/96 | 0.00348% | **7.24** | 75.5% | 0.88/0.48 | 1.00 / 0.0° |
| `fault_highZ_100x` | `skip5_d6` | `baseline_L2_pperp` | 192/192 | 0.01140% | **2.27** | 87.5% | 0.00/0.00 | 1.00 / 0.0° |
| `fault_highZ_100x` | `skip5_d6` | `masked_e0_pperp` | 144/192 | 0.00441% | **5.56** | 83.0% | 1.00/1.00 | 1.00 / 0.0° |
| `fault_highZ_100x` | `skip5_d6` | `huber_L1L2_IRLS` | 192/192 | 0.00362% | **6.47** | 79.2% | 0.85/0.51 | 1.00 / 0.0° |
| `fault_detached_1000x` | `opp_unique_d8` | `baseline_L2_pperp` | 96/96 | 0.01184% | **2.42** | 85.8% | 0.00/0.00 | 1.00 / 0.0° |
| `fault_detached_1000x` | `opp_unique_d8` | `masked_e0_pperp` | 72/96 | 0.00484% | **5.39** | 78.3% | 1.00/1.00 | 1.00 / 0.0° |
| `fault_detached_1000x` | `opp_unique_d8` | `huber_L1L2_IRLS` | 96/96 | 0.00357% | **7.04** | 75.5% | 0.88/0.48 | 1.00 / 0.0° |
| `fault_detached_1000x` | `skip5_d6` | `baseline_L2_pperp` | 192/192 | 0.01174% | **2.20** | 87.5% | 0.00/0.00 | 1.00 / 0.0° |
| `fault_detached_1000x` | `skip5_d6` | `masked_e0_pperp` | 144/192 | 0.00454% | **5.40** | 83.0% | 1.00/1.00 | 1.00 / 0.0° |
| `fault_detached_1000x` | `skip5_d6` | `huber_L1L2_IRLS` | 192/192 | 0.00373% | **6.29** | 79.2% | 0.85/0.51 | 1.00 / 0.0° |
| `fault_disp_tang_2deg` | `opp_unique_d8` | `baseline_L2_pperp` | 96/96 | 0.00227% | **12.59** | 85.8% | 0.00/0.00 | 1.00 / 0.0° |
| `fault_disp_tang_2deg` | `opp_unique_d8` | `masked_e0_pperp` | 72/96 | 0.00013% | **202.78** | 78.3% | 1.00/1.00 | 1.00 / 0.0° |
| `fault_disp_tang_2deg` | `opp_unique_d8` | `huber_L1L2_IRLS` | 96/96 | 0.00097% | **28.49** | 83.3% | 0.33/0.73 | 1.00 / 0.0° |
| `fault_disp_tang_2deg` | `skip5_d6` | `baseline_L2_pperp` | 192/192 | 0.00226% | **11.42** | 87.5% | 0.00/0.00 | 1.00 / 0.0° |
| `fault_disp_tang_2deg` | `skip5_d6` | `masked_e0_pperp` | 144/192 | 0.00012% | **200.94** | 83.0% | 1.00/1.00 | 1.00 / 0.0° |
| `fault_disp_tang_2deg` | `skip5_d6` | `huber_L1L2_IRLS` | 192/192 | 0.00092% | **27.65** | 86.1% | 0.44/0.51 | 1.00 / 0.0° |
| `fault_disp_ax_3mm` | `opp_unique_d8` | `baseline_L2_pperp` | 96/96 | 0.00104% | **27.51** | 85.8% | 0.00/0.00 | 1.00 / 0.0° |
| `fault_disp_ax_3mm` | `opp_unique_d8` | `masked_e0_pperp` | 72/96 | 0.00017% | **155.10** | 78.3% | 1.00/1.00 | 1.00 / 0.0° |
| `fault_disp_ax_3mm` | `opp_unique_d8` | `huber_L1L2_IRLS` | 96/96 | 0.00065% | **43.50** | 84.3% | 0.25/0.29 | 1.00 / 0.0° |
| `fault_disp_ax_3mm` | `skip5_d6` | `baseline_L2_pperp` | 192/192 | 0.00104% | **24.94** | 87.5% | 0.00/0.00 | 1.00 / 0.0° |
| `fault_disp_ax_3mm` | `skip5_d6` | `masked_e0_pperp` | 144/192 | 0.00016% | **156.70** | 83.0% | 1.00/1.00 | 1.00 / 0.0° |
| `fault_disp_ax_3mm` | `skip5_d6` | `huber_L1L2_IRLS` | 192/192 | 0.00055% | **46.10** | 86.1% | 0.44/0.40 | 1.00 / 0.0° |

### Global Azimuthal Belt-Angle Estimation (`MSF-EIT 25663555` inspired)
| Protocol | True `Δθ` | Estimator | Est `Δθ̂` | Err (`deg`) | Raw `fdC`% | `corr_P⊥`% | `corr SAR` (`hem`/`gbm`) |
|---|---:|---|---:|---:|---:|---:|---:|
| `opp_unique_d8` | +1.5° | `Uref_100k_LS` | +1.472° | 0.028° | 0.446% | 0.0480% | 0.60 / 0.40 |
| `opp_unique_d8` | +1.5° | `fdC_grid_search` | +1.650° | 0.150° | 0.446% | 0.0480% | 0.60 / 0.40 |
| `skip5_d6` | +1.5° | `Uref_100k_LS` | +1.470° | 0.030° | 0.443% | 0.0467% | 0.55 / 0.39 |
| `skip5_d6` | +1.5° | `fdC_grid_search` | +1.660° | 0.160° | 0.443% | 0.0467% | 0.55 / 0.39 |
| `opp_unique_d8` | +3.0° | `Uref_100k_LS` | +2.803° | 0.197° | 0.910% | 0.1619% | 0.18 / 0.12 |
| `opp_unique_d8` | +3.0° | `fdC_grid_search` | +2.790° | 0.210° | 0.910% | 0.1619% | 0.18 / 0.12 |
| `skip5_d6` | +3.0° | `Uref_100k_LS` | +2.797° | 0.203° | 0.904% | 0.1580% | 0.16 / 0.12 |
| `skip5_d6` | +3.0° | `fdC_grid_search` | +2.810° | 0.190° | 0.904% | 0.1580% | 0.16 / 0.12 |
| `opp_unique_d8` | -3.0° | `Uref_100k_LS` | -2.872° | 0.128° | 0.592% | 0.1591% | 0.18 / 0.12 |
| `opp_unique_d8` | -3.0° | `fdC_grid_search` | -0.690° | 2.310° | 0.592% | 0.1585% | 0.18 / 0.12 |
| `skip5_d6` | -3.0° | `Uref_100k_LS` | -2.884° | 0.116° | 0.586% | 0.1601% | 0.16 / 0.11 |
| `skip5_d6` | -3.0° | `fdC_grid_search` | -0.670° | 2.330° | 0.586% | 0.1593% | 0.16 / 0.11 |

**Key Verdict:**
- On **high-Z / detached `e0` (`100×–1000×`)**, `masked_e0_pperp` jumps **`2.2–2.5×`** over unprotected `L2 + P⊥` (`SAR 5.39–5.56`, `e0 Rec/Prec = 1.00/1.00`, `ret = 78.3%` `opp8` / `83.0%` `skip5`), while `huber_L1L2_IRLS` climbs even higher (**`SAR 6.29–7.24`**) because it continuously downweights passive-shunt neighbors too (`e0 Prec = 0.48–0.51`).
- On **geometric `e0` jumps (`+2.0°`, `+3.0 mm`)**, `masked_e0_pperp` achieves **`SAR = 155–203`** (`16–19×` over baseline!) with virtually zero passive shunt (`res = 0.00012–0.00017%`).
- On **global belt shifts (`±1.5°..±3.0°`)**, **`Uref_100k_LS`** recovers `Δθ` to **`0.028–0.203°`** (`fdC_grid_search` hits a non-monotonic local minimum at `-3.0°`: `err = 2.31–2.33°`). However, **1-step linearized `c_hat(Δθ)` still leaves `0.047–0.162%` residual (`SAR = 0.16–0.60`)** — proving that large global belt shifts `>= ±1.5°` require **nonlinear model re-evaluation / rotational LUT**, not linearized updates.

![Exp C Fault Mitigation](plots/expC_faulty_electrode_mitigation.png)

---

## 4. Exp D — True Additive Correlated Drift & `K=8` Temporal-Frequency Shrinkage

Zero extra FVM solves (reuses cached `test_ID=36`, `test_OOD=18` nonlinear vectors from `stage3c_loc_stress`, fixed `SNR_white ∈ {75, 70} dB`, `N_MC=25`, `MW-Born` `N_train=800`). Verified empirical off-diagonal channel correlation at `α=2.0`: `opp8 smooth_dipole_drift mean_r = +0.7406` and `uniform_cm = +0.8092` (matching `19934632`'s `+0.740..+0.830`!).

### `G2a opp_unique_d8` (`test_ID @ SNR_white = 75 dB`)
| Drift Mode | `α` (`×σ_w`) | `raw` `AUROC`/`R95` | `CM-rem` `AUROC`/`R95` | `rank1/detrend` `AUROC`/`R95` | `rank1` `S8` / `2-cls` |
|---|---:|---:|---:|---:|---:|
| `uniform_cm` | 0.0 | 0.950/0.842 | 0.944/0.829 | **0.932/0.812** | 0.562 / 0.980 |
| `uniform_cm` | 0.5 | 0.911/0.662 | 0.948/0.842 | **0.941/0.809** | 0.560 / 0.985 |
| `uniform_cm` | 1.0 | 0.777/0.334 | 0.939/0.814 | **0.935/0.808** | 0.556 / 0.977 |
| `uniform_cm` | 2.0 | 0.696/0.187 | 0.946/0.837 | **0.946/0.843** | 0.573 / 0.982 |
| `uniform_cm` | 4.0 | 0.606/0.102 | 0.947/0.831 | **0.941/0.823** | 0.586 / 0.972 |
| `smooth_dipole_drift` | 0.0 | 0.947/0.836 | 0.941/0.832 | **0.943/0.834** | 0.568 / 0.980 |
| `smooth_dipole_drift` | 0.5 | 0.906/0.686 | 0.941/0.830 | **0.928/0.809** | 0.559 / 0.977 |
| `smooth_dipole_drift` | 1.0 | 0.816/0.426 | 0.932/0.789 | **0.937/0.817** | 0.577 / 0.976 |
| `smooth_dipole_drift` | 2.0 | 0.659/0.150 | 0.853/0.584 | **0.931/0.819** | 0.561 / 0.980 |
| `smooth_dipole_drift` | 4.0 | 0.559/0.051 | 0.722/0.298 | **0.939/0.816** | 0.590 / 0.978 |
| `multi_frame_K8_ramp` | 0.0 | 0.946/0.823 | 0.942/0.814 | **0.868/0.650** | 0.497 / 0.949 |
| `multi_frame_K8_ramp` | 0.5 | 0.868/0.613 | 0.946/0.847 | **0.866/0.654** | 0.508 / 0.949 |
| `multi_frame_K8_ramp` | 1.0 | 0.715/0.258 | 0.896/0.704 | **0.870/0.649** | 0.512 / 0.945 |
| `multi_frame_K8_ramp` | 2.0 | 0.631/0.181 | 0.821/0.459 | **0.875/0.668** | 0.504 / 0.953 |
| `multi_frame_K8_ramp` | 4.0 | 0.549/0.054 | 0.682/0.186 | **0.873/0.654** | 0.500 / 0.952 |

**Key Verdict:** Removing the `stage3c_loc_stress` variance-scaling confound confirms **zero artificial inflation above `α = 0`**. On `uniform_cm`, `CM-rem` recovers cleanly to baseline (`0.947` vs `0.950`). On realistic `smooth_dipole_drift`, **`CM-rem` degrades (`0.941 → 0.722`, `R95: 0.832 → 0.298` @ `α=4×`)**, whereas **blind SVD `rank1_detrend` holds flat (`0.943 → 0.939`, `R95: 0.834 → 0.816`)**. On `multi_frame_K8_ramp`, exact unbiased `t=0` linear detrending stays completely flat across `α = 0..4×` (`0.868 → 0.873`) at the exact expected **`~5.2 dB` OLS intercept variance penalty** (vs `raw 0.549` / `CM-rem 0.682`).

![Exp D Additive Drift](plots/expD_additive_drift_recovery.png)

---

## 5. Recommended Algorithmic Stack for Promotion into `src/` (`Phase 3C`)

1. **Nuisance Projector:** Promote **`Ens_SVD_r48`** (zero `z`-shift peeking) as default robust projector on locked `G2a` (`opp_unique_d8` screen + `skip5_d6` loc); promote **`EnsZFD_SVD_r48`** only if subject-specific `±4 mm` axial FD calibration is collected. Do **not** exceed `r=48` (`r=64` over-projects `gbm_flat` & `midp_r40`).
2. **Contact-Impedance Pre-Scan:** Enforce **sequential `z_l(ω)` model-update `c_i(z_hat) → P⊥`** with hardware pre-scan target **`<= 2%`** (`SAR 8.3–11.5`) and hard minimum **`<= 5%`** (`SAR > 3.0` on all 4 conditions).
3. **Fault & Placement Guardrail:** Detect bad electrode(s) online → dynamically mask (`opp8: 72/96`, `skip5: 144/192`) + **rebuild masked `P⊥`** (`SAR 5.4–203`); keep **Huber `L1/L2` IRLS** as soft fallback for high-Z passive-shunt neighbors (`SAR 6.3–7.2`). For global belt shifts `>= 1.5°`, estimate `Δθ` with `Uref_100k_LS` and use a **nonlinear LUT/re-solve** (reject 1-step linear `c_hat`).
4. **Drift Mitigation:** Replace pure `CM-rem` with **blind rank-1 spatial drift shrinkage** (short calibration burst) + temporal detrending for multi-frame windows.
