# Phase 3C — `3888381` Parity Gate, Larger `MW-Born` Benchmark, Classical vs `TinyGN` vs `MLP` vs `CircCNN_tiny` & `int8_sim` Audit

## 1. Scope & Mandatory Honesty Labels
- **Head model:** `single 49 y male MRI (3888381)`, `odc-by`, `4.0 mm` FVM (`60,222` active voxels, `MD5=247d5f512295fb4fd8fe66031ba059fc`), `+Y/-Y chirality UNVERIFIED`.
- **Dielectric brackets:** `APPROX_DIGITIZED` (Yang 2016 rabbit *ex vivo* clot), `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET`, `PARAMETRIC_MIXING_BRACKET` (`edema` `U[0.118, 0.50] S/m`), `NEEDS_MANUAL_CITATION_CHECK` (`GBM` Rasool 2023 `200 kHz`).
- **OOD proxies:** `single-anatomy parametric cross-subject proxies` (`D2_spongiosa`, `skull_0.5x`, `ring_z_plus4mm`, own `subj_ci`, `D1`-ensemble `P⊥`).
- **Noise & hardware labels:** `K=64* ideal white-noise lower bound` (`-18.06 dB`), `ESTIMATED_INT8_BYTES` (weights/scales/biases/coords only; excludes SRAM activation buffers & MCU runtime overhead), `int8_sim (not on-MCU execution)`, `DESKTOP_CPU_TIMING_ONLY`.

## 2. Step 0 — `3888381` & `numba` Parity Gate (`Poin 5` Open Caveat Closed)
- **Overall verdict:** **`ALL_PASS`** (`wall=83.11 s`)
- **`numba` vs pure-NumPy/SciPy fallback (`3888381`, `1-RHS`, `sym_A2=0.0`):** `iters=147/147`, `rel_diff_x=2.012e-15`, `numba=0.904 s` vs `scipy=39.1969 s` (`43.4×` speedup).
- **Exact cyclic-shift equivariance:** `skip5_d6` `(16, 12)` `max_err = 0.00e+00`; `opp_unique_d8` expanded via exact antiparallel half-swap `-np.roll(v_rel, 6, axis=1)` to `(16, 12)` `max_err = 0.00e+00`; `CircCNN_tiny` even-shift (`2..14`, `G2a`-preserving) `max_err = 2.78e-17`.

| Parity Check | Got | Ref | Rel Diff (%) | Status |
|---|---:|---:|---:|---|
| G2a opp8 30ctr hem_wmscaled fdC_sub_pct (FRESH src.fvm3d_cem) | `0.033320972` | `0.033320972` | `0.00000%` | `PASS` |
| G2a opp8 30ctr hem_wmscaled fdC_sub_pct (cached) | `0.033320972` | `0.033320972` | `0.00000%` | `PASS` |
| G2a opp8 D1 nl_tang_0.25 d1_hard_r48 med (%) | `0.00052446379` | `0.00052446379` | `0.00000%` | `PASS` |
| G2a opp_unique_d8 ens_r32 skull_0.5x tang025 SAR_mean | `8.6165317` | `8.6165317` | `0.00000%` | `PASS` |
| G2a opp_unique_d8 ens_r32 midp_r40 gbm_flat ret_pct | `54.11167` | `54.11167` | `0.00000%` | `PASS` |
| G2a skip5_d6 ens_r32 skull_0.5x tang025 SAR_mean | `7.6520207` | `7.6520207` | `0.00000%` | `PASS` |
| G2a skip5_d6 ens_r32 midp_r40 gbm_flat ret_pct | `54.23295` | `54.23295` | `0.00000%` | `PASS` |

## 3. Exp A — Larger `MW-Born` Dataset & Expanded Exact Nonlinear Test Sets
- **`train` (`MW-Born`):** `4000` (`1000` healthy residual nulls + `3000` lesions), **`val`:** `800` (`200` nulls + `600` lesions).
- **Exact nonlinear 3D FVM held-out test sets (zero inverse crime!):** `test_ID=64` lesions (`36` cached + `28` fresh) + `10` NL jitter nulls; `test_OOD=36` lesions (`18` cached + `18` fresh) + `30` NL jitter nulls.
- **Fresh NL solver stats:** `92` solves, `0` fallbacks, `max_rel_res=1.00e-10`, `max_recip=2.49e-11`, `max_gauge=5.84e-09`.

## 4. Exp B — Headline Results @ `75 dB` (`ens_r32`, `tier=all`)
### 4.1 Held-Out Exact Nonlinear `test_ID`
| Protocol | Model | AUROC | R@Spec95 | 2-cls bal | 3-cls bal | Sec8 | Sec8±1 | Quad4 | MAE° | PE mm | PE/R |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `opp_unique_d8` | `LogReg_Ridge` | 0.954 | 0.864 | 0.983 | 0.740 | 0.630 | 0.857 | 0.762 | 10.9 | 12.0 | 0.145 |
| `opp_unique_d8` | `Tikhonov_192` | 0.954 | 0.864 | — | — | 0.527 | 0.852 | 0.722 | 15.4 | 19.1 | 0.231 |
| `opp_unique_d8` | `NOSER_192` | 0.954 | 0.864 | — | — | 0.586 | 0.873 | 0.759 | 12.4 | 11.4 | 0.138 |
| `opp_unique_d8` | `TinyGN_grid96_k12_int8sim` | 0.954 | 0.864 | — | — | 0.557 | 0.829 | 0.713 | 12.8 | 11.9 | 0.144 |
| `opp_unique_d8` | `MLP_fp32` | 0.995 | 0.979 | 0.998 | 0.730 | 0.787 | 0.965 | 0.875 | 5.7 | 8.1 | 0.098 |
| `opp_unique_d8` | `MLP_ptq_int8sim` | 0.995 | 0.977 | 0.998 | 0.733 | 0.789 | 0.964 | 0.875 | 6.2 | 8.2 | 0.099 |
| `opp_unique_d8` | `MLP_qat_int8sim` | 0.995 | 0.979 | 0.998 | 0.741 | 0.791 | 0.962 | 0.878 | 6.7 | 8.0 | 0.096 |
| `opp_unique_d8` | `CircCNN_tiny_fp32` | 0.992 | 0.974 | 0.991 | 0.716 | 0.728 | 0.938 | 0.860 | 9.5 | 8.3 | 0.100 |
| `opp_unique_d8` | `CircCNN_tiny_ptq_int8sim` | 0.991 | 0.971 | 0.992 | 0.713 | 0.724 | 0.937 | 0.854 | 9.5 | 8.3 | 0.100 |
| `opp_unique_d8` | `CircCNN_tiny_qat_int8sim` | 0.991 | 0.968 | 0.992 | 0.716 | 0.723 | 0.934 | 0.856 | 9.4 | 8.1 | 0.098 |
| `skip5_d6` | `LogReg_Ridge` | 0.958 | 0.873 | 0.991 | 0.733 | 0.687 | 0.902 | 0.807 | 8.9 | 11.4 | 0.138 |
| `skip5_d6` | `Tikhonov_192` | 0.958 | 0.873 | — | — | 0.593 | 0.892 | 0.747 | 12.6 | 15.5 | 0.188 |
| `skip5_d6` | `NOSER_192` | 0.958 | 0.873 | — | — | 0.603 | 0.914 | 0.805 | 9.6 | 10.1 | 0.123 |
| `skip5_d6` | `TinyGN_grid96_k12_int8sim` | 0.958 | 0.873 | — | — | 0.576 | 0.875 | 0.759 | 10.1 | 11.2 | 0.136 |
| `skip5_d6` | `MLP_fp32` | 0.998 | 0.983 | 0.999 | 0.732 | 0.838 | 0.979 | 0.912 | 5.2 | 7.8 | 0.094 |
| `skip5_d6` | `MLP_ptq_int8sim` | 0.997 | 0.985 | 0.999 | 0.734 | 0.828 | 0.979 | 0.908 | 5.6 | 7.8 | 0.095 |
| `skip5_d6` | `MLP_qat_int8sim` | 0.998 | 0.983 | 0.999 | 0.732 | 0.838 | 0.978 | 0.910 | 6.6 | 8.0 | 0.097 |
| `skip5_d6` | `CircCNN_tiny_fp32` | 0.996 | 0.983 | 0.997 | 0.729 | 0.715 | 0.936 | 0.851 | 8.4 | 7.5 | 0.091 |
| `skip5_d6` | `CircCNN_tiny_ptq_int8sim` | 0.995 | 0.983 | 0.995 | 0.731 | 0.713 | 0.932 | 0.848 | 8.4 | 7.5 | 0.091 |
| `skip5_d6` | `CircCNN_tiny_qat_int8sim` | 0.995 | 0.982 | 0.995 | 0.729 | 0.713 | 0.932 | 0.847 | 8.1 | 7.4 | 0.090 |

### 4.2 Held-Out Exact Nonlinear `test_OOD` (`D2_spongiosa`, `skull_0.5x`, `ring_z_plus4mm`)
| Protocol | Model | AUROC | R@valSpec95 | Actual OOD Spec | 2-cls bal | Sec8 | Sec8±1 | MAE° | PE mm | PE/R |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `opp_unique_d8` | `LogReg_Ridge` | 0.830 | 0.768 | 0.692 | 0.992 | 0.553 | 0.791 | 16.2 | 15.3 | 0.185 |
| `opp_unique_d8` | `Tikhonov_192` | 0.830 | 0.768 | 0.692 | — | 0.511 | 0.811 | 19.5 | 20.4 | 0.246 |
| `opp_unique_d8` | `NOSER_192` | 0.830 | 0.768 | 0.692 | — | 0.555 | 0.849 | 14.8 | 12.8 | 0.155 |
| `opp_unique_d8` | `TinyGN_grid96_k12_int8sim` | 0.830 | 0.768 | 0.692 | — | 0.562 | 0.834 | 14.7 | 13.6 | 0.165 |
| `opp_unique_d8` | `MLP_fp32` | 0.978 | 0.965 | 0.852 | 0.999 | 0.746 | 0.920 | 6.2 | 9.4 | 0.114 |
| `opp_unique_d8` | `MLP_ptq_int8sim` | 0.978 | 0.967 | 0.850 | 0.999 | 0.744 | 0.920 | 6.5 | 9.6 | 0.117 |
| `opp_unique_d8` | `MLP_qat_int8sim` | 0.978 | 0.967 | 0.860 | 0.999 | 0.758 | 0.919 | 7.3 | 9.3 | 0.113 |
| `opp_unique_d8` | `CircCNN_tiny_fp32` | 0.974 | 0.962 | 0.851 | 0.996 | 0.698 | 0.918 | 9.0 | 8.4 | 0.102 |
| `opp_unique_d8` | `CircCNN_tiny_ptq_int8sim` | 0.973 | 0.956 | 0.854 | 0.996 | 0.694 | 0.914 | 8.7 | 8.4 | 0.101 |
| `opp_unique_d8` | `CircCNN_tiny_qat_int8sim` | 0.973 | 0.956 | 0.852 | 0.996 | 0.696 | 0.919 | 8.5 | 8.3 | 0.100 |
| `skip5_d6` | `LogReg_Ridge` | 0.827 | 0.780 | 0.669 | 0.999 | 0.639 | 0.844 | 11.0 | 14.9 | 0.180 |
| `skip5_d6` | `Tikhonov_192` | 0.827 | 0.780 | 0.669 | — | 0.604 | 0.841 | 14.7 | 16.3 | 0.197 |
| `skip5_d6` | `NOSER_192` | 0.827 | 0.780 | 0.669 | — | 0.595 | 0.894 | 11.3 | 11.8 | 0.143 |
| `skip5_d6` | `TinyGN_grid96_k12_int8sim` | 0.827 | 0.780 | 0.669 | — | 0.606 | 0.875 | 11.3 | 12.5 | 0.151 |
| `skip5_d6` | `MLP_fp32` | 0.988 | 0.977 | 0.880 | 1.000 | 0.813 | 0.956 | 6.0 | 8.8 | 0.107 |
| `skip5_d6` | `MLP_ptq_int8sim` | 0.988 | 0.977 | 0.880 | 1.000 | 0.811 | 0.959 | 6.0 | 9.0 | 0.109 |
| `skip5_d6` | `MLP_qat_int8sim` | 0.988 | 0.977 | 0.869 | 1.000 | 0.788 | 0.960 | 6.2 | 8.5 | 0.103 |
| `skip5_d6` | `CircCNN_tiny_fp32` | 0.981 | 0.973 | 0.827 | 1.000 | 0.670 | 0.917 | 7.9 | 8.1 | 0.098 |
| `skip5_d6` | `CircCNN_tiny_ptq_int8sim` | 0.981 | 0.974 | 0.830 | 1.000 | 0.672 | 0.920 | 8.0 | 8.2 | 0.099 |
| `skip5_d6` | `CircCNN_tiny_qat_int8sim` | 0.981 | 0.972 | 0.831 | 1.000 | 0.659 | 0.917 | 8.3 | 8.4 | 0.101 |

### 4.3 Classical Solvers GREIT-Style Metrics & CPU Timing (`75 dB`, `ens_r32`)
| Protocol | Model | Split | PE mm | PE/R | MAE° | Sec8 | RES | AR | SD | CPU ms/f |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `opp_unique_d8` | `Tikhonov_192` | `test_ID` | 19.5 | 0.236 | 23.4 | 0.516 | 0.488 | 0.103 | 0.000 | 0.004 |
| `opp_unique_d8` | `Tikhonov_192` | `test_OOD` | 23.9 | 0.289 | 23.9 | 0.528 | 0.519 | 0.085 | 0.000 | 0.006 |
| `opp_unique_d8` | `NOSER_192` | `test_ID` | 9.3 | 0.113 | 12.8 | 0.547 | 0.661 | 0.077 | 0.000 | 0.007 |
| `opp_unique_d8` | `NOSER_192` | `test_OOD` | 13.7 | 0.166 | 13.9 | 0.583 | 0.659 | 0.068 | 0.000 | 0.064 |
| `opp_unique_d8` | `Huber_IRLS_GN_192` | `test_ID` | 9.3 | 0.112 | 9.5 | 0.562 | 0.684 | 0.067 | 0.000 | 9.898 |
| `skip5_d6` | `Tikhonov_192` | `test_ID` | 15.6 | 0.189 | 12.9 | 0.609 | 0.500 | 0.125 | 0.000 | 0.051 |
| `skip5_d6` | `Tikhonov_192` | `test_OOD` | 16.4 | 0.198 | 14.9 | 0.583 | 0.498 | 0.103 | 0.000 | 0.020 |
| `skip5_d6` | `NOSER_192` | `test_ID` | 9.7 | 0.117 | 8.2 | 0.625 | 0.653 | 0.043 | 0.000 | 0.020 |
| `skip5_d6` | `NOSER_192` | `test_OOD` | 12.1 | 0.147 | 12.5 | 0.639 | 0.648 | 0.039 | 0.000 | 0.018 |
| `skip5_d6` | `Huber_IRLS_GN_192` | `test_ID` | 7.9 | 0.096 | 6.4 | 0.656 | 0.682 | 0.037 | 0.000 | 12.975 |

### 4.4 TinyML Budget & `fp32 → int8_sim` Quantization (`ESTIMATED_INT8_BYTES`, Excludes SRAM Buffers)
| Protocol | Model | Params | Est `int8` B | MACs/f | `fp32` AUROC | `QAT` AUROC | `fp32` S8 | `PTQ` S8 | `QAT` S8 | `fp32→QAT` ΔPE mm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `opp_unique_d8` | `TinyGN_grid48_k8` | 1920 | 2372 | 1920 | — | — | 0.531 | 0.531 | — | 0.05 |
| `opp_unique_d8` | `TinyGN_grid48_k12` | 2880 | 3364 | 2880 | — | — | 0.531 | 0.531 | — | -0.17 |
| `opp_unique_d8` | `TinyGN_grid48_k16` | 3840 | 4356 | 3840 | — | — | 0.516 | 0.516 | — | 0.13 |
| `opp_unique_d8` | `TinyGN_grid96_k8` | 2304 | 3140 | 2304 | — | — | 0.531 | 0.531 | — | -0.22 |
| `opp_unique_d8` | `TinyGN_grid96_k12` | 3456 | 4324 | 3456 | — | — | 0.547 | 0.547 | — | 0.03 |
| `opp_unique_d8` | `TinyGN_grid96_k16` | 4608 | 5508 | 4608 | — | — | 0.562 | 0.578 | — | 0.03 |
| `opp_unique_d8` | `MLP` | 15344 | 16144 | 15232 | 1.000 | 1.000 | 0.828 | 0.828 | 0.844 | -0.35 |
| `opp_unique_d8` | `CircCNN_tiny` | 1871 | 2298 | 21582 | 0.998 | 1.000 | 0.688 | 0.719 | 0.719 | -0.22 |
| `opp_unique_d8` | `TinyGN_grid96_k12+CircCNN_tiny` | 5327 | 6622 | 25038 | — | — | — | — | — | — |
| `skip5_d6` | `TinyGN_grid48_k8` | 3456 | 3908 | 3456 | — | — | 0.656 | 0.656 | — | 0.15 |
| `skip5_d6` | `TinyGN_grid48_k12` | 5184 | 5668 | 5184 | — | — | 0.625 | 0.625 | — | 0.03 |
| `skip5_d6` | `TinyGN_grid48_k16` | 6912 | 7428 | 6912 | — | — | 0.594 | 0.594 | — | 0.24 |
| `skip5_d6` | `TinyGN_grid96_k8` | 3840 | 4676 | 3840 | — | — | 0.609 | 0.609 | — | -0.13 |
| `skip5_d6` | `TinyGN_grid96_k12` | 5760 | 6628 | 5760 | — | — | 0.594 | 0.609 | — | -0.07 |
| `skip5_d6` | `TinyGN_grid96_k16` | 7680 | 8580 | 7680 | — | — | 0.609 | 0.609 | — | -0.08 |
| `skip5_d6` | `MLP` | 20864 | 21552 | 20768 | 0.997 | 0.997 | 0.828 | 0.812 | 0.859 | -0.06 |
| `skip5_d6` | `CircCNN_tiny` | 1871 | 2298 | 21582 | 1.000 | 1.000 | 0.656 | 0.672 | 0.656 | -0.06 |
| `skip5_d6` | `TinyGN_grid96_k12+CircCNN_tiny` | 7631 | 8926 | 27342 | — | — | — | — | — | — |

## 5. Exp C — Additive Dipole Drift (`α=2.0×`) & `e0` Fault Check
| Protocol | Test | Split | α | Mitigation | Model | AUROC | Sec8 | PE mm |
|---|---|---|---:|---|---|---:|---:|---:|
| `opp_unique_d8` | `smooth_dipole_drift` | `test_ID` | 0.0 | `raw` | `MLP_qat_int8sim` | 0.991 | 0.782 | 7.7 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_ID` | 0.0 | `raw` | `CircCNN_tiny_qat_int8sim` | 0.986 | 0.728 | 7.9 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_ID` | 0.0 | `raw` | `TinyGN_grid96_k12_int8sim` | 0.954 | 0.550 | 11.4 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_ID` | 2.0 | `raw` | `MLP_qat_int8sim` | 0.951 | 0.633 | 10.9 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_ID` | 2.0 | `raw` | `CircCNN_tiny_qat_int8sim` | 0.957 | 0.583 | 11.0 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_ID` | 2.0 | `raw` | `TinyGN_grid96_k12_int8sim` | 0.678 | 0.508 | 13.5 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_ID` | 2.0 | `rank1_detrend` | `MLP_qat_int8sim` | 0.986 | 0.778 | 8.0 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_ID` | 2.0 | `rank1_detrend` | `CircCNN_tiny_qat_int8sim` | 0.982 | 0.701 | 8.2 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_ID` | 2.0 | `rank1_detrend` | `TinyGN_grid96_k12_int8sim` | 0.942 | 0.550 | 12.7 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_OOD` | 0.0 | `raw` | `MLP_qat_int8sim` | 0.970 | 0.767 | 9.0 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_OOD` | 0.0 | `raw` | `CircCNN_tiny_qat_int8sim` | 0.961 | 0.687 | 8.6 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_OOD` | 0.0 | `raw` | `TinyGN_grid96_k12_int8sim` | 0.832 | 0.574 | 14.0 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_OOD` | 2.0 | `raw` | `MLP_qat_int8sim` | 0.918 | 0.600 | 11.7 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_OOD` | 2.0 | `raw` | `CircCNN_tiny_qat_int8sim` | 0.912 | 0.559 | 11.2 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_OOD` | 2.0 | `raw` | `TinyGN_grid96_k12_int8sim` | 0.665 | 0.509 | 14.2 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_OOD` | 2.0 | `rank1_detrend` | `MLP_qat_int8sim` | 0.970 | 0.750 | 9.0 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_OOD` | 2.0 | `rank1_detrend` | `CircCNN_tiny_qat_int8sim` | 0.959 | 0.691 | 8.7 |
| `opp_unique_d8` | `smooth_dipole_drift` | `test_OOD` | 2.0 | `rank1_detrend` | `TinyGN_grid96_k12_int8sim` | 0.813 | 0.563 | 13.1 |
| `opp_unique_d8` | `injected_e0_detached_1000x` | `test_ID_1les` | — | `Tikhonov_192_unmasked` | `Tikhonov_192_unmasked` | — | 0.000 | 39.3 |
| `opp_unique_d8` | `injected_e0_detached_1000x` | `test_ID_1les` | — | `Huber_IRLS_GN_192` | `Huber_IRLS_GN_192` | — | 0.000 | 58.0 |
| `opp_unique_d8` | `injected_e0_detached_1000x` | `test_ID_1les` | — | `Tikhonov_192_masked_e0_72ch` | `Tikhonov_192_masked_e0_72ch` | — | 1.000 | 22.7 |
| `skip5_d6` | `smooth_dipole_drift` | `test_ID` | 0.0 | `raw` | `MLP_qat_int8sim` | 0.995 | 0.830 | 8.1 |
| `skip5_d6` | `smooth_dipole_drift` | `test_ID` | 0.0 | `raw` | `CircCNN_tiny_qat_int8sim` | 0.995 | 0.711 | 7.4 |
| `skip5_d6` | `smooth_dipole_drift` | `test_ID` | 0.0 | `raw` | `TinyGN_grid96_k12_int8sim` | 0.962 | 0.583 | 10.8 |
| `skip5_d6` | `smooth_dipole_drift` | `test_ID` | 2.0 | `raw` | `MLP_qat_int8sim` | 0.976 | 0.696 | 10.4 |
| `skip5_d6` | `smooth_dipole_drift` | `test_ID` | 2.0 | `raw` | `CircCNN_tiny_qat_int8sim` | 0.948 | 0.636 | 10.7 |
| `skip5_d6` | `smooth_dipole_drift` | `test_ID` | 2.0 | `raw` | `TinyGN_grid96_k12_int8sim` | 0.667 | 0.536 | 12.4 |
| `skip5_d6` | `smooth_dipole_drift` | `test_ID` | 2.0 | `rank1_detrend` | `MLP_qat_int8sim` | 0.995 | 0.815 | 8.4 |
| `skip5_d6` | `smooth_dipole_drift` | `test_ID` | 2.0 | `rank1_detrend` | `CircCNN_tiny_qat_int8sim` | 0.991 | 0.696 | 7.5 |
| `skip5_d6` | `smooth_dipole_drift` | `test_ID` | 2.0 | `rank1_detrend` | `TinyGN_grid96_k12_int8sim` | 0.959 | 0.554 | 11.6 |
| `skip5_d6` | `smooth_dipole_drift` | `test_OOD` | 0.0 | `raw` | `MLP_qat_int8sim` | 0.984 | 0.785 | 8.8 |
| `skip5_d6` | `smooth_dipole_drift` | `test_OOD` | 0.0 | `raw` | `CircCNN_tiny_qat_int8sim` | 0.978 | 0.674 | 8.6 |
| `skip5_d6` | `smooth_dipole_drift` | `test_OOD` | 0.0 | `raw` | `TinyGN_grid96_k12_int8sim` | 0.831 | 0.600 | 12.0 |
| `skip5_d6` | `smooth_dipole_drift` | `test_OOD` | 2.0 | `raw` | `MLP_qat_int8sim` | 0.961 | 0.693 | 9.8 |
| `skip5_d6` | `smooth_dipole_drift` | `test_OOD` | 2.0 | `raw` | `CircCNN_tiny_qat_int8sim` | 0.924 | 0.646 | 10.1 |
| `skip5_d6` | `smooth_dipole_drift` | `test_OOD` | 2.0 | `raw` | `TinyGN_grid96_k12_int8sim` | 0.664 | 0.569 | 12.9 |
| `skip5_d6` | `smooth_dipole_drift` | `test_OOD` | 2.0 | `rank1_detrend` | `MLP_qat_int8sim` | 0.986 | 0.781 | 9.1 |
| `skip5_d6` | `smooth_dipole_drift` | `test_OOD` | 2.0 | `rank1_detrend` | `CircCNN_tiny_qat_int8sim` | 0.978 | 0.650 | 8.6 |
| `skip5_d6` | `smooth_dipole_drift` | `test_OOD` | 2.0 | `rank1_detrend` | `TinyGN_grid96_k12_int8sim` | 0.826 | 0.594 | 13.1 |
| `skip5_d6` | `injected_e0_detached_1000x` | `test_ID_1les` | — | `Tikhonov_192_unmasked` | `Tikhonov_192_unmasked` | — | 0.000 | 37.6 |
| `skip5_d6` | `injected_e0_detached_1000x` | `test_ID_1les` | — | `Huber_IRLS_GN_192` | `Huber_IRLS_GN_192` | — | 0.000 | 46.8 |
| `skip5_d6` | `injected_e0_detached_1000x` | `test_ID_1les` | — | `Tikhonov_192_masked_e0_144ch` | `Tikhonov_192_masked_e0_144ch` | — | 1.000 | 19.0 |

## 6. Artifacts & Plots
- Plots (`608.8 KiB` total, `dpi=150`): `plots/exp1_classical_vs_tinygn_vs_ml_loc.png` (133.4 KiB), `plots/exp2_train_val_id_ood_and_curves.png` (210.7 KiB), `plots/exp3_tinyml_pareto_24kib_and_int8.png` (147.7 KiB), `plots/exp4_drift_and_bin_2cls_summary.png` (117.0 KiB)
- CSV/JSON outputs in `results/`: `step0_parity_gate.json`, `expA_test_lesions_meta.csv`, `expA_parity_and_born_check.json`, `expB_all_models_metrics.csv`, `expB_classical_greit_metrics.csv`, `expB_tinyml_budget_and_quant.csv`, `expB_learning_curves.csv`, `expC_drift_and_fault_check.csv`, `models_summary.json`, `stage3c_phase3c_3d_tinyml_metrics.json`.
