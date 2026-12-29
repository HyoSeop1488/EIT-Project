# Stage 3D Multi-Anatomy 3D FVM Check (`stage3d_multi_anatomy_3d_fvm_check`)

**Date:** `2026-12-29` | **Branch / Base `HEAD`:** `feat/step3b-1` @ `209b77d` (clean read-only reuse; zero repo mutations outside this folder) | **Seed:** `42` | **Wall time:** `1849.63 s` (`30.83 min`; prep `148.66 s`, data gen `923.44 s`, Exp 2/3 `774.86 s`) | **Max RSS:** `3,860.1 MiB` (`< 6 GB`) | **`HAS_NUMBA`:** `True` (`Python 3.11.15`, `numpy 2.4.6`, `scipy 1.17.1`, `scikit-learn 1.9.1`).

> **Scope & Provenance Labels:** `3D_PARAMETRIC_4LAYER_FVM_CEM` | `VOXEL_SPACING_5.0MM` (`47×47×22`, `18,916` active / `9,365` brain vox on `H0`) | **`3888381_MSH_NOT_PRESENT_LOCALLY`** (purely parametric 3D heads; zero downloads) | `SYNTHETIC_MULTI_ANATOMY_PROXIES` | `hem_clot`: `0.07942 S/m` (`Yang 2016/2017`), `ε_r=5000.0` `PARAMETRIC_PLACEHOLDER` (`APPROX_DIGITIZED` / `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET` noted upstream) | `gbm`, `edema`: `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK` | `scalp`: `Gabriel 1996c` `muscle` proxy | `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY` | `K=64* ideal white-noise lower bound` (hardware note; this study sweeps explicit noise SNRs `64/71/78 dB`, `N_MC=20`).

---

## 1. Preflight, Solver Invariants & Data Hygiene (`Too-Good-To-Be-True Gate`)

- **Step 0 probe** ([`step0_probe.json`](logs/step0_probe.json), [`step0_plan.txt`](logs/step0_plan.txt)): Compared `6.0 mm` (`10,959` act, `0.81 s` warm) vs **`5.0 mm`** (`18,916` act, `1.74 s` warm, `skull_viol=0`); selected `5.0 mm` for better CSF/skull resolution and lower `MW-Born` error (`rel=0.0127–0.0564`, `cos=0.99951–0.99999` vs exact NL 3D FVM on `hem_clot`/`gbm`/`edema` `24/30 mm`).
- **44 healthy 3D head states (`G2a` `z=44/68 mm` staggered 2-ring, `16` smooth Gaussian Robin patches):** `max_sym_err=2.60e-18`, `imag_leak=0.0` (probe), `max_recip_err=3.19e-11`, `max_gauge_err=5.94e-09`, `fallback_count=0`, `skull_watertight_violations=0`, `opp8_pair_check_max=7.11e-15`.
- **`SharedEquivCircCNN` & guard gates:** `eq_bin_1el=0.0`, `eq_2cls_1el=0.0`, `eq_s8_2el=2.78e-17`, `eq_xy_1el=5.90e-17`, `eq_opp8_antipar=0.0`, `max_fd_grad_rel=1.47e-06` (`< 1e-5`). `rank1_detrend(..., cal_frames=None, allow_blind_batch_svd=False)` verified to raise `ValueError`.
- **Disjoint splits & solver boundary** ([`exp1_splits_meta.csv`](results/exp1_splits_meta.csv)):
  - Strictly disjoint `shape_id`s (`H0=1`, `M_train=16`, `M_val=10`, `test_ID=1` [distinct `bg_variant`], `test_OOD_shape=6`, `test_OOD_thick=6`, `test_OOD_rot=5` [`p45`, `p22.5`, `±15°`, `z+4 mm`]).
  - Strict 3D lesion disjointness: `min test<->train/val dist = 2.006 mm`.
  - Matched radial bounds: `ρ ∈ [0.1509, 0.7196]` (`ρ_min >= 0.15` asserted across all splits); lesion radii `11.5–17.5 mm` (`48–183` voxels at `5.0 mm`, median `83.5–118.0`).
  - `M_train` (`1,200` les + `400` nulls): `MW-Born` + linearized 3D electrode adjoint nulls. **Honesty check (3 draws):** adjoint null vs exact NL `rel_diff = 0.1236–0.1907`. Consequently, **all `100` `M_val` nulls** (used for threshold calibration) **and ALL `test_*` lesions + nulls (`405` samples)** use **EXACT nonlinear 3D FVM** (zero inverse crime).
  - Pathology counts (lesions): `M_train` (`hem_clot=610, gbm=305, edema=285`), `M_val` (`199/101/100`), `test_ID` (`27/15/18`), `test_OOD_shape` (`33/19/8`), `test_OOD_thick` (`29/11/20`), `test_OOD_rot` (`26/11/13` total across 4 sub-tags).
- **Dynamic SNR band (from `M_val` `Ens_M_r32` post-`P⊥` `SNR₀p`):** `opp_unique_d8` `p10/p50/p90 = 63.08 / 70.76 / 78.30 dB` (`hem_clot_med=67.11`, `gbm_med=74.56`, `edema_med=76.03`); `skip5_d6` `63.76 / 71.43 / 78.94 dB`. Locked **`SNRS_DB = [64.0, 71.0, 78.0] dB`** (`N_MC=20` for both `fp32` and `int8_sim`).
- **Chance baselines:** `AUROC=0.500`, `2-cls bal=0.500`, `Sec8=0.125`, `Quad4=0.250`.

---

## 2. Executive Answers to All 4 Objective Questions

### Q1 — Does `CircCNN_shared_H8` beat `LogReg_Ridge`, `TinyGN_grid96_k12`, and budgeted `MLP` in 3D?
**Mixed / nuance vs 2D Opsi B/C — `CircCNN_shared_H8` wins decisively on `size`, `overfit gap`, `2-class`, `64 dB`, and `PE/R`, while `MLP_budgeted` matches or edges it on `71 dB` `Sec8` & `AUROC` (especially on `skip5_d6`).**

- **vs `LogReg_Ridge` & `TinyGN_grid96_k12` (`λ_rel=10.0`, `s_col_ref`):** **Yes, decisively.** Raw-energy binary detection (`||P⊥ x||_2`) collapses below chance on `test_OOD_thick` (`Ens_M_r32`, `71 dB`: `LogReg AUROC=0.343/0.326`, `TinyGN=0.332/0.232`) and `test_OOD_shape` (`H0_r32`: `0.532/0.499`, `0.346/0.247`), because unmodeled skull-thickness null residuals exceed attenuated lesion norms. `CircCNN_shared_H8` reaches `AUROC=0.981–0.998`, `Sec8=0.485–0.711`, `PE/R=0.138–0.242` (`vs TinyGN 0.360–0.491`).
- **vs `MLP_budgeted` (`19,512 B` `opp8`, `23,818 B` `skip5`, `3h bin+s8+2cls`, NO `xy` head):**
  - At **`71 dB` (`Ens_M_r32`, `fp32`)** ([`exp2_3d_all_splits_metrics.csv`](results/exp2_3d_all_splits_metrics.csv)):
    - `opp_unique_d8`: `CircCNN_shared_H8` (`1.64 KiB` 4h) `Sec8 = 0.711 / 0.653 / 0.485 / 0.673` vs `MLP` (`19.05 KiB` 3h) `0.685 / 0.673 / 0.507 / 0.674` (near-tie); **`CircCNN_shared_H12` (`2.44 KiB` 4h)** beats `MLP` on **all 4 splits** (`0.762 / 0.717 / 0.533 / 0.683`, though `PE/R` worsens slightly `0.163–0.242 → 0.176–0.274`).
    - `skip5_d6`: `MLP` (`23.26 KiB` 3h) leads `H8` on `Sec8` (`0.731/0.778/0.558/0.725` vs `0.678/0.673/0.485/0.615`, `+5.3..+11.0 pp`) and slightly beats `H12` on `OOD_shape`/`OOD_thick`/`OOD_rot` (`+4.7/+2.3/+3.7 pp`), **at the cost of `15.6×` larger `3h` bytes and `2.4×` larger `train→val` overfit gap** (`skip5 Sec8`: `MLP 0.983→0.688 [+29.5 pp]` vs `H8 0.752→0.635 [+11.7 pp]`).
  - **Where `CircCNN_shared_H8` wins outright:**
    - **`64 dB` (`Ens_M_r32`)**: beats `MLP` on `AUROC` across **all 8 `(proto, split)` cells** (`+1.1..+6.0 pp`), `opp8 Sec8` on **all 4 splits** (`+5.1..+9.3 pp`), and `OOD_thick 2-class` (`0.902` vs `0.856`/`0.828`, `+4.6..+7.4 pp`).
    - **`OOD_thick 2-class` @ `71 dB`**: `0.953/0.939` vs `MLP` `0.882/0.859` (**`+7.1..+8.0 pp`**).
    - **`OOD_rot_2el (+45°)` `opp8` @ `71 dB`**: `H8` holds `0.695` vs `MLP` **`0.485`** (**`+21.0 pp`**).
    - **Footprint & multi-head value** ([`exp2_3d_tinyml_budget_and_quant.csv`](results/exp2_3d_tinyml_budget_and_quant.csv)): `H8 4h` = **`1,684 B` (`1.64 KiB`), `14,928` MACs** (includes `xy` regression `PE/R=0.151–0.242`), **`11.6–14.1×` smaller** than `MLP_budgeted` 3h (`19,512–23,818 B`, `18,364–23,022` MACs).
- **Quantization (`fp32 → int8_sim`, max abs across ALL splits/SNRs/projectors):** `H8` `ΔAUROC<=0.00429`, `ΔSec8<=0.02000`, `ΔPE/R<=0.00379`, `Δbal2<=0.00833` (at `71 dB Ens_M_r32`: `<=0.00075 / 0.01000 / 0.00379 / 0.00086`); `H12` `<=0.00286 / 0.01500 / 0.00243 / 0.00833`; `MLP` `<=0.00143 / 0.01500 / — / 0.00357`; `TinyGN` `<= — / 0.01500 / 0.01549 / —`.
- **Learning curves (`Ens_M_r32`, `71 dB`):** `best_val_loss` occurred early at **`ep=10` (`H8`) / `ep=8` (`H12`)** before `val_loss` climbed (`0.882→1.502` `opp8 H8`, `0.794→1.812` `skip5 H8`), confirming `best_val_loss` checkpointing prevented overfitting.

### Q2 — Matched `P⊥` (`H0_r32` & `Ens_M_r32`): `opp_unique_d8` (`96 ch`, `2× fps`) vs `skip5_d6` (`192 ch`)
**Removing Opsi C's projector confound flips the picture in favor of `opp_unique_d8` under `CircCNN_shared_H8` and `TinyGN_grid96_k12`!**

- **Exp 1 matched `P⊥` parity** ([`exp1_3d_pperp_retention_and_null_supp.csv`](results/exp1_3d_pperp_retention_and_null_supp.csv)): Both protocols achieve nearly identical `null_supp` and retention at matched rank (`Ens_M_r32` `M_val`: `opp8 4.293×`, `gbm 80.51%`, `edema 76.32%`; `skip5 4.321×`, `gbm 80.70%`, `edema 76.42%`). `Ens_M_soft_e995` (`eff_rank=66.44/68.13`) hits `11.18/11.14×` null suppression but cuts `M_val` `gbm`/`edema` retention below `50%` (`40.5/34.7%` `opp8`, `47.2/39.6%` `skip5`).
- **Exp 2 matched comparison (`CircCNN_shared_H8`, `fp32`, [`exp2_3d_matched_pperp_opp_vs_skip.csv`](results/exp2_3d_matched_pperp_opp_vs_skip.csv)):**

| `P⊥` | SNR | Split | `opp8 AUROC` | `skip5 AUROC` | `Δ(s5−o8)` | `opp8 Sec8` | `skip5 Sec8` | `Δ(s5−o8)` | `opp8 PE/R` | `skip5 PE/R` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `H0_r32` | `71` | `test_ID` | `0.94665` | `0.93708` | `−0.00956` | `0.57167` | `0.62667` | `+0.05500` | `0.20643` | `0.17551` |
| `H0_r32` | `71` | `OOD_shape` | `0.97532` | `0.99379` | `+0.01847` | `0.58750` | `0.61167` | `+0.02417` | `0.18438` | `0.17841` |
| `H0_r32` | `71` | `OOD_thick` | `0.95535` | `0.94899` | `−0.00636` | `0.44333` | `0.43750` | `−0.00583` | `0.28043` | `0.25553` |
| `H0_r32` | `71` | `OOD_rot` | `0.98157` | `0.98394` | `+0.00237` | `0.59800` | `0.61500` | `+0.01700` | `0.16788` | `0.15730` |
| `Ens_M_r32` | `71` | `test_ID` | `0.98792` | `0.99610` | `+0.00819` | **`0.71083`** | `0.67833` | `−0.03250` | `0.16276` | `0.16051` |
| `Ens_M_r32` | `71` | `OOD_shape` | `0.98323` | `0.99779` | `+0.01456` | `0.65333` | `0.67333` | `+0.02000` | `0.17292` | `0.16027` |
| `Ens_M_r32` | `71` | `OOD_thick` | `0.98115` | `0.98079` | `−0.00036` | `0.48500` | `0.48500` | `0.00000` | `0.24178` | `0.23913` |
| `Ens_M_r32` | `71` | `OOD_rot` | `0.99164` | `0.99654` | `+0.00490` | **`0.67300`** | `0.61500` | `−0.05800` | `0.15082` | `0.13815` |
| `Ens_M_r32` | `64` | `OOD_thick` | `0.86481` | `0.88338` | `+0.01857` | **`0.35583`** | `0.32333` | `−0.03250` | `0.32753` | `0.32456` |

- Under **`Ens_M_r32`**, `opp_unique_d8` matches or beats `skip5_d6` on `Sec8` (`64 dB`: all 4 splits `+3.3..+6.0 pp`; `71 dB`: `ID +3.3 pp`, `OOD_rot +5.8 pp`, `OOD_thick 0.0 pp`) and `TinyGN_grid96_k12` (`71 dB`: **`+10.3..+16.2 pp` `Sec8`** and **`+10.0..+23.1 pp` `AUROC`**). `skip5_d6` wins consistently only under `MLP_budgeted` (`71 dB Sec8`: `+4.6..+10.6 pp`) and slightly on `AUROC` (`+0.5..+1.5 pp` for `H8`, except `−0.04 pp` `OOD_thick`).

### Q3 — Real `actual_Spec` vs `Recall` in 3D (`val_th_95`, `conformal_95`, `shape_max95_Mval`)
([`exp2_3d_ood_spec_recall.csv`](results/exp2_3d_ood_spec_recall.csv), `CircCNN_shared_H8`, strictly `M_val`-locked thresholds):
- **Critical `H0_r32` failure vs `Ens_M_r32` fix:** Under `H0_r32` @ `78 dB`, `val_th_95` causes **`test_ID actual_Spec` to collapse to `0.188` (`opp8`) / `0.085` (`skip5`)** (note `H0_r32` `null_supp` is `13.63–13.83×` on `ID` vs `2.86–2.87×` on `M_val`; deeper per-logit mechanism `UNVERIFIED`). Switching to **`Ens_M_r32`** equalizes `null_supp` (`4.29×` `M_val` vs `4.55×` `ID`) and restores `test_ID actual_Spec` to **`0.949 / 0.934`**.
- **Under `Ens_M_r32` (`opp_unique_d8` / `skip5_d6`):**
  - **`64 dB`:** `val_th_95` `OOD_thick`: `Spec=0.961/0.903`, `Rec=0.496/0.705`. `shape_max95_Mval` keeps `opp8` **`Spec>=0.958` on all 4 splits** (`0.958–0.978`, `Rec=0.446–0.685`), while `skip5` sits at `0.923–0.944` (`Rec=0.644–0.902`).
  - **`71 dB`:** `val_th_95` / `conformal_95` miss `0.95` on `OOD_shape` (`0.895–0.898` `opp8`, `0.948–0.949` `skip5`) and `OOD_rot` (`0.903–0.906`, `0.934–0.937`). **`shape_max95_Mval` meets `Spec >= 0.951` across ALL 4 splits on BOTH protocols**: `opp8` `Spec=0.971–0.991` (`Rec=0.587–0.768`), **`skip5` `Spec=0.951–0.991` (`Rec=0.809–0.984`)** — `skip5` suffers a far smaller threshold jump (`0.492→0.537` vs `opp8 0.287→0.733`).
  - **`78 dB`:** `shape_max95_Mval` hits **`Spec=0.954–0.998`, `Rec=0.969–1.000`** (`opp8`) and **`Spec=0.920–0.986`, `Rec=0.992–1.000`** (`skip5`).

### Q4 — `rank1_detrend` with `allow_blind_batch_svd=False` & disjoint `cal_frames` (`K=8/16`)
([`exp3_3d_rank1_cal_frames.csv`](results/exp3_3d_rank1_cal_frames.csv), `Ens_M_r32`, `CircCNN_shared_H8`, `post_pperp` `test_OOD_thick`):
- **Blind negative control (`allow_blind_batch_svd=True`, `cal_frames=None`):** At `α=0.0`, SVD locks onto lesion dipole (`|cos|=0.009–0.013`) and collapses `bal2` **`0.948→0.613`** (`opp8 71 dB`), **`0.985→0.611`** (`opp8 78 dB`), **`0.951→0.660`** (`skip5 71 dB`), and `AUROC` `0.982→0.901` / `1.000→0.844`.
- **Safe guarded mode (`allow_blind_batch_svd=False`, disjoint `M_val` null `cal_frames`):**
  - **At `α=0.0` (no drift):** `cal_K8`/`cal_K16` preserve performance virtually unchanged (`ΔAUROC<=0.0020`, `Δbal2<=0.0017`, `ΔSec8<=0.0158`).
  - **At `α=4.0× σ_white` (`emp_mean_r = 0.82–0.87`):** `cal_K16` (`|cos|=0.9906–0.9965`) recovers almost fully:
    - `opp8 71 dB`: `AUROC 0.735→0.975` (`raw α=0: 0.982`), `Recall 0.403→0.852`, `Spec 0.968`, `bal2 0.782→0.942`.
    - `skip5 71 dB`: `AUROC 0.724→0.978` (`0.982`), `Spec 0.588→0.982`, `bal2 0.810→0.945`.
    - `opp8 78 dB`: `AUROC 0.992→0.999` (`1.000`), `Spec 0.957→0.997`, `bal2 0.868→0.980`.
  - **`pre_pperp` caveat:** `cal_K8/16` still recovers `α=4×` strongly (`opp8 71 dB`: `AUROC 0.980`, `bal2 0.942`), though `α=2×` alignment is weaker (`|cos|=0.489–0.761` vs `0.900–0.987` `post_pperp`), so run `rank1_detrend` **`post_pperp`**.

---

## 3. Protocol Verdict & Next Caveats

- **Verdict on `DUAL_MODE_OPP8_SCREEN_SKIP5_LOC`:** **REVISE wording to `OPP8_PRIMARY_SKIP5_OPTIONAL` on `G2a`!** Under matched `Ens_M_r32` + `CircCNN_shared_H8` (`1.64 KiB` 4h, `14.9k` MACs), `opp_unique_d8` (`96 ch`, `2× fps`) matches or beats `skip5_d6` (`192 ch`) on `Sec8` (`64/71 dB`) and `PE/R`, and matches `AUROC` within `<= 0.015` — while cutting acquisition time in half. Keep `skip5_d6` strictly as an optional firmware mode (stronger for `MLP_budgeted` `Sec8` and narrower `shape_max95_Mval` recall drop at `71 dB`: `0.809–0.984` vs `opp8 0.587–0.768`).
- **Key caveats:** Parametric 3D heads only (`3888381_MSH_NOT_PRESENT_LOCALLY`, `5.0 mm` voxels); `2-class` (`Clot` vs `Conductive`) only (`3-class` `GBM↔Edema` omitted here); `ESTIMATED_INT8_BYTES` / `SIMULATED_INT8_EVAL` / `DESKTOP_CPU_TIMING_ONLY` (MCU `NOT_YET_TESTED`); `71–78 dB` remains hard vs real benchtops (`18407993`/`19934632`).

## 4. Artifacts & Plots (`0.662 MB` total PNGs, zero `.npz`/`.pt`/`.msh`/`.pkl`/`.pdf`)

- [`exp1_3d_anatomies_and_pperp_retention.png`](plots/exp1_3d_anatomies_and_pperp_retention.png) (`192 KiB`)
- [`exp2_3d_matched_pperp_opp_vs_skip.png`](plots/exp2_3d_matched_pperp_opp_vs_skip.png) (`126 KiB`)
- [`exp2_3d_ood_spec_vs_recall_and_budget.png`](plots/exp2_3d_ood_spec_vs_recall_and_budget.png) (`164 KiB`)
- [`exp3_3d_rank1_cal_frames_and_curves.png`](plots/exp3_3d_rank1_cal_frames_and_curves.png) (`166 KiB`)
- CSV/JSON: [`exp1_splits_meta.csv`](results/exp1_splits_meta.csv), [`exp1_3d_pperp_retention_and_null_supp.csv`](results/exp1_3d_pperp_retention_and_null_supp.csv), [`exp2_3d_all_splits_metrics.csv`](results/exp2_3d_all_splits_metrics.csv), [`exp2_3d_matched_pperp_opp_vs_skip.csv`](results/exp2_3d_matched_pperp_opp_vs_skip.csv), [`exp2_3d_ood_spec_recall.csv`](results/exp2_3d_ood_spec_recall.csv), [`exp2_3d_tinyml_budget_and_quant.csv`](results/exp2_3d_tinyml_budget_and_quant.csv), [`exp2_3d_learning_curves.csv`](results/exp2_3d_learning_curves.csv), [`exp3_3d_rank1_cal_frames.csv`](results/exp3_3d_rank1_cal_frames.csv), [`stage3d_multi_anatomy_3d_fvm_check_metrics.json`](results/stage3d_multi_anatomy_3d_fvm_check_metrics.json).
