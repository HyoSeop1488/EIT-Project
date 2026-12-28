# Opsi B — Multi-Anatomy 2D Complex CEM Shape-Bias & Skull-Thickness Generalization Audit

**Date:** 2026-12-28 | **Branch:** `feat/step3b-1` (base `9a120e6`, read-only reuse of `src/` & `configs/`) | **Seed:** `42` | **Wall time:** `942.2 s` (`15.70 min`; data gen `317.5 s`, train/eval `611.7 s` + overhead)  
**Environment:** Local CPU (`./.venv_eit/bin/python`, Python `3.11.15`, `torch` absent — pure-NumPy `TinyMLP` & `EquivCircCNN`, `8` cores / `6` workers)

> **Scope & Honesty Labels:** `2D_4LAYER_CEM_HZ_1M` (NOT 3D head volume), `SYNTHETIC_MULTI_ANATOMY_PROXIES`, `ESTIMATED_INT8_BYTES` (excludes SRAM activation buffers & MCU overhead), `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`. Lesion parameters use `configs/dielectric_params.json` (`schema 1.1`): `hem_clot` (`σ=0.07942 S/m` Yang 2016/2017; `ε_r=5000.0` `PARAMETRIC_PLACEHOLDER`), `gbm` & `edema` (`PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK`). Primary-literature caveats (`APPROX_DIGITIZED`, `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET`, `PARAMETRIC_MIXING_BRACKET`) remain in force.

---

## 1. Experimental Setup & Pre-Flight Verification

- **Exact Nonlinear 2D Complex CEM Everywhere (Zero Born Approximation, Zero Inverse Crime):**
  - Complex symmetry `||A - A^T||_F = 0.000e+00`, reciprocity `1.113e-14` (`opp_unique_d8`) / `9.514e-15` (`skip5_d6`), `rel_order=True` vs `std` (`rel_order=False`) reordering `0.000e+00`.
  - **Cyclic-shift equivariance verified before training:**
    - `opp_unique_d8` (`8×12` expanded via exact antiparallel swap `[v; -roll(v, 6, axis=1)]` → `16×12`): `max_err = 0.000e+00`.
    - `skip5_d6` (`16×12`): `max_err = 0.000e+00`.
    - End-to-end physical `+22.5°` rotated `H0` mesh vs `np.roll(x0, +1, axis=0)`: `2.384e-07` (`opp_unique_d8`), `3.675e-07` (`skip5_d6`).
    - `EquivCircCNN`: `binary = 0.000e+00`, `2class = 0.000e+00`, `sector8 = 5.551e-17`, `xy = 5.204e-17`.
  - **Finite-difference gradient checks (all 8 custom heads):** `TinyMLP` `5.390e-08 .. 1.307e-06`, `EquivCircCNN` `1.608e-07 .. 5.774e-07` (all `< 1e-5`).
- **Disjoint Splits & Matched `r_min` Parity (`ρ ∈ [0.15, 0.72]` across ALL splits!):**
  - `min_dist(test ↔ train/val) = 1.501 mm`; `0` overlapping `shape_id`s across `H0`, `M_train (24)`, `M_val (6)`, `test_OOD_shape (8)`, `test_OOD_thick (6)`, `test_OOD_rot (3)`.
  - `train`/`val` use coarse meshes (`~2,336` tris); ALL `test_*` splits use fine meshes (`~4,320` tris).
  - Exact executed counts ([`expA_splits_meta.csv`](results/expA_splits_meta.csv)): `S_train=1,600` (`1,200/400`), `S_val=400` (`300/100`), `M_train=1,600`, `M_val=400`, `test_ID=180` (`120/60`), `test_OOD_shape=180` (`120/60`), `test_OOD_thick=120` (`80/40`), `test_OOD_rot=120` (`+22.5°`: `40/20`, `±15°`: `40/20`).
  - **Chance baselines:** Binary `AUROC = 0.500`, `2-class Clot vs Cond = 0.500`, `Sector-8 = 0.125`, `Quad-4 = 0.250`.
  - **Zero test leakage:** Controlled `P⊥` (`H0` coarse mesh FD `r=24`), scalers, `LogReg C`, `Ridge α`, `TinyGN` `L-curve λ`, early stopping (best `val_loss`), and `val_th(Spec>=0.95)` are ALL fit strictly on `train`/`val`.
- **Signal Probe & SNR Band:** `H0` `10–15 mm` lesions span `53.8–70.7 dB` (`hem_clot 53.8–61.6`, `gbm 60.4–68.3`, `edema 62.8–70.7 dB` @ `0 dB`). Selected `SNR = 60, 68, 75 dB` (`N_MC = 20` for `fp32` `test_*`, `N_MC = 5` for `int8_sim`, `n_mc = 1` for `train`/`val`).
- **Fixed `H0` `P⊥` (`r=24`) Null Suppression (Physical Cause of `OOD` `Spec` Drop):**
  - `test_ID`: `8.5×` (`opp8`) / `8.6×` (`skip5`) (`0.0465% → 0.0054–0.0055%`)
  - `test_OOD_rot`: `7.6×` / `7.8×`
  - `test_OOD_shape`: `4.8×` / `4.9×` (`0.0480% → 0.0097–0.0100%`)
  - `test_OOD_thick`: **`2.7×` / `2.8×`** (`0.0504% → 0.0181–0.0186%`)
  - (`Ens` `P⊥` from `3` `M_train` shapes matched within `0.1–0.7×`.)

---

## 2. Executive Answers to the 3 Core Questions

### (a) How much of `MLP`'s `Sec8` lead disappears on unseen head shapes / rotations / thickness?
- On pure contour shift (`OOD_shape`) and rotations (`rot`), **`MLP`'s `Sec8` does NOT collapse** (within `±3–6 pp` of `test_ID` at `68/75 dB`) — showing `Phase 3C`'s `Sec8` gap was not purely contour memorization.
- **However, `MLP` degrades sharply on continuous localization (`PE/R`), `OOD_thick` `2-class`, low-SNR `opp8`, and overfitting gap:**
  - **`train → val` `Sec8` overfitting gap (`68 dB`, `Regime S`):** `MLP` **`+21.0 pp` (`opp8`: `0.983→0.773`) / `+22.0 pp` (`skip5`: `1.000→0.780`)** vs `CircCNN_tiny` **`+6.7 pp` (`0.810→0.743`) / `+10.6 pp` (`0.856→0.750`)** (`2.1–3.1×` tighter).
  - **`PE/R` median (`CircCNN_tiny` wins by `1.25–2.89×` EVERYWHERE):**
    - `68 dB opp8 M`: `ID 0.087 vs 0.187` (`2.15×`), `OOD_shape 0.101 vs 0.183` (`1.81×`), **`OOD_thick 0.112 vs 0.324` (`2.89×`)**.
    - `68 dB skip5 M`: `ID 0.084 vs 0.123`, `OOD_shape 0.102 vs 0.128`, **`OOD_thick 0.138 vs 0.254` (`1.84×`)**.
  - **`2-class Clot vs Cond` on `test_OOD_thick` (`68/75 dB`):** `CircCNN_tiny` holds **`0.993–1.000`**, while `MLP` drops to **`0.840–0.854` (`S`) / `0.889–0.927` (`M`)**.
  - **Low-SNR `60 dB` `opp_unique_d8`:** `CircCNN_tiny` beats `MLP` even on `Sec8` (`S`: `ID 0.489 vs 0.465`, `OOD_shape 0.539 vs 0.512`, `OOD_thick 0.466 vs 0.441`; `M`: `0.467 vs 0.440`, `0.529 vs 0.510`, `0.481 vs 0.459`).

### (b) Does `Regime M` (multi-anatomy training) close the `OOD_shape` and `actual_OOD_Spec` gap?
- **YES — major gain on `actual_OOD_Spec` at `val`-locked `Spec>=0.95` threshold, plus consistent gains on `OOD_shape` `Sec8`/`PE/R` and `OOD_thick` `PE/R`/`2-cls`:**
  - `68 dB opp8` `actual_spec` (`S → M`): `CircCNN_tiny` `OOD_shape 0.904→0.941`, **`OOD_thick 0.881→0.949`** (`+6.8 pp`).
  - `68 dB skip5` `actual_spec` (`S → M`): `MLP` `OOD_shape 0.892→0.956`, **`OOD_thick 0.891→0.952`**; `CircCNN_tiny` `0.913→0.946`, `0.886→0.939`.
  - `75 dB opp8` `actual_spec` (`S → M`): `CircCNN_tiny` `OOD_shape` **`0.816→0.939`** (`+12.3 pp`), `OOD_thick` **`0.677→0.821`** (`+14.4 pp`).
  - `75 dB skip5` `actual_spec` (`S → M`): `CircCNN_tiny` `OOD_shape 0.838→0.905`, `OOD_thick` **`0.676→0.842`** (`+16.6 pp`); `MLP` `0.820→0.901`, `0.802→0.909`.
  - **Residual ceiling:** At `75 dB`, `OOD_thick` `actual_spec` still sits below `0.95` (`0.821–0.909` neural; `0.245–0.440` linear `LogReg`/`TinyGN`) because fixed `H0` `P⊥` only suppresses `OOD_thick` jitter by `2.7–2.8×` vs `8.5–8.6×` on `test_ID`.

### (c) Which model wins on unseen anatomies under `<= 24 KiB` (`ESTIMATED_INT8_BYTES`)?
- **`CircCNN_tiny` (`EquivCircCNN`, `Regime M`) is the clear overall Pareto winner:**
  - **`3,324 B` (`3.25 KiB`)** combined `bin+s8+2cls` (`+1,060 B` `xy` = `4.28 KiB` total; **`5.3×` smaller** than `MLP` on `opp8`, **`7.0×` smaller** on `skip5`), `25,800` MACs (`bin+s8`).
  - Wins `PE/R` (`1.25–2.89×`), `OOD_thick 2-class` (`0.997–1.000`), `60 dB opp8 Sec8`, `68/75 dB opp8 OOD_shape Sec8` (`0.759/0.845`), and overfitting gap (`2–3×` smaller).
  - Negligible `fp32 → int8_sim` delta (`|ΔSec8| <= 0.017`, `|ΔPE/R| <= 0.012`, `|ΔAUROC| <= 0.000`, `|Δbal2| <= 0.001`).
- **`TinyGN_grid96_k12` (`4.22 KiB` `opp8`, `6.47 KiB` `skip5`):** Confirms Poin 4A/4B **`λ_rel >= 10` operating rule** — `L-curve` picks `20.7–35.7` on `opp8` (matching/beating `λ=10`), but drops to `2.34–4.03` on `skip5 @ 75 dB` and degrades (`OOD_shape Sec8 0.453→0.370–0.417`). Still lags neural models on 4-layer nonlinear localization (`PE/R 0.282–0.366`).

---

## 3. Compact Verified Results Tables (`fp32`, `N_MC=20`, [`expB_all_splits_metrics.csv`](results/expB_all_splits_metrics.csv))

### TinyML Footprint Budget ([`expB_tinyml_budget_and_quant.csv`](results/expB_tinyml_budget_and_quant.csv))

| Protocol | Model | `bin` (B) | `s8` (B) | `2cls` (B) | `xy` (B) | Combined `bin+s8+2cls` (B / KiB) | MACs (`bin+s8[+2cls]`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `opp_unique_d8` | `MLP` | 7,068 | 7,236 | 3,228 | 5,364 | 17,532 (17.12 KiB) | 16,544 |
| `opp_unique_d8` | `CircCNN_tiny` | 1,108 | 1,108 | 1,108 | 1,060 | **3,324 (3.25 KiB)** | 25,800 (`bin+s8`) |
| `opp_unique_d8` | `TinyGN_grid96_k12` | — | — | — | 4,324 | 4,324 (4.22 KiB) | 3,456 |
| `skip5_d6` | `MLP` | 9,948 | 10,116 | 3,156 | 6,604 | 23,220 (22.68 KiB) | 22,424 |
| `skip5_d6` | `CircCNN_tiny` | 1,108 | 1,108 | 1,108 | 1,060 | **3,324 (3.25 KiB)** | 25,800 (`bin+s8`) |
| `skip5_d6` | `TinyGN_grid96_k12` | — | — | — | 6,628 | 6,628 (6.47 KiB) | 5,760 |

*Note:* `CircCNN_tiny` `bin+s8+2cls` uses separate unshared backbones; sharing the conv trunk reduces MACs further. `MLP skip5` `bin+s8+xy` would exceed `24 KiB`.

### `SNR = 68 dB` (`opp_unique_d8` & `skip5_d6`, `Regime S` vs `M`)

| Proto | Model | Reg | `Sec8` `tr/va/ID/sh/th/r1/ro` | `PE/R` `ID/sh/th` | `Spec` `ID/sh/th` | `2cls` `OOD_th` |
|---|---|---:|---|---|---|---|
| `opp8` | `LogReg_Ridge` | S | `0.619/0.513/0.463/0.476/0.435/0.415/0.438` | `0.332/0.303/0.412` | `0.953/0.900/0.584` | `0.895` |
| `opp8` | `LogReg_Ridge` | M | `0.618/0.423/0.449/0.445/0.442/0.440/0.415` | `0.339/0.281/0.402` | `0.988/0.965/0.679` | `0.940` |
| `opp8` | `TinyGN_damped10` | M | `0.427/0.403/0.450/0.422/0.354/0.435/0.463` | `0.323/0.366/0.438` | `0.954/0.908/0.731` | `N/A` |
| `opp8` | `MLP` | S | `0.983/0.773/0.731/0.735/0.622/0.698/0.725` | `0.160/0.191/0.380` | `0.923/0.886/0.883` | `0.851` |
| `opp8` | `MLP` | M | `0.922/0.647/0.726/0.725/0.611/0.710/0.752` | `0.187/0.183/0.324` | `0.936/0.895/0.895` | `0.915` |
| `opp8` | `CircCNN_tiny` | S | `0.810/0.743/0.724/0.746/0.634/0.720/0.699` | **`0.093/0.122/0.149`** | `0.942/0.904/0.881` | **`0.993`** |
| `opp8` | `CircCNN_tiny` | M | `0.816/0.627/0.694/`**`0.759/0.651/0.748`**`/0.674` | **`0.087/0.101/0.112`** | **`0.956/0.941/0.949`** | **`0.997`** |
| `skip5` | `LogReg_Ridge` | S | `0.759/0.490/0.455/0.436/0.408/0.464/0.443` | `0.323/0.308/0.430` | `0.978/0.898/0.525` | `0.902` |
| `skip5` | `TinyGN_damped10` | M | `0.473/0.423/0.485/0.435/0.374/0.422/0.510` | `0.305/0.340/0.380` | `0.991/0.930/0.654` | `N/A` |
| `skip5` | `MLP` | S | `1.000/0.780/0.774/0.791/0.685/0.737/0.794` | `0.111/0.160/0.293` | `0.957/0.892/0.891` | `0.840` |
| `skip5` | `MLP` | M | `0.967/0.723/`**`0.782/0.824`**`/0.659/`**`0.811/0.761`** | `0.123/0.128/0.254` | **`0.983/0.956/0.952`** | `0.889` |
| `skip5` | `CircCNN_tiny` | S | `0.856/0.750/0.725/0.775/0.634/0.735/0.738` | **`0.077/0.106/0.155`** | `0.942/0.913/0.886` | **`0.995`** |
| `skip5` | `CircCNN_tiny` | M | `0.879/0.693/0.711/0.792/`**`0.669`**`/0.746/0.744` | **`0.084/0.102/0.138`** | `0.969/0.946/0.939` | **`0.999`** |

*(Full `60 dB`, `75 dB`, `int8_sim`, `TinyGN_lcurve`, and `MAE°` rows live in [`expB_all_splits_metrics.csv`](results/expB_all_splits_metrics.csv).)*

---

## 4. `AGENTS.md` Too-Good-To-Be-True Gate Findings

1. **`r_min` parity confirmed (`test_ID <= val`):** Fixing `ρ_min = 0.15` across ALL splits completely eliminated `Phase 3C`'s artificial `test_ID > val` inflation on `Regime S` (`opp8 MLP`: `val=0.773 → ID=0.731`; `skip5 MLP`: `val=0.780 → ID=0.774`).
2. **Important `Exp C` blind-SVD `rank1_detrend` catch ([`expC_drift_check.csv`](results/expC_drift_check.csv)):** Calling `rank1_detrend(d_i)` with **`cal_frames=None`** on a mixed lesion-rich batch (`120` strong lesions + `60` nulls) at `75 dB` (`drift 2σ = 0.036%` vs lesion `0.03–0.20%`) caused `u_1` to latch onto the **dominant lesion dipole** rather than drift, degrading `AUROC` (`1.000 → 0.713–0.853`) and `Sec8` (`0.784 → 0.516–0.700` `opp8 M`). **Rule:** `rank1_detrend` MUST use **drift-dominated `cal_frames`** (null/baseline frames), NEVER blind batch-SVD on lesion-rich high-SNR batches.
3. **Remaining limitations:** `2D_4LAYER_CEM_HZ_1M` lacks 3D axial spreading and realistic `3888381` skull/CSF irregularity; `TinyGN` `2-class` phase readout omitted (`N/A`); `test_OOD_thick` `actual_spec` still falls below `0.95` at `75 dB` (`0.821–0.909`) under fixed `H0` `P⊥`.
4. **Next step:** Promote `Regime M` multi-anatomy training + **`CircCNN_tiny`** evaluation to multi-anatomy 3D heads (and re-run `Opsi C` `OOD` specificity calibration with thickness/adaptive `P⊥` + `cal_frames`-fitted `rank1_detrend`).

## 5. Artifacts

- Scripts: [`anatomy_common.py`](scripts/anatomy_common.py), [`step0_probe.py`](scripts/step0_probe.py), [`step1_run_experiment.py`](scripts/step1_run_experiment.py), [`step2_plots_and_summary.py`](scripts/step2_plots_and_summary.py)
- Logs & JSON: [`step0_plan.txt`](logs/step0_plan.txt), [`stage3d_multi_anatomy_bias_audit_metrics.json`](results/stage3d_multi_anatomy_bias_audit_metrics.json)
- CSVs: [`expA_splits_meta.csv`](results/expA_splits_meta.csv), [`expB_all_splits_metrics.csv`](results/expB_all_splits_metrics.csv), [`expB_tinyml_budget_and_quant.csv`](results/expB_tinyml_budget_and_quant.csv), [`expB_learning_curves.csv`](results/expB_learning_curves.csv), [`expC_drift_check.csv`](results/expC_drift_check.csv)
- Plots (`734.1 KiB` total): [`exp1_anatomies_and_rmin_parity.png`](plots/exp1_anatomies_and_rmin_parity.png), [`exp2_regimeS_vs_regimeM_generalization.png`](plots/exp2_regimeS_vs_regimeM_generalization.png), [`exp3_learning_curves_and_ood_spec.png`](plots/exp3_learning_curves_and_ood_spec.png), [`exp4_tinyml_24kib_and_drift.png`](plots/exp4_tinyml_24kib_and_drift.png)
