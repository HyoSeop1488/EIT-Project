# Opsi C — Cross-Thickness `P⊥`, `OOD_thick` Specificity Calibration, `CircCNN_shared` & `cal_frames` `rank1_detrend`

**Scope & Honesty Labels:** `2D_4LAYER_CEM_HZ_1M`, `SYNTHETIC_MULTI_ANATOMY_PROXIES`, `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`; `hem_clot` uses `sigma=0.07942 S/m` (`Yang 2016/2017`) and `eps_r=5000.0` (`PARAMETRIC_PLACEHOLDER`); `gbm`/`edema` remain `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK` (cross-species sensitivity context: `APPROX_DIGITIZED`, `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET`, `PARAMETRIC_MIXING_BRACKET`).
**Reproducibility:** `SEED=42`, `HEAD=005b9e1` (`feat/step3b-1`; prompt referenced `805b9e1`, verified actual `HEAD` is `005b9e1`), wall time **`1465.2 s` (`24.42 min`)** (`gen=256.4 s`, `P⊥=47.5 s`, `Exp2+3=1092.7 s`), `N_MC=20` for **both** `fp32` and `int8_sim`.

## 0. Anti-Leakage & Verification Gate (`AGENTS.md` §6)

- **Disjoint splits:** `M_train=24` shapes (`1,350` les / `450` null, coarse), **`M_val=12` shapes** (`400` les / `200` null, coarse), `test_ID=1` (`H0_fine`, `120/80`), `test_OOD_shape=8` (`fine`, `120/80`), `test_OOD_thick=6` (`fine`, `80/80`), `test_OOD_rot=3` (`fine`, `80/40`). Zero overlapping `shape_id`s; `min test<->train/val lesion dist = 1.501 mm`; matched `ρ ∈ [0.15, 0.72]` across **all** splits.
- **Fit strictly on `train`/`val`:** `P⊥` suite, `StandardScaler`, `C`/`α`, Ridge baseline-norm calibrators, early stopping (`best_val_loss`), and all specificity thresholds (`val_th_95`, `conformal_95`, `shape_max95_Mval`) use zero `test_*` information.
- **`SharedEquivCircCNN` preflight checks:** `eq_bin_1el=0.000e+00`, `eq_2cls_1el=0.000e+00`, `eq_s8_2el=2.776e-17`, `eq_xy_1el=5.898e-17`, `eq_opp8_antipar=0.000e+00`, central FD grad max **`1.472e-06`** (`< 1e-5`).
- **Chance baselines:** `AUROC=0.500`, `2-class bal=0.500`, `Sec8=0.125`, `Quad4=0.250`.

---

## Executive Answers

### (a) Does `Ens_M` + conformal / `shape_max95` / baseline-norm calibration lift `75 dB OOD_thick` `actual_Spec` to `~0.95` without over-projecting `edema`/`gbm`?
**Yes — specifically with `CircCNN_shared_H8` + `M_val`-selected `Ens_M` + `shape_max95_Mval` (NOT with raw `norm_energy` or `Ens_M_r48`).**
- **Why `Ens_M_r48` is rejected:** On `M_val`, `Ens_M_r48` crashes `gbm`/`edema` retention to **`25.0%` / `27.7%`** (`opp8`) and **`39.0%` / `39.7%`** (`skip5`).
- **`M_val`-only winners (highest `M_val` null suppression with `gbm` & `edema` retention `>= 50%`):**
  - `opp_unique_d8` → **`Ens_M_r32`** (`M_val` supp `11.20×`, `ID` `16.07×`, `OOD_thick` `3.25×`; `M_val` retention `gbm=67.3%`, `edema=71.2%`, `hem_clot=88.6%`).
  - `skip5_d6` → **`Ens_M_soft_e995`** (`eff_rank=39.54`, `M_val` supp `15.14×`, `ID` `17.56×`, `OOD_thick` `5.21×`; `M_val` retention `gbm=50.9%`, `edema=52.8%`, `hem_clot=77.8%`).
- **Calibration comparison @ `75 dB` (`CircCNN_shared_H8`, `actual_Spec` / `R@th`):**

| Protocol | `P⊥` | Method (`M_val` only) | `ID` Spec | `OOD_shape` Spec | **`OOD_thick` Spec (`R`)** | `OOD_rot` Spec |
|---|---|---|---:|---:|---:|---:|
| `opp_unique_d8` | `H0_r24` | `val_th_95` | 0.966 | 0.921 | 0.921 (0.999) | 0.955 |
| `opp_unique_d8` | `Ens_M_r32` | `val_th_95` | 0.939 | 0.914 | 0.917 (0.999) | 0.938 |
| `opp_unique_d8` | `Ens_M_r32` | `conformal_95` | 0.939 | 0.915 | 0.917 (0.999) | 0.938 |
| `opp_unique_d8` | `Ens_M_r32` | `baseline_norm_cal` | 0.940 | 0.917 | 0.915 (0.999) | 0.941 |
| `opp_unique_d8` | `Ens_M_r32` | **`shape_max95_Mval`** | **0.972** | **0.956** | **0.952 (0.999)** | **0.974** |
| `skip5_d6` | `H0_r24` | `val_th_95` | 0.927 | 0.911 | 0.854 (0.999) | 0.930 |
| `skip5_d6` | `Ens_M_soft_e995` | `val_th_95` | 0.923 | 0.931 | 0.918 (0.997) | 0.911 |
| `skip5_d6` | `Ens_M_soft_e995` | `conformal_95` | 0.923 | 0.934 | 0.922 (0.997) | 0.915 |
| `skip5_d6` | `Ens_M_soft_e995` | `baseline_norm_cal` | 0.927 | 0.921 | 0.926 (0.997) | 0.916 |
| `skip5_d6` | `Ens_M_soft_e995` | **`shape_max95_Mval`** | **0.974** | **0.974** | **0.964 (0.992)** | **0.969** |

- **Raw `norm_energy` fails `OOD_thick`:** `val_th_95` / `conformal_95` / `baseline_norm_cal` yield `actual_Spec = 0.309–0.476` on `H0_r24`..`Ens_M_r32` (and `0.833–0.906` only with over-projecting `Ens_M_r48`). Baseline-norm linear extrapolation under-predicts extreme out-of-bracket variance despite strong in-bracket correlations (`log_norm_V2 r_skull=+0.482`, `mean_phase_V2V1 r_skull=-0.675`, `cv_abs_V2 r_scalp=-0.785`).
- **Caveat on `bal2=1.000` / `AUROC=1.000` @ `75 dB`:** Reflects 2D unit-depth (`h_z=1 m`) CEM without 3D axial attenuation (`14–20×`). At `60 dB OOD_thick`, `CircCNN_shared_H8` drops realistically to `AUROC=0.937` (`opp8`) / `0.930` (`skip5`), `Sec8=0.498` / `0.419`.

![Exp 1A](plots/exp1_pperp_retention_vs_null_supp.png)
![Exp 1B](plots/exp1_ood_spec_calibration_75db.png)

---

### (b) Does `CircCNN_shared` match `CircCNN_unshared_cond` while staying `<= 24 KiB` AND `<= 35k MACs` worst-case?
**Yes on `bytes`, `MACs`, `AUROC`, `Sec8`, `2-cls`, and `OOD_thick` `actual_Spec` — with a modest `PE/R` trade-off (`+0.03–0.05 R` at `H8`, narrowed at `H12`).**

| Model | Heads | `ESTIMATED_INT8_BYTES` | Worst-case MACs | Exp MACs (`5%` FPR) | `<=24 KiB` | `<=35k MACs` |
|---|---|---:|---:|---:|:---:|:---:|
| `CircCNN_unshared_cond` | `3 (bin+s8+2cls)` | `3,324 B` (`3.25 KiB`) | `38,224` | `13,714.0` | YES | **NO** |
| **`CircCNN_shared_H8`** | `3 (bin+s8+2cls)` | **`1,524 B` (`1.49 KiB`)** | **`13,648`** | `12,485.2` | **YES** | **YES** |
| **`CircCNN_shared_H8`** | `4 (+xy)` | **`1,684 B` (`1.64 KiB`)** | **`14,928`** | `12,549.2` | **YES** | **YES** |
| **`CircCNN_shared_H12`** | `4 (+xy)` | **`2,500 B` (`2.44 KiB`)** | **`24,528`** | `21,115.6` | **YES** | **YES** |

- **Accuracy @ `75 dB` (`opp8 Ens_M_r32`, `fp32`, `train→val→ID→OOD_shape→OOD_thick`):**
  - `CircCNN_shared_H8`: `Sec8` = `0.921 → 0.790 → 0.808 → 0.748 → 0.709`; `PE/R` = `0.094/0.124/0.153`; `OOD_thick actual_Spec` = **`0.917`**.
  - `CircCNN_unshared_cond`: `Sec8` = `0.887 → 0.802 → 0.820 → 0.776 → 0.733`; `PE/R` = `0.062/0.084/0.100`; `OOD_thick actual_Spec` = `0.694` (`+22.4 pp` lower than shared!).
  - **`TinyGN_damped10` (`4,324 B` `opp8`):** `OOD_thick` `AUROC=0.778` (`opp8`) / `0.971` (`skip5`), `Sec8=0.453` / `0.590`.
- **Exact CSV-backed `fp32 → int8_sim` deltas (`N_MC=20` for both):**
  - `CircCNN_shared_H8`: `max_all` `|ΔAUROC|=0.00076`, `|ΔSec8|=0.00438`, `|ΔPE/R|=0.00284`, `|Δbal2|=0.00125` (`75 dB win_pperp`: `0.00002` / `0.00333` / `0.00284` / `0.00000`).
  - `CircCNN_shared_H12`: `max_all` `0.00018` / `0.00438` / `0.00135` / `0.00062`.
  - `CircCNN_unshared_cond`: `max_all` `0.00024` / `0.00687` / `0.00213` / `0.00062`.
  - `TinyGN_damped10`: `max_all` `|ΔSec8|=0.00833`, `|ΔPE/R|=0.00340`.

![Exp 2](plots/exp2_circcnn_shared_pareto_and_int8.png)

---

### (c) Does `cal_frames`-fitted `rank1_detrend` fully fix Opsi B's blind-SVD trap (`α = 0, 2×, 4×`)?
**Yes — completely, both `post_pperp` and `pre_pperp`, even with just `K=8` disjoint null drift frames.**
- True rank-1 session drift (`emp_mean_r` at `α=4.0×`: `+0.7150` `post_pperp`, `+0.8596` `pre_pperp`, matching `19934632`'s `+0.740..+0.830`).
- On `opp_unique_d8`, `post_pperp`, `75 dB`, `test_OOD_thick` (`CircCNN_shared_H8`):
  - `α = 0×`: `raw` `AUROC=0.9993`, `Sec8=0.7119`, `bal2=1.0000` vs **`blind_cal_None`** `AUROC=0.5796`, `Sec8=0.3187`, `bal2=0.5000` (`|cos|=0.0066`) vs **`cal_K8`** `AUROC=0.9993`, `Sec8=0.7069`, `bal2=1.0000`.
  - `α = 4×`: `raw` `AUROC=0.9578`, `Sec8=0.5856`, `PE/R=0.2026` vs **`blind_cal_None`** `AUROC=0.5891`, `bal2=0.5000` vs **`cal_K8` / `cal_K32`** `AUROC=0.9998 / 0.9999`, `Sec8=0.7144 / 0.7163`, `|cos|=0.9949 / 0.9989`.
- On `skip5_d6`, `post_pperp`, `75 dB`, `test_OOD_thick`, `α = 4×`: `raw` `actual_Spec` collapses `0.913 → 0.284` (`AUROC 0.772`); `cal_K8` restores `actual_Spec=0.917`, `AUROC=0.996`, `bal2=1.000`.
- *Subtle note:* At `68 dB opp8 OOD_shape α=4×`, `blind_cal_None` accidentally locks onto drift (`|cos|=0.9975`) only because drift exceeded lesion norm; across `α=0/2×` and `75 dB`, `blind_cal_None` destroys `bal2` to `~0.50`. Always pass disjoint drift-dominated `cal_frames`!

![Exp 3](plots/exp3_rank1_cal_frames_recovery.png)

---

### (d) Does `opp_unique_d8` hold multi-anatomy 2D parity vs `skip5_d6`?
**Yes for `CircCNN_shared_H8` (matches or outperforms `skip5_d6` at `2×` frame rate); NO for linear `TinyGN_damped10`.**
- `CircCNN_shared_H8` (`winning P⊥`): `opp8` beats `skip5` on `OOD_shape` / `OOD_thick` `Sec8` at **`60 dB`** (`0.427/0.498` vs `0.364/0.419`), **`68 dB`** (`0.629/0.608` vs `0.548/0.564`), and **`75 dB`** (`0.748/0.709` vs `0.718/0.696`), with `ID 75 dB = 0.808 vs 0.784`.
- **`TinyGN_damped10`** still favors `skip5_d6` (`75 dB OOD_thick`: `AUROC 0.971 vs 0.778`, `Sec8 0.590 vs 0.453`).
- **Scope boundary:** Because this is a **`2D_4LAYER_CEM_HZ_1M`** suite, treat `opp8`-only parity as a **hypothesis for multi-anatomy 3D verification** — do **not** revise the 3D `DUAL_MODE_OPP8_SCREEN_SKIP5_LOC` decision yet!

---

## Proposed Read-Only Guard/Docstring Diff for `src/robust_pperp.py`

*(Proposal only — `src/robust_pperp.py` was **NOT** edited.)*

```diff
--- a/src/robust_pperp.py
+++ b/src/robust_pperp.py
@@ -511,6 +511,7 @@ def rank1_detrend(
     X: np.ndarray,
     *,
     u_axis: Optional[np.ndarray] = None,
     cal_frames: Optional[np.ndarray] = None,
+    allow_blind_batch_svd: bool = True,  # future major: default False
 ) -> Tuple[np.ndarray, np.ndarray]:
     """Blind rank-1 spatial drift projection `X - <X, u> u` (default additive-drift mitigator).
 
     Validated across `opp_unique_d8` & `skip5_d6` (`test_ID`/`test_OOD`, `70/75 dB`) on
     `smooth_dipole_drift` in `stage3d_robust_pperp_faults` Exp D (holding `AUROC` near-flat
     from `alpha=0` to `alpha=4x` where `cm_remove` degrades sharply).
 
+    WARNING (Opsi B/C lesion-dipole trap): Calling `rank1_detrend(X)` with BOTH
+    `u_axis=None` and `cal_frames=None` on a batch containing lesions lets SVD lock onto
+    the lesion-dipole axis (`|cos(u_bl, u_true)|=0.007-0.142`), collapsing `2-class`
+    balanced accuracy to `~0.50` and `AUROC` to `0.58-0.72` at `alpha=0..4x`.
+    Always pass `u_axis` or disjoint drift-dominated `cal_frames` (`K >= 8` null frames).
+
     Drift axis priority:
       1. Caller-supplied `u_axis` (real unit vector of shape `(M,)`).
       2. Leading right singular vector of `[Re(cal_frames); Im(cal_frames)]`.
       3. Leading right singular vector of `[Re(X); Im(X)]` (requires batch `N >= 2`).
 
     Returns `(X_detrended, u_unit)`.
     """
@@ -534,6 +542,13 @@ def rank1_detrend(
     else:
+        if not allow_blind_batch_svd:
+            raise ValueError(
+                "rank1_detrend blind batch SVD disabled; pass u_axis or disjoint null cal_frames (K >= 8)."
+            )
         if X2.shape[0] < 2:
             raise ValueError("rank1_detrend requires u_axis, cal_frames, or batch size N >= 2")
+        import warnings
+        warnings.warn(
+            "rank1_detrend called without u_axis/cal_frames; blind SVD may remove lesion-dipole signal.",
+            UserWarning, stacklevel=2,
+        )
         M_svd = np.vstack([np.real(X2), np.imag(X2)]) if is_cplx else X2.astype(np.float64)
         _, _, vh = np.linalg.svd(M_svd, full_matrices=False)
         u = vh[0].astype(np.float64)
```

## Remaining Limitations & Next Pure-EIT Step

1. `2D_4LAYER_CEM_HZ_1M` only — next step is a **multi-anatomy 3D FVM** check evaluating `CircCNN_shared_H8` (`<= 24 KiB`, `<= 35k MACs`), `Ens_M_*` + `shape_max95`, and `opp8` vs `skip5` beyond the single `3888381` MRI head.
2. `bal2=1.000` / `AUROC=1.000` @ `75 dB` reflect 2D unit-depth SNR headroom and fixed `hem_clot` `ε_r=5000.0` (`PARAMETRIC_PLACEHOLDER`).
3. `CircCNN_shared_H8` still shows a `train→val` `Sec8` generalization gap (`+13.1 pp` `opp8`, `+7.6 pp` `skip5` @ `75 dB`) due to `24` `M_train` shapes and `12` disjoint variable-thickness `M_val` shapes.
4. `baseline_norm_cal` extrapolates poorly on `OOD_thick` `norm_energy` outside `M_train`'s thickness range; `shape_max95_Mval` on `CircCNN_shared` probability is the verified winner (note `n_shapes=12` finite-sample variance).
