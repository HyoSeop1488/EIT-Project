# Low-Norm / Zero-Input Bias Fix Report (`stage3d_low_norm_bias_fix`)

**Date:** `2026-12-29` | **Branch / `HEAD`:** `feat/step3b-1` @ `af0f01a` (synced with `origin/feat/step3b-1`, clean read-only reuse) | **Seed:** `42` | **Wall time:** `1,551.22 s` (`25.85 min`: prep `122.26 s`, `420` exact-NL 3D FVM solves `739.63 s` [`1.76 s/solve`], `52` `SharedEquivCircCNN(H=8)` fits + eval `670.21 s`) | **Max RSS:** `3,706.9 MiB` (`< 5 GB`) | **`HAS_NUMBA`:** `True` (`single_process_numba_prange`, `fallback_count = 0`, `fit_parity_max_diff = 0.0`).

> **Scope & Provenance Labels:** `3D_PARAMETRIC_4LAYER_FVM_CEM` | `VOXEL_SPACING_5.0MM` | **`3888381_MSH_NOT_PRESENT_LOCALLY`** | `SYNTHETIC_MULTI_ANATOMY_PROXIES` | `DESKTOP_CPU_TIMING_ONLY` | Zero repo mutations outside `eit_audit/stage3d_low_norm_bias_fix/` | Zero `.npz`/`.pt`/`.pkl`/`.msh`/`.pdf` dumps.

---

## 1. Key Pre-Run Source-Code Catch & `C0` Reproduction

Inspecting [`src/circ_cnn_shared.py`](../../src/circ_cnn_shared.py) (line `834`) and [`opsiC_common.py`](../stage3d_opsiC_pperp_spec_cal_circcnn/scripts/opsiC_common.py) (line `448`) before running showed that **`SharedEquivCircCNN.fit()` ALREADY applies `1:1` balanced binary BCE weighting on `M_train` (`pos_weight_bin = n_neg / n_pos = 400 / 1200 = 1/3`)**; only `M_val` `best_val_loss` checkpointing used `pos_weight_bin = 1.0` (`4:1` pos:neg).

Therefore, `C1` was split cleanly into:
- **`C1a_unweighted_3to1`** (`78 dB` counterfactual): true unweighted `3:1` BCE (`pos_weight_bin = 1.0` on `M_train` & `M_val`) to measure the exact `ln(3) = +1.0986` prior shift.
- **`C1b_bal_train_val`** (`71` & `78 dB`): `1:1` balanced BCE on **both** `M_train` and `M_val` checkpointing.

`C0_baseline` reproduced `cb3ac82` / `af0f01a` to **all 5 decimals** at `78 dB` (`opp_unique_d8 H0_r32`: `val_th_95=0.18098`, `ID Spec=0.18750`, `AUROC=0.98221`, `logit(0)=+1.9977`, `p0=0.88056`; `opp_unique_d8 Ens_M_r32`: `0.10726`, `0.94875`, `0.99985`, `+1.2628`, `0.77950`; `skip5_d6 H0_r32`: `0.26087`, `0.08500`, `0.96708`, `+3.2467`, `0.96256`; `skip5_d6 Ens_M_r32`: `0.10972`, `0.93375`, `0.99998`, `+0.6353`, `0.65369`). White-noise probe uses `n = 200` (vs `n = 100` in `af0f01a`).

*Unique pool sizes: `M_train` `1,200` anom / `400` orig null (`+81` WN-aug anchors in `C2..C5` = `20.25%` of orig nulls: `27` each of `scale ∈ {0.0, 0.25, 0.5}` + matching white noise), `M_val` `400` / `100` (exact-NL nulls), `test_ID` `60` / `40`, `test_OOD_shape` `60` / `40`, `test_OOD_thick` `60` / `60`, `N_MC=20`. Chance baselines: `AUROC=0.500`, `2-cls=0.500`, `Sec8=0.125`, `Quad4=0.250`.*

---

## 2. Executive Comparison (`78 dB` Primary & `71 dB` Control)

### `78 dB` (`val_th_95` and `shape_max95_Mval` [`_s`], [`bias_fix_summary.csv`](results/bias_fix_summary.csv))

| Proto / `P⊥` | Variant | `ep` | `logit(0)` | `P(x=0)` | `wnFPR_v` | `wnFPR_s` | `ID_Sp_v` | `ID_Sp_s` | `Th_AUC` | `Th_Rc_s` | `Th_S8` | `Th_PE` | `Th_b2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `opp8 / H0_r32` | `C0_baseline` | `9` | `+1.9977` | `0.88056` | `0.985` | `0.475` | `0.18750` | `0.79375` | `0.98235` | `0.93583` | `0.5775` | `0.2285` | `0.9655` |
| `opp8 / H0_r32` | `C1a_unweighted_3to1` | `9` | `+2.7384` | `0.93926` | `1.000` | `0.845` | `0.07500` | `0.46500` | `0.97717` | `0.95417` | `0.5483` | `0.2167` | `0.9603` |
| `opp8 / H0_r32` | `C1b_bal_train_val` | `8` | `+1.8291` | `0.86165` | `0.965` | `0.535` | `0.22000` | `0.74125` | `0.98006` | `0.94250` | `0.5642` | `0.2252` | `0.9672` |
| `opp8 / H0_r32` | `C2_wn_null_aug` / `C3` | `11` | `+1.4300` | `0.80691` | `0.895` | `0.435` | `0.30875` | `0.77750` | `0.99162` | `0.95417` | `0.5417` | `0.2326` | `0.9595` |
| `opp8 / H0_r32` | `C4_wn_plus_std` | `8` | `+0.5062` | `0.62392` | `0.785` | `0.520` | `0.37875` | `0.59000` | `0.98967` | `0.96667` | `0.5492` | `0.2407` | `0.9346` |
| `opp8 / H0_r32` | `C5_bal_wn_plus_std` | `7` | `−0.2428` | `0.43960` | `0.810` | `0.440` | `0.37625` | `0.67875` | `0.98535` | `0.93583` | `0.5342` | `0.2318` | `0.9363` |
| `opp8 / Ens_M_r32` | `C0_baseline` / `C1b` | `10` | `+1.2628` | `0.77950` | `0.570` | `0.170` | `0.94875` | `0.97375` | `0.99983` | `0.96917` | `0.6375` | `0.2176` | `0.9862` |
| `opp8 / Ens_M_r32` | `C1a_unweighted_3to1` | `10` | `+2.2226` | `0.90226` | `0.865` | `0.460` | `0.90375` | `0.96500` | `0.99993` | `0.98833` | `0.6033` | `0.2133` | `0.9819` |
| `opp8 / Ens_M_r32` | `C2_wn_null_aug` / `C3` | `9` | `+0.5197` | `0.62709` | `0.735` | `0.220` | `0.94500` | `0.98000` | `0.99951` | `0.97417` | `0.6267` | `0.2064` | `0.9785` |
| `opp8 / Ens_M_r32` | **`C4` / `C5` (`+std`)** | `6` | **`−1.9739`** | **`0.12197`** | **`0.075`** | **`0.010`** | **`0.95375`** | **`0.97125`** | `0.99592` | `0.90083` | `0.6025` | `0.2230` | `0.9431` |
| `skip5 / H0_r32` | `C0_baseline` / `C1b` | `9` | `+3.2467` | `0.96256` | `1.000` | `0.950` | `0.08500` | `0.25250` | `0.97501` | `0.95083` | `0.5792` | `0.2253` | `0.9776` |
| `skip5 / H0_r32` | `C1a_unweighted_3to1` | `14` | `+5.4876` | `0.99588` | `1.000` | `1.000` | `0.09500` | `0.16875` | `0.99143` | `0.98000` | `0.5583` | `0.2176` | `0.9845` |
| `skip5 / H0_r32` | `C2_wn_null_aug` / `C3` | `11` | `+2.5141` | `0.92512` | `0.945` | `0.785` | `0.17625` | `0.36750` | `0.97650` | `0.94833` | `0.5767` | `0.2168` | `0.9647` |
| `skip5 / H0_r32` | `C4` / `C5` (`+std`) | `9` | `+0.2449` | `0.56091` | `0.770` | `0.430` | `0.46125` | `0.72875` | `0.95456` | `0.88500` | `0.5808` | `0.2190` | `0.9526` |
| `skip5 / Ens_M_r32` | `C0_baseline` / `C1b` | `11` | `+0.6353` | `0.65369` | `0.845` | `0.605` | `0.93375` | `0.95250` | `0.99867` | `0.99167` | `0.5983` | `0.2202` | `0.9810` |
| `skip5 / Ens_M_r32` | `C1a_unweighted_3to1` | `11` | `+3.3302` | `0.96545` | `0.840` | `0.415` | `0.93750` | `0.97375` | `0.99968` | `0.96583` | `0.6267` | `0.1996` | `0.9750` |
| `skip5 / Ens_M_r32` | `C2_wn_null_aug` / `C3` | `11` | `+0.6887` | `0.66567` | `0.515` | `0.410` | `0.89375` | `0.91500` | `0.99726` | `0.98000` | `0.6233` | `0.1831` | `0.9923` |
| `skip5 / Ens_M_r32` | **`C4` / `C5` (`+std`)** | `8` | `+0.2197` | `0.55469` | `0.200` | **`0.020`** | **`0.93625`** | **`0.97875`** | `0.99789` | `0.87750` | `0.6192` | `0.1935` | `0.9405` |

*(Where `C2`/`C3` or `C4`/`C5` are grouped, `best_ep` and all metrics were bit-identical. At `71 dB` control: `Ens_M_r32 C0` hits `wnFPR_v = 0.140/0.090` [`wnFPR_s = 0.035/0.065`], `ID_Sp_v = 0.925/0.960`, `Th_AUC = 0.9812/0.9808`; `C4/C5` keeps `Th_AUC = 0.9690–0.9767` and `Th_b2 = 0.9155–0.9310` vs `C0 0.9388–0.9526`. Full `71 dB` & `test_OOD_shape` rows are in [`bias_fix_summary.csv`](results/bias_fix_summary.csv).)*

**`M_train → M_val` generalization gaps (`Ens_M_r32`, `78 dB`):** `C0` `Sec8` `0.8567→0.7500` (`opp8`) / `0.8717→0.7650` (`skip5`); `C4` `0.8058→0.7325` / `0.8425→0.7775` (all `val_loss` best epochs `6–11`). On `test_OOD_shape @ 78 dB`, `Ens_M_r32` `C0/C2/C4` all hold `AUROC >= 0.99952`, `ID/OOD_shape bal2 = 1.000`, and `Sp_s >= 0.96000`.

---

## 3. Direct Answers to Objective Questions (a)–(c)

### (a) How much of positive `logit(0)` comes from `3:1` class imbalance (`C1`) vs norm inversion (`C2`/`C3`)?

- **Class imbalance (`ln(3) = +1.0986`) accounts for `0%` of `C0`'s residual positive `logit(0)`:** `src/circ_cnn_shared.py:834` and `opsiC_common.py:448` **already** train with `pos_weight_bin = n_neg / n_pos = 1/3` (`1:1` balanced BCE). Disabling it (`C1a_unweighted_3to1`) pushes `logit(0)` **higher** on all four `78 dB` cells by **`+0.7407` (`opp8 H0`), `+0.9598` (`opp8 EnsM`), `+2.2409` (`skip5 H0`, `ep 9→14`), and `+2.6949` (`skip5 EnsM`)**.
- **Unbalanced `M_val` checkpointing (`4:1`) is also not the cause:** `C1b_bal_train_val` is bit-identical to `C0` on `3/4` `78 dB` cells (`opp8 H0`: `ep 9→8`, `logit(0): +1.9977→+1.8291`).
- **Norm inversion dominates:** Adding `20.25%` near-zero / white-noise null anchors (`C2_wn_null_aug`, `81` frames) lowers `logit(0)` on `3/4` `78 dB` cells (`opp8 H0`: `−0.5677`, `opp8 EnsM`: `−0.7431`, `skip5 H0`: `−0.7326`; `skip5 EnsM`: `+0.0534`) and shifts the `0.0×` norm-sweep `logit_p50` down across all `4` cells (`−0.56` to `−1.74`), confirming the inverted origin boundary — yet `20%` anchors alone are **insufficient** to suppress `wnFPR_v` below `0.515`.

### (b) Which recipe achieves `white_noise FPR <= 0.05–0.10` and `test_ID Spec >= 0.93` on BOTH `H0_r32` and `Ens_M_r32` without degrading `OOD_thick`?

**None of `C0..C5` passes on `H0_r32 @ 78 dB`.** Even `C4`/`C5` only brings `H0_r32` down to `wnFPR_v = 0.770–0.810` (`wnFPR_s = 0.430–0.520`) and `test_ID Spec = 0.376–0.461` (`val_th_95`) / `0.590–0.729` (`shape_max95_Mval`), because unconstrained ReLU biases cannot cleanly defeat a systematic `M_train_null > M_train_pos` norm inversion under `H0_r32`.

On **`Ens_M_r32 @ 78 dB`**, **`C4_wn_plus_std` / `C5_bal_wn_plus_std`** is the clear best candidate, **with an explicit recall/`2-cls` trade-off**:
- `opp8 Ens_M_r32 C4/C5`: **`wnFPR_v = 0.075`**, **`wnFPR_s = 0.010`**, **`ID_Sp_v = 0.95375`**, **`ID_Sp_s = 0.97125`**, `Th_AUC = 0.99592` (`−0.00391` vs `C0`), `Th_S8 = 0.6025` (`−0.0350`), **`Th_b2 = 0.9431` (`−0.0431`)**, **`Th_Rc_s = 0.90083` (`−0.06834`)**.
- `skip5 Ens_M_r32 C4/C5`: `wnFPR_v = 0.200`, **`wnFPR_s = 0.020`**, **`ID_Sp_v = 0.93625`**, **`ID_Sp_s = 0.97875`**, `Th_AUC = 0.99789` (`−0.00078`), `Th_S8 = 0.6192` (`+0.0208`), `Th_PE = 0.1935` (`−0.0267` better), **`Th_b2 = 0.9405` (`−0.0405`)**, **`Th_Rc_s = 0.87750` (`−0.11417`)**.
- Note: `StandardScaler` (`C4/C5`) reduces `OOD_thick bal2` by **`−0.0405` to `−0.0431`** and `shape_max95_Mval` recall by **`−0.0683` to `−0.1142`** at `78 dB` (and slightly lowers `71 dB` `Th_AUC` by `−0.0045` to `−0.0121` vs `C0`).

### (c) Recommendation for `src/circ_cnn_shared.py` Before `feat/step3b-1 → main` Merge Review

1. **Add a lightweight `audit_zero_and_white_noise_fpr(...)` diagnostic helper** (pure NumPy, zero behavior change to existing API) that logs `logit(0)`, `P(anom | x=0)`, `white_noise_FPR @ val_th_95`, and `white_noise_FPR @ shape_max95_Mval` at the calibrated `snr_db` noise floor so any latent low-norm bias is immediately flagged during training/eval.
2. **Do NOT make `StandardScaler` or `C2_wn_null_aug` mandatory defaults** in `src/circ_cnn_shared.py`: `C2` alone fails to clear `wnFPR_v <= 0.50`, and `StandardScaler` (`C4/C5`) trades **`−4.1..−4.3 pp` `OOD_thick bal2`** and **`−6.8..−11.4 pp` `Th_Rc_s`** at `78 dB` (and `−0.005..−0.012` `Th_AUC` at `71 dB`). Keep `C0` (`pos_weight_bin = n_neg/n_pos`, `normalize_l2 = False`) as the backward-compatible default, optionally exposing `val_balance_bin: bool = False` if desired (minor impact).
3. **Require `Ens_M_r32` + `shape_max95_Mval` + a runtime energy-floor gate** (`||P⊥ x||_2` vs calibrated `σ_white`, rejecting ultra-low-energy frames before neural triage — `NOT_YET_TESTED` in code) rather than relying on `SharedEquivCircCNN` alone to handle `0×`/ultra-low-jitter inputs. Keep `H0_r32` strictly as a diagnostic control (never a deployment projector).

---

## 4. Artifacts (`543.1 KiB` PNGs, zero `.npz`/`.pt`/`.pkl`/`.msh`/`.pdf`)

- [`plots/fix1_zero_bias_and_norm_sweep.png`](plots/fix1_zero_bias_and_norm_sweep.png) (`340.1 KiB`)
- [`plots/fix2_spec_recall_and_ood_tradeoff.png`](plots/fix2_spec_recall_and_ood_tradeoff.png) (`202.9 KiB`)
- [`results/bias_fix_summary.csv`](results/bias_fix_summary.csv) (`572` data rows)
- [`results/bias_fix_norm_sweep.csv`](results/bias_fix_norm_sweep.csv) (`264` data rows)
- [`results/bias_fix_saved_logits.csv`](results/bias_fix_saved_logits.csv) (`mc0` & `n=200` WN summaries @ `78 dB`)
- [`results/stage3d_low_norm_bias_fix_metrics.json`](results/stage3d_low_norm_bias_fix_metrics.json)
- [`scripts/run_bias_fix.py`](scripts/run_bias_fix.py), [`scripts/make_bias_fix_plots.py`](scripts/make_bias_fix_plots.py), [`logs/run_bias_fix.log`](logs/run_bias_fix.log)
