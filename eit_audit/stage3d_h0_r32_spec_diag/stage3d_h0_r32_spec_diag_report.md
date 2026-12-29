# Diagnostic Report: `H0_r32 @ 78 dB test_ID` Specificity Collapse (`stage3d_h0_r32_spec_diag`)

**Date:** `2026-12-29` | **Branch / `HEAD`:** `feat/step3b-1` @ `6e1456a` (clean read-only reuse; local `origin/feat/step3b-1` ref is at `7a272f1` — `cb3ac82` and `6e1456a` not yet pushed) | **Seed:** `42` | **Wall time:** `1,543.38 s` (`25.72 min`: prep `107.02 s`, `440` exact-NL 3D FVM solves `784.91 s` [`1.78 s/solve`], training/eval `~651 s`) | **Max RSS:** `3,671.6 MiB` (`< 5 GB`) | **`HAS_NUMBA`:** `True` (`single_process_numba_prange`; initial `ProcessPoolExecutor` + `NUMBA_NUM_THREADS=1` attempt was aborted after spotting likely `fork`-after-Numba-`prange` deadlock).

> **Scope & Provenance Labels:** `3D_PARAMETRIC_4LAYER_FVM_CEM` | `VOXEL_SPACING_5.0MM` | **`3888381_MSH_NOT_PRESENT_LOCALLY`** | `SYNTHETIC_MULTI_ANATOMY_PROXIES` | `DESKTOP_CPU_TIMING_ONLY` | Zero repo mutations outside `eit_audit/stage3d_h0_r32_spec_diag/` | Zero `.npz`/`.pt`/`.pkl`/`.msh`/`.pdf` dumps. Note: wall time exceeded the `12–15 min` target because running all `440` exact-NL solves plus `50` `SharedEquivCircCNN` fits in pure NumPy took `25.72 min` single-process to avoid `fork` deadlock; `max_RSS = 3.59 GiB < 5 GB`.

---

## 1. Exact Reproduction of `cb3ac82` (`78 dB`, `val_th_95`, `N_MC=20`)

Reproducing `cb3ac82`'s exact RNG order (prep + item sampling + `nrng` noise streams) using promoted [`src/circ_cnn_shared.py`](../../src/circ_cnn_shared.py) (`SharedEquivCircCNN(24, hidden_ch=8)`, `fit_null_thresholds`, `evaluate_threshold_diagnostics(..., return_raw_scores=True)`) matched `cb3ac82` to **all 5 decimals** on every cell:

| Protocol | Projector | `val_th_95` | `conformal_95` | `shape_max95` | `test_ID Spec` | `test_ID Rec` | `test_ID AUROC` | `logit(0)` | `P(anom\|x=0)` | `white78 FPR` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `opp_unique_d8` | `H0_r32` | `0.18098` | `0.29441` | `0.50824` | **`0.18750`** | `0.99500` | `0.98221` | `+1.9977` | **`0.88056`** | **`0.970`** |
| `opp_unique_d8` | `Ens_M_r32` | `0.10726` | `0.14210` | `0.25002` | `0.94875` | `1.00000` | `0.99985` | `+1.2628` | `0.77950` | `0.640` |
| `skip5_d6` | `H0_r32` | `0.26087` | `0.32813` | `0.53149` | **`0.08500`** | `0.99667` | `0.96708` | `+3.2467` | **`0.96256`** | **`1.000`** |
| `skip5_d6` | `Ens_M_r32` | `0.10972` | `0.11036` | `0.17758` | `0.93375` | `1.00000` | `0.99998` | `+0.6353` | `0.65369` | `0.850` |

*Chance baselines: `AUROC=0.500`, `2-cls=0.500`, `Sec8=0.125`, `Quad4=0.250`. Unique pool sizes: `M_train` `1,200` anom / `400` null (`80` exact-NL paired), `M_val` `400` / `100` (exact-NL nulls), `test_ID` `60` / `40`, `test_OOD_thick` `60` / `60`, `H0_nom_null_exact` `40`, `N_MC=20`.*

---

## 2. Executive Answers — Root Cause & Recommendations

### (a) Exact Verified Root Cause (**PROVEN — Inverted Low-Norm Bias Boundary**)

`H0_r32 @ 78 dB` collapses `test_ID` specificity to `0.18750` (`opp8`) / `0.08500` (`skip5`) because **`SharedEquivCircCNN(H=8)` trained with `normalize_l2=False` learns a strong positive zero-input bias (`P(anom | x=0) = 0.88056` / `0.96256`) and assigns *higher* anomaly probability as `||P⊥ x||_2` shrinks toward the white-noise floor!**

Three independent quantitative proofs from saved logits ([`diag_factor_norms_and_cosines.csv`](results/diag_factor_norms_and_cosines.csv), [`saved_null_and_pos_logits.csv`](results/saved_null_and_pos_logits.csv), [`stage3d_h0_r32_spec_diag_metrics.json`](results/stage3d_h0_r32_spec_diag_metrics.json)):

1. **Norm inversion in `M_train` under `H0_r32 @ 78 dB`:** Mismatched `M_train` nulls sit at median `||P⊥ x||_2 = 0.000390` (`opp8`) / `0.000391` (`skip5`), **higher** than `M_train` lesion medians (`0.000289` / `0.000273`). `M_val` nulls sit at `0.000338` / `0.000333`. By contrast, geometry-matched `test_ID` nulls are crushed by `13.626×` / `13.825×` down to **`0.000148` / `0.000147`**, barely above the `78 dB` white-noise floor (`0.000125` / `0.000126`).
2. **Pure white-noise probe (zero anatomy/electrode residual):** `pure_white_noise_78dB` (`n=100`, `norm_p50=0.000125–0.000126`) hits **`FPR = 0.970` (`opp8`, `prob_p50=0.47194` vs `th=0.18098`)** and **`FPR = 1.000` (`skip5`, `prob_p50=0.84630` vs `th=0.26087`)**.
3. **Monotonic counterfactual norm sweep on `M_val_null` (+ fixed `78 dB` white noise):** Scaling `M_val_null` down from `2.0× → 1.0× → 0.5× → 0.25× → 0.1× → 0.0×` pushes `logit_p50` strictly upward:
   - `opp8 H0_r32`: `−12.4367 → −5.7617 → −2.4487 → −0.8591 → −0.3059 → −0.0582` (`FPR`: `0.00 → 0.05 → 0.27 → 0.74 → 0.92 → 0.94`).
   - `skip5 H0_r32`: `−14.5710 → −6.2146 → −2.1838 → +0.2393 → +1.5045 → +1.7597` (`FPR`: `0.00 → 0.09 → 0.38 → 0.79 → 0.98 → 0.99`).
   - Consequently, `test_ID_null_all20` shifts from `M_val_null` `logit_p50 = −5.8519 / −5.9114` to **`−0.7025 / +1.0348`**, pushing `81.25%` (`opp8`) / `91.50%` (`skip5`) above `val_th_95`.

**Factors B and C are RULED OUT as root causes:**
- **Factor B (`M_train` adjoint vs exact-NL nulls, `n=80` paired, `5/head`):** `raw_rel_diff_med = 0.1298` (`p95=0.250–0.252`), `post_pperp_rel_diff_med = 0.1155–0.1216`, RMS differs `< 0.0001%`. Replacing those `80` adjoint nulls with exact-NL nulls reproduces the same `H0_r32 @ 78 dB` collapse (`B0_adj_nulls_paired` `Spec=0.30125/0.18250` vs `B1_exact_nl_nulls_only` `0.29125/0.26375`; `B2_hybrid` `0.27125/0.05750`), and paired logits on `A0` are nearly identical (`opp8 p50: −6.9423 vs −6.9525`).
- **Factor C (`test_ID` `bg_variant` vs `H0` nominal):** `test_ID` scales (`wm=0.97367, skull=0.96683, scalp=0.96076, csf=0.98139, z=1.03883`) shift `post_rms` by only `+0.00021–0.00022%` (`0.00809% → 0.00830%` `opp8`, `0.00794% → 0.00816%` `skip5`; mean offset `0.00022%`). Evaluating **exact `H0` nominal nulls (zero `bg_variant` mismatch)** produces an even **worse** collapse (`opp8 FPR=0.850`, `logit_p50=−0.4081`; `skip5 FPR=0.950`, `logit_p50=+0.9809`).

**Factor A — Scaling / Augmentation Ablation (`78 dB`, `val_th_95`, [`diag_ablation_summary.csv`](results/diag_ablation_summary.csv)):**

| Variant | `opp8 H0` `ID Spec` | `opp8 H0` `OOD_th AUROC` | `skip5 H0` `ID Spec` | `skip5 H0` `OOD_th AUROC` | `opp8 EnsM` `OOD_th AUROC` | `prob_zero` (`opp8 H0` / `EnsM`) |
|---|---:|---:|---:|---:|---:|---:|
| `A0_baseline_cb3ac82` | `0.18750` | `0.98235` | `0.08500` | `0.97501` | `0.99983` | `0.88056` / `0.77950` |
| `A1_normalize_l2_true` | **`0.79000`** | `0.96725` | **`0.78875`** | `0.97626` | `0.99110` | `0.55025` / `0.63475` |
| `A2_std_scaler_Mtrain` | `0.42750` | `0.98957` | `0.56875` | `0.96667` | `0.99943` | `0.83298` / **`0.39517`** |
| `A3_low_norm_null_aug` | `0.38000` | `0.99169` | `0.09750` | `0.97944` | `0.99929` | `0.68016` / `0.58654` |
| `B0_adj_nulls_paired` | `0.30125` | `0.99231` | `0.18250` | `0.94881` | `0.99886` | `0.83554` / `0.62781` |
| `B1_exact_nl_nulls_only` | `0.29125` | `0.99168` | `0.26375` | `0.92207` | `0.99924` | `0.84565` / `0.69188` |

*Note on `shape_max95_Mval` with `A1_normalize_l2_true` @ `78 dB H0_r32`: `test_ID Spec` reaches `0.94000` (`opp8`) / `0.93125` (`skip5`), vs `0.79375` / `0.25250` under `A0`. At `71 dB`, `A1` trades off `OOD_thick AUROC`: `opp8 H0 0.95535 → 0.91849`, `opp8 EnsM 0.98115 → 0.96489`, `skip5 H0 0.94899 → 0.93082`, `skip5 EnsM 0.98079 → 0.97069`.*

### (b) Should `src/circ_cnn_shared.py` or `M_train` Null Generation Change?

- **Do NOT flip `make_ring_tensor(..., normalize_l2=False)` default to `True`:** It lowers `test_OOD_thick` `AUROC` on `7/8` `(proto, projector, SNR)` cells by **`−0.00714` to `−0.03686`** (`71/78 dB`; only `skip5_d6 H0_r32 78 dB` ticks `+0.00125`: `0.97501 → 0.97626`) because discarding signal amplitude hurts thick-skull discrimination.
- **No change required to `M_train` adjoint null generation for this bug** (`Factor B` ruled out; keeping exact-NL `M_val` nulls for threshold calibration remains best practice).
- **Recommended lightweight safeguard (future PR):** Add a mandatory **zero-input & pure-white-noise null FPR audit** inside training/evaluation scripts (logging `logit(0)`, `P(anom | x=0)`, and `white_noise FPR @ val_th_95`), and test injecting pure-white-noise / near-zero null frames during training (so the network cannot learn "tiny norm = anomaly") — without breaking `src/circ_cnn_shared.py`'s backward-compatible API.

### (c) Does `Ens_M_r32` Alone Already Resolve It Safely?

**On `test_ID` in `cb3ac82`, yes — on ultra-clean low-jitter heads, NO (latent bias remains!).**
- `Ens_M_r32` equalizes `test_ID` null residual norm (`0.000278` / `0.000279`) to `M_val` (`0.000258` / `0.000257`) and `M_train` (`0.000253` / `0.000251`), restoring `test_ID Spec` to **`0.94875` / `0.93375`** (`shape_max95_Mval`: `0.97375` / `0.95250`).
- **However, `Ens_M_r32` STILL exhibits the exact same latent positive zero-input bias:** `prob_zero = 0.77950` (`opp8`) / `0.65369` (`skip5`), and `pure_white_noise_78dB` triggers **`FPR = 0.640` (`opp8`) / `0.850` (`skip5`)**. On the norm sweep, shrinking `M_val_null` to `0.0×` (`+ 78 dB` white noise) raises `Ens_M_r32` `FPR` from `0.05 → 0.56` (`opp8`) and `0.08 → 0.88` (`skip5`).
- Therefore, **do not rely solely on `Ens_M_r32` to hide zero-input bias in real-hardware triage**: always pair `Ens_M_r32` + `shape_max95_Mval` with an explicit white-noise/zero-input FPR gate (or energy-floor check / white-noise null augmentation during training).

---

## 3. Artifacts (`495.9 KiB` PNGs, zero `.npz`/`.pt`/`.pkl`/`.msh`/`.pdf`)

- [`plots/diag1_h0_vs_ens_logit_distributions.png`](plots/diag1_h0_vs_ens_logit_distributions.png) (`329.9 KiB`)
- [`plots/diag2_ablation_fix_spec_recall.png`](plots/diag2_ablation_fix_spec_recall.png) (`166.0 KiB`)
- [`results/diag_ablation_summary.csv`](results/diag_ablation_summary.csv) (`450` data rows)
- [`results/saved_null_and_pos_logits.csv`](results/saved_null_and_pos_logits.csv) (per-sample `mc0` raw logits, probs & norms)
- [`results/diag_factor_norms_and_cosines.csv`](results/diag_factor_norms_and_cosines.csv) (`56` data rows across all groups)
- [`results/stage3d_h0_r32_spec_diag_metrics.json`](results/stage3d_h0_r32_spec_diag_metrics.json) (summary, parity, Factor B/C & norm sweep)
- [`scripts/run_diag.py`](scripts/run_diag.py), [`scripts/make_diag_plots.py`](scripts/make_diag_plots.py), [`logs/run_diag.log`](logs/run_diag.log)
