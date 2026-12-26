# Stage 3B-Explore-ML Report (Local CPU)

**Scope:** Read-only ML and complex-feature exploration building on `stage3b_explore_physics` (`skip3_d4` winner). Zero edits to `src/`, `configs/`, `notebooks/`, `README.md`, `.gitignore`, `.venv_eit/`, `eit_audit/progress.md`, prior `stage*/` folders, or Git state. No large `.npz` dumps saved.

- **Environment:** Python `3.11.15`, `numpy 2.4.6`, `scipy 1.17.1`, `pandas 3.1.2`, `matplotlib 3.11.2`, `scikit-learn 1.9.1`, `pyeit 1.2.4`, **`torch MISSING`** (implemented `TinyCircular1DCNN` in pure NumPy with analytical backprop + Adam + simulated symmetric per-channel `int8`).
- **Dataset (`SEED=42`, single-LU shared across `adj_d1`, `skip3_d4`, `hybrid_full`):** `4,640` samples generated in `32.63 s` (`train n8`: `400` normal + `800` single; `val n8`: `120` + `240`; `test n10`: `200` + `400`; `multi n10`: `160` OOD 2-inclusion per mode). Total wall time: **`389.6 s`** (`Exp 1: 114.6 s`, `Exp 2: 89.9 s`, `Exp 3: 151.1 s`).
- **Physical caveats (honest labels):** `PEM_ONLY_NO_CONTACT_IMPEDANCE`, `CRANIAL_2LAYER_NO_SCALP_NO_CSF` (`r_brain = 0.75`, `σ_brain = 0.107`, `σ_skull = 0.010`), `12_DUAL_FREQ_SLOTS_UNVERIFIED_NEEDS_LITERATURE`, `DESKTOP_CPU_TIMING_ONLY`, and `ESTIMATED_INT8_BYTES + SIMULATED_INT8_EVAL` (not MCU hardware).

---

## Step 0 — Verified Checks & Critical Ordering Discovery

| Verification | Exact Measured Error |
|---|---|
| Single-LU parity vs `EITForward.solve_eit` (`adj_d1` / `skip3_d4` / `hybrid_full`) | `8.882e-15` / `1.421e-14` / `1.421e-14` |
| Adapted `F2_hankel_svd` parity vs `src/features.py` (`adj_d1`) | `0.000e+00` |
| Exact `32×` symmetry perms (16 shifts / 16 flips, transformed-mesh exact, `neg_signs=0`) | `adj_d1`: `3.997e-15` / `4.441e-15`; `skip3_d4`: `5.995e-15` / `6.661e-15`; `hybrid_full`: `5.995e-15` / `6.661e-15` |
| `rel-order` pure `np.roll` equivariance across all 16 rotations (`adj_d1` & `skip3_d4`) | **`0.000e+00`** |
| Adjoint Jacobian vs central FD (`cranial n_layer=8`) | `2.383e-08` |
| `TinyCircular1DCNN` analytical grad vs central FD (`binary` & `sector8`) | `2.626e-06` (`< 1e-5`) |
| `TinyCircular1DCNN` exact `45°` shift equivariance (`sector8`) | **`0.000e+00`** |

**Critical discovery (`std` vs excitation-relative order):** `pyeit`'s `parser_meas="std"` (and `rotate_meas`) sorts measurement pairs inside each excitation row by *global* electrode index `e0..e15`, causing wrap-around column jumps across rows (`col_diff ∈ {-12, 0, 1}` for `adj_d1`, `{-11, 0, 1}` for `skip3_d4`). Reordering each row by relative offset `(m - ex_a) % 16` makes all 16 belt rotations become exact `np.roll(X, -k, axis=0)` (`max_err = 0.000e+00`). Also note: `n_fan=8` meshes have **8-fold** exact triangle symmetry (odd `22.5°` shifts flip diagonal splits). For `skip3_d4`, `flip+180` is not a naive row column reversal (`min_err = 2.054`), so exact channel permutations from `build_symmetry_group` must be used.

---

## Experiment 1 — Solving the `PE/R ≈ 0.26–0.29` Radial Bottleneck

**Root cause:** Black-box MSE regressors (`Ridge`, `MLP`, `RBF-Nystroem`) suffer **shrinkage-to-center** (`r_bias_slope = 0.43–0.71` cranial, `0.24–0.39` extremity), blowing up **shallow `PE/R` to `0.45–0.67`**. On `extremity`, mixed `+`/`-` contrast cancels linear `Ridge`.

**Breakthrough:** One-step exact-adjoint linearized Tikhonov back-projection centroid **`GN_Tikhonov_abs`** (`R = Jᵀ(JJᵀ + λI)⁻¹`, thresholded `|Δσ|` centroid inside ROI) eliminates radial shrinkage (`r_bias_slope = 0.93–0.99`) and cuts `PE/R` dramatically in **`0.0065–0.033 ms/frame`** on desktop CPU:

| Mode / Protocol (`40 dB`, `n8→n10`) | Method | PE/R med | Ang med (°) | `|Δr|` med | `r_bias` | S8 Acc | Deep / Mid / Shallow PE/R |
|---|---|---|---|---|---|---|---|
| `cranial skip3_d4` | `Ridge_xy` | `0.348` | `14.4°` | `0.242` | `0.586` | `0.518` | `0.226` / `0.399` / `0.586` |
| `cranial skip3_d4` | `Ridge_unit_dV` | `0.301` | `12.3°` | `0.182` | `0.530` | `0.575` | `0.199` / `0.293` / `0.520` |
| `cranial skip3_d4` | `MLP64_32_xy` | `0.435` | `37.2°` | `0.182` | `0.733` | `0.330` | `0.331` / `0.440` / `0.599` |
| `cranial skip3_d4` | `RBF_Nystroem300` | `0.270` | **`9.5°`** | `0.164` | `0.560` | **`0.598`** | **`0.192`** / `0.258` / `0.474` |
| `cranial skip3_d4` | `GN_Tikhonov_abs` (`0.0065 ms`) | **`0.207`** | `10.2°` | **`0.111`** | **`0.959`** | `0.548` | `0.351` / **`0.198`** / **`0.142`** |
| `cranial hybrid_full` | `GN_Tikhonov_abs` (`0.020 ms`) | **`0.161`** | **`5.4°`** | **`0.094`** | **`0.987`** | **`0.613`** | `0.213` / **`0.159`** / **`0.135`** |
| `extremity adj_d1` | `Ridge_xy` | `0.478` | `39.4°` | `0.435` | `0.237` | `0.370` | `0.207` / `0.376` / `0.648` |
| `extremity adj_d1` | `MLP_signed_abs` | `0.339` | `27.2°` | `0.191` | `0.751` | `0.405` | `0.267` / `0.345` / `0.366` |
| `extremity adj_d1` | `GN_Tikhonov_abs` (`0.033 ms`) | **`0.067`** | **`3.4°`** | **`0.049`** | **`0.937`** | **`0.740`** | **`0.154`** / **`0.083`** / **`0.051`** |
| `extremity skip3_d4` | `GN_Tikhonov_abs` (`0.023 ms`) | **`0.099`** | **`4.1°`** | **`0.072`** | **`0.932`** | **`0.710`** | `0.174` / `0.113` / `0.086` |
| `extremity hybrid_full` | `GN_Tikhonov_abs` (`0.021 ms`) | **`0.066`** | **`2.9°`** | **`0.050`** | **`0.930`** | `0.708` | **`0.123`** / `0.086` / `0.054` |

At **`30 dB`**, `GN_Tikhonov_abs` still dominates: `extremity` `PE/R = 0.264` (`adj_d1`), `0.270` (`skip3_d4`, `S8 = 0.510`), **`0.179`** (`hybrid_full`, `S8 = 0.558`); `cranial` **`0.314`** (`hybrid_full`, `S8 = 0.443`), `0.399` (`skip3_d4`, `S8 = 0.393`), `0.443` (`adj_d1`, `S8 = 0.310`) vs black-box `0.432–0.793`.

**Complementary weakness & TinyML Flash note:** On `cranial skip3_d4`, `GN_Tikhonov_abs` trails `RBF_Nystroem300` in the **deep** ring (`0.351` vs `0.192`) because Tikhonov favors high-sensitivity outer pixels for weak deep inclusions. Also, a full `R_mat` on `n_layer=8` (`~288 × 192 = 55k` weights) exceeds `24 KiB` unless projected onto a coarse pixel grid (e.g., `~96–128` ROI pixels) or SVD-truncated before MCU deployment.

Direction-only heads (`exp1_direction_only.csv`) confirm angle is not the bottleneck on `cranial skip3_d4` (`Ridge_dir_cs`: `10.5°`, `S8 = 0.575`; `hybrid_full`: `8.9°`, `S8 = 0.640`).

---

## Experiment 2 — Honest `F2_hankel_svd` & Cauchy-Pole Ablation

**Verdict (nuanced, NOT one-size-fits-all):**

1. **Where `F2_hankel_svd` genuinely wins:** For **linear models (`LogReg` / `Ridge`) on `adj_d1`** under mixed polarity (`extremity`), `F2_hankel_svd` (`32d`) clearly beats `F1_signed`, `F_abs`, `F_sq`, and `F_proto_svd` (`0.867` vs `0.557` / `0.748` / `0.763` / `0.748`), hits `multi2 = 0.945`, stays invariant under `-ΔV` (`0.867`, shift `0.000`) and `+22.5°` rotation (`0.864`), and cuts `Ridge` `PE/R` to **`0.187`** (vs `0.412–0.495`, driven by the weighted `u₀` dominant-angle terms `[30:32]`). Even `F2_poles_only` (`6d`) reaches `0.808` (`LogReg`) / `0.822` (`MLP`) on `extremity adj_d1` because 1-electrode dipole spacing produces sharp spikes in the 16-pt mean profile `p`.
2. **Where `F2_hankel_svd` loses:** On **`skip3_d4`** (our winning cranial protocol), wider excitation arcs blur the 16-pt mean profile `p`, collapsing `F2_poles_only` to chance (`0.444–0.535` `MLP32_16`, `0.599–0.626` `LogReg`). `F2_hankel_svd` (`0.702` cranial `MLP32_16`, `0.556` @ `30 dB`) loses to both **`F1_signed` (`0.861` / `0.700`, `multi2 = 0.965`, though `-ΔV` flips to `0.171`)** and cheap **`F_abs = |ΔV|`** (`0.761` / `0.586`, `multi2 = 0.906`, **`0.000` flip shift**, **`0.0017 ms/frame` = `~400×` faster than `F2`'s `0.677 ms/frame`**!). On `extremity skip3_d4 MLP32_16`, `F_abs` (`0.844` / `0.667` @ `30 dB`) also beats `F2` (`0.837` / `0.548`).
3. **Cheap rotation invariance:** `F_proto_svd` (`25d`, `0.076 ms/frame`, **`9×` faster than `F2`**) achieves `feat_shift_rot22_med = 0.034–0.039` (vs `0.075–0.091` `F2`, `0.816–0.831` `F_abs`, `1.244–1.311` `F1_signed`).

---

## Experiment 3 — `32×` Symmetry Augmentation & Tiny `Circular-1D-CNN`

Both `MLP_SymAug32x` and `CircCNN_tiny` (`H1=12, H2=12, Hh=12, k=3`, canonical `rel-order`, global scalar normalization) deliver major gains over `MLP_base` on `n_layer=8 → 10`:

| Mode | Protocol | Model (`prec`) | Est. `int8` B / MACs (`bin+s8`) | Bin `40 / 30 dB` | Bin `Rec@95` (`40`) | Bin `Shift` | `S8` `40 / 30 dB` | `S8` `Shift / Flip180` |
|---|---|---|---|---|---|---|---|---|
| `extremity` | `skip3_d4` | `MLP_base` (`fp32`) | `22,488 B` / `21,264` | `0.856 / 0.681` | `0.613` | `0.826` | `0.695 / 0.388` | `0.665 / 0.678` |
| `extremity` | `skip3_d4` | **`MLP_SymAug32x`** (`fp32`) | `22,488 B` / `21,264` | **`0.936 / 0.781`** | **`0.835`** | **`0.929`** | **`0.808 / 0.545`** | **`0.798 / 0.793`** |
| `extremity` | `skip3_d4` | **`CircCNN_tiny`** (`int8_sim`) | **`2,928 B`** / `30,348` | `0.908 / 0.746` | `0.788` | **`0.908`** | `0.765 / 0.473` | `0.768 / 0.700` |
| `extremity` | `adj_d1` | `CircCNN_tiny` (`int8_sim`) | `3,000 B` / `31,500` | `0.896 / 0.787` | `0.750` | `0.896` | `0.783 / 0.543` | `0.785 / 0.763` |
| `cranial` | `skip3_d4` | `MLP_base` (`fp32`) | `22,488 B` / `21,264` | `0.861 / 0.700` | `0.543` | `0.813` | `0.623 / 0.380` | `0.643 / 0.655` |
| `cranial` | `skip3_d4` | **`MLP_SymAug32x`** (`fp32`) | `22,488 B` / `21,264` | **`0.890`** / `0.727` | `0.673` | `0.887` | **`0.645 / 0.475`** | **`0.665 / 0.670`** |
| `cranial` | `skip3_d4` | **`CircCNN_tiny`** (`int8_sim`) | **`2,928 B`** / `30,348` | **`0.889 / 0.759`** | **`0.720`** | **`0.889`** | `0.630 / 0.410` | `0.645 / 0.615` |
| `cranial` | `adj_d1` | `CircCNN_tiny` (`int8_sim`) | `3,000 B` / `31,500` | `0.764 / 0.645` | `0.510` | `0.764` | `0.570 / 0.318` | `0.573 / 0.545` |

- **TinyML efficiency:** `CircCNN_tiny` (`skip3_d4`) uses **`2,928 B` (`2.86 KiB`, `8.4×` smaller than `24 KiB`!)** combined for both Binary + Sector-8 (`1,201` params each, `14,124 + 16,224 = 30,348` MACs/frame) while **matching `MLP_SymAug32x` on cranial `40 dB` Binary (`0.889` vs `0.890`), beating it on `30 dB` (`0.759` vs `0.727`) and `Rec@95` (`0.720` vs `0.673`), and providing exact cyclic-shift invariance**.
- **Simulated `int8` quantization (`fp32 → int8_sim`):** `max |ΔAUROC_40| = 0.0004`, `max |ΔAUROC_30| = 0.0005`, `max |ΔS8| = 0.0025`, `max |ΔRec95| = 0.010`.
- **Convergence:** All 4 `skip3_d4` training curves converged cleanly with zero collapse (`dead_relu_frac = 0.33–0.48`); `cranial` peaked early (`ep 6` binary, `ep 11` sector8), leaving clear room for stronger regularization/wider capacity on Colab T4.

---

## Key Outputs & Recommendations

**Saved artifacts (`eit_audit/stage3b_explore_ml/`):**
- Scripts: `common_ml.py`, `step0_probe.py`, `numpy_circcnn.py`, `run_all_experiments.py`, `make_plots.py`
- Results: `exp1_radial_bottleneck.csv`, `exp1_direction_only.csv`, `exp1_cranial_skip3_40db_scatter.json`, `exp2_f2_hankel_ablation.csv`, `exp2_feature_latency.csv`, `exp3_circcnn_vs_mlp.csv`, `exp3_tinyml_budget.csv`, `exp3_training_curves.json`, `summary.json`
- Plots (`dpi=150`, `550.3 KiB` total): `exp1_radial_vs_angular_error.png`, `exp2_f2_hankel_vs_cheap_invariants.png`, `exp3_circcnn_vs_mlp_symaug.png`, `exp3_accuracy_vs_tinyml_budget.png`

**Recommendations for Step 3B-1 / Phase 3C:**
1. **Standardize canonical excitation-relative ordering `(m - ex_a) % 16`** across all spatial CNN/SVD pipelines before `torch` training on Colab T4.
2. **Adopt `skip3_d4 (192 ch)`** as default single protocol (`+12.6 pp` cranial Binary AUROC `@ 40 dB` over `adj_d1` with `CircCNN_tiny`), and evaluate `hybrid_full` (`400 ch`) when hardware scan rate allows (`PE/R = 0.161` cranial, `0.066` extremity!).
3. **Move to Physics-Informed TinyML in Phase 3C:** Pair a **coarse-grid/SVD-truncated `R_tikh @ ΔV`** localization branch (fixing `r_bias` shrinkage) with a **`CircCNN_tiny` / `ResNet1D` backbone + `32×` symmetry augmentation** (leveraging `~3 KiB` CNN budget + strong deep-ring feature learning).
4. **Keep `F2_hankel_svd` documented honestly** as an `adj_d1` linear-baseline invariant feature (`0.867` `LogReg`), not as the default `skip3_d4` frontend (use `F1_signed` / `F_abs` or `CircCNN_tiny` instead).
5. **Yes — proceed to Explore #2B (CEM 2D + 6-compartment anatomical head mesh)** next, since both protocol (`skip3_d4`) and TinyML model family (`SymAug32x` + `CircCNN` + Tikhonov physics prior) are now sharply validated on PEM 2-layer proxies.
