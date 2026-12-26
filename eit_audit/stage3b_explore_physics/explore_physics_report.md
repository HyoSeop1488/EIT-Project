# Stage 3B-Explore-Physics Report

**Environment:** Local CPU (`Python 3.11.15`, `pyeit 1.2.4`, `numpy 2.4.6`, `SEED = 42`)  
**Total compute wall time:** `180.5 s` (`Exp A: 19.4 s`, `Exp B: 91.1 s`, `Exp C: 59.0 s`, `Plots: 11.0 s`)  
**Repo core status:** Strictly read-only (zero edits to `src/`, `configs/`, `notebooks/`, `README.md`, `.gitignore`, `.venv_eit/`, `progress.md`, or prior audit folders; zero Git commands).  
**Output footprint:** `~1.08 MiB` total (`results/`: `148 KiB`, `plots/`: `784 KiB`, `scripts/`: `116 KiB`, `logs/`: `32 KiB`).

## Honest Physical & Model Caveats
- **`PEM_ONLY_NO_CONTACT_IMPEDANCE`:** `pyeit 1.2.4`'s `EITForward.solve` explicitly notes only Point/simple electrode modeling is implemented (*"CEM is under development"*). Contact impedance swings are not physically modeled.
- **`PARAMETRIC_3LAYER_SKULL_CSF_BRAIN_NO_SCALP`:** 3-layer cranial models omit scalp/soft-tissue outer layer and use two concentric CSF proxy bands: thick `Δr = 0.08` (`[0.70, 0.78)`, `15.0%` area, `n10` `15` elems/sector, `n8` `6` elems/sector) and thin sensitivity `Δr = 0.04` (`[0.72, 0.76)`, `5.1%` area, `n14` `10` elems/sector). Even `Δr = 0.04` (~3.6 mm on a 90 mm head) slightly exceeds physiological 2–3 mm subarachnoid CSF.
- **`DUAL_FREQ_12_SLOTS_UNVERIFIED_NEEDS_LITERATURE`:** `configs/dielectric_params.json` was left untouched. Single-range PDF conductivities were used: `σ_brain = 0.107 S/m`, `σ_skull = 0.010 S/m`, `σ_csf = 1.80 S/m`, `σ_edema = 0.118 S/m` (range `0.118–0.160`), `σ_tumor = 0.375 S/m` (range `0.250–0.500`), `σ_ext = 0.25 S/m`.
- **`PARAMETRIC_PLACEHOLDER_COMPLEX`:** The `+155.7°` phase-rotation check in Experiment C uses synthetic complex conductivity (`0.25+0.02j → 0.26+0.05j`, tumor `0.50+0.04j → 0.62+0.14j`), NOT literature-verified human dual-frequency constants.
- **Mesh rotation artifact:** `CompatibleMeshCircle` has 80 boundary nodes (`4.5°` spacing on `n10`). Rotating `el_pos` by `+1.5°/+5.0°` on a nominally circular homogeneous mesh produces a small mesh-discretization residual (`0.13%–0.48%` ext, `0.29%–1.04%` cran `adj`).

## Step 0 — API & Solver Verification
- `protocol.create(n_el=16, dist_exc=d, step_meas=1, parser_meas="std")`: `adj (d=1)` yields `M=208` (`16×13`); `skip1..skip5 (d=2,3,4,6)` yield `M=192` (`16×12`); `opposite (d=8)` returns **16 ordered pairs with exact anti-parallel duplicates** (`max|v[:96] + v[96:]| = 0.00e+00`, SVD rank `76` vs `76`), so `opp_unique` uses `ex_mat[:8]` (`M=96`).
- Single-LU multi-protocol solver (`solve_multi_protocol`) matches `EITForward.solve_eit` to **`max_err <= 8.88e-15`** across all 8 protocols (`adj`, `skip1`, `skip2`, `skip3`, `skip5`, `opp_unique`, `hybrid_full=400`, `hybrid_budget=200`).
- Smooth `r²`-weighted periodic angular warp (`smooth_angular_warp`) preserves radial coordinates identically and keeps **`0` negative-area triangles up to `±5.0°`** (vs `el_only`, which inverts 1 triangle at `±5.0°`). Shift parity at `±1.5°` (`n=20`, ext `adj`): `smooth_warp` `9.291%` vs `el_only` `9.350%`. Area-preserving ellipse (`x·√(a/b), y/√(a/b)`) yields exact `area_ratio = 1.000000` and `0` negative triangles up to `a/b = 1.25`.

## Experiment A — Excitation Patterns × Skull & CSF Shunting

### Controlled Mid-Depth Tumor (`r=0.35`, `σ=0.375`, `r_inc=0.10`, 4 angles) & Localization (`n8→n10 @ 40 dB`)

| Protocol | `M` | 2L `n10` Tumor `%` | 2L Atten (vs NoSkull) | 3L-Thin `n14` `%` (`Δr=0.04`) | 3L-Thick `n10` `%` (`Δr=0.08`) | 3L-Thick Atten | 2L Med Ang Err (°) | 2L `S8` Acc | 2L `PE/R` med | 3L-Thick `S8` Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adj_d1` | 208 | 0.470 | 2.75× | 0.131 | 0.058 | 22.40× | 17.73 | 0.490 | 0.278 | 0.125 |
| `skip1_d2` | 192 | 0.739 | 2.16× | 0.216 | 0.098 | 16.35× | 10.90 | 0.595 | 0.287 | 0.150 |
| `skip2_d3` | 192 | 0.662 | 1.83× | 0.195 | 0.087 | 14.00× | 12.54 | 0.580 | 0.260 | 0.170 |
| **`skip3_d4`** | **192** | **0.912** | **1.58×** | **0.289** | **0.131** | **10.96×** | **8.95** | **0.695** | **0.266** | **0.220** |
| `skip5_d6` | 192 | 1.133 | 1.51× | 0.386 | 0.177 | 9.69× | 9.63 | 0.630 | 0.265 | 0.195 |
| `opp_unique_d8` | 96 | 1.182 | 1.51× | 0.412 | 0.190 | 9.42× | 15.09 | 0.585 | 0.275 | 0.135 |
| `hybrid_budget` | 200 | 0.846 | 1.69× | 0.263 | 0.118 | 12.14× | 10.19 | 0.595 | 0.260 | 0.160 |
| `hybrid_full` | 400 | 0.846 | 1.69× | 0.263 | 0.118 | 12.14× | **7.50** | 0.655 | 0.262 | 0.190 |

*(Noise floors for comparison: `25520786` brachial `0.048%`, `liuxx012` leg `0.91%`, `40 dB` AWGN `1.00%`, Nolte `14833292` complex/mag CV `2.02%`/`2.76%`, `liuxx012` arm `2.90%`, `25520786` carotid `3.18%`.)*

**Key surprises & findings:**
1. **`skip3_d4` decisively beats `adj_d1` on 2-layer cranial:** `1.94×` larger mid-depth tumor shift (`0.912%` vs `0.470%`), **`2×` lower median angular error (`8.95°` vs `17.73°`)**, **`+20.5 pp` `S8` accuracy (`0.695` vs `0.490`)**, and **fewer channels (`192` vs `208`)**. Even at `30 dB`, `skip3_d4` cuts error from `42.1°` → `25.4°` (`S8: 0.300 → 0.455`).
2. **`opp_unique_d8` maximizes SNR but hurts localization:** Highest shift (`1.182%` 2L, `0.412%` thin-CSF), yet only `8` unique excitations (`M=96`) degrade `S8` (`0.585`) and angular error (`15.09°`) vs `skip3_d4` (`0.695`, `8.95°`).
3. **CSF shunting is brutal (even thin `Δr=0.04`):** Thick CSF (`Δr=0.08`) pushes total attenuation from `2.75×` → `22.40×` (`adj`) and drops `S8` to chance (`0.125`). Thin CSF (`Δr=0.04`, `n14`) still cuts mid-depth tumor signal by an extra `2.9×` (`0.385% → 0.131%` `adj`; `0.794% → 0.289%` `skip3`; `1.047% → 0.412%` `opp_u`). Realistic cranial EIT needs **wide-skip excitation (`skip3`/`skip5`) + low noise (`≥ 50 dB` or heavy `K`-frame averaging) + verified resting contact stability** (`25520786` brachial `0.048%` shows resting physiological CV can be tiny, whereas motion/arm CV `2.90%` overwhelms CSF-shunted signals).
4. **Jacobian conditioning:** Adding thick CSF drops brain-ROI `‖J_rel‖_F` by `~15–45×` (`0.689 → 0.015` `adj`, `0.607 → 0.032` `skip3`) and worsens brain `s1/s20` conditioning (`7.47 → 8.97` `adj`, `6.41 → 19.17` `skip3`). Notably, `skip3_d4` maintains **better** brain conditioning (`6.41`) than `adj_d1` (`7.47`) on 2-layer cranial.

## Experiment B — Elastic Belt Mechanics & Jitter Augmentation (`n10`, `n=100`)

| Deformation | Ext `adj` med `%` | Cran 2L `adj` med `%` | Cran 2L `skip3` med `%` | Cran 2L `opp_u` med `%` | Cran 2L `adj` `F0` FPR (`40 dB`) | Cran 2L `adj` `MLP` FPR (`40 dB`) |
|---|---:|---:|---:|---:|---:|---:|
| Rigid `+1.5°` (mesh disc.) | 0.133 | 0.287 | 0.190 | 0.198 | 0.36 | 0.05 |
| Rigid `+5.0°` (mesh disc.) | 0.476 | 1.036 | 0.708 | 0.731 | 1.00 | 0.06 |
| i.i.d. Jitter `±0.50°` | 2.992 | 4.560 | **3.587** | 3.677 | 1.00 | 0.44 |
| i.i.d. Jitter `±1.50°` | 9.088 | 13.337 | **10.357** | 10.677 | 1.00 | 0.50 |
| i.i.d. Jitter `±2.25°` | 14.029 | 21.922 | **16.827** | 17.475 | 1.00 | 0.51 |
| Local stretch `1.5°` (4 el) | 1.484 | 3.171 | **2.467** | 2.735 | 1.00 | 0.56 |
| Local stretch `3.0°` (4 el) | 2.982 | 6.361 | **4.957** | 5.494 | 1.00 | 0.48 |
| Ellipse `a/b=1.05` (unmatched) | 3.880 | 7.431 | **5.893** | 6.754 | 1.00 | 0.00* |
| Ellipse `a/b=1.15` (unmatched) | 11.242 | 21.270 | **16.969** | 19.443 | 1.00 | 0.00* |
| Ellipse `a/b=1.25` (unmatched) | 18.306 | 33.916 | **27.347** | 31.316 | 1.00 | 0.00* |
| **Ellipse `a/b=1.05/1.15/1.25` (ref-absorbed)** | **0.000** | **0.000** | **0.000** | **0.000** | **0.09** | **0.06** |

*\*Note: cranial `MLP` output saturated negative on the strongly out-of-distribution unmatched ellipse direction (FPR=0.00 is an OOD artifact, not robustness).*

- **`skip3_d4` is ALSO 20–32% less sensitive to every single belt distortion** than `adj_d1` on cranial 2-layer (and 20–32% less on extremity jitter/stretch).
- **Static elliptical shape costs almost nothing once absorbed by `V_ref_subj`:** Normal shift drops to `0.000%`, and mid-depth tumor shift stays constant (`0.912% → 0.931%` for cranial `skip3_d4` even at `a/b = 1.25`).
- **Jitter augmentation rescue (`extremity adj-208`, `n_tr=400 → n_te=200`, `±1.5°` @ `40 dB`):**
  - `RegimeB_AWGN_only`: `MLP` FPR = **`0.70`**, AUROC = `0.5137`, Recall = `0.71`.
  - `RegimeB_plus_Jitter1.5`: `MLP` FPR drops **`0.70 → 0.07` (10×)**, AUROC rises to `0.5907`, **but Recall collapses to `0.17`**. Because unmatched `±1.5°` jitter produces `9.09%` shift (`~10×` a clean `0.93%` anomaly; `F0` norm-gate AUROC = `0.5802`), software augmentation suppresses false alarms but **cannot rescue lost sensitivity**. Mechanical rigidity (`< 0.5°` jitter) or same-placement `V_ref_subj`/fdEIT cancellation is mandatory.

## Experiment C — Real-Hardware Frontend Perturbations (Nolte `14833292` Profile)

1. **Per-channel static gain imbalance (`n10`, `adj-208`, `40 dB`):**
   - **Uncalibrated** (gain mismatch between `V` and `V_ref`): `±12%` blows Normal shift to `7.80%` ext / `7.41%` cran (`F0` FPR = `1.000`, AUROC `0.736` / `0.504`); `0.55–2.84×` blows it to **`81.13%` / `72.81%`** (`F0` FPR = `1.000`, AUROC `0.412` / `0.411`).
   - **Calibrated** (static gain shared by `V` and `V_ref`): `global_l2` preserves AUROC cleanly (`±12%`: `0.906` vs `0.908` ext, `0.718` vs `0.716` cran; `0.55–2.84×`: `0.896` ext, `0.705` cran). **`channelwise_abs` (`(V - V_ref)/|V_ref|`)** cancels gain *identically* (`34.39%` ext, `162.58%` cran), **but amplifies white noise on tiny opposite-side channels** (`F0` AUROC drops `0.908 → 0.839` ext, `0.716 → 0.639` cran).
2. **`+3.0%` global session jump:**
   - Raw `V - V_ref`: shift jumps `1.00% → 3.16%`, `F0` FPR = **`1.000`**, `F0` AUROC drops `0.908 → 0.683` (ext) / `0.716 → 0.509` (cran).
   - **`α`-rescaled (`V - α·V_ref`, `α = ⟨V, V_ref⟩/‖V_ref‖²`):** Fully restores `F0` AUROC (`0.905` ext, `0.712` cran) and `MLP` FPR (`0.300 → 0.030` ext, `0.080 → 0.050` cran). *(F0 FPR rises slightly `0.09 → 0.175` ext because the `1.03×` scaling also magnifies AWGN on `V`.)*
3. **`+155.7°` static complex phase rotation (`PARAMETRIC_PLACEHOLDER`):**
   - Raw `‖V_f2_rot - V_f1‖/‖V_f1‖`: **`187.82%`** for both normal & tumor (complete blow-up).
   - Real-phase alignment (`exp(-jφ̂)`): `5.275%` normal vs `5.282%` tumor (masked by the `6.31°` homogeneous dispersion shift).
   - **Complex `α_c`-alignment (`V_f2_rot - α_c·V_f1`):** Cancels BOTH static phase offset AND homogeneous background dispersion: **`3.43e-13%` (normal) vs `0.263%` (tumor)**!
4. **Electrode handedness reversal (`flip+180°`, exact protocol parity `max_err = 1.83e-15`):**
   - Canonical zero-shot `extremity_sector8_MLP64_32_int8.npz`: `orig = 0.6800`, `flip0` (wrong label) = `0.0475`, `flip180` (wrong label) = `0.0350`, **`flip180` + software permutation fix = `0.6800`** (exact recovery). Verifying `flip180` against true mirrored sector yields `0.7375`, confirming the physics is symmetric.
   - Quick `MLP(64,32)` (`n8 n=600 → n10 n=400`): `no_aug` `0.5425`/`0.5700` → **`flip180_aug` `0.6475`/`0.6475`**.

## Concrete Design Takeaways for Phase 3B-1
1. **Default Excitation Protocol → Switch from `adj_d1 (208)` to `skip3_d4 (192)`** (and benchmark `skip5_d6` in Colab 3B-1). On 2-layer cranial, `skip3_d4` delivers `+94%` mid-depth tumor shift, `2×` lower angular error, `+20.5 pp` `S8` accuracy, better brain-ROI Jacobian conditioning, and `20–32%` lower sensitivity to belt jitter/stretch/ellipse — all with **16 fewer channels**!
2. **Preprocessing Pipeline → Make `α`-rescaling (real tdEIT) / complex `α_c`-alignment (fdEIT) mandatory**, keep **`global_l2`** normalization (NOT `channelwise_abs`, which hurts SNR on small opposite-side channels), and enforce an explicit **electrode handedness & channel-mapping calibration gate** at device boot (`flip+180°` silently destroys `S8` to `3.5%`).
3. **Mechanical Belt Design → Prioritize static rigidity (`< 0.5°` relative jitter) + same-placement `V_ref_subj`/fdEIT** over elastic fabric straps: an unmatched `±0.5°` jitter (`3.0%–4.6%`) already swamps tumor contrast, and augmentation alone cannot recover lost recall. Static head eccentricity (`a/b ≤ 1.25`) is harmless once absorbed into `V_ref_subj`.
4. **Cranial Realism Roadmap (Colab Phase 3B-1):** Add CEM contact impedance + realistic 3-layer/4-layer head geometry (or `3888381` mesh) + verified `10/100 kHz` dielectric values (`configs/dielectric_params.json`), AND target `≥ 50 dB` effective SNR via `K`-frame averaging + wide-skip excitation (`skip3`/`skip5`) to clear CSF shunting.
5. **Artifacts Generated:**
   - Results: `expA_{mesh_regions,baseline_boost,depth_attenuation,jacobian_svd,localization_ridge}.csv`, `expB_{belt_distortions,ellipse_and_rot_on_tumor,jitter_aug_rescue}.csv`, `expC_{gain_imbalance,session_jump,phase_rotation_placeholder,handedness_flip}.csv`, `summary.json`
   - Plots: `expA_patterns_2layer_vs_csf_3layer.png`, `expA_detection_vs_localization_tradeoff.png`, `expB_elastic_belt_distortions.png`, `expC_frontend_perturbations.png`
