# Stage 3D Real-Data Complex `fdEIT` Validation Report (`stage3d_real_nolte_fdeit_val`) — Zenodo `14833292` (`potato_target.pkl`, `1/500 kHz`, `complex128`)

- **Date:** `2026-12-28` | **Environment:** Local CPU (`./.venv_eit/bin/python`, `Python 3.11.15`; `numba=False`; zero packages installed/upgraded)
- **Repo / Branch / `HEAD`:** `HyoSeop1488/EIT-Project`, `feat/step3b-1`, `dd7a25d` (**read-only reuse of promoted `src/` modules; zero edits to `src/`, `configs/`, `notebooks/`, `README.md`, `AGENTS.md`, `eit_audit/progress.md`, or prior frozen `eit_audit/stage*/` archives; zero Git writes**)
- **Dataset:** Zenodo [`14833292`](https://doi.org/10.5281/zenodo.14833292) (`cc-by-4.0`, `potato_target.pkl`, `v0.pkl`, `noise.pkl`; **`pla_target.pkl` real-only skipped**)
- **`SEED`:** `42` | **Step Wall Times:** Step 0 `12.17 s` (pickle stream audit `3.15 s` on `588.6 MB` SI), Step 1 `7.44 s`, Step 2 `171.60 s`, Step 3 `28.36 s` (excl. Zenodo download)
- **Primary Summary JSON:** [`results/stage3d_real_nolte_fdeit_val_metrics.json`](results/stage3d_real_nolte_fdeit_val_metrics.json)

---

## 0. Scope Boundaries & Honest Caveats (Read First)

- **`NON_CLINICAL_PHANTOM`:** Plexiglas cylindrical tank (`dia = 19.5 cm`, `r = 97.5 mm`, `h = 15 cm`, saline `5.37 S/m`, `I = 1 mA`, `16`-el adjacent, `Sciospec EIT32`) with a `1 cm` dia (`3 cm` length) pre-soaked potato cylinder (`0.165 S/m` @ `1 kHz` → `2.25 S/m` @ `500 kHz`). Validates complex dual-frequency `fdEIT` calibration, drift/session jumps, phase information, `TinyGN` regimes, and dynamic `e0` masking — **not** clinical cranial sensitivity.
- **`1_500_KHZ_NOT_10_100_KHZ`:** Dual-frequency band is `1 / 500 kHz` (wider dispersive contrast than `10 / 100 kHz` intracranial targets, plus strong high-frequency cable/MUX mismatch).
- **`NO_500KHZ_EMPTY_TANK_NOISE`:** `noise.pkl` holds `100` empty-tank frames at `1 kHz` only (`cols=['images', 'voltages']`). Complex `fdEIT` binary anomaly detection (`AUROC` vs empty-tank `fdEIT` noise) is therefore honestly omitted.
- **`SURROGATE_TANK_MESH_APPROX`:** Tank reconstructions use promoted `src.cem_2d` (`977` nodes, `1,824` tris, `r = 0.0975 m`, `h_z = 0.15 m`, `σ_bg = 5.37 S/m`, `z_el = 1e-4 Ω·m²`, `sym_err = 0.0`, `recip_err = 5.08e-16`, `r_v0 = 0.99260`). Pixel-to-mm scale uses `xc=yc=31.5 px`, `r_max_ctr=28.991 px`, `r_tgt=sqrt(29/π)=3.038 px`, `r_tank_est=32.030 px` (no ruler coordinates in `Dataset_Description.pdf`).
- **`TinyGN` & Fault Scope Labels:** `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`, and `SYNTHETIC_E0_FAULT_INJECTED_INTO_REAL_FRAME`.

---

## 1. Step 0 — Download, MD5, Streaming Pickle Audit & Orientation Check

All `3` files matched live Zenodo API (`https://zenodo.org/api/records/14833292`) and `manifest_zenodo_selected.json` exact byte counts and MD5s, and passed `O(1)`-RAM streaming `pickletools.genops` opcode inspection (`logs/step0_pickle_audit.txt`, `0` suspicious globals, `0` unallowlisted globals, `has_ext=False`, loaded strictly via allowlisted `RestrictedUnpickler`):

| File | Size (SI `B`) | MD5 Verified | Proto | Globals | Shapes / `NaN`/`Inf`/`0` |
|---|---:|---|---:|---:|---|
| `v0.pkl` | `2,350` | `78e8d6a4e4259c049ffa1bd0c9f59593` | `5` | `11` | `(208,)` `float64` (`0`/`0`/`0`) |
| `noise.pkl` | `3,619,766` | `b293c66c73b3abb05355a7f9dc2d3396` | `5` | `11` | `voltages`: `(100, 208)` `complex128` (`0`/`0`/`0`) |
| `potato_target.pkl` | `588,609,263` | `c1a2888b61638cb27c04c994106fe8e5` | `5` | `10` | `13,717` rows = `11 × 1,247` exact; `images` `64×64` (`area=29.0 px` all); `voltages_1khz`, `voltages_500khz`, `voltage_diff` `(13717, 208)` `complex128` (`0`/`0`/`0`) |

**Orientation & Polarity Check (`logs/step0_schema.txt`):**
- Direct `src.protocols.build_protocol_pairs("adj_d1", n_el=16, rel_order=False)` (`(k+1, k)` polarity) matches `v0.pkl` at **`r = +0.992600`** (`flip_b=False, flip_i=False, shift=0`).
- On `48` outer Run-0 `1 kHz` frames (`neg_ds`, potato `0.165` < saline `5.37 S/m`): `flip_b=False, flip_i=False, shift=0` in `img_y_down` (`atan2(ry, rx)`, `offset = -179.72°`) hits **`med_err = 1.65°` (`p90 = 3.81°`)** — equivalent to Stage 1C-C's `math_y_up` `(flip_b=True, flip_i=True, shift=0, offset=+179.68°)` (`med_err = 1.77°`, `p90 = 3.99°`). We map target `(x, y)` via `(-rx, -ry) * px_to_m` into `src.cem_2d`'s CCW frame without permuting raw channels.

---

## 2. Exp A — Signal, `voltage_diff` Mystery, Mismatch, `noise.pkl` & Reciprocity

Sources: [`results/expA_nolte_complex_audit.csv`](results/expA_nolte_complex_audit.csv), [`results/expA_summary.json`](results/expA_summary.json). Plot: `plots/expA_14833292_mismatch_noise_recip.png`.

| Signal | `min |V|` | `max |V|` | Bipolar `DR_med` (dB) | Global `DR` (dB) | `Im / Re` Norm |
|---|---:|---:|---:|---:|---:|
| `v0_mag_1khz` | `1.259e-04` | `2.955e-03` | `27.41` | `27.41` | `0.0000` |
| `noise_1khz` (`n=100`) | `1.185e-04` | `3.136e-03` | `27.51` | `28.45` | `0.1925` |
| `potato_1khz` | `1.306e-04` | `3.710e-03` | `23.90` | `29.07` | `0.2054` |
| `potato_500khz` | `6.358e-07` | `5.663e-03` | **`43.31`** | **`79.00`** | `0.4318` |
| `potato_voltage_diff` *(EXCLUDED)* | `1.146e-03` | `3.560e+02` | `38.37` | `109.85` | `0.5081` |

- **Exact `voltage_diff` formula solved:** `MAX |voltage_diff − (V_1kHz − V_500kHz) / V_500kHz| = 0.000e+00` across all `13,717 × 208` entries (`rel_err = 730.01×` vs `V_500kHz − V_1kHz`). Division by tiny uncalibrated `V_500kHz` (`6.358e-07`) blows magnitudes up to `356.0` — strictly **excluded** from all downstream tests.
- **Static `500 vs 1 kHz` mismatch (`V500 / V1`, all rows):** gain `min=0.0028`, `p10=0.5521`, `med=1.6215`, `p90=2.8381`, `max=5.8847`; phase `circ_mean = +168.30°`, `circ_med = +162.67°`, `R_bar = 0.6213`, `IQR = 64.28°`, `p10..p90_rel = [-64.57°, +80.29°]`.
- **Two distinct sessions split at `Run 5 → 6`:**
  - `Session A (runs 0–5)`: step vec jump `0.819–1.280%`; within-pos CV `V1 = 0.712%`, `V500 = 0.886%`; `fdC` RMS/`||V500|| = 1.310%` (`37.65 dB`).
  - **`Run 5 → 6` jump:** `V1` norm `+3.044%` (vec **`4.425%`**), **`V500` norm `+0.959%` (vec `15.143%`!)**, `c_i` shift **`med |dc|/c = 21.864%` (`max = 541.223%`)**!
  - `Session B (runs 6–10)`: step vec jump `0.285–0.910%`; within-pos CV **`V1 = 0.277%`**, **`V500 = 0.460%`** (`~2×` quieter than Session A).
- **`noise.pkl` (`1 kHz`, `n=100`; `NO_500KHZ_EMPTY_TANK_NOISE`):** single-frame complex vs `mean(noise)` **`2.021%` med (`33.89 dB`; RMS `2.113%`, `33.50 dB`)**; mag vs `v0` `2.757%` (`31.19 dB`); **`v0` vs `mean(|noise|)` = `1.893%`**. Consecutive **`pair-diff`** drops `10 dB` to **`0.639%` (`43.89 dB` cplx; `0.593%`, `44.54 dB` mag)** because of strong temporal drift (**`norm vs idx r = −0.6392`**). Inter-channel `Re` residual corr: `mean_r = +0.0004`, **`mean|r| = 0.2224`** (`2.77×` white `0.0804`); `potato r0–5` `V1_Re`: `mean_r = +0.1004` (`|r|=0.1167` vs white `0.0092`, `12.7×`), `V500_Re`: `mean_r = +0.0619` (`|r|=0.1739`, `18.9×`).
- **4-wire reciprocity (`104` `adj_d1` pairs):** `v0_mag_1khz` `2.779%`; `noise_1khz` `4.044%` cplx (`2.769%` mag, `1.114°`); `potato_1khz` **`3.058%`** (`1.619%` mag, `1.006°`); **`potato_500khz` raw `123.041%`** (`78.618%` mag, **`61.644°`**; `c_i` ratio **`123.753%`**) — confirming severe non-reciprocal per-channel `500 kHz` cable/MUX transfer functions! Dividing out static per-channel `H5_hat = r5_B / v_pred_std` drops Run-6 `V500` reciprocity from **`121.23%` → `1.54%`** (and confirms opposite-sign physics: `corr(Re dV_1kHz, Re dV_fd_Hcal) = −0.7170`, `Im/Re(dV_fd_Hcal) = 0.770` vs `dV_1kHz` `0.142`!).

---

## 3. Exp B — `c_i` Calibration, Complex vs Mag CV & `TinyGN` Regimes

Sources: [`results/expB_calibration_and_cv.csv`](results/expB_calibration_and_cv.csv), [`results/expB_recon_and_tinygn.csv`](results/expB_recon_and_tinygn.csv), [`results/expB_summary.json`](results/expB_summary.json). Plots: `expB_complex_fdeit_cv_and_drift.png`, `expB_recon_and_tinygn_regimes.png`.

### 3.1 Uncentered Residual Reduction & Cross-Session `c_i` Failure (`Train A r0–5 → Test B r6–10`)

- **Within Session A:** `raw fd` **`164.54%`** → `fdW` (`α_cplx = 1.1023 ∠ +155.84°`) **`55.85%`** → **`fdC (c_A)` `1.62%` (`101.5×` reduction!)**.
- **Session B:** fresh `c_B` **`1.27%`** (`+rank1_detrend`: **`1.13%`**). Applying **stale `c_A`** jumps **`11.8×`** to **`14.95%`** (`cm_remove` `14.93%`; **`rank1_detrend` `7.04%`, `2.12×` cut**).
- **Cross-session `Ridge` localization (`Train A → Test B`):** stale `c_A` collapses to **`73.97°` (`PE/R = 3.24`, `S8 = 0.125`)** (`cm_remove`: `73.31°`; `rank1_detrend`: `75.26°` — multi-channel shift cannot be fixed by rank-1 alone!) vs **fresh `c_B` `4.85°` (`PE/R = 0.164`, `S8 = 0.863`)**. **Lesson:** `c_i` MUST be re-calibrated after any session restart or contact re-seat.

### 3.2 Leak-Free Complex vs Magnitude-Only `Ridge(alpha=10.0)` CV (`all11` `n=13,717` & `Session B` `n=6,235`)

| Mode | `all11 pos_group5` (`med°` / `PE/R` / `S8`) | `all11 blk4×4` (`med°` / `PE/R` / `S8`) | `Sess. B pos_group5` (`med°` / `S8`) |
|---|---|---|---|
| `td_1khz_cplx` / `mag` | `2.88° / 0.075 / 0.903` vs `2.86° / 0.076 / 0.905` | `5.76° / 0.096 / 0.709` vs `5.61° / 0.096 / 0.731` | `2.33° / 0.928` vs `2.21° / 0.933` |
| `sf_500khz_cplx` | `2.93° / 0.037 / 0.910` | `5.07° / 0.054 / 0.768` | `2.79° / 0.922` |
| `fd_raw_cplx` / `mag` | `2.66° / 0.032 / 0.920` vs `5.31° / 0.072 / 0.836` | `5.24° / 0.048 / 0.725` vs `8.78° / 0.100 / 0.678` | `2.28° / 0.928` vs `3.68° / 0.898` |
| `fdW_alpha_cplx` / `mag` | `4.10° / 0.055 / 0.870` vs `5.75° / 0.084 / 0.817` | `6.39° / 0.073 / 0.768` vs `7.46° / 0.110 / 0.732` | `3.50° / 0.902` vs `4.62° / 0.867` |
| **`fdC_ci_cplx` / `mag`** | **`4.29° / 0.070 / 0.870` vs `22.38° / 0.337 / 0.446`** | **`7.97° / 0.103 / 0.677` vs `45.52° / 0.450 / 0.253`** | **`3.12° / 0.913` vs `12.06° / 0.642`** |

Preserving complex phase is essential for `fdEIT`: dropping phase in `fdC` worsens `all11 pos_group5` angular error **`5.2×`** (`4.29° → 22.38°`) and `PE/R` **`4.8×`**. (`fd_raw_cplx` slightly edges `fdC_ci_cplx` in supervised `Ridge` because `Ridge` mean-centers and fits per-channel weights without `|c_i|` noise amplification.) On `all11 blk4×4`, `rank1_detrend` slightly trims `fdW_alpha_cplx` (`6.39°→6.29°`, `S8 0.768→0.773`) and `fdC_ci_cplx` `med°` (`7.97°→7.92°`, `PE/R 0.103→0.101`; `p90 58.4°→71.7°`), while `cm_remove` lifts `fd_raw_cplx` (`S8 0.725→0.745`, `p90 72.0°→45.4°`).

### 3.3 Stratified Real Complex `fdEIT` Recon & `TinyGN_grid96_k12` Regime (`n=36`, Run 6)

| Modality | `λ` Setting (`λ_rel`) | Method | `PE/R` (`mm`) | `MAE°` | `S8` / `Q4` | `cos(k12,dir)` | `cos(fp32,i8)` | CPU `ms/f`* |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `td_1khz_Hcal_Re` | L-curve (`0.0056`) | `Tikhonov_p000` | `0.024` (`2.4`) | `1.0°` | `0.917 / 0.972` | — | — | `0.080` |
| `td_1khz_Hcal_Re` | L-curve (`0.0562`) | `TinyGN_k12_int8` | `0.121` (`11.8`) | `3.0°` | `0.833 / 0.861` | **`0.638`** | `0.99992` | `0.113` |
| `td_1khz_Hcal_Re` | `damped_10` / `50` | `TinyGN_k12_int8` | `0.102` / `0.087` | `2.4° / 2.2°` | **`1.000 / 1.000`** | **`0.988 / 0.992`** | `0.99998` | `0.103` |
| `fd_500_1k_Hcal_Re` | L-curve (`0.5623`) | `NOSER_p050` | `0.090` (`8.7`) | `3.0°` | `0.806 / 0.944` | — | — | `0.029` |
| `fd_500_1k_Hcal_Re` | L-curve (`0.5623`) | `Huber_IRLS_GN` | `0.083` (`8.1`) | `2.0°` | **`0.917 / 0.972`** | — | — | `40.295` |
| `fd_500_1k_Hcal_Re` | L-curve (`0.5623`) | `TinyGN_k12_int8` | `0.130` (`12.7`) | `6.4°` | `0.611 / 0.861` | **`0.907`** | `0.99994` | `0.102` |
| **`fd_500_1k_Hcal_Re`** | **`damped_10` / `50`** | **`TinyGN_k12_int8`** | **`0.098` / `0.080`** | **`3.2° / 3.7°`** | **`0.861 / 0.944`** | **`0.975 / 0.980`** | **`0.99997`** | **`0.101`** |
| `fdC_ci_raw_globph` | L-curve (`1.000`) | `NOSER_p050` | `0.052` (`5.0`) | `4.9°` | `0.861 / 0.944` | — | — | `0.037` |
| `fdC_ci_raw_globph` | L-curve (`1.000`) | `TinyGN_k12_int8` | `0.124` (`12.1`) | `7.9°` | `0.611 / 0.806` | **`0.735`** | `0.99990` | `0.102` |
| `fdC_ci_raw_globph` | `damped_10` / `50` | `TinyGN_k12_int8` | `0.120` / `0.129` | `4.6° / 4.5°` | **`0.861 / 0.972`** | **`0.961 / 0.985`** | **`0.99997`** | `0.102` |

*\*`ESTIMATED_INT8_BYTES = 4,516 B (4.41 KiB)` (`3,648` MACs/f) for `TinyGN_grid96_k12`; `SIMULATED_INT8_EVAL`; `DESKTOP_CPU_TIMING_ONLY`.* **Takeaway:** Reproduces Poin 4A (`KIT4`/`KIT5`) verbatim on real complex `fdEIT` — `k=12` drops sharply at low L-curve `λ_rel` (`cos = 0.638–0.907`), while in our damped `λ_rel = 10–50` regime it achieves **`cos(k12, dir) = 0.961–0.992`** and **`cos(fp32, int8_sim) >= 0.99990` (`ΔPE <= 0.45 mm`)**. Notably, `fdC_ci_raw_globph` (`φ_opt` global scalar phase only, no `1/H_500` amplification of dead channels) reaches `Q4 = 1.000` (`NOSER damped_10/50`), confirming why avoiding inverse-gain amplification on tiny channels helps noise stability.

---

## 4. Exp C — Real Complex `e0` Fault Test & `NOSER` `s_col` Guard

Sources: [`results/expC_complex_e0_faults.csv`](results/expC_complex_e0_faults.csv), [`results/expC_summary.json`](results/expC_summary.json). Plot: `plots/expC_complex_e0_noser_floor_fix.png`.

Dynamic masking via `src.robust_pperp.build_masked_channel_indices("adj_d1", [0], n_el=16, rel_order=False)` drops `52` channels touching `e0` (**`156/208` surviving**). Directly beneath `e0` (`tri #1568`, `[94.2, -3.0] mm`), `s_col` drops **`32.4×`** (`9.052e-07 → 2.794e-08`; near-`e0` median ratio `0.1254`).

| Strategy (`fd_500_1k_Hcal`, L-curve `λ_rel=0.10`, `n=36`) | `clean_0x` `PE mm / S8` | `fault_5x` `PE mm / S8 / hij` | `fault_20x` `PE mm / S8 / hij` | Blind-spot `||R[w]||` vs full |
|---|---:|---:|---:|---:|
| `unmasked_Tikh_p000` | `5.2 / 0.722` | `56.7 / 0.222 / 0.06` | `81.2 / 0.167 / 0.00` | — |
| `unmasked_NOSER_p050` | `9.8 / 0.722` | `36.4 / 0.222 / 0.00` | `49.6 / 0.139 / 0.00` | `1.00×` |
| `Huber_IRLS_raw_p000` | — | `45.3 / 0.389 / 0.06` | `94.2 / 0.167 / 0.36` | — |
| `Huber_IRLS_post_CM_trap` | — | `48.5 / 0.417 / 0.06` | `94.5 / 0.167 / 0.31` | — |
| `masked_e0_Tikh_p000` | `12.1 / 0.611` | `12.1 / 0.611 / 0.00` | `12.1 / 0.611 / 0.00` | — |
| `masked_e0_NOSER_unfloored` | `12.4 / 0.722` | `12.4 / 0.722 / 0.00` | `12.4 / 0.722 / 0.00` | `0.63×` (`damped_1`: `0.92×`) |
| **`masked_e0_NOSER_frozen_scol`** | **`12.3 / 0.750`** | **`12.3 / 0.750 / 0.00`** | **`12.3 / 0.750 / 0.00`** | **`0.04×` (`damped_1`: `0.05×`)** |
| `masked_e0_NOSER_floor25med` | `12.4 / 0.722` | `12.4 / 0.722 / 0.00` | `12.4 / 0.722 / 0.00` | `0.51×` (`damped_1`: `0.75×`) |

*(Note: Plot Panel C labels Poin 4A `KIT4 full_1264` `116.10×` separately as its clean-masked **node-amplitude** blow-up `+0.372 → +43.198`, distinct from Nolte `adj208`'s sensitivity-row `||R[w]||` ratios.)*

On `14833292 adj_d1_208`, **`masked_e0_NOSER_frozen_scol`** beats all strategies on L-curve `S8` (`0.750`, `Q4 = 0.861`, `0.00` hijack) while safely suppressing blind-spot sensitivity (`0.04×` vs `0.63–0.92×` un-floored; `td_1khz_Hcal`: `5.6 mm`, `S8 = 0.889`, `Q4 = 0.972` vs unmasked `83.6 mm`, `S8 = 0.167`). `Huber_IRLS_post_CM_trap` again degrades mildly relative to `Huber_IRLS_raw` (`fault_5x`: `45.3 → 48.5 mm` `fd`, `22.5 → 22.9 mm` `td`), and `52/208` (`25%`) faulty channels overwhelm Huber's breakdown point at `20×` RMS (`hijack = 0.31–0.36`).

---

## 5. Cross-Dataset Synthesis & Final `src/` Polish Recommendation

| Dataset | Freq / Dtype | Empirical Noise / Repeat | Recip. Med `%` | Key Lesson Validated |
|---|---|---|---:|---|
| `18407993` | `10/50/500/1000 kHz`, `|V|` | `43.31 dB` (`DF L1 1M`) | — | `fdC` survives `L0↔L1` (`SAR 1.56–2.26` vs `td 0.81–1.14`) |
| `19934632` | `10–100 kHz`, `1°` int phase | `29.48` raw / `38.43 dB` det. z | — | `run01` settling gate; no `1°` phase export; `mean_r=+0.83` |
| `KIT4`/`KIT5` (`24120439`) | `UNKNOWN`, real `float64` | `59.3–68.4 dB` pair (`8/9`) | `0.26–2.28%` | Wide-pattern skull gain; `NOSER` `63×→116×` blind-spot trap; `TinyGN` `λ >= 10` |
| **`Nolte` (`14833292`)** | **`1/500 kHz`, `complex128`** | **`33.9 dB` 1f / `43.9 dB` pair (`1k` only)** | **`3.1%` (`1k`) / `123%` (`500k` raw → `1.5%` `H_cal`)** | **Fresh `c_i` `164.5→1.62%` (stale `14.95%` fails!); phase cuts err `5.2×`; `frozen_scol` `S8=0.750`; `TinyGN k12` `λ>=10` `cos>=0.961`** |
| `#4B G2a` Target | Simultaneous `10/100 kHz`, `complex128` | `64.55–74.80 dB` (`Cons K=64* +10 dB`) | `< 1%` design goal | **`~21–41 dB` quieter** than `14833292` `1f`/`pair` noise |

**Concrete `src/` polish recommendation (before wrapping up experimental validation):**
1. Add an optional **`s_col_ref: np.ndarray | None = None`** (or `s_col_floor_frac: float = 0.0`) parameter to `src/tinygn.py` (`build_weighted_tikh_svd`) — keeping existing defaults `None`/`0.0` for 100% backward compatibility — so every masked `NOSER` caller freezes `s_col` from the unmasked baseline Jacobian automatically (eliminating the `KIT4` `116×` blow-up while preserving or improving `14833292` `S8 = 0.750`).
2. Add a session/impedance **`c_i` freshness check** into the `#4B` firmware spec (mandatory `c_i` re-calibration after any restart, cable swap, or `> 2–5%` baseline drift — justified directly by `14833292`'s `Run 5 → 6` `15.1%` `500 kHz` jump!).
3. **All real-data gaps (`24120439`, `18407993`, `19934632`, `14833292`) are now closed** — proceed to optional `src/tinygn.py` `s_col_ref` polish + `progress.md` checkpoint, then `#4B` Option C datasheets/LTspice & KTI MTIC 2027 drafting!
