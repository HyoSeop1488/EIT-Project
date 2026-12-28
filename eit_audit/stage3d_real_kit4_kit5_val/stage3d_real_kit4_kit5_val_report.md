# Stage 3D Real-Data Validation Report (`stage3d_real_kit4_kit5_val`) — Zenodo `24120439` (`KIT4` Agar Cylinder & `KIT5` 3D Head Tank)

- **Date (UTC):** `2026-12-27` | **Environment:** Google Colab CPU (`Python 3.13.18`, `numpy 2.4.6`, `scipy 1.16.3`, `h5py 3.14.0`, `numba 0.64.0`, `matplotlib 3.10.0`; zero packages installed/upgraded)
- **Repo / Branch / `HEAD`:** `HyoSeop1488/EIT-Project`, `feat/step3b-1`, `cae6cce` (**read-only reuse of promoted `src/` modules; zero edits to `src/`, `configs/`, `notebooks/`, `README.md`, `AGENTS.md`, `eit_audit/progress.md`, or prior frozen `eit_audit/stage*/` archives; zero Git commits/pushes**)
- **Dataset:** Zenodo [`24120439`](https://doi.org/10.5281/zenodo.24120439) (`cc-by-4.0` data/meshes/Jacobians; `MIT` `ExampleCodes` — static text read only, never executed)
- **`SEED`:** `42` | **Exp B Wall Time:** `302.93 s` (`5m 05s` total)
- **Primary Summary JSON:** [`results/stage3d_real_kit4_kit5_val_metrics.json`](results/stage3d_real_kit4_kit5_val_metrics.json)

---

## 0. Scope Boundaries & Honest Caveats (Read First)

- **`NON_CLINICAL_PHANTOM`:** Physical saline/agar tank results (`KIT4` `2.26× / 0.50×`, `KIT5` `1.175×` conductive cylinders) validate forward/inverse solvers, dynamic fault masking, drift mitigation, and quantization parity — they do **not** establish clinical cranial `fdEIT` sensitivity.
- **`EXCITATION_FREQ_UNKNOWN` & `SINGLE_FREQ_REAL_DATA`:** Neither `KIT4` nor `KIT5` states excitation frequency (`kHz`) in `README.md`, tracking PDFs, `units_info`, or `ExampleCodes`. Voltages are real `float64` (NOT complex dual-frequency `10/100 kHz` `fdEIT`).
- **`PDF_TOOLS_NOT_INSTALLED`:** `pdftotext`, `pypdf`, `pypdf2`, `pdfplumber`, and `fitz` were not pre-installed in this Colab runtime; tracking PDFs were scanned via pure-Python `zlib` `BT/ET` stream extraction (zero installs), recovering exact metadata (`KIT4` `1.35 / 3.05 / 0.67 mS/cm`, `16 el 2.5×7 cm`; `KIT5` `4.00 / 4.70 mS/cm`, `32 el r=0.5 cm`, `h=5.4 cm`, `r=3.0/4.0 cm`).
- **`SHIPPED_MESH_EXACT` vs `SURROGATE_TANK_MESH_APPROX`:** Zenodo `24120439` **does ship** exact 2D/3D computational meshes and precomputed Jacobians (`J_AgarCylinderPhantom.mat` `[1264×1197]`, `J_HeadPhantom.mat` `[2048×8848]`). Reconstructions using promoted `src.cem_2d` and `src.fvm3d_cem` proxies are tagged **`SURROGATE_TANK_MESH_APPROX`** prominently.
- **`NO_RULER_GROUND_TRUTH_COORDS`:** Dataset docs supply dimensions, conductivities, region names (`Middle`/`Back`/`Front`), and photos, not exact `(x, y, z)` mm centers. Quantitative `PE (mm)`, `PE/R`, `MAE (°)`, `Sec8`, and `Quad4` are anchored to **`SHIPPED` consensus centroids** (`REL_TO_SHIPPED_FULL_TIKH_LCURVE` on `KIT4`, `REL_TO_SHIPPED_NOSKULL_CONSENSUS` on `KIT5`). `region_acc`, `side_acc`, `RES`, `AR`, and `SD` are independent of those anchors.
- **`TinyGN` & Fault Scope Labels:** `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`, and `SYNTHETIC_E0_FAULT_INJECTED_INTO_REAL_FRAME`.
- **Cross-Domain Transfer:**
  - `KIT4_AgarCylinder`: **`CROSS_DOMAIN_TRANSFER_SKIPPED: PROTOCOL_OR_GEOMETRY_MISMATCH`** (`freq UNKNOWN`, dual opposite-sign inclusions `2.26×/0.50×` vs single-inclusion training, `+7.03°` CCW `el[0]` offset, `7 cm` tank height vs 2D unit-depth slice).
  - `KIT5_HeadPhantom`: **`CROSS_DOMAIN_TRANSFER_SKIPPED: PROTOCOL_OR_GEOMETRY_MISMATCH`** (`32`-el 3D head vs `16`-el 2D ring, 4 non-`adj_d1` patterns on even electrodes only, `freq UNKNOWN`).

---

## 1. Step 0 — Download, MD5, Zip Safety & Schema Audit

All `5` target files passed live Zenodo API cross-check vs `manifest_zenodo_selected.json`, exact byte-size + MD5 verification, and zip safety checks (`0` `..` traversal, `0` leading `/`, `0` symlinks, `< 1.5 GB` uncompressed):

| File | Bytes (SI) | MD5 Match | Zip Entries / Uncomp. |
|---|---:|---|---|
| `README.md` | `3,507` | `md5:a0059e5940ba71f45a689e93f3254f55` | — |
| `KIT4AgarCylinderTank_DataTracking.pdf` | `122,671` | `md5:a277413fa36f07876fd91278f7871454` | — |
| `KIT5HeadTank_DataTracking.pdf` | `602,985` | `md5:260cc02dbb66102ff350c176a882ec50` | — |
| `AgarCylinderPhantom.zip` | `12,482,688` | `md5:658694f69f64075b6fefec2e2c597131` | `26` / `12.52 MB` SI |
| `HeadPhantom.zip` | `151,384,895` | `md5:a3b7c24dfd85a2248cfe5e3292e9ef92` | `106` / `151.78 MB` SI |

**Key schema verifications (`logs/step0_schema.txt`):**
- **Matrix flattening order:** HDF5 `(N_exc, N_el)` **`C-order` (`V.reshape(-1)`)** matches both shipped Jacobians (`KIT4` `corr(J@ds, dV) = 1.0000` vs `F-order` `0.2627`; `KIT5` `res = 0.038–0.157` vs `F-order` `0.977`).
- **Channel counts & NaN/Inf/zero:** `0` NaN, `0` Inf, `0` exact zeros across all `KIT4` (`2` meas `.mat`) and `KIT5` (`27` meas `.mat` = `18` targets + `9` refs) files. Note: `3o20_Back_NoInc` and `3o30_Front_NoInc` are value-identical (`||3o20 − 3o30|| = 0.000e+00`).
- **Current injection layout:** `KIT4` injects `3.0 mA` across `79` rows (`0..15` `adj`, `16..31` `skip-1`, `32..47` `skip-2`, `48..63` `skip-3`, `64..78` `all-against-0`). `KIT5` injects `~0.994 mA` strictly on the **`16` even electrodes** (`max|I[:, 1::2]| = 0.0`) across `64` rows (`0..15` `skip-5 d=6`, `16..31` `non-uniform`, `32..47` `skip-1 d=2`, `48..63` `skip-3 d=4`).
- **Protocol polarity catch (`src.protocols`):** `build_protocol_pairs("adj_d1", n_el=16, rel_order=False)` uses `(k+1, k)` polarity (`V[k+1] − V[k]`), fixing `KIT4 adj_d1_208` `V_ref` correlation vs `src.cem_2d` from `−0.99878` to **`+0.99878`**.
- **Photographed geometry:** `KIT4 1o1` has `+small` (`3.05 mS/cm`, SE near `el 14–16`) and `-large` (`0.67 mS/cm`, NW/N near `el 4–9`). `KIT5` maps `Back = −Y`, `Middle ≈ +1.3 cm`, `Front = +Y`, all on `+X`.

---

## 2. Exp A — Empirical Measurement, SNR, Drift, Reciprocity & DR Audit

Source: [`results/expA_kit4_kit5_measurement_audit.csv`](results/expA_kit4_kit5_measurement_audit.csv), [`results/expA_summary.json`](results/expA_summary.json). Plot: `plots/expA_kit4_kit5_dr_snr_reciprocity.png`.

### 2.1 `KIT4 AgarCylinderPhantom` (`16` el, `r=14 cm`, `3.0 mA`, freq `UNKNOWN`)

| Pattern Subset | `n_ch` | Empirical `ADC DR` (dB) | Shift `%` (`1o1 vs 1o0`) | 4-Wire Recip. Med `%` |
|---|---:|---:|---:|---:|
| `full_1264` (single-ended*) | `1,264` | `97.39`* | `25.184%` | `0.726%` |
| `adj_d1_rows0_15` | `256` | `44.50`* | `22.086%` | `2.101%` |
| `skip1_d2_rows16_31` | `256` | `76.26`* | `24.452%` | `0.755%` |
| `skip2_d3_rows32_47` | `256` | `37.04`* | `25.953%` | `0.609%` |
| `skip3_d4_rows48_63` | `256` | `75.75`* | `26.864%` | **`0.548%`** |
| **`adj_d1_bipolar_208ch`** | **`208`** | **`18.98`** | `27.989%` | `2.101%` |
| `skip1_d2_bipolar_192_adjmeas` | `192` | `15.72` | `31.453%` | — |
| `skip2_d3_bipolar_192_adjmeas` | `192` | `21.83` | `29.714%` | — |
| `skip3_d4_bipolar_192_adjmeas` | `192` | `16.83` | `31.799%` | — |

*\*Single-ended voltages cross zero, inflating raw `max/min |V|` DR (`KIT5` single-ended similarly `77.6–106.2 dB`). Bipolar non-current-carrying `KIT4` pairs give realistic **`15.72–21.83 dB`** DR — right alongside `18407993` (`13.15 dB` med) and simulated `G2a opp_unique_d8` (`17.11 dB`).*

### 2.2 `KIT5 HeadPhantom` Repeatability, Drift Structure & Benchmark Gap

- **Repeatability (`9` duplicate pairs, `full_2048`):** Overall range `0.0381%–0.3105%`. `3o10_Middle_NoInc` is a mild outlier (`0.3105%`, pair `50.16 dB`, est. single-frame `53.17 dB`, `norm_drift = +0.1879%`). Across the remaining **`8` duplicate pairs**: pair diff `0.0381%–0.1085%`, **pair SNR `59.29–68.39 dB` (median `64.60 dB`)**, **est. single-frame SNR `62.30–71.40 dB`**.
- **Residual correlation & drift:** `mean cos(dV_repeat, V) = +0.480` (range `+0.067..+0.805`) with `I_diff = 0.038%–0.049%`, showing substantial common-mode current-amplitude drift. Subsampled 128-ch inter-channel Pearson `mean_r = −0.006` (`mean|r| = 0.410` vs white-noise `n=9` expectation `0.292`), sharply cleaner than `19934632` (`mean_r = +0.740 / +0.830`).
- **Comparison vs prior real benchmarks & `#4B` target envelope:**
  - `19934632` (`r2–4 raw` / `det. z`): `29.48` / `38.43 dB`
  - `18407993` (`DF L1 1M`): `43.31 dB`
  - **`KIT5` (lab multi-average, single-freq):** **`59.29–68.39 dB` pair (`62.30–71.40 dB` single-frame)** — **`~21–25 dB` quieter** than `18407993` and **entering the `#4B` target band (`64.55–74.80 dB`)**! *(Note: `KIT5` achieves this on single-freq lab bench hardware, NOT portable simultaneous `10/100 kHz` `fdEIT`.)*

### 2.3 `KIT5` Frontal Skull Attenuation & Reciprocity by Pattern (`1.175×` Contrast)

| Pattern | `Front_Small` NS→Sk (`ratio`) | `Front_Large` NS→Sk (`ratio`) | Recip. Med `%` (Sk) | Repeat SNR (dB) |
|---|---:|---:|---:|---:|
| `full_2048` | `3.5045% → 0.4285%` (`8.18×`) | `5.1324% → 0.9840%` (`5.22×`) | `0.675%` | `67.01` |
| `skip1_d2` (`rows 32:48`) | `3.1189% → 0.2798%` (`11.15×`) | `4.3913% → 0.6270%` (`7.00×`) | `2.284%` | `68.36` |
| `skip3_d4` (`rows 48:64`) | `3.6929% → 0.4004%` (`9.22×`) | `5.3235% → 0.9095%` (`5.85×`) | `0.975%` | `65.18` |
| `skip5_d6` (`rows 0:16`) | `3.5684% → 0.4528%` (`7.88×`) | `5.2843% → 1.0406%` (`5.08×`) | `0.341%` | `68.31` |
| **`non_uniform` (`rows 16:32`)** | **`3.5818% → 0.5165%` (`6.94×`)** | **`5.4019% → 1.1990%` (`4.51×`)** | **`0.258%`** | `67.04` |

Both tanks show the exact same reciprocity advantage for wider patterns: `KIT4` drops `2.101% (adj) → 0.548% (skip-3)`, and `KIT5` drops `2.284% (skip-1) → 0.258% (non-uniform)`.

---

## 3. Exp B — Reconstructions, Promoted `src/` Surrogates & `e0` Fault Stress Test

Sources: [`results/expB_real_recon_metrics.csv`](results/expB_real_recon_metrics.csv), [`results/expB_tinygn_quant_and_budget.csv`](results/expB_tinygn_quant_and_budget.csv), [`results/expB_tinygn_rank_regime_check.json`](results/expB_tinygn_rank_regime_check.json), [`results/expB_real_e0_fault_check.csv`](results/expB_real_e0_fault_check.csv). Plots: `expB_kit4_recon_comparison.png`, `expB_kit5_headtank_recon_and_metrics.png`, `expB_real_e0_fault_and_tinygn_fp32_int8.png`.

### 3.1 Promoted `src/` Forward Solver Verification (`SURROGATE_TANK_MESH_APPROX`)

| Proxy | Module | Size | `sym_err` | `recip_err` | `gauge_err` | `V_ref` Corr vs Real | Build / Solve |
|---|---|---:|---:|---:|---:|---:|---:|
| `KIT4` disk (`r=0.14 m, h_z=0.07 m, +7.03°`) | `src.cem_2d` | `977` nodes / `1,824` tris | **`0.0`** | `1.82e-15` | exact saddle | `full1264: +0.99949` / `adj208: +0.99878` | `0.066 s` |
| `KIT5` 3D head (`h=8.0 mm`, no interior skull) | `src.fvm3d_cem` | `3,673` active vox, `32` el | **`2.82e-18`** | `1.90e-11` | `3.26e-09` | `full2048 NoSkull: +0.99578` | `6.82 s` / `6.13 s` |

On `KIT4 adj_d1_208`, `src.cem_2d` (`NOSER p=0.50`) achieves `+PE = 11.5 mm (S8=1, Q4=1, MAE=0.8°)` and `−PE = 7.0 mm (S8=1, Q4=1, MAE=7.0°)`. On `KIT5` (`n=12` canonical frames), `src.fvm3d_cem` achieves **median `PE = 10.12 mm` (`NoSkull 4.92 mm`, `Skull 15.77 mm`), `PE/R = 0.104`, `MAE = 2.06°`, `S8 = 1.000`, `region_acc = 1.000`, `side_acc = 1.000`!**

### 3.2 `KIT5` Reconstruction Comparison (`n=18` Real Target States, `SHIPPED_MESH_EXACT`, L-curve `λ_rel`: Tikh `0.0439`, NOSER `0.1389`)

| Method | Med `PE (mm)` | `PE/R` | Med `MAE (°)` | `S8` | `Reg` | `RES` | CPU `ms/f`* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Tikhonov_Lcurve` (`p=0.0`) | `9.91` | `0.102` | **`2.79°`** | **`1.000`** | **`1.000`** | **`0.213`** | `11.31` |
| **`NOSER_p050_Lcurve` (`p=0.50`)** | **`8.39`** | **`0.087`** | `4.62°` | **`1.000`** | **`1.000`** | `0.224` | `11.49` |
| `Huber_IRLS_GN_p050` | `9.30` | `0.096` | `5.09°` | **`1.000`** | **`1.000`** | `0.231` | `4,019.57` |
| `TinyGN_grid96_k12_fp32` *(L-curve)* | `53.93` | `0.556` | `26.41°` | `0.556` | `0.500` | `0.228` | `0.005` |
| `TinyGN_grid96_k12_int8sim` *(L-curve)* | `54.01` | `0.557` | `26.09°` | `0.556` | `0.556` | `0.228` | `0.271` |

*\*`DESKTOP_CPU_TIMING_ONLY`. Breakdown (`NoSkull n=8` / `Skull n=10`): `Tikhonov` `0.49 / 11.96 mm` (`S8=1.000`); `NOSER` `3.21 / 14.76 mm` (`S8=1.000`); `Huber` `4.86 / 14.38 mm` (`S8=1.000`).*

**`KIT5` Skull (`n=9`) drift mitigation ablation (`NOSER p=0.50`):** `raw = 14.76 mm`, `rescale_alpha_real = 14.46 mm` (**best, `−0.30 mm`**), `rank1_detrend = 14.74 mm`, `cm_remove = 14.76 mm` (all `S8 = 1.000`).

### 3.3 Honest Discovery: `TinyGN_grid96_k12` Quantization Parity vs Low-Rank Operating Regime

- **Footprint & `fp32 → int8_sim` parity (`ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`):**
  - `KIT4 adj_d1_208`: **`4,516 B` (`4.41 KiB`)**, `3,648` MACs, `cos = 0.9877`, `ms_i8 = 0.241`
  - `KIT4 full_1264`: **`17,188 B` (`16.79 KiB`)**, `16,320` MACs, `cos = 0.9522`, `ms_i8 = 0.370`
  - `KIT5 full_2048`: **`26,596 B` (`25.97 KiB`, > 24 KiB)**, `25,728` MACs, `cos = 0.9992`, `ΔPE = +0.58 mm`, `ms_i8 = 0.271`
- **Why `TinyGN_grid96_k12` degraded at sharp L-curve `λ_rel = 0.01–0.14` (`expB_tinygn_rank_regime_check.json`):**
  - At low `λ_rel`, `R_g = P @ R_n` has a **flat singular spectrum** (`KIT4 full_1264` @ `0.01`: `s₁₂/s₁ = 0.622`, `cos(k=12, direct) = 0.1766`; `KIT5` @ `0.14`: `cos = 0.709`, `dir PE = 29.6 mm` vs `k12 PE = 66.0 mm`).
  - **At Stage 3B's skull-damped `λ_rel = 10–200` regime**, `k=12` matches direct `grid96` nearly exactly:
    - `KIT4 adj_d1_208` @ `λ_rel = 10 / 50`: **`cos(k=12, direct) = 0.9815 / 0.9973`** (both `+SE` and `−NW` peaks recovered!).
    - `KIT4 full_1264` @ `λ_rel = 50`: **`cos = 0.9402`**.
    - `KIT5 full_2048` @ `λ_rel = 200`: **`cos = 0.9947`**, `k12 PE = 19.95 mm` vs `dir PE = 19.94 mm` (`Δ = 0.01 mm`!), `S8 = 0.667`.
  - **Engineering takeaway:** `TinyGN_grid96_k12` is validated as a **low-rank localization operator for damped `λ_rel >= 10–200` regimes**, NOT a drop-in substitute for sharp `λ_rel = 0.01–0.14` multi-target imaging.

### 3.4 Real-Data Single-Electrode `e0` Fault Stress Test (`SYNTHETIC_E0_FAULT_INJECTED_INTO_REAL_FRAME`, `p=0.0`)

| Tank / Pattern | Clean Tikh | Unmasked `e0` Fault | Huber post-`CM P⊥` (trap) | Huber raw residual | **Dynamic Masked `e0` (`p=0.0`)** | Masked `e0` `NOSER p=0.50`* |
|---|---:|---:|---:|---:|---:|---:|
| `KIT4 full_1264` (`840/1,264` surv) | `+0.0 / −0.0 mm` (`S8=1/1`) | `+20.9 / −154.3` (`1/0`) | `+75.2 / −128.0` (`0/0`) | `+75.3 / −128.7` (`0/0`) | **`+2.0 / −4.5 mm` (`1/1`)** | `+72.3 / −75.2` (`0/0`) |
| `KIT4 adj_d1_208` (`156/208` surv) | `+37.3 / −10.0 mm` (`S8=1/1`) | `+100.9 / −18.6` (`0/0`) | `+67.4 / −127.2` (`0/0`) | `+59.6 / −125.3` (`0/0`) | **`+36.4 / −5.0 mm` (`1/1`)** | `+32.7 / −4.7` (`1/1`) |
| `KIT5 Skull n=6` (`1,705/2,048` surv) | `11.64 mm` (`S8=1.000`) | `57.92 mm` (`0.333`) | `24.76 mm` (`0.500`) | **`17.41 mm` (`0.667`)** | **`11.33 mm` (`1.000`)** | `15.31 mm` (`1.000`) |

**Two critical real-data engineering catches verified:**
1. **Phase 3C unmasked-`P⊥` smearing trap reproduced on real `KIT5` data:** Applying mean-removal (`cm_remove`) before Huber degrades `med PE` from `17.41 mm (S8=0.667)` to `24.76 mm (S8=0.500)`.
2. **NEW **`NOSER` blind-spot blow-up trap** discovered on `KIT4`:** Under hard `e0` masking (`840/1,264` surviving), `s_col` at node `idx=2` right beneath `e0` drops **`63×`** (`1.690e-4 → 2.681e-6`). Recomputing un-floored `NOSER p=0.50` (`s_col^−0.5`) blows up that single node by **`116×`** (`+0.372 → +43.198` on **clean** masked data!). **Rule:** Always use `p=0.0` (standard `Tikhonov`) or freeze/floor `s_col` from the unmasked baseline Jacobian whenever applying dynamic electrode masking or outlier downweighting.

---

## 4. Comparison vs Cranial `fdEIT` & Recommendation for Poin 4B (`14833292`)

| Property | `KIT4` (`24120439`) | `KIT5` (`24120439`) | Cranial `fdEIT` Target (`3888381` / `#4B`) |
|---|---|---|---|
| Electrodes / Geometry | `16` el 2D cyl (`r=14 cm`) | `32` el 3D head tank | `16` el staggered 2-ring `G2a` (`44/68 mm`) |
| Frequency / Data Type | `UNKNOWN`, real `float64` | `UNKNOWN`, real `float64` | Simultaneous `10/100 kHz`, `complex128` |
| Contrast | `2.26× / 0.50×` agar | `1.175×` conductive (skull shell) | Dispersive `ΔΔU_fd,c` (`~0.009–0.050%`) |
| Empirical Noise / Repeat | `N=1` (no repeat) | `59.3–68.4 dB` pair (`8/9` pairs) | `#4B` target: `64.6–74.8 dB` (`K=64* +10 dB`) |

**Recommendation for Poin 4B (Zenodo `14833292`, `~588.6 MB` SI `potato_target.pkl`):** **`GO (CONDITIONAL, TARGETED)`**. `KIT4`/`KIT5` (`24120439`) rigorously validated our real-data `cem_2d`/`fvm3d_cem` solvers, `e0` dynamic masking (`+NOSER` blind-spot catch), drift handling, and `TinyGN` `int8_sim` regime limits — **but cannot test complex dual-frequency `c_i` calibration, `+155.7°` phase rotation, or `0.55–2.84×` inter-frequency gain mismatch**. Running Poin 4B specifically on `potato_target.pkl` (`1/500 kHz complex128`, excluding unreliable `voltage_diff`, skipping real-only `pla_target.pkl` for complex checks, applying `(flip_b=True, flip_i=True, shift=0, +180°)` handedness fix, and noting no `500 kHz` empty-tank noise exists) closes the remaining **complex `fdEIT`** real-data gap.
