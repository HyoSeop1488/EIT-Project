# Stage 1C-C Report (Google Colab) — Zenodo `24120439` (KIT4/KIT5 HDF5) & `14833292` (Nolte Real fdEIT/tdEIT) Audit + Initial TinyML `int8` Benchmarks

- **Date:** `2026-12-26` | **Environment:** Google Colab (`Python 3.13.18`, `numpy 2.4.6`, `scipy 1.16.3`, `pandas 2.2.3`, `sklearn 1.6.1`, `matplotlib 3.10.0`, `h5py 3.14.0`, `torch 2.14.1+cpu`, `pyeit` OK).
- **Env Protection:** `h5py 3.14.0` was already pre-installed; `pypdf 7.4.2` was installed with `--upgrade-strategy only-if-needed` (`numpy 2.4.6` and `torch 2.14.1+cpu` verified **unchanged**).
- **Safety Compliance:**
  - Zero downloaded `.py`/`.m` scripts executed (static text read only).
  - Zero raw `pickle.load()` calls — all 4 `.pkl` files passed O(1)-RAM lazy streaming `pickletools.genops` audits (`0` suspicious globals, `has_ext=False`) and were deserialized strictly via allowlisted `RestrictedUnpickler`, one large pickle at a time with `del` + `gc.collect()`.
  - Zip archives passed `..`, leading `/`, symlink, and `< 1.5 GB` uncompressed checks (macOS `._*` AppleDouble entries skipped during `.mat` reads).
  - Zero edits to `configs/dielectric_params.json` (all **12 dual-frequency `10/100 kHz` human tissue slots remain `UNVERIFIED_NEEDS_LITERATURE`**).
  - Zero `git commit` or `git push` run from Colab.

---

## 1. Download & MD5 Verification Summary (`12/12 OK`, `1,263.98 MB` SI)

All manifest entries matched live Zenodo API URLs, byte sizes, and MD5 checksums (`MATCH`), plus 3 small doc PDFs found on live record `24120439` (`GettingStarted.pdf`, `KIT4Agar_KIT5Head_DataTracking.pdf`, `KIT4AgarChestTank_DataTracking.pdf`). `3888381/realistic_tet_mesh_6c.msh` and `18440110` were skipped as planned (reserved for Phase 3B). Remaining `/content` free space: **`114.05 GB`**.

---

## 2. KIT4 `AgarCylinderPhantom` & KIT5 `HeadPhantom` (`24120439`, HDF5 v7.3)

Both `.mat` measurement sets are MATLAB v7.3 HDF5 (`voltages_matrix`, `currents_matrix`, `units_info` = `'voltages are in Volts, currents are in milli Amperes'`; MATLAB `[N_el x N_inj]` reads transposed in `h5py` as `(N_inj, N_el)`). Meshes/Jacobians are v5/v7 MAT. **Excitation frequency (`kHz`) is NOT stated in `README.md`, `GettingStarted.pdf`, tracking PDFs, or `units_info` → recorded as `UNKNOWN`.**

### 2.1 KIT4 `AgarCylinderPhantom` (`16` el, `I = 3.0 mA`, freq `UNKNOWN`)
- Full `1,264`-ch (`79 × 16`): `||V_2Incs − V_NoInc||₂ / ||V_NoInc||₂ =` **`25.1843%`** (`||V_NoInc|| = 4.1764 V`, `||V_2Incs|| = 5.1430 V`).
- Adjacent block (`rows 0:16`):
  - Full `16 × 16 = 256` ch: `22.0859%`
  - Non-current-carrying single-ended (`16 × 14 = 224` ch): `32.9718%`
  - **Bipolar adj-adj (`16 × 13 = 208` ch):** **`27.9893%`** (`||V_NoInc|| = 0.18957 V`)

### 2.2 KIT5 `HeadPhantom` (`32` el, `I = 0.996 mA`, `1.175×` contrast: `4.00 → 4.70 mS/cm`, freq `UNKNOWN`)
*Caveat: KIT5 is a 32-electrode 3D head phantom with a physical skull shell, NOT directly comparable 1-to-1 with Stage 2A's 16-electrode 2D circular solid ring (`σ_skull = 0.010` vs `σ_brain = 0.107`, `10.7×` contrast).*

- **Baseline voltage ratio (`NoInc`):** `||V_NoInc_NoSkull|| / ||V_NoInc_Skull||` = **`0.740×–0.754×`** (i.e., **`||V_Skull|| / ||V_NoSkull|| = 1.33×–1.35×`**, peak `1.40×–1.52×`), markedly smaller than Stage 2A's 2D solid-ring peak boost (`7.29×` `n_layer=8`, `5.82×` `n_layer=10`).
- **Duplicate run repeatability (KIT5 noise floor):** **`0.038%–0.109%`** (`3o10` = `0.310%`), enabling clean detection even at `0.28%–0.43%` shifts behind the frontal skull.
- **Full `2,048`-ch (`64 × 32`) paired inclusion attenuation:**

| Position | Inclusion | `NoSkull` shift % | `Skull` shift % | `||ΔV_NS|| / ||ΔV_SK||` | Rel. Shift Ratio (`NS / SK`) |
|---|---|---:|---:|---:|---:|
| `Middle` | `SmallInc` (`r=3 cm`) | `0.6032%` | `0.6886%` | `0.648×` | `0.876×` |
| `Middle` | `LargeInc` (`r=4 cm`) | `0.9968%` | `0.9789%` | `0.754×` | `1.018×` |
| `Back` | `SmallInc` (`r=3 cm`) | `1.4477%` | `0.8113%` | `1.340×` | `1.784×` |
| `Back` | `LargeInc` (`r=4 cm`) | `2.6104%` | `1.2488%` | `1.570×` | `2.090×` |
| **`Front`** | **`SmallInc` (`r=3 cm`)** | **`3.5045%`** | **`0.4285%`** | **`6.164×`** | **`8.179×`** |
| **`Front`** | **`LargeInc` (`r=4 cm`)** | **`5.1324%`** | **`0.9840%`** | **`3.931×`** | **`5.216×`** |

- **Per-pattern attenuation on `Front` (`1.175×` contrast behind thick frontal bone):**
  - `skip-1` (`rows 32:48`, `dist=2`, most adjacent-like): `Small` `3.119% → 0.280%` (**`11.15×`** rel / **`8.69×`** `||ΔV||`); `Large` `4.391% → 0.627%` (**`7.00×`** rel / **`5.46×`** `||ΔV||`).
  - `skip-3` (`rows 48:64`, `dist=4`): `Small` `9.22×` rel; `Large` `5.85×` rel.
  - `skip-5` (`rows 0:16`, `dist=6`): `Small` `7.88×` rel; `Large` `5.08×` rel.
  - **`non-uniform` (`rows 16:32`, wide):** `Small` `3.582% → 0.516%` (**`6.94×`** rel / **`5.09×`** `||ΔV||`); `Large` `5.402% → 1.199%` (**`4.51×`** rel / **`3.30×`** `||ΔV||`) — nearly **2× better frontal-skull penetration** than `skip-1`!
  - *(Note: individual `_1`/`_2` checks confirmed `Middle`'s `~0.6–1.0%` shift is repeatable across runs, not a single corrupted frame.)*

---

## 3. Nolte `14833292` Tank Dataset Audit & Critical Data Quirks

Streaming `pickletools.genops` opcode audit confirmed **0 suspicious globals** and `has_ext=False` across all 4 files (`v0.pkl`: 11, `noise.pkl`: 11, `pla_target.pkl`: 11, `potato_target.pkl`: 10 globals — exact subset of Stage 1C-B's allowlist).

**Three critical discrepancies vs `Dataset_Description.pdf` discovered:**
1. **`pla_target.pkl` is REAL `float64` (`|V|`), NOT `complex128`**, with **`64×64` images** (not `32×32`) and **`13,718` rows** (`11 × 1,247 + 1` duplicate at row `7482`, `(39.0, 4.0)`). Comparing `PLA` against complex `noise.pkl` would produce a fake `AUROC = 1.0` from `Im(noise) ≠ 0` (`19.25%` of real norm) vs `Im(PLA) = 0`; therefore all `PLA` binary evaluations strictly use **magnitude-domain references** (`v0` and `mean(|noise|)`).
2. **`potato_target.pkl` is `complex128`** (`13,717 = 11 × 1,247` exact, **`64×64` images**), with **`+155.7°` phase rotation** and **channel-dependent gain** (`|V500/V1|` p10–p90 = `0.55–2.84`) between `1 kHz` and `500 kHz`, plus a **`+3.0%` session jump in `V1` between Run 5 and Run 6** (`0.01738 → 0.01790`). Within-position CV across 11 runs: `PLA = 0.48%`, `potato V1 = 2.15%`, `potato V500 = 7.07%`.
3. **Stored `voltage_diff` columns do NOT equal raw `V − v0` or `V500 − V1`** (`rel_err ≈ 1.0`; `PLA` `voltage_diff` is strictly positive `[0.004, 1.162]`, mean `~0.18`; `potato` `voltage_diff` has `||dV|| ≈ 27.9`). All benchmarks therefore recompute clean physics-based differences directly from `voltages`, `voltages_1khz`, `voltages_500khz`, `v0`, and `mean(noise)`.

**Channel Profile Alignment (`v0` vs `pyeit 1.2.4` homogeneous `adj-208`, `n_layer=8`):**
- **Pearson `r = 0.99338` at `shift = 0`, `flipped_blocks = False`, `flipped_inner = False`** (exact classic 13-ch U-shaped adjacent block layout!).
- Tank geometry fit (union of centroids): `center = (31.500, 31.500)`, `r_max = 28.991 px`, **`1,247` shared positions** between `PLA` and `potato`.
- Reference discrepancy: `||mean(|noise|) − v0|| / ||v0|| = 1.893%` (`v0` stores real `|V|`, NOT `complex128`).

**Signal Shift Medians (`||ΔV||₂ / ||V_ref||₂`):**
- `noise.pkl` (`100` empty-tank frames, `1 kHz`): **`2.02%`** complex vs `mean(noise)`, **`2.76%`** `|V|` vs `v0`.
- `PLA 1 kHz` (`|V|`): **`1.47%`** vs `v0`, **`2.58%`** vs `mean(|noise|)` (`PLA mean` matches `v0` within `0.23%`!).
- `Potato 1 kHz`: **`7.40%`** complex vs `mean(noise)`, **`7.61%`** `|V|` vs `v0`.
- `Potato fdEIT (500 − 1 kHz)`: **`218.03%`** raw `V500 − V1`, **`62.31%`** `|V500| − |V1|`, **`55.64%`** `α_cplx` residual (`||V500 − α_cplx·V1||/||V500||`), **`65.14%`** `α_real` residual (all elevated by the `155.7°` static frequency-response mismatch).

---

## 4. Real `14833292` Benchmarks — Zero-Shot vs Leak-Free In-Domain (NEVER Mixed!)

### 4.1 Zero-Shot Stage 2B `*_int8.npz` Transfer (NO Retraining; Synthetic Regime B → Real Sciospec Tank)

| Dataset / Reference | `F0_norm` AUROC | `ext_bin_MLP32_16` (`7.5 KB`) | `cran_bin_MLP32_16` | `ext_bin_LogReg` |
|---|---:|---:|---:|---:|
| `PLA 1 kHz` vs `v0` (`|V|`) | `0.1875` | `0.3601` | `0.7371` | **`0.8357`** |
| **`PLA 1 kHz` vs `mean(|noise|)`** | `0.7519` | **`0.8910`** *(+0.139!)* | `0.8373` | `0.8363` |
| `Potato 1 kHz` vs `v0` (`|V|`) | **`1.0000`** | `0.8662` | `0.0203` *(inv)* | `0.0000` *(inv)* |
| `Potato 1 kHz` vs `mean(|noise|)` | **`1.0000`** | **`0.9255`** | `0.0139` *(inv)* | `0.0000` *(inv)* |
| `Potato 1 kHz` vs `mean(Re(noise))` | **`1.0000`** | **`0.9327`** | `0.0099` *(inv)* | `0.0000` *(inv)* |

*Note: Channel profile shift alignment (`shift=0, no flip`) left scores identical.*
**`ORIENTATION_DIAGNOSTIC` (`extremity_sector8_MLP64_32_int8`, zero-shot, `n=1500`):**
- `PLA |V|−v0`: unshifted `0.026` (`±1`: `0.353`) → **flipped `(flip_b=True, flip_i=True, shift=0, +180°)` = `0.498` (`±1`: `0.604`, `4×` random chance!)** — confirming the synthetic `int8` MLP learned genuine 16-el adjacent spatial geometry, while camera/electrode handedness in `14833292` is reversed + rotated `180°` relative to `pyeit`.
- `Potato Re`: unshifted `0.095` → best sweep `(shift=1, flip_b=True, flip_i=True, +180°)` = `0.279` (`±1`: `0.571`).

### 4.2 In-Domain Leak-Free 5-Fold GroupKFold Binary Detection
*Caveat: `noise.pkl` contains only `n=100` empty-tank frames at `1 kHz` (`~20`/fold). **NO `500 kHz` empty-tank noise exists, so `fdEIT` binary detection is honestly OMITTED.** `PLA` complex/Re vs complex noise is also omitted to avoid dtype-mismatch leakage.*

- `PLA 1 kHz` (`|V|` vs `v0`): `F0_norm = 0.1875` (`R@S95 = 0.015`) → **`LogReg_balanced = 0.9863` (`R@S95 = 0.9718`)**.
- `PLA 1 kHz` (`|V|` vs `mean|noise|`): `F0_norm = 0.7519` (`R@S95 = 0.232`) → **`LogReg_balanced = 0.9864` (`R@S95 = 0.9714`)**.
- `Potato 1 kHz` (`mag`, `Re`, `complex`): `F0_norm = 1.0000`, `LogReg_balanced = 1.0000` *(reflects large `~7.4%` shift + session offset vs `noise.pkl`)*.

### 4.3 In-Domain Leak-Free 5-Fold GroupKFold Localization (`Ridge(cos θ, sin θ)` on Shared `1,247` Positions)

| Modality & Feature | CV Split | Med Err (°) | p90 Err (°) | `Q4` Acc | `S8` Acc (`±1`) | `PE/R` Med |
|---|---|---:|---:|---:|---:|---:|
| **`PLA tdEIT 1 kHz` (`|V|−v0`, `208d`)** | Pos-grp | **`2.28°`** | **`5.85°`** | **`0.963`** | **`0.926` (`0.999`)** | **`0.029`** |
| `PLA tdEIT 1 kHz` (`|V|−v0`, `208d`) | `4×4` blk | `4.43°` | `28.59°` | — | `0.792` | `0.058` |
| `PLA tdEIT` `F2_hankel_32d` (`n=2500`, `0.57 ms/f`) | Pos-grp | `17.40°` | `124.55°` | `0.582` | `0.483` (`0.770`) | `0.264` |
| `Potato tdEIT 1 kHz` (`complex 416d`) | Pos-grp | `2.88°` | `9.48°` | `0.954` | `0.903` (`0.999`) | `0.083` |
| `Potato tdEIT 1 kHz` (`complex 416d`) | `4×4` blk | `5.08°` | `28.46°` | — | `0.782` | `0.109` |
| `Potato tdEIT` `F2_hankel_32d` (`n=2500`) | Pos-grp | `10.60°` | `29.54°` | `0.834` | `0.685` (`0.976`) | `0.213` |
| `Potato 500 kHz` single-freq (`complex 416d`, ablation) | Pos-grp | `2.93°` | `8.34°` | `0.956` | `0.910` (`0.999`) | `0.041` |
| **`Potato fdEIT raw (500−1k)` (`complex 416d`)** | Pos-grp | **`2.62°`** | **`7.43°`** | **`0.963`** | **`0.922` (`1.000`)** | **`0.034`** |
| `Potato fdEIT raw (500−1k)` (`complex 416d`) | `4×4` blk | **`4.48°`** | **`20.92°`** | — | **`0.807`** | **`0.051`** |
| `Potato fdEIT raw (500−1k)` (`Re 208d`) | Pos-grp | `2.68°` | `7.62°` | `0.960` | `0.916` (`0.999`) | `0.036` |
| `Potato fdEIT mag (|V500|−|V1|, 208d)` | Pos-grp | `5.29°` | `16.07°` | `0.922` | `0.836` (`0.996`) | `0.079` |
| `Potato fdEIT α_real` (`complex 416d`) | Pos-grp | `3.69°` | `11.14°` | `0.943` | `0.884` (`0.998`) | `0.050` |
| `Potato fdEIT α_cplx` (`complex 416d`) | Pos-grp | `4.05°` | `12.59°` | `0.936` | `0.870` (`0.998`) | `0.060` |
| `Potato fdEIT α_cplx` `F2_hankel_32d` (`n=2500`) | Pos-grp | `21.06°` | `69.29°` | `0.703` | `0.487` (`0.886`) | `0.358` |

**Takeaway:** On the exact same `1,247` tank positions, `potato fdEIT raw (500−1 kHz)` cuts `PE/R` by **`2.4×`** (`0.083 → 0.034`) vs `potato tdEIT 1 kHz` and beats it on `4×4` spatial-block CV too (`4.48°` vs `5.08°`, `S8 = 0.807` vs `0.782`). Much of this gain comes from stronger `500 kHz` potato contrast + fold-train mean centering removing the static `155.7°` frontend mismatch (confirmed by `pot_500k_singlefreq` alone hitting `2.93°`, `PE/R = 0.041`). `F2_hankel_svd` again underperforms `F1` on single-polarity targets, matching Stage 2B's exact honest verdict.

---

## 5. Artifacts & Phase 3B Recommendations

- **Outputs archived to `/content/stage1c_c_results.tar.gz`:** `stage1c_c_metrics.json`, `stage1c_c_report.md`, intermediate JSONs, and 4 plots (`0.614 MB` SI total): `kit5_head_attenuation_vs_contrast.png`, `nolte_signal_vs_noise_td_vs_fd.png`, `nolte_channel_profile_alignment.png`, `nolte_localization_cdf_td_vs_fd.png`.
- **Phase 3B Recommendations:**
  1. **Upgrade cranial excitation patterns beyond adjacent-only:** KIT5 proved `non-uniform` / wide-skip patterns nearly **halve** frontal-skull attenuation vs `skip-1` (`6.94×` vs `11.15×` on `SmallInc`, `4.51×` vs `7.00×` on `LargeInc`) at `1.175×` moderate contrast.
  2. **Model frequency-dependent frontend phase/gain mismatch** in Phase 3B fdEIT simulation (`155.7°` rotation + `0.55–2.84×` per-channel gain observed in real Sciospec `1/500 kHz` data), plus run-to-run drift (`+3.0%` jump in `potato V1`).
  3. **Domain-randomize polarity/handedness & keep `30–34 dB` noise augmentation** (`14833292` real tank noise sits at `31–34 dB`, and electrode handedness reversal caused unshifted zero-shot `sector8` to collapse `0.498 → 0.026`).
  4. **Literature-lock the 12 `UNVERIFIED_NEEDS_LITERATURE` dual-freq dielectric slots** in `configs/dielectric_params.json` before finalizing the WWU `realistic_tet_mesh_6c.msh` Phase 3B cranial model.
