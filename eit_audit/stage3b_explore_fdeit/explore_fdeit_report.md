# Stage 3B-Explore-fdEIT-Lit — Primary Literature 10/100 kHz Dielectrics & Complex 2D CEM `fdEIT`

**Date:** 2026-12-26 | **Environment:** Local CPU (`.venv_eit`, Python 3.11.15) | **Wall Time:** `39.96 s` (`SEED = 42`) | **Core Repo Mutation:** **None** (`configs/dielectric_params.json`, `src/`, `notebooks/`, and prior `stage*/` untouched).

---

## Executive Summary

1. **Primary Literature Extraction (`proposed_dielectric_params_verified.json`):** Downloaded and verified S. Gabriel, R. W. Lau, & C. Gabriel (1996c), *Phys. Med. Biol.* 41, 2271–2293 (`Table 1`, p. 2291 visually transcribed), C. Gabriel (1996) DTIC Appendix C (IFAC-CNR mirror, adds `csf` + 4-digit `τ`), L. Yang et al. (2016) *Sensors* 16:1942 & (2017) *Sensors* 17:791 (`Table 1`, p. 13), and L. Yang et al. (2017) *PLoS ONE* 12(1):e0170563 (human head electrode–skin `z_l(ω)`). Nine healthy/reference tissue slots are `VERIFIED_PRIMARY_LITERATURE`; `hemorrhage` is verified as a **fresh-blood (`0.700 S/m`, Gabriel) vs. clotted-blood (`0.07942 S/m`, Yang 2016/2017)** bracket; `vasogenic_edema` and `glioblastoma` dual-frequency dispersion/`ε_r` are honestly flagged **`PARAMETRIC_PATHOLOGY_BRACKET` (`NEEDS_MANUAL_CITATION_CHECK`)**.
2. **Exact `complex128` 2D CEM Solver (`cem_fem_complex.py`):** Passed all four invariants to machine precision on `thick`/`thin` × `coarse`/`fine` 4-layer elliptical heads (`real_err ≤ 2.80e-15`, `imag_leak = 0`, `gauge ≤ 5.35e-15`, `reciprocity ≤ 3.63e-14`, `bipolar_err ≤ 1.65e-15`). Zero-jitter parity of `build_jittered_thin_fine` vs. `m_thin` is `3.89e-07` (`n_per_period=10`, `el_coverage_frac=0.25`).
3. **Breakthrough — Simultaneous `fdEIT` Defeats the Elastic-Belt Jitter Wall by `42–85×`:** On `thin_fine` (`skip5_d6`, `n = 40/level`), simultaneous `10/100 kHz` per-channel-calibrated `fdEIT` (`ΔΔU_fd,c = U_100k - c_i·U_10k`) collapses the `±0.25°` belt-jitter artifact from **`1.038%` (`tdEIT`)** down to **`0.0122%` (`84.9×`, flat `z_l`)** and **`0.0248%` (`41.8×`, Yang 2017 `z_l(ω)`)**, lifting a `20 mm` mid-brain tumor's `SAR` from **`0.185` (10 mm `tdEIT`)** to **`3.82` (`flat_z`) / `1.66` (`yang_z`)** (and `10 mm` tumor `SAR` to **`1.70` / `0.75`**). Asynchronous acquisition (`±0.50°`, independent jitter per frequency) **worsens** artifact to **`2.92%` (`√2 × tdEIT`)** — proving simultaneous multi-frequency excitation is mandatory.
4. **Honest Sub-Type & Contact Findings:**
   - **Clotted blood** (`0.07942 S/m`, between WM `0.0695 @ 10k` and `0.0819 @ 100k`) flips contrast sign between `10` and `100 kHz` (**`∠ = +110.4°`, `|ΔU_100k|/|ΔU_10k| = 1.38×`, `ΔΔU_fd,c = 0.094%`** — larger than its own `tdEIT` shift!).
   - **Glioblastoma separation depends on dispersion assumption:** With `+25%` σ jump (`0.300 → 0.375`), `|ΔU_100k|/|ΔU_10k| = 1.05×` (`Re(fd/ΔU₁₀k) = +0.098`); if tumor σ is flat (`0.375 → 0.375`), `ΔΔU_fd,c` drops `6.5×` (`0.047% → 0.007%`) and overlaps `nondisp` (`-0.013`).
   - **Frequency-dependent `z_l(ω)` & AFE mismatch:** Uniform `z_l` drop (`420−430j → 96−26j Ω`) injects **`1.29%` (`skip5_d6`) / `1.56%` (`hybrid_full`)** baseline-free shift; `1-el 5×` dry contact at **`100 kHz` only (`0.238%`)** hurts **`4.3×` more** than at `10 kHz` only (`0.055%`), confirming Yang et al. (2017) *PLoS ONE*. Per-channel complex calibration `c_i = U_ref_i(100k)/U_ref_i(10k)` cancels Nolte `14833292`'s `+155.7°` phase + `0.55–2.84×` gain mismatch from **`159.8%` → `1.19e-14%`** (exact zero) while preserving `20 mm` tumor shift (`0.0438%` vs. `0.0413%` ideal).

---

## 1. Verified Primary Literature Table (`10 kHz`, `50 kHz`, `100 kHz`)

Evaluated directly from Gabriel Eq. (4) (`ε*(ω) = ε_∞ + Σ Δε_n / (1 + (jωτ_n)^(1-α_n)) + σ_i / (jωε_0)`, `γ = σ + jωε_0ε_r`, `CODATA 2018 ε_0 = 8.8541878128e-12 F/m`) in [compute_cole_cole.py](scripts/compute_cole_cole.py). Full proposal JSON: [proposed_dielectric_params_verified.json](results/proposed_dielectric_params_verified.json).

| Tissue (Cole–Cole Key) | σ@10k (S/m) | ε_r@10k | σ@50k (S/m) | σ@100k (S/m) | ε_r@100k | Δσ/σ (%) | Status / Source |
|---|---:|---:|---:|---:|---:|---:|---|
| `csf` (`csf`) | 2.00000 | 109.0 | 2.00000 | 2.00000 | 109.0 | +0.0% | `VERIFIED_PRIMARY_LITERATURE` (C. Gabriel '96 App. C row 593; Duck '90 = 1.81) |
| `blood` (`blood`, fresh) | 0.70004 | 5248.2 | 0.70080 | 0.70292 | 5120.0 | +0.4% | `VERIFIED_PRIMARY_LITERATURE` (PMB 41 Table 1 p. 2291) |
| `muscle` / `scalp` proxy | 0.34083 | 25908.7 | 0.35183 | 0.36185 | 8089.1 | +6.2% | `VERIFIED_PRIMARY_LITERATURE` (`scalp` composite proxy; PMB Table 1) |
| `gray_matter` | 0.11487 | 22241.1 | 0.12752 | 0.13367 | 3221.8 | +16.4% | `VERIFIED_PRIMARY_LITERATURE` (PMB Table 1) |
| `white_matter` | 0.06948 | 12467.9 | 0.07758 | 0.08185 | 2107.6 | +17.8% | `VERIFIED_PRIMARY_LITERATURE` (PMB Table 1) |
| `compact_skull` / `cortical_bone` | 0.02043 | 521.6 | 0.02064 | 0.02079 | 227.6 | +1.8% | `VERIFIED_PRIMARY_LITERATURE` (PMB Table 1; PDF nominal = 0.010) |
| `bone_cancellous` (sens.) | 0.08262 | 1657.7 | 0.08342 | 0.08389 | 471.7 | +1.5% | `VERIFIED_PRIMARY_LITERATURE` (PMB Table 1) |
| `fat` (infiltrated) | 0.04295 | 911.6 | 0.04327 | 0.04340 | 101.5 | +1.0% | `VERIFIED_PRIMARY_LITERATURE` (PMB Table 1) |
| `skin_wet` (sens.) | 0.00293 | 29009.9 | 0.02937 | 0.06584 | 15356.7 | +2145.7% | `VERIFIED_PRIMARY_LITERATURE` (PMB Table 1; App. C `τ₃ = 1.592 μs`) |
| `skin_dry` (sens.) | 0.00020 | 1133.6 | 0.00027 | 0.00045 | 1119.2 | +121.1% | `VERIFIED_PRIMARY_LITERATURE` (PMB Table 1) |
| `hemorrhage` (clotted) | 0.07942 | *5000* | 0.07942 | 0.07942 | *5000* | 0.0% | `VERIFIED σ` (Yang '17 Table 1 / '16 Fig 4a); *ε_r parametric* |
| `vasogenic_edema` | *0.118* | *12467.9* | — | *0.123* | *2107.6* | *+4.2%* | `PARAMETRIC_PATHOLOGY_BRACKET` (`NEEDS_MANUAL_CITATION_CHECK`) |
| `glioblastoma` | *0.300* | *33361.6* | — | *0.375* | *4832.7* | *+25.0%* | `PARAMETRIC_PATHOLOGY_BRACKET` (`NEEDS_MANUAL_CITATION_CHECK`) |

**Contact impedance anchor (Yang et al., 2017, *PLoS ONE* 12(1):e0170563, `1 cm² = 1e-4 m²`):** `z(10 kHz) ≈ 420 − 430j Ω → 0.042 − 0.043j Ω·m²`, `z(100 kHz) ≈ 96 − 26j Ω → 0.0096 − 0.0026j Ω·m²` (six-decade tuple in text spanning `10 Hz–1 MHz`, `500 Ω` cited as `10 kHz` reference).

---

## 2. Complex `complex128` 2D CEM Solver Verification

From [step1_complex_cem_verify.txt](logs/step1_complex_cem_verify.txt) (heterogeneous dispersive 4-layer head + non-uniform complex capacitive `z_l`, `hybrid_full` 400 ch):

| Mesh | Nodes / Tri | Real Parity Rel. Err | Imag Leak | Gauge `|ΣU|` | Complex Reciprocity | Bipolar Parity | `|Im|/|Re|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `thick_coarse` | 1233 / 2336 | `1.85e-15` | `0.00e+00` | `1.99e-15` | `1.25e-14` | `4.21e-16` | `0.0948` |
| `thick_fine` | 2241 / 4320 | `2.76e-15` | `0.00e+00` | `2.59e-15` | `3.63e-14` | `1.65e-15` | `0.0947` |
| `thin_coarse` | 1281 / 2432 | `2.80e-15` | `0.00e+00` | `1.83e-15` | `1.45e-14` | `2.62e-16` | `0.0824` |
| `thin_fine` | 2305 / 4448 | `2.40e-15` | `0.00e+00` | `5.35e-15` | `1.82e-14` | `1.04e-15` | `0.0824` |

---

## 3. Experiment 1 — Dispersion & Sub-Type Separation (`thin_fine`, `skip5_d6`, `20 mm` mid-brain)

Healthy background weighted residual `‖U_h(100k) − α_c·U_h(10k)‖ / ‖U_h(100k)‖ = 0.888%` (non-zero due to heterogeneous layered dispersion: scalp `+6.2%`, skull `+1.8%`, CSF `0%`, brain `+17.8%`).

| Pathology | `td@10k` (%) | `td@100k` (%) | `ΔΔU_fd,w` (%) | `ΔΔU_fd,c` (%) | `|ΔU₂/ΔU₁|` | `∠⟨ΔU₁, ΔU₂⟩` | `Re(fd/ΔU₁)` | `Im(fd/ΔU₁)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hemorrhage_fresh` | 0.6007 | 0.6148 | 0.0170 | 0.0182 | 0.9764 | −1.92° | +0.0229 | +0.0116 |
| `glioblastoma_disp*` | 0.4354 | 0.4802 | 0.0449 | 0.0467 | 1.0520 | −2.51° | +0.0981 | −0.0019 |
| `glioblastoma_flat_sig*` | 0.4868 | 0.4802 | 0.0080 | 0.0072 | 0.9410 | −2.43° | −0.0127 | +0.0044 |
| `glioblastoma_nondisp*` | 0.4870 | 0.4806 | 0.0078 | 0.0084 | 0.9414 | −2.86° | −0.0127 | −0.0026 |
| `vasogenic_edema*` | 0.1688 | 0.1387 | 0.0303 | 0.0298 | 0.7837 | −3.88° | −0.1710 | −0.0087 |
| `hemorrhage_clotted` | 0.0461 | 0.0666 | 0.0947 | 0.0944 | 1.3790 | **+110.44°** | **−1.4344** | **+1.3365** |

*`10 mm` mid-brain (`skip5_d6`, `ΔΔU_fd,c`):* `glioblastoma_disp* 0.0208%`, `glioblastoma_flat_sig* 0.0074%`, `vasogenic_edema* 0.0110%`, `hemorrhage_fresh 0.0038%`, `hemorrhage_clotted 0.0307%` (`+112.06°`). Note that `fdEIT` **trades raw amplitude (`~10×` smaller than `tdEIT`)** for **massive geometric common-mode rejection (`42–85×`)** — so overall `SAR` still jumps **`4.1–9.2×`** under belt jitter!

---

## 4. Experiment 2 — Simultaneous `fdEIT` vs. Elastic-Belt Jitter Wall (`thin_fine`, `n = 40/level`)

| `z_l` Mode | Protocol | Jitter | `td@100k` (%) | `fdW_sub` (%) | `fdC_sub` (%) | Suppress (`α_c` / `c_i`) | `SAR` `td10k`→`fdC10` (10 mm) | `SAR` `fdC20` (20 mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `flat_z` (`0.01`) | `skip5_d6` | ±0.25° | 1.038 | 0.0157 | **0.0122** | 66.3× / **84.9×** | 0.185 → **1.700** | **3.818** |
| `flat_z` (`0.01`) | `skip5_d6` | ±0.50° | 2.026 | 0.0317 | 0.0244 | 64.0× / 83.0× | 0.095 → 0.852 | **1.914** |
| `flat_z` (`0.01`) | `skip5_d6` | ±1.50° | 6.113 | 0.0967 | 0.0724 | 63.2× / 84.5× | 0.031 → 0.287 | 0.646 |
| `flat_z` (`0.01`) | `hybrid_full` | ±0.25° | 1.085 | 0.0169 | 0.0128 | 64.0× / **85.0×** | 0.139 → **1.294** | **2.906** |
| `yang_z` (`z_l(ω)`) | `skip5_d6` | ±0.25° | 1.038 | 0.0282 | **0.0248** | 36.8× / **41.8×** | 0.185 → 0.750 | **1.661** |
| `yang_z` (`z_l(ω)`) | `skip5_d6` | ±0.50° | 2.026 | 0.0531 | 0.0481 | 38.2× / 42.2× | 0.095 → 0.388 | 0.858 |
| `yang_z` (`z_l(ω)`) | `skip5_d6` | ±1.50° | 6.113 | 0.1621 | 0.1472 | 37.7× / 41.5× | 0.031 → 0.127 | 0.280 |
| `yang_z` (`z_l(ω)`) | `hybrid_full` | ±0.25° | 1.085 | 0.0286 | 0.0250 | 37.9× / **43.5×** | 0.139 → 0.595 | **1.318** |

**Asynchronous control (`±0.50°`, `flat_z`, independent draw at `10k` vs. `100k`):** **`2.924%`** (`skip5_d6`) / **`2.980%`** (`hybrid_full`) — `120×` worse than simultaneous `fdEIT`. Hardware simultaneous dual-frequency excitation is **non-negotiable**. Why `yang_z` gives `42×` vs `flat_z` `85×`: capacitive `z(10k) = 0.042−0.043j` vs `z(100k) = 0.0096−0.0026j` creates slightly different current crowding at finite electrode edges.

---

## 5. Experiment 3 — Contact Impedance `z_l(ω)` & AFE Calibration (`thin_fine`)

- **Baseline-free uniform `z_l` drop:** `0.02 → 0.005 Ω·m²` gives `1.508%` (`skip5_d6`) / `1.829%` (`hybrid_full`); Yang 2017 `420−430j → 96−26j Ω` gives `1.289%` / `1.562%`.
- **1-electrode `5×` dry contact (`e0`, subject-referenced to Yang baseline):**
  - Both freq: `0.196%` unmasked → **`0.108%` masked** (`144/192 ch`, `skip5_d6`).
  - `10 kHz` only: `0.055%` → **`0.031%` masked**.
  - **`100 kHz` only: `0.238%` → `0.132%` masked** (`4.3×` worse than `10 kHz` only!).
- **AFE mismatch (`+155.7°` phase + `0.55–2.84×` gain spread, Nolte `14833292`):**

| Protocol | Uncal. (`α_c` ideal) | Scalar `α_c` (phase only) | Per-Ch `c_i` (healthy cal.) | `AFE + ±0.5°` (scalar) | `AFE + ±0.5°` (`c_i`) | `20 mm` GBM* (`c_i`) |
|---|---:|---:|---:|---:|---:|---:|
| `skip5_d6` | 159.80% | 40.66% | **`1.19e-14%`** | 40.57% | **`0.0508%`** | `0.0438%` (ideal `0.0413%`) |
| `hybrid_full` | 158.15% | 43.39% | **`1.04e-14%`** | 43.43% | **`0.0496%`** | `0.0331%` (ideal `0.0329%`) |

---

## 6. Limitations & Concrete Rules for Updating `configs/dielectric_params.json` (Step 3B-1)

- **2D unit-depth slice (`h_z = 1 m`):** Does not model 3D vertical current shunting (verify attenuation scaling on Colab 3D `3888381` mesh in Step 3B-1).
- **Noise floor requirement:** Because `ΔΔU_fd,c` for a `10–20 mm` lesion is `0.02–0.09%`, AFE hardware needs **`>= 70–80 dB` effective SNR** (achievable via lock-in/matched filtering + `K`-frame averaging) — far stricter than `tdEIT`'s `50–60 dB` noise floor!
- **Rules for Step 3B-1 `configs/dielectric_params.json` promotion:**
  1. Promote the 9 Gabriel (1996c) / IFAC Appendix C tissues (`csf`, `blood`, `muscle`, `gray_matter`, `white_matter`, `compact_skull`, `cortical_bone`, `fat`, `scalp` proxy with `skin_wet`/`skin_dry` sensitivity tags) **verbatim** with full DOI/table citations.
  2. Store `hemorrhage` explicitly as a **dual-state bracket** (`fresh_blood` Gabriel vs `clotted_blood` Yang 2016/2017 `0.07942 S/m` @ 50 kHz).
  3. Keep `glioblastoma` and `vasogenic_edema` dispersion/`ε_r` flagged `PARAMETRIC_PATHOLOGY_BRACKET` (`NEEDS_MANUAL_CITATION_CHECK`) until primary human ex-vivo/in-vivo multi-frequency tables (e.g., Proescholdt et al. / Latikka et al.) are directly verified and appended.
  4. Require **per-channel complex ratio calibration (`c_i`) + simultaneous dual-frequency excitation + `skip5_d6` (or `hybrid_full`)** as architectural defaults for Phase 3B-1/3C.

---

## 7. Saved Artifacts

- **Literature Cache (`lit_cache/`, `13 MB`, local only — do not commit PDFs!):** `gabriel_1996c_pmb41.pdf`, `ifac_appendix_c.html`, `ifac_csf.html`, `yang_2017_sensors_17_791.pdf`, `yang_2016_sensors_16_1942.pdf`, `yang_2017_plosone_contact.xml`.
- **Scripts:** [fetch_lit.py](scripts/fetch_lit.py), [fetch_lit2.py](scripts/fetch_lit2.py), [compute_cole_cole.py](scripts/compute_cole_cole.py), [cem_fem_complex.py](scripts/cem_fem_complex.py), [run_fdeit_experiments.py](scripts/run_fdeit_experiments.py), [make_fdeit_plots.py](scripts/make_fdeit_plots.py).
- **Results:** [proposed_dielectric_params_verified.json](results/proposed_dielectric_params_verified.json), [step1_cem_verify.json](results/step1_cem_verify.json), [exp1_fdeit_pathology_separation.csv](results/exp1_fdeit_pathology_separation.csv), [exp2_fdeit_vs_belt_jitter.csv](results/exp2_fdeit_vs_belt_jitter.csv), [exp2b_async_jitter_control.csv](results/exp2b_async_jitter_control.csv), [exp3a_freq_dependent_contact.csv](results/exp3a_freq_dependent_contact.csv), [exp3b_afe_mismatch_calibration.csv](results/exp3b_afe_mismatch_calibration.csv), [summary.json](results/summary.json).
- **Plots (`667.1 KiB` total, `dpi=150`):** [exp0_cole_cole_10_100khz_spectra.png](plots/exp0_cole_cole_10_100khz_spectra.png), [exp1_fdeit_tumor_edema_hemorrhage.png](plots/exp1_fdeit_tumor_edema_hemorrhage.png), [exp2_fdeit_defeats_belt_jitter.png](plots/exp2_fdeit_defeats_belt_jitter.png), [exp3_freq_dependent_contact_and_afe_cal.png](plots/exp3_freq_dependent_contact_and_afe_cal.png).
