# Stage 3B-Explore-TinyGN Report

**Date:** 2026-12-26  
**Environment:** Local CPU (`./.venv_eit/bin/python`, `SEED=42`), wall time **`66.48 s`** (experiments)  
**Scope:** Strictly read-only over repository core (`src/`, `configs/`, `notebooks/`, `README.md`, `.gitignore`, `.venv_eit/`, `eit_audit/progress.md`, and all prior `stage*/` folders unmodified; zero Git commands; zero installs; zero downloads).

## Mandatory Scientific & Measurement Labels
- **Conductivities:** `PARAMETRIC_4LAYER_SINGLE_RANGE_LITERATURE_APPROX` (`scalp=0.33`, `skull=0.010`, `csf=1.79`, `brain=0.107`, `edema=0.135`, `tumor=0.375 S/m`; brain anomaly sweeps use `edema ~ U[0.118, 0.160]`, `tumor ~ U[0.250, 0.500]`).
- **Dual-frequency slots:** `configs/dielectric_params.json`'s 12 `10/100 kHz` slots remain untouched (`UNVERIFIED_NEEDS_LITERATURE`).
- **MCU footprint & quantization:** `ESTIMATED_INT8_BYTES` + `SIMULATED_INT8_EVAL` + `DESKTOP_CPU_TIMING_ONLY` (not measured MCU firmware or SRAM peak).
- **Contact impedance:** 2D unit-depth slice (`h_z = 1 m`), nominal `z_0 = 0.01 Ω·m²`.
- **Independent meshes:** Train / build `J_cem` & `CircCNN_tiny` on `head_coarse` (`1,233` nodes / `2,336` tri thick; `1,281` / `2,432` thin); evaluate on `head_fine` (`2,241` / `4,320` thick; `2,305` / `4,448` thin). Both meshes maintain `>= 29` CSF triangles per `45°` sector (`>= 72` fine).

---

## Step 0 — Verification Highlights
- `TinyCircular1DCNN` analytic vs finite-difference gradient check passed: `max_rel_err = 2.626e-06`.
- `CircCNN_tiny` (`H=(12,12,12), k=3, L=16`): `skip5_d6 (C=12)` **`1,464 B` (`1.43 KiB`)**, `14,124` MACs; `hybrid_full (C=25)` **`1,932 B` (`1.89 KiB`)**, `21,612` MACs.
- Smoothly jittered 2-edge CEM boundary meshes (`±0.25°`, `±0.50°`): zero degenerate triangles (`min_area >= 5.249e-06 m²`), zero-jitter parity `2.487e-13`, exact reciprocity under heterogeneous 4-layer `σ` + non-uniform `z_l` (`rel_err = 8.552e-15` at `±0.25°`, `1.456e-14` at `±0.50°`).
- Ellipse mirror-flip check (`y -> -y`, `x -> -x`): `err_mx = err_my = 1.923e-05` (`skip5_d6`), `1.863e-05` (`hybrid_full`) on normalized `dV` (small triangulation-diagonal chirality in `_stitch_rings`, `~1.6e-3` on absolute `U_ref`, negligible relative to `50–60 dB` noise).

---

## 1. Unclipped `λ` Sweep & NOSER Depth Weighting (`thick` 4-layer, `head_coarse → head_fine`, `n_test=300`)

**Finding 1A — Interior optimum found (NOT past `500`):**  
At `60 dB` (`p=0.0`, fixed `th=0.50`), `skip5_d6` peaks cleanly at **`λ_rel = 50`** (`PE/R = 0.152`, `med = 0.098`, `S8 = 0.690`, `tumor PE/R = 0.080`), then degrades monotonically to `0.258` at `λ_rel = 10,000`. `hybrid_full` peaks sharply at **`λ_rel = 200–500`** (`PE/R = 0.1284 / 0.1279`, `med = 0.0902 / 0.0875`, `S8 = 0.757 / 0.747`, `tumor PE/R = 0.070 / 0.076`), drifting to `0.155` at `λ_rel = 10,000`.  
GCV systematically under-regularized (`2.51` `skip5_d6`, `3.16` `hybrid_full` @ `60 dB`; `12.59 / 25.12` @ `50 dB`), whereas L-curve sat closer (`10.0 / 19.95` @ `60 dB`; `25.12 / 39.81` @ `50 dB`).

**Finding 1B — Honest NOSER trade-off (`p = 0.0 → 1.0`, val-tuned `λ_rel, th`):**  
Deep/mid sensitivity weighting helps `skip5_d6` **slightly** on deep/mid rings (`p=0 → 0.5`: deep `0.155 → 0.123`, mid `0.146 → 0.119`, overall `0.148 → 0.141`, tumor `0.077 → 0.073`), **but worsens shallow `PE/R` (`0.146 → 0.168`) and lowers `r_bias_slope` (`0.449 → 0.409 → 0.347` overall; `0.674 → 0.619 → 0.529` tumor-only)** because boosting deep columns pulls noisy/shallow centroids inward toward the brain center. On `hybrid_full @ 60 dB`, unweighted **`p=0.0`** outright wins (`PE/R = 0.113`, `r_bias = 0.612`, `tumor r_bias = 0.728`).

| Protocol | SNR | `p` | `λ_rel` (val) | `th` | PE/R Mean (Med) | Deep / Mid / Shallow | `r_bias` | S8 | Tumor PE/R (`r_bias`, S8) |
|---|---:|---:|---:|---:|---|---|---|---|---|
| `skip5_d6` | 50 dB | 0.00 | 50 | 0.3 | 0.266 (0.214) | 0.196 / 0.289 / 0.283 | 0.375 | 0.433 | 0.178 (0.578, 0.600) |
| `skip5_d6` | 50 dB | 0.50 | 10 | 0.3 | 0.259 (0.202) | 0.210 / 0.284 / 0.265 | 0.304 | 0.433 | 0.165 (0.478, 0.593) |
| `skip5_d6` | 60 dB | 0.00 | 10 | 0.3 | 0.148 (0.100) | 0.155 / 0.146 / 0.146 | 0.449 | 0.697 | 0.077 (0.674, 0.860) |
| `skip5_d6` | 60 dB | 0.25 | 10 | 0.3 | **0.140 (0.091)** | 0.135 / 0.128 / 0.153 | 0.434 | 0.693 | **0.069** (0.655, 0.847) |
| `skip5_d6` | 60 dB | 0.50 | 10 | 0.3 | 0.141 (0.094) | 0.123 / 0.119 / 0.168 | 0.409 | **0.703** | 0.073 (0.619, 0.847) |
| `hybrid_full` | 50 dB | 0.00 | 50 | 0.3 | 0.225 (0.178) | 0.215 / 0.214 / 0.240 | 0.423 | 0.497 | 0.123 (0.607, 0.693) |
| `hybrid_full` | 50 dB | 0.25 | 50 | 0.3 | **0.223 (0.174)** | 0.202 / 0.206 / 0.249 | 0.384 | **0.503** | 0.128 (0.561, 0.700) |
| `hybrid_full` | 60 dB | 0.00 | 50 | 0.3 | **0.113 (0.077)** | 0.129 / 0.102 / 0.115 | **0.612** | **0.750** | **0.056 (0.728, 0.880)** |
| `hybrid_full` | 60 dB | 0.50 | 50 | 0.4 | 0.116 (0.079) | 0.131 / 0.097 / 0.124 | 0.579 | 0.747 | 0.062 (0.659, 0.867) |

---

## 2. MCU `<= 24 KiB` (`24,576 B`) Co-Existence (`CircCNN_tiny + TinyGN`)

### 2A. Binary Detector (`CircCNN_tiny_int8_sim`, `n_train=800` [40–65 dB], `n_test=400` on `head_fine`)
Quantization drop (`fp32 → int8_sim`) is **`<= 0.0002` AUROC** in every tested cell. `CircCNN_tiny` beats scalar `F0_norm` by **`+0.144 to +0.151` AUROC at `50 dB`** and **`+0.077 to +0.078` at `60 dB`**.

| Protocol | SNR | Model | Est. Flash | MACs | AUROC (Tumor) | Rec @ val Spec≥95% (Ach. Spec) | Tumor Rec |
|---|---:|---|---:|---:|---|---|---:|
| `skip5_d6` | 50 dB | `F0_norm` | 4 B | 192 | 0.761 (0.904) | 0.440 (0.945) | 0.740 |
| `skip5_d6` | 50 dB | `CircCNN_tiny_int8_sim` | **1,464 B** | **14,124** | **0.911 (0.995)** | 0.695 (0.980) | 0.970 |
| `skip5_d6` | 60 dB | `F0_norm` | 4 B | 192 | 0.905 (1.000) | 0.820 (0.925) | 1.000 |
| `skip5_d6` | 60 dB | `CircCNN_tiny_int8_sim` | **1,464 B** | **14,124** | **0.982 (1.000)** | 0.960 (0.905) | 1.000 |
| `hybrid_full` | 50 dB | `F0_norm` | 4 B | 400 | 0.757 (0.909) | 0.495 (0.915) | 0.790 |
| `hybrid_full` | 50 dB | `CircCNN_tiny_int8_sim` | **1,932 B** | **21,612** | **0.901 (0.999)** | 0.760 (0.925) | 0.990 |
| `hybrid_full` | 60 dB | `F0_norm` | 4 B | 400 | 0.908 (0.999) | 0.725 (0.965) | 0.990 |
| `hybrid_full` | 60 dB | `CircCNN_tiny_int8_sim` | **1,932 B** | **21,612** | **0.986 (1.000)** | 0.930 (0.975) | 1.000 |

### 2B. Combined Flash Budget Pareto (`CircCNN_tiny + TinyGN`, `ESTIMATED_INT8_BYTES`)
**Surprise:** **Both `skip5_d6` and `hybrid_full` fit far below `24 KiB` once polar-grid + SVD low-rank compression is applied** — with zero accuracy loss vs the `802 KiB–1.66 MiB` `fp32` references (minor SVD denoising actually shaves `~0.001–0.002` off `PE/R`). Direct dense grids on `hybrid_full` (`28–55 KiB`) exceed `24 KiB`, whereas `grid48_svd_k8_int8` achieves **`285×` Flash compression** (`1.70 MB → 5.97 KiB`).

| Protocol (`p`) | TinyGN Method | TinyGN B | CircCNN B | Total B (KiB) | Fits 24 KiB? | Total MACs | PE/R 60 dB (50 dB) | S8 60 dB (50 dB) | Tumor PE/R 60 dB | CPU ms/frame* |
|---|---|---:|---:|---:|:---:|---:|---|---|---:|---:|
| `skip5_d6` (`0.00`) | `full_fp32_ref` | 819,456 | 1,464 | 820,920 (801.7) | NO | 216,876 | 0.148 (0.265) | 0.697 (0.430) | 0.077 | — |
| `skip5_d6` (`0.50`) | `grid96_direct_int8` | 19,588 | 1,464 | 21,052 (20.56) | **YES** | 32,556 | 0.140 (0.259) | 0.717 (0.423) | 0.072 | — |
| `skip5_d6` (`0.50`) | `grid96_svd_k12_int8` | 4,324 | 1,464 | **5,788 (5.65)** | **YES** | **17,580** | 0.141 (0.261) | 0.710 (0.430) | 0.072 | — |
| `skip5_d6` (`0.00`) | `grid48_svd_k8_int8` | 2,372 | 1,464 | **3,836 (3.75)** | **YES** | **16,044** | — (0.263) | — (0.427) | — | — |
| `hybrid_full` (`0.00`) | `full_fp32_ref` | 1,698,048 | 1,932 | 1,699,980 (1,660) | NO | 444,012 | 0.113 (—) | 0.750 (—) | 0.056 | — |
| `hybrid_full` (`0.00`) | `grid64_direct_int8` | 26,372 | 1,932 | 28,304 (27.64) | NO | 47,212 | 0.113 (—) | 0.747 (—) | 0.055 | — |
| `hybrid_full` (`0.00`) | **`grid48_svd_k8_int8`** | **4,036** | **1,932** | **5,968 (5.83)** | **YES** | **25,196** | **0.112** (—) | **0.743** (—) | **0.054** | **0.101** |
| `hybrid_full` (`0.00`) | `grid64_svd_k8_int8` | 4,292 | 1,932 | **6,224 (6.08)** | **YES** | **25,324** | 0.112 (0.221) | 0.743 (0.507) | 0.055 | 0.102 |
| `hybrid_full` (`0.00`) | `grid128_svd_k16_int8` | 9,604 | 1,932 | **11,536 (11.27)** | **YES** | **30,060** | 0.113 (—) | **0.750** (—) | **0.054** | **0.074** |

*\*`DESKTOP_CPU_TIMING_ONLY` for `TinyGN` matvec+centroid loop (single-frame Python/NumPy). Note: `—` denotes cells omitted from the compact table slice; full 244-row grid is saved in `results/exp2b_tinygn_pareto.csv`.*

---

## 3. Physiological Scalp Thickness (`6.5–7.6 mm` vs `12.2–14.3 mm`)

Tightening outer scalp from `(0.85, 1.00]` (`12.15–14.25 mm`) to physiological `(0.92, 1.00]` (`6.48–7.60 mm`, keeping skull `7.29–8.55 mm` and CSF `3.24–3.80 mm`) substantially lifts long-skip tumor signal and `50/60 dB` localization — while `adj_d1` barely improves:

| Kind (`10 mm` mid `r=0.40`) | Protocol | Thick Shift (`‖ΔU‖`) | Thin Shift (`‖ΔU‖`) | Thick → Thin Margin @ 50 dB | Thick → Thin Margin @ 60 dB |
|---|---|---:|---:|---|---|
| Tumor | `adj_d1` | 0.223% (`0.0108`) | 0.237% (`0.0184`) | `-3.03 → -2.49 dB` | `+6.97 → +7.51 dB` |
| Tumor | `skip3_d4` | 0.202% (`0.0435`) | 0.256% (`0.0738`) | `-3.89 → -1.84 dB` | `+6.11 → +8.16 dB` |
| Tumor | **`skip5_d6`** | 0.255% (`0.0601`) | **0.338% (`0.1008`)** | **`-1.86 → +0.58 dB`** | **`+8.14 → +10.58 dB`** |
| Tumor | `opp_unique` | 0.276% (`0.0466`) | **0.368% (`0.0777`)** | **`-1.19 → +1.33 dB`** | **`+8.81 → +11.33 dB`** |
| Edema | `skip5_d6` | 0.049% (`0.0114`) | 0.060% (`0.0179`) | `-16.27 → -14.43 dB` | `-6.27 → -4.43 dB` |

- **Localization (`head_coarse → head_fine`, `n_test=200`, `60 dB`):**
  - `skip5_d6 (p=0.0)`: `PE/R = 0.147 → 0.116`, `S8 = 0.715 → 0.750`, `tumor PE/R = 0.079 → 0.060`.
  - `hybrid_full (p=0.0)`: `PE/R = 0.110 → 0.097`, **`S8 = 0.765 → 0.840`**, **`tumor PE/R = 0.057 → 0.047`**, **`tumor S8 = 0.92 → 0.96`** (`p=0.5`: `PE/R = 0.091`, `med = 0.057`, `tumor PE/R = 0.039`, `tumor S8 = 0.95`).
- **Key caveat:** `10 mm` **edema** remains `-4.43 dB` below `60 dB` even with thin scalp — early small-edema detection requires larger lesion volume or `>= 65–70 dB` effective SNR.

---

## 4. Joint Belt Jitter + `1-el 5×` Loose Contact Stress Test (`thick` 4-layer, `n=40/cell`)

**Surprise:** Jitter and loose-contact impedance combine **purely in quadrature (`ratio_vs_quad = 0.998–0.999` across every cell!)**, NOT compounding (`ratio_vs_sum = 0.838–0.965`). However, **tiny geometric belt slip completely overwhelms `1-el 5×` loose contact** because it perturbs all 16 electrodes relative to a static session baseline across the conductive scalp:

| Protocol | Jitter | `z_k` Mode | Jitter Only | `z_k` Only | Joint Med (p95) | vs Sum / vs Quad | `SAR` Med (p95) |
|---|---:|---|---:|---:|---|---|---|
| `adj_d1` | `0.00°` | `1el_5x_unmasked` | 0.000% | 0.295% | 0.295% (0.421%) | — | 0.76 (0.53) |
| `adj_d1` | `0.00°` | `1el_5x_masked` | 0.000% | 0.100% | 0.100% (0.149%) | — | 2.23 (1.50) |
| `skip5_d6` | `0.00°` | `1el_5x_unmasked` | 0.000% | 0.204% | 0.204% (0.317%) | — | 1.25 (0.80) |
| `skip5_d6` | `0.00°` | `1el_5x_masked` | 0.000% | 0.095% | 0.095% (0.146%) | — | 2.69 (1.74) |
| `adj_d1` | `±0.25°` | `1el_5x_unmasked` | 1.474% | 0.295% | 1.487% (1.937%) | 0.838 / **0.998** | 0.15 (0.12) |
| `skip5_d6` | `±0.25°` | `1el_5x_unmasked` | 1.054% | 0.204% | 1.067% (1.335%) | 0.848 / **0.999** | 0.24 (0.19) |
| `skip5_d6` | `±0.25°` | `1el_5x_masked` | 1.018% | 0.095% | 1.031% (1.349%) | 0.914 / **0.998** | 0.25 (0.19) |
| `adj_d1` | `±0.50°` | `1el_5x_unmasked` | 2.949% | 0.295% | 2.949% (3.851%) | 0.906 / **0.999** | 0.08 (0.06) |
| `skip5_d6` | `±0.50°` | `1el_5x_unmasked` | 2.109% | 0.204% | 2.106% (2.638%) | 0.911 / **0.999** | 0.12 (0.10) |
| `skip5_d6` | `±0.50°` | `1el_5x_masked` | 2.037% | 0.095% | 2.044% (2.690%) | 0.954 / **0.999** | 0.12 (0.09) |

**Implication:** `±0.25°` (`~0.4 mm` slip!) produces **`1.05%` (`skip5_d6`) / `1.47%` (`adj_d1`)** Normal false shift — **`4–7×` larger than a `10 mm` tumor**. Static session-difference EIT cannot tolerate `>= 0.25°` repositioning error; this strongly motivates **simultaneous dual-frequency `fdEIT`** (same physical belt position cancels static geometry/jitter!).

---

## MCU Design Readiness Verdict
- **Is `CircCNN_tiny + TinyGN` ready to lock at the MCU software-architecture level?** **YES.** Both **`skip5_d6` (`5.65 KiB`, `17.6k` MACs)** and **`hybrid_full` (`5.83 KiB`, `25.2k` MACs)** fit comfortably under **`25%` of the `24 KiB` Flash cap** with near-zero `int8_sim` loss (`AUROC = 0.982 / 0.986`, `tumor PE/R = 0.072 / 0.054` @ `60 dB`).
- **Which protocol should we lock?** Prefer **`hybrid_full` (`adj_d1 + skip3_d4`, `400 ch`)** if analog MUX switching time permits (`2.0×` slower frame rate than `skip5_d6`), because its **`5.83 KiB` (`grid48_svd_k8_int8`)** footprint actually beats `skip5_d6` by **`−0.029 PE/R`**, **`+0.04–0.09 S8`**, and **`+0.16 r_bias`** at `60 dB`! Keep **`skip5_d6` (`192 ch`, `5.65 KiB`)** as the fast-acquisition single-pattern baseline (and note `hybrid (adj+skip5)` is worth testing in Phase 3B-1!).
- **What blocks locking final physics/clinical claims?** Two items — directly pointing to our next stages:
  1. **`#4A` Literature-verified `10/100 kHz` `fdEIT`:** Replacing `UNVERIFIED_NEEDS_LITERATURE` slots in `configs/dielectric_params.json` and proving simultaneous dual-frequency cancellation defeats the `±0.25°–0.50°` belt jitter wall exposed in Step 4.
  2. **Colab 3D `3888381` realistic head mesh check:** Validating that 2D `h_z = 1 m` conclusions (`skip5`/`hybrid` margin, `60 dB` target, SVD rank `k=8–16`) hold under real 3D current shunting and finite electrode height.

## Output Artifacts
- **Scripts:** `scripts/step0_probe.py`, `scripts/run_tinygn_experiments.py`, `scripts/make_tinygn_plots.py`
- **Results:** `results/exp1a_lambda_sweep.csv`, `results/exp1b_noser_sweep.csv`, `results/exp1c_step1_winners.csv`, `results/exp1d_gcv_lcurve.csv`, `results/exp2a_circcnn_binary.csv`, `results/exp2a_roc_cache.json`, `results/exp2b_tinygn_pareto.csv`, `results/exp3a_scalp_thickness_atten.csv`, `results/exp3b_scalp_thickness_loc.csv`, `results/exp3c_joint_jitter_contact.csv`, `results/summary.json`
- **Plots (`dpi=150`, `803.9 KiB` total):**
  - `plots/exp1_unclipped_lambda_and_noser_depth.png` (`320.9 KiB`)
  - `plots/exp2_tinygn_circcnn_24kib_pareto.png` (`222.1 KiB`)
  - `plots/exp3_thick_vs_thin_scalp_comparison.png` (`127.5 KiB`)
  - `plots/exp4_joint_jitter_and_contact_z.png` (`133.4 KiB`)
- **Logs:** `logs/step0_probe.txt`, `logs/run_experiments.txt`
