# Stage 3B-Explore-CEM-Anatomical Report

**Scope & Environment:** Self-contained 2D Complete Electrode Model (CEM) finite-element exploration in `./eit_audit/stage3b_explore_cem/` (pure `numpy` + `scipy.sparse.linalg.splu`, zero repo core mutations, zero package installs, zero Git commands, zero `.npz` dumps).  
**Wall Time:** `66.99 s` (Exp 1 + Exp 2) + `~32 s` (Exp 2C extended-`λ` & `60 dB` diagnostic). Total output footprint: `1.1 MiB` (`811.8 KiB` across 4 PNGs, `dpi=150`).  
**Seed:** `42`.  
**Conductivity Label:** **`PARAMETRIC_4LAYER_SINGLE_RANGE_LITERATURE_APPROX`** (~50 kHz single-range reference values; `configs/dielectric_params.json`'s 12 dual-frequency `10/100 kHz` slots remain untouched as **`UNVERIFIED_NEEDS_LITERATURE`**).

---

## 0. Exact 2D CEM Solver Verification (`step0_verify.py`)

Exact `(N_nodes + L + 1)` symmetric saddle-point system enforcing zero-sum gauge `∑ U_l = 0` via Lagrange multiplier `μ` across `L = 16` resolved 2-edge boundary electrodes (`unit-depth 2D slice h_z = 1 m`, so `z_l [Ω·m²]` acts numerically as `[Ω·m]` across 2D arc length `|e_l|`; physical 3D axial electrode height `h_z ≠ 1 m` scales `z_l` vs interior `σ` accordingly).

### Meshes & Timing
| Mesh | Nodes | Triangles | Semi-axes `(a, b)` | Electrode len `|e_l|` | Regions (tri) | Single-LU solve (all 5 protocols) |
|---|---:|---:|---|---|---|---:|
| `ext_disk` | `1,169` | `2,208` | `(0.060, 0.060) m` | `5.89 mm` | `bg: 2,208` | `9.92 ms` |
| `head_coarse` | `1,233` | `2,336` | `(0.095, 0.081) m` | `7.95–9.32 mm` | `brain: 1,056, csf: 256, skull: 512, scalp: 512` | `9.83 ms` |
| `head_fine` | `2,241` | `4,320` | `(0.095, 0.081) m` | `7.95–9.32 mm` | `brain: 1,760, csf: 640, skull: 960, scalp: 960` | `28.63 ms` |

Head normalized radii: `brain ≤ 0.72` (`σ = 0.107 S/m`), `CSF (0.72, 0.76]` (`1.79 S/m`, thickness `3.24–3.80 mm`), `skull (0.76, 0.85]` (`0.010 S/m`, `7.29–8.55 mm`), `scalp (0.85, 1.00]` (`0.33 S/m`, `12.15–14.25 mm`). Inclusions strictly in brain: `edema = 0.135 S/m` (`[0.118, 0.160]`), `tumor = 0.375 S/m` (`[0.250, 0.500]`). Canonical excitation-relative `(m - ex_a) % 16` channel ordering used throughout (`adj_d1`: 208, `skip3_d4`: 192, `skip5_d6`: 192, `opp_unique`: 96, `hybrid_full`: 400).

### Verified Mathematical Invariants (4-layer elliptical + inclusion + 50× non-uniform `z_l`)
| Invariant | Result |
|---|---|
| Matrix symmetry `max|K - K^T|` | `0.000e+00` |
| Basis vs direct bipolar `max|ΔU|` | `2.220e-15` |
| Zero-sum gauge `max|∑ U_l|` | `3.553e-15` |
| Lagrange multiplier `max|μ|` | `1.315e-15` |
| Electrode current recovery `max|I - Î|` | `1.560e-15` |
| Current conservation `|∑ Î|` | `1.932e-14` |
| Exact reciprocity `max|V - V_rec|` | `2.376e-14` (rel **`6.935e-15`**) |
| Adjoint `J_cem` vs 4th-order central FD (`head_coarse`, 12 tri × 400 ch, `eps_rel=1e-3`) | max rel err **`7.106e-08`** (scalp `6.19e-10`, skull `1.80e-09`, CSF `9.70e-09`, brain `3.45e-08–7.11e-08`) |
| Adjoint `J_cem` vs 4th-order central FD (`ext_disk`, `eps_rel=1e-3`) | max rel err **`7.699e-09`** |
| PEM limit (`unit disk, z_l=1e-7`, `width 11.25° → 0.23°`) | `0.105682 → 0.035762 → 0.015542 → 0.007159 → 0.002959 → 0.001181` (monotone `O(width)`) |
| Cross-check vs `pyEIT 1.2.4` PEM (`n_layer=12`) norm ratio | `1.0010` |

*(Note: Behind the 100:1 skull+CSF barrier, standard 2-point central FD at `eps_rel = 1e-6` suffered float64 cancellation `3.3e-5` on brain triangles; stepping to `1e-4` dropped it 100× to `3.1e-7`, and 4th-order FD at `1e-3` confirmed `7.11e-08`.)*

---

## 1. Contact Impedance (`z_l`) Swings & Outer Scalp Sweat Shunting

### 1A. Static Uniform `z_l` (`1e-4` to `1.0 Ω·m²`)
Uniform contact impedance cancels strongly in 4-electrode difference EIT across a **10,000×** sweep:
- `extremity` (`skip3_d4`): `‖U‖` ratio `1.000 → 1.024`; `10 mm` tumor shift `1.684% → 1.728%`.
- `cranial_4layer` (`skip3_d4` / `adj_d1`): `‖U‖` ratio `1.000 → 1.073` / `1.103`; `10 mm` tumor shift `0.188% → 0.196%` / `0.213% → 0.217%`. (Slightly higher voltage drift on scalp because conductive scalp shunts low-`z_l` electrodes.)

### 1B. Dynamic Loose/Dry Contact Swings (`z_0 = 0.01 Ω·m²`) & Passive-Shunt Residual
| Mode | Case | `z_mult` | Protocol | Kept / Total | False Shift Unmasked (%) | False Shift Masked (%) | Near Tumor Masked (%) | `SAR` Unmasked → Masked |
|---|---|---:|---|---:|---:|---:|---:|---|
| `cranial_4layer` | `1el_e0` | `1.5×` | `adj_d1` | `156/208` | `0.101%` | `0.034%` | `0.214%` | `2.15 → 6.32` |
| `cranial_4layer` | `1el_e0` | `1.5×` | `skip3_d4` | `144/192` | `0.070%` | `0.030%` | `0.179%` | `2.77 → 5.89` |
| `cranial_4layer` | `1el_e0` | `1.5×` | `opp_unique` | `72/96` | `0.068%` | `0.032%` | `0.244%` | `3.85 → 7.61` |
| `cranial_4layer` | `1el_e0` | `5.0×` | `adj_d1` | `156/208` | `0.268%` | `0.090%` | `0.214%` | `0.81 → 2.37` |
| `cranial_4layer` | `1el_e0` | `5.0×` | `skip3_d4` | `144/192` | `0.187%` | `0.081%` | `0.179%` | `1.04 → 2.21` |
| `cranial_4layer` | `1el_e0` | `5.0×` | `opp_unique` | `72/96` | `0.180%` | `0.086%` | `0.244%` | `1.44 → 2.85` |
| `cranial_4layer` | `1el_e0` | `20.0×` | `adj_d1` | `156/208` | `0.330%` | `0.111%` | `0.214%` | `0.65 → 1.92` |
| `cranial_4layer` | `1el_e0` | `20.0×` | `skip3_d4` | `144/192` | `0.230%` | `0.100%` | `0.179%` | `0.84 → 1.79` |
| `cranial_4layer` | `2el_e0e1` | `5.0×` | `adj_d1` | `132/208` | `0.471%` | `0.141%` | `0.202%` | `0.46 → 1.43` |
| `cranial_4layer` | `2el_e0e1` | `5.0×` | `skip3_d4` | `112/192` | `0.317%` | `0.119%` | `0.159%` | `0.61 → 1.33` |
| `extremity` | `1el_e0` | `5.0×` | `skip3_d4` | `144/192` | `0.104%` | `0.056%` | `1.087%` | `16.53 → 19.47` |

**Key physical finding (not captured by PEM):** Masking every channel that touches the loose electrode(s) cuts Normal false shift by **`2.2–3.3×`** and rescues cranial `1-el 5×` tumor `SAR` from `< 1` to **`2.21–2.85`**, **but does NOT drive false shift to `0.000%`!** Even when `I_k = 0` and `e_k` is unmeasured, the loose metal pad still alters passive current shunting `(1/z_k)∫_{e_k}(u - U_k)ds` across the conductive scalp/tissue, leaving a **`0.08–0.11%`** (1-el `5–20×`) or **`0.12–0.14%`** (2-el `5×`) residual artifact floor.

### 1C. Outer Scalp Sweat/Gel Shunting (`σ_scalp: 0.33 → 0.66 → 1.65 S/m`)
| `σ_scalp` | Mult | Protocol | Uncalibrated Normal Drift (%) | Calibrated Tumor Shift (%) | Tumor Ret. vs `0.33` | `‖U‖` Ratio |
|---:|---:|---|---:|---:|---:|---:|
| `0.66` | `2×` | `adj_d1` | `46.29%` | `0.177%` | `82.0%` | `0.557` |
| `0.66` | `2×` | `skip3_d4` | `37.10%` | `0.139%` | `71.6%` | `0.635` |
| `0.66` | `2×` | `opp_unique` | `32.74%` | `0.178%` | `68.4%` | `0.679` |
| `1.65` | `5×` | `adj_d1` | `77.39%` | `0.105%` | `48.3%` | `0.247` |
| `1.65` | `5×` | `skip3_d4` | `69.69%` | `0.074%` | `38.3%` | `0.309` |
| `1.65` | `5×` | `opp_unique` | `65.59%` | `0.091%` | `35.2%` | `0.349` |

Uncalibrated `2×` sweat drift produces **`32.7–46.3%`** false shift (~`126–214×` larger than a 10 mm tumor). Even after exact baseline re-calibration, `5×` sweat shunts away **`52–65%`** of tumor shift.

---

## 2. 4-Layer Anatomical Cranial Head (Dual Shunting: Scalp + Skull + CSF + Brain)

### 2A. Controlled Dual-Shunting Attenuation (`10 mm` inclusion, `r_norm = 0.40`, 4-angle avg)
| Kind | Model | Protocol | Rel. Shift (%) | Raw `‖ΔU‖` | Atten vs `hom` | Atten vs `2-layer` | Margin vs `40 dB` (`1.00%`) | Margin vs `50 dB` (`0.316%`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `tumor` | `hom` | `skip5_d6` | `2.292%` | `0.5303` | `1.00×` | `0.53×` | `+7.20 dB` | `+17.20 dB` |
| `tumor` | `2layer` | `skip3_d4` | `0.986%` | `0.7602` | `2.02×` | `1.00×` | `-0.13 dB` | `+9.87 dB` |
| `tumor` | `3layer` | `skip5_d6` | `0.379%` | `0.2369` | `6.05×` | `3.19×` | `-8.43 dB` | `+1.57 dB` |
| `tumor` | `4layer` | `adj_d1` | `0.223%` | `0.0108` | `7.95×` | `2.29×` | `-13.03 dB` | `-3.03 dB` |
| `tumor` | `4layer` | `skip3_d4` | `0.202%` | `0.0435` | `9.87×` | `4.88×` | `-13.89 dB` | `-3.89 dB` |
| `tumor` | `4layer` | `skip5_d6` | **`0.255%`** | **`0.0601`** | `8.98×` | `4.74×` | **`-11.86 dB`** | **`-1.86 dB`** |
| `tumor` | `4layer` | `opp_unique` | **`0.276%`** | `0.0466` | `8.58×` | `4.57×` | **`-11.19 dB`** | **`-1.19 dB`** |
| `edema` | `4layer` | `skip5_d6` | `0.049%` | `0.0114` | `9.12×` | `4.87×` | `-26.27 dB` | `-16.27 dB` |
| `edema` | `4layer` | `opp_unique` | `0.052%` | `0.0089` | `8.71×` | `4.69×` | `-25.61 dB` | `-15.61 dB` |

**Subtle `adj_d1` nuance (raw `‖ΔU‖` vs `rel_shift`):** Relative shift of `adj_d1` appears slightly higher in `4-layer` (`0.223%`) than `3-layer` (`0.133%`) purely because the conductive scalp collapses `adj_d1`'s baseline `‖U_ref‖` by `~6.9×` while `‖ΔU‖` drops `~4.1×`. Against real **thermal/ADC noise**, **`skip5_d6` produces `5.5×` larger raw voltage (`0.0601` vs `0.0108`)** AND higher relative shift (`0.255%`). On the 4-layer head, a 10 mm mid tumor sits **`1.2–3.9 dB` below `50 dB`**, and a 10 mm mid edema sits **`15.6–18.3 dB` below `50 dB`**.

### 2B & 2C. Independent-Mesh Localization (`head_coarse n=600 → head_fine n=300`)
Initial Exp 2B capped `GN_Tikhonov_abs` at `lam_rel ≤ 0.5`, which clipped on every `50 dB` row across `2-layer`, `3-layer`, and `4-layer`. Removing that cap (`exp2c_gn_lam_and_60db_check.csv`, `lam_rel ∈ [0.05..200]`) completely flipped the ranking on `4-layer`:

| Model / Protocol | SNR | Method | Hyperparams | `PE/R` mean (med) | `ang_med` (°) | `S8` Acc | `r_bias` |
|---|---:|---|---|---:|---:|---:|---:|
| `2layer` / `hybrid_full` | `50 dB` | `Ridge_xy` | `α=1e-4` | `0.226 (0.215)` | `5.5°` | `0.783` | `0.607` |
| `2layer` / `hybrid_full` | `50 dB` | `GN_Tikhonov_abs` | `λ=0.5, th=0.4` | **`0.149 (0.072)`** | `7.0°` | `0.680` | `0.708` |
| `4layer` / `hybrid_full` | `40 dB` | `Ridge_xy` | `α=1e-4` | `0.361 (0.349)` | `62.4°` | `0.223` | `0.013` |
| `4layer` / `hybrid_full` | `40 dB` | `GN_Tikh (cap 0.5)` | `λ=0.01, th=0.4` | `0.438 (0.434)` | `92.1°` | `0.140` | `0.090` |
| `4layer` / `skip5_d6` | `50 dB` | `Ridge_xy` | `α=1e-5` | `0.293 (0.272)` | `30.0°` | `0.370` | `0.257` |
| `4layer` / `skip5_d6` | `50 dB` | **`GN_Tikh_ext_lam`** | `λ=50, th=0.4` | **`0.283 (0.202)`** | `23.7°` | **`0.423`** | `0.301` |
| `4layer` / `skip5_d6` | `50 dB` | `GN_Tikh (tumor only)` | `λ=50, th=0.4` | `0.166 (0.132)` | `12.7°` | `0.600` | `0.617` |
| `4layer` / `hybrid_full` | `50 dB` | `Ridge_xy` | `α=1e-5` | `0.278 (0.250)` | `26.2°` | `0.430` | `0.400` |
| `4layer` / `hybrid_full` | `50 dB` | **`GN_Tikh_ext_lam`** | `λ=200, th=0.4` | **`0.230 (0.163)`** | **`16.4°`** | **`0.523`** | `0.364` |
| `4layer` / `hybrid_full` | `50 dB` | `GN_Tikh (tumor only)` | `λ=200, th=0.4` | **`0.122 (0.099)`** | `8.2°` | **`0.753`** | `0.642` |
| `4layer` / `hybrid_full` | `60 dB` | `Ridge_xy` | `α=1e-5` | `0.235 (0.225)` | `9.1°` | `0.680` | `0.470` |
| `4layer` / `hybrid_full` | `60 dB` | **`GN_Tikh_ext_lam`** | `λ=200, th=0.4` | **`0.121 (0.092)`** | **`6.5°`** | **`0.740`** | `0.648` |
| `4layer` / `hybrid_full` | `60 dB` | `GN_Tikh (tumor only)` | `λ=200, th=0.4` | **`0.071 (0.064)`** | **`3.8°`** | **`0.873`** | `0.773` |

---

## 3. Honest Caveats & Concrete Rules for Phase 3B-1 / Phase 4

### Caveats
1. **2D unit-depth slice (`h_z = 1 m`):** Real 3D skull/scalp axial current spread lowers deep-brain sensitivity further; validate on a 3D anatomical head mesh (e.g., deferred Zenodo `3888381/realistic_tet_mesh_6c.msh`) in Colab Phase 3B-1.
2. **Single-range conductivities only:** Tagged `PARAMETRIC_4LAYER_SINGLE_RANGE_LITERATURE_APPROX` (~50 kHz). No dual-frequency `(10 vs 100 kHz)` values were fabricated.
3. **Homogeneous-in-compartment scalp & skull:** Real sutures, diploe, hair, and sweat patches add spatial heterogeneity beyond uniform `σ_scalp` sweeps.
4. **No electrode slip combined with `z_k` swing yet:** Combined elastic belt motion + contact drift remains to be stress-tested jointly on real phantom/human hardware (`24120439`, `14833292`, `25520786`).

### Actionable Rules
1. **Phase 3B-1 Cranial Protocol:** Switch default cranial sweep from `adj_d1` / `skip3_d4` to **`skip5_d6` (192 ch) or `hybrid (adj+skip5 / opp)`** — `skip5_d6` achieves `5.5×` higher raw `‖ΔU‖` than `adj_d1` and highest relative sensitivity (`0.255%`) on the 4-layer head.
2. **Phase 3B-1 Effective SNR Target:** Cranial 4-layer early triage is **NOT viable at `40 dB` for 10 mm lesions** (`PE/R = 0.36–0.44`, `S8 ≈ 0.14–0.22`). Target **`≥ 55–60 dB` effective SNR** via hardware frontend + **`K = 16–64` frame averaging** (`40 dB + K=64 → 58.1 dB`), where tumor-only `hybrid_full GN_Tikh` hits **`PE/R = 0.071`, `S8 = 0.873`**.
3. **Inverse Regularization Grid:** Never cap `GN_Tikhonov_abs` at `lam_rel = 0.5` on multi-layer anatomical Jacobians — sweep **`lam_rel ∈ [1, 10, 50, 200, 1000]`** (scalp+CSF+skull ill-conditioning shifts the optimum up by `~100–400×` vs 2-layer!).
4. **Phase 4 Hardware Pre-Scan Gate:**
   - **Pre-scan per-electrode contact impedance (`z_l`) monitor:** Flag any electrode jumping `> 1.5×` vs baseline and apply channel masking (cuts loose-contact artifact `2.2–3.3×`). Remember passive metal shunting still leaves a `~0.08–0.14%` residual on conductive scalp — so **hardware must alert the operator to re-seat/re-gel any electrode `> 2×` nominal rather than relying purely on software masking**.
   - **Baseline invalidation for sweat/gel drift:** Monitor global `‖U‖` ratio; a `> 15%` drop flags superficial sweat/gel shunting (`2×` sweat drops `‖U‖` by `37–44%` and causes `33–46%` false drift), forcing fresh subject baseline capture.

---

## Output Files (`./eit_audit/stage3b_explore_cem/`)
- `scripts/cem_fem.py`, `scripts/step0_verify.py`, `scripts/run_cem_experiments.py`, `scripts/check_gn_60db.py`, `scripts/make_cem_plots.py`
- `logs/step0_cem_verify.txt`, `logs/run_experiments.txt`
- `results/step0_verification.json`, `exp1a_static_zl_sweep.csv`, `exp1b_dynamic_zl_swings.csv`, `exp1c_scalp_sweat_shunting.csv`, `exp2a_4layer_dual_shunting.csv`, `exp2b_4layer_localization.csv`, `exp2b_scatter_cache.json`, `exp2c_gn_lam_and_60db_check.csv`, `summary.json`
- `plots/exp0_cem_verification_and_mesh.png` (`381.1 KiB`), `exp1_contact_impedance_swings.png` (`212.7 KiB`), `exp2_4layer_dual_shunting.png` (`94.4 KiB`), `exp2_4layer_localization_gn_vs_ridge.png` (`123.7 KiB`)
