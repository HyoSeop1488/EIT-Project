# Stage 3D-Solver-Diel-Verify — CEM Robin-BC & `IT'IS V5.0` Audit Report

- **Date:** `2026-12-27`
- **Branch / Base `HEAD`:** `feat/step3b-1` (`8b31f7e`)
- **Environment:** `./.venv_eit/bin/python` (`Python 3.11.15`; `numba` absent locally; read-only check found `/usr/local/bin/matlab` `24.1.0.2537033 (R2024a)`, EIDORS not checked/installed)
- **Overall Solver Verdict:** **`ALL_PASS` (`25/25` rows, `2.085 s`)**
- **Overall Dielectric Verdict:** **`NO_CONFIG_CHANGE_NEEDED`** (`configs/dielectric_params.json` `schema 1.1` untouched)
- **Backing Artifacts:** [`cem_robin_vs_src_check.csv`](results/cem_robin_vs_src_check.csv) | [`dielectric_gabriel_vs_itis_v5.csv`](results/dielectric_gabriel_vs_itis_v5.csv) | [`stage3d_solver_diel_verify_metrics.json`](results/stage3d_solver_diel_verify_metrics.json) | [`step0_cache_and_env.txt`](logs/step0_cache_and_env.txt) | [`step0_refs_notes.txt`](logs/step0_refs_notes.txt)

> **Safety & execution boundary:** Zero edits were made to `src/`, `configs/`, `notebooks/`, `README.md`, `AGENTS.md`, `eit_audit/progress.md`, or prior frozen `eit_audit/stage*/` archives. Zero downloaded third-party scripts were executed (static text/data inspection only). All downloads live inside gitignored `lit_cache/` (`.gitignore:56:**/lit_cache/`).

---

## 1. Cache Reuse, MD5 Verification & Static Reference Summary

| Zenodo ID | Artifact | Size (SI) | MD5 Verified | Archive Safety | Usage |
|---|---|---:|---|---|---|
| `21376087` | `delalande_README_v2.md` (reused from `stage4b_afe_audit/lit_cache/ext_4b/`) | `9,128 B` | `8d75cc25a465a1f80cbaa12a05673160` | Reused | Documentation check |
| `23239050` | `Robin_CEM_Reproducibility_20261008.zip` (`mit-license`, `2026-10-14`) | `1,542,058 B` | `ac9db3436f9f18a122d931626cc02c79` (`MATCH`) | `106` members, `8.03 MB` uncomp., `0` `..`/`/`/symlinks | Static inspect + `circle16.json` pure-data load |
| `21376087` | `where_the_current_goes_pipeline.zip` (`cc-by-4.0`, `2026-07-15`) | `1,762,637 B` | `c69b03ab5c0730888f8d3e6e74ab74e4` (`MATCH`) | `49` members, `14.58 MB` uncomp., `0` `..`/`/`/symlinks | Static inspect + `itis_v5_cole_cole_SI.csv` |

Total new downloads: **`3.30 MB` SI** (`< 10 MB` limit).

- **Zenodo `23239050` (Chen, Deakin, Adler, Ledger & Lionheart 2026):** Formally proves (Lean 4 `formal/CEM/Equivalence.lean`, Theorem 1; `MeanZero.lean`, Proposition S1) equivalence between the augmented CEM saddle-point block system $[H,-C;-C^T,D][u;U]=[0;I]$ and the Schur-complement Robin-BC formulation: $H Z_0 = C$, $M = D - C^T Z_0$, $G = (M + \alpha J)^{-1} - \alpha^{-1} J$, $U = G I$, $u = Z_0 U$ (with $J = L^{-1}\mathbf{1}\mathbf{1}^T$). Local P1 edge weights match `src/cem_2d.py:_precompute_boundary_pattern` identically ($B_{\text{loc}}=(h/z_l)[[1/3,1/6],[1/6,1/3]]$, $C_{\text{loc}}=(h/z_l)[1/2,1/2]$, $D_{\text{loc}}=h/z_l$).
- **Zenodo `21376087` (Delalande & Tamagawa 2026):** Ships `112`-tissue `itis_v5_cole_cole_SI.csv` (IT'IS Foundation V5.0) and `cole_cole_4disp_v1.py` ($\varepsilon^*(\omega) = \varepsilon_\infty + \sum_{n=1}^4 \Delta\varepsilon_n / (1+(j\omega\tau_n)^{1-\alpha_n}) + \sigma_i / (j\omega\varepsilon_0)$, matching Gabriel 1996c Eq. 4 and `src/cem_2d.py`). Note `EPS0_ITIS = 8.854187817e-12` vs `configs/dielectric_params.json` `8.8541878128e-12` (`rel diff = 4.744e-10`).

---

## 2. CEM Forward-Solver Verification (`src/cem_2d.py` vs Robin-BC CEM)

Script: [`scripts/verify_cem_robin.py`](scripts/verify_cem_robin.py) — compares `src/cem_2d.py` against an independent pure-SciPy Robin-BC CEM implementation derived from `23239050` Theorem 1 / Prop. S1 (zero downloaded code executed).

| Test Group | Case / Protocol | `U` / `V` Rel Err | `Im(V)` Rel Err / Leak | Reciprocity Err | Gauge / Cons Err | Status |
|---|---|---:|---:|---:|---:|---|
| `circle16_23239050` | `2,692` nodes, `5,126` tris, `z=0.125`, `16` pats | `1.842e-15` (`u`: `3.806e-15`, gnd: `2.293e-15`) | `0.0` | `5.882e-16` | `M_null=6.382e-15`, energy `2.053e-15` | `PASS` |
| `complex_4layer_head` | `10 kHz`, `yang_z`, `adj_d1` / `skip5_d6` / `opp_unique_d8` | `1.972e-14` / `1.429e-14` / `1.468e-14` | `1.946e-13` / `7.439e-14` / `7.587e-14` | `1.395e-14` / `4.240e-15` / `4.078e-15` | `3.55e-15` | `PASS` |
| `complex_4layer_head` | `100 kHz`, `yang_z`, `adj_d1` / `skip5_d6` / `opp_unique_d8` | `1.940e-14` / `1.256e-14` / `1.301e-14` | `3.363e-14` / `3.082e-14` / `3.251e-14` | `1.179e-14` / `3.526e-15` / `3.100e-15` | `3.56e-15` | `PASS` |
| `real_complex_parity` | Real-only `100 kHz` head, `z=0.0096` | `3.311e-15` | `imag_leak = 0.0` | `< 1e-14` | `< 1e-14` | `PASS` |
| `disk_zl_sweep` | `z_l ∈ {1e-5..1e3} Ω·m²` (`h_z=1.0 m` slice), `opp_unique_d8` | `2.527e-15..2.643e-12` | `0.0` | `5.14e-16..1.09e-15` | Strictly monotone (`True`) | `PASS` |
| `mesh_refinement` | Disk `N=305 → 1,169 → 4,577` (`z_l=0.01`) | `1.227e-15..6.080e-15` | `0.0` | `< 1e-14` | Monotonic, obs. order `p=0.992` | `PASS` |
| `complex_inclusion_fdeit` | `GBM_disp` (`adj`/`skip5`/`opp8`) | `6.904e-12..9.530e-12` (`fdC`) | phase diff `4.08e-12..7.08e-12°` | — | `fdC=0.0534–0.0766%`, `∠=-2.614°` | `PASS` |
| `complex_inclusion_fdeit` | `hem_clot` (`adj`/`skip5`/`opp8`) | `1.567e-12..2.330e-12` (`fdC`) | phase diff `2.43e-10..3.85e-10°` | — | `fdC=0.1050–0.1698%`, `∠=+110.66°` | `PASS` |
| `fvm3d_synthetic_box` | `8×8×8` 2-region `100 kHz` box (`3888381` `SKIPPED_LOCAL`) | `1.065e-15` | `imag_leak = 0.0` | `1.086e-15` | `sym=0.0`, `gauge=2.84e-13`, `cons=1.32e-15` | `PASS` |

Key physics checks:
- **Why complex-symmetric (`A = A^T`, NOT `A^H`) is critical:** Replacing `C^T` with `C^H` in the Robin Schur complement produces catastrophic error on the 4-layer head — `10 kHz`: `V_rel = 0.860` (`86.0%`), `Im_rel = 0.337` (`33.7%`); `100 kHz`: `V_rel = 0.957` (`95.7%`), `Im_rel = 1.092` (`109.2%`). `src/cem_2d.py` (`A_sym_err = 0.0`) and `fvm3d_complex.py` (`sym = 0.0`) both preserve exact complex reciprocity.
- **Contact-impedance asymptotics & scaling:** `diag(U) / (z_l (1 − 1/L) / |e_l|)` converges smoothly from `2588.6` (`z_l=1e-5`) → `3.723` (`1e-2`) → `1.0274` (`1.0`) → **`1.0000`** (`1e3 Ω·m²`). Scaling invariance `U(3.7σ, z/3.7) = U(σ, z)/3.7` holds to `4.880e-15`; slice-thickness scaling `h_z=2.5 m` holds to `9.392e-15`. Note: `z_l` units in `src/cem_2d.py` are `Ω·m²` (`h_z = 1.0 m` slice).
- **Mesh convergence:** Reference method is `FINE_MESH_AND_RICHARDSON_EXTRAPOLATION` (no closed-form multi-electrode disk CEM formula); relative error vs Richardson extrapolation drops `14.57% → 7.33% → 3.69%`, giving observed order **`p = 0.992`** (`O(h)`, expected for P1 FEM with electrode-edge singularities).
- **3D scope caveat:** `fvm3d_complex.py` has top-level `numba` and Colab `/content/EIT-Project` imports (`numba` is not installed locally), so Test 5 validates its exact discrete assembly equations on a synthetic `8×8×8` box (`SYNTHETIC_3D_BOX_8x8x8_EQUATION_CHECK`); the `251 MB` `3888381` head mesh was **`SKIPPED_LOCAL`**.

![CEM Robin-BC parity, z_l sweep, and mesh refinement](plots/exp1_cem_robin_vs_src_and_zl.png)

---

## 3. Healthy-Tissue Audit (`configs/dielectric_params.json` `schema 1.1` vs `IT'IS V5.0`)

Script: [`scripts/audit_itis_v5.py`](scripts/audit_itis_v5.py) — full `10 / 50 / 100 kHz` rows in [`results/dielectric_gabriel_vs_itis_v5.csv`](results/dielectric_gabriel_vs_itis_v5.csv).

| `configs/` Key | `IT'IS V5.0` Row Name | `σ` @ `10 kHz` (`cfg` vs `IT'IS`, `Δ%`) | `σ` @ `100 kHz` (`cfg` vs `IT'IS`, `Δ%`) | `ε_r` @ `10 kHz` (`Δ%`) | `ε_r` @ `100 kHz` (`Δ%`) | Flag |
|---|---|---|---|---:|---:|---|
| `scalp` *(muscle proxy)* | `Muscle` | `0.340831` vs `0.340832` (`+0.0001%`) | `0.361849` vs `0.361848` (`-0.0001%`) | `-0.0000%` | `+0.0000%` | `EXACT_<=0.01%` |
| `scalp` *(name warning!)* | `Scalp` *(maps to Skin Dry!)* | `0.340831` vs `0.000204` (`-99.94%`) | `0.361849` vs `0.000451` (`-99.88%`) | `-95.62%` | `-86.16%` | `DIFF_>5%` *(variant)* |
| `scalp` *(subcut. option)* | `Fat (Average Infiltrated)` | `0.340831` vs `0.042954` (`-87.40%`) | `0.361849` vs `0.043402` (`-88.01%`) | `-96.48%` | `-98.75%` | `DIFF_>5%` *(variant)* |
| `compact_skull` / `cortical_bone` | `Bone (Cortical)` / `Skull` / `Skull (Cortical)` | `0.020430` vs `0.020430` (`+0.0016%`) | `0.020791` vs `0.020791` (`+0.0001%`) | `+0.0025%` | `+0.0008%` | `EXACT_<=0.01%` |
| `csf` | `Cerebrospinal Fluid` | `2.000000` vs `2.000000` (`0.0000%`) | `2.000000` vs `2.000000` (`+0.0000%`) | `-0.0000%` | `-0.0002%` | `EXACT_<=0.01%` |
| `white_matter` | `Brain (White Matter)` | `0.069483` vs `0.069483` (`-0.0007%`) | `0.081846` vs `0.081846` (`+0.0006%`) | `-0.0000%` | `-0.0001%` | `EXACT_<=0.01%` |
| `gray_matter` | `Brain (Grey Matter)` | `0.114870` vs `0.114870` (`-0.0004%`) | `0.133668` vs `0.133667` (`-0.0008%`) | `-0.0025%` | `-0.0019%` | `EXACT_<=0.01%` |
| `blood` | `Blood` | `0.700038` vs `0.700038` (`+0.0000%`) | `0.702922` vs `0.702922` (`-0.0000%`) | `-0.0000%` | `-0.0000%` | `EXACT_<=0.01%` |
| `muscle` | `Muscle` | `0.340831` vs `0.340832` (`+0.0001%`) | `0.361849` vs `0.361848` (`-0.0001%`) | `-0.0000%` | `+0.0000%` | `EXACT_<=0.01%` |
| `fat` *(infiltrated)* | `Fat` / `Fat (Average Infiltrated)` / `SAT` | `0.042954` vs `0.042954` (`-0.0006%`) | `0.043402` vs `0.043402` (`-0.0009%`) | `-0.0036%` | `+0.0032%` | `EXACT_<=0.01%` |
| `fat` *(alt. variant)* | `Fat (Not Infiltrated)` | `0.042954` vs `0.023831` (`-44.52%`) | `0.043402` vs `0.024414` (`-43.75%`) | `+19.06%` | `-8.48%` | `DIFF_>5%` *(variant)* |
| `fat` *(alt. variant)* | `Breast Fat` | `0.042954` vs `0.024676` (`-42.55%`) | `0.043402` vs `0.025049` (`-42.29%`) | `-40.42%` | `-30.43%` | `DIFF_>5%` *(variant)* |
| `bone_cancellous` *(extra)* | `Bone (Cancellous)` / `Skull (Cancellous)` | `0.082623` vs `0.082623` (`+0.0000%`) | `0.083892` vs `0.083892` (`+0.0001%`) | `+0.0024%` | `+0.0009%` | `EXACT_<=0.01%` |
| `skin_dry` *(extra)* | `Skin` / `Scalp` | `0.000204` vs `0.000204` (`0.0000%`) | `0.000451` vs `0.000451` (`0.0000%`) | `0.0000%` | `0.0000%` | `EXACT_<=0.01%` |
| `fat_not_infiltrated` *(extra)* | `Fat (Not Infiltrated)` | `0.023831` vs `0.023831` (`+0.0002%`) | `0.024414` vs `0.024414` (`+0.0003%`) | `+0.0029%` | `+0.0014%` | `EXACT_<=0.01%` |
| `skin_wet` *(extra)* | `MISSING_IN_ITIS_V5_EXPORT` | `0.002932` (not in CSV) | `0.065837` (not in CSV) | — | — | `MISSING_IN_ITIS_V5` |

### Findings & Naming/Gap Notes

- **Maximum discrepancy across all `10` directly matched tissues:** **`|Δσ| <= 0.001615%`**, **`|Δε_r| <= 0.003566%`**, explained entirely by 5th-digit rounding of $\tau_1,\tau_2,\tau_3$ (e.g., `0.00015916` vs `0.000159155` s, `1.3263e-07` vs `1.32629e-07` s) and $\varepsilon_0$ (`4.744e-10`).
- **`IT'IS V5.0` naming/export traps:**
  - `Scalp` in `IT'IS V5.0` maps verbatim to **`Skin (Dry)`** (`0.000204 → 0.000451 S/m`, `50–100×` below cortical skull!), which is unphysical for a `6.4 mm` bulk single-layer scalp compartment (dry stratum corneum is `< 0.1 mm` and belongs inside contact impedance `z_l`). Keeping Gabriel `muscle` (`0.3408 → 0.3618 S/m`) as our bulk scalp proxy remains physically appropriate, with `skin_wet`/`fat_infiltrated` already retained as sensitivity bounds.
  - `Blood Plasma`, `Blood Serum`, and `Lymph` are all-`0.0` (unpopulated) in `itis_v5_cole_cole_SI.csv`.
  - `Skin (Wet)` is absent from this `112`-row export.
  - `Dura` is present (`0.5013 S/m`, `ε_r=904.7` @ `10 kHz`; `0.5019 S/m`, `ε_r=326.3` @ `100 kHz`) and currently omitted from our 4/6-layer head meshes (minor thin-layer modeling caveat).
- **PDF single-range vs `IT'IS V5.0` (for context, already documented in `configs/`):** `compact_skull` PDF nominal `0.010` (`[0.0043, 0.018]`) vs `IT'IS` `0.0204–0.0208 S/m`; `csf` PDF `1.79–1.81` vs `IT'IS` `2.00 S/m`; `WM` PDF nominal `0.107` (`[0.07, 0.15]`) vs `IT'IS` `0.0695–0.0818 S/m`.
- **Absent pathology slots (`0` hits in `IT'IS V5.0`):** `glioblastoma` (`PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK`), `vasogenic_edema` (`PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK`), and `hemorrhage.clotted_blood_yang2016` (`σ` from Yang 2016/2017; `ε_r=5000.0` `PARAMETRIC_PLACEHOLDER`).

![configs/dielectric_params.json vs IT'IS V5.0 comparison](plots/exp2_gabriel_vs_itis_v5_sigma_er.png)

---

## 4. Recommendation

**`NO_CONFIG_CHANGE_NEEDED` for `configs/dielectric_params.json` (`schema 1.1`).** Both foundational layers are independently verified:
1. `src/cem_2d.py` (real + `complex128`) agrees with the Zenodo `23239050` Robin-BC CEM formulation to **`10^-15 – 10^-12`** across `circle16.json`, 4-layer complex cranial meshes (`10/100 kHz`), `z_l` sweeps (`1e-5..1e3 Ω·m²`), and complex inclusion `fdEIT` shifts.
2. All `10` matched healthy tissues in `configs/dielectric_params.json` agree with `IT'IS V5.0` (`21376087`) to **`<= 0.0036%`**. No healthy-tissue patch is needed; simply keep the existing `scalp` (`muscle` proxy), `fat` (`infiltrated`), and 3-pathology-slot caveats explicit in downstream papers and Phase 3C experiments.
