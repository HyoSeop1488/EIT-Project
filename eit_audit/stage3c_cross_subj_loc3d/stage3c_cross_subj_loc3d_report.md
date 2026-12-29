# Stage 3C-CrossSubj-Loc3D Report — Cross-Subject `P⊥` Generalization & 8-Sector Localization

**Date:** `2026-12-27` | **Branch:** `feat/step3b-1` | **Seed:** `42` | **Compute:** Google Colab CPU (`2` vCPU, `12 GiB` RAM)
**Mesh:** WWU DUNEuro `3888381` (`realistic_tet_mesh_6c.msh`, `odc-by`, `MD5=247d5f512295fb4fd8fe66031ba059fc`, `4.0 mm` FVM, `60,222` active vox)
**Solver:** Complex-symmetric (`A = A^T`, `complex128`) `ssor_cocg(w=1.55, rtol=1e-10)`: `G2a` exact `2×8` batched RHS; `G2b` `16`-RHS `D1` baseline + exact `8`-dipole RHS (`rel_diff=2.457e-10`, `2.76×` faster). Fallbacks: Exp A `0`, Exp B `0`.
**Repo Safety:** Zero edits to `src/`, `configs/`, `notebooks/`, `README.md`, `AGENTS.md`, `eit_audit/progress.md`, or prior `eit_audit/stage*/`. No `git commit`/`push`.

## 1. Executive Verdict — **`OPP8_ONLY`**

> G2a opp8 matches G2a skip5 closely on 8-sector accuracy (ID@75dB delta=+0.0 pp; equal-time 70dB opp8 K=2=100.0% vs skip5 K=1=100.0%), preserves lower ADC DR (17.11 vs 21.93 / 31.91 dB), and achieves 2x frame rate (211 vs 422 ms @ T_int=2 ms) with comparable cross-subject P_perp SAR.

### Exp C Decision Matrix (`G2a opp8` vs `G2a skip5` vs `G2b opp8`)

| Metric | `G2a opp_unique_d8` | `G2a skip5_d6` | `G2b opp_unique_d8` |
|---|---:|---:|---:|
| Channels / Real DoF | 96 / 192 | 192 / 384 | 96 / 192 |
| DoF Consumed by `r=48` | 25.0% | 12.5% | 25.0% |
| `ADC DR` (`100 kHz`) | 17.11 dB | 21.93 dB | 31.91 dB |
| `T_frame` @ `T_int=2 ms` (`K=1` / `K=64`) | 211.2 ms / 13.52 s | 422.4 ms / 27.03 s | 211.2 ms / 13.52 s |
| `D1` `nl_tang_0.25` `SAR` (`hem_wmsc`) | 54.54 | 49.77 | 32.16 |
| Mismatch `subj_ci` `tang 0.25°` `SAR` (min / med / max) | 5.4 / 9.7 / 35.2 | 4.8 / 8.8 / 32.6 | 2.6 / 5.8 / 17.6 |
| Mismatch `subj_ci` `axial 0.5 mm` `SAR` (min / med) | 3.4 / 18.9 | 3.0 / 16.5 | 3.6 / 8.4 |
| `d1_ci` Mismatch Healthy Base Res. (med % / SAR) | 0.3052% / 0.09 | 0.3103% / 0.08 | 0.4014% / 0.10 |
| `8-Sector` Post-`P⊥` `hem_wmsc` (`med` / `min` %) | 0.0895% / 0.0404% | 0.0905% / 0.0388% | 0.1116% / 0.0549% |
| `8-Sector` Retention (mean / min %) | 76.3% / 65.3% | 76.7% / 68.5% | 81.4% / 75.1% |
| `8-Sector` `SNR₀p` (`med`, `0 dB` margin) | 60.96 dB | 60.87 dB | 59.05 dB |
| `8-Sector` Shannon Eff. Rank / `s₁/s₈` | 5.28 / 7.04 | 5.10 / 7.27 | 5.35 / 5.77 |
| `8-Sector` Max Cos / Antipodal Cos / Min Euclid | 0.596 / 0.097 / 0.553 | 0.630 / 0.053 / 0.542 | 0.602 / 0.075 / 0.609 |
| `sector8` Acc ID @ `75 dB` (`±1` / `quad4`) | 100.0% (100.0% / 100.0%) | 100.0% (100.0% / 100.0%) | 100.0% (100.0% / 100.0%) |
| `sector8` Acc Equal-Time (`70 dB`: `opp8 K=2` vs `skip5 K=1`) | 100.0% | 100.0% | 100.0% |
| `sector8` Acc OOD (`D2` / `z+4mm`, `75 dB`) | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| Subtype 3-Class MF Acc (`75 dB` / `K=64*` from `60 dB`) | 85.9% / 91.0% | 89.2% / 95.0% | 93.1% / 96.8% |

![Exp C Decision Matrix](plots/expC_protocol_decision_matrix.png)

## 2. Exp A — Cross-Subject & Belt-Shift `P⊥` Generalization

*Scope:* `n_jitter=3` draws on `D1_matched` (parity anchor) and `n_jitter=1` draw (`SEED=42` draw #0) on the `6` mismatched conditions (`unif_0.5x_sweat` on all `7`). All modified tissue conditions are **single-anatomy parametric cross-subject proxies on Zenodo `3888381`** (NOT true multi-subject MRI meshes). `SAR` uses `D1` `30 mm center` projected target signal (`hem_clot_yang16_cd_wmscaled`).

| Config | Condition | `subj_ci` `tang 0.25°` (`none` → `r=48` %) | `SAR` (`hem_wmsc`) | `subj_ci` `ax 0.5 mm` (`r=48` %) | `SAR` | `d1_ci` base res (`r=48` %) | `SAR` |
|---|---|---:|---:|---:|---:|---:|---:|
| `G2a opp8` | `D1_matched` | 0.0371% → **0.00052%** (70.7×) | **54.54** | 0.00065% (47.2×) | 43.90 | 0.00000% | — |
| `G2a opp8` | `D2_spongiosa` | 0.0373% → **0.00081%** (46.0×) | **35.25** | 0.00096% (16.2×) | 29.65 | 0.07495% | 0.38 |
| `G2a opp8` | `skull_0.5x` | 0.0401% → **0.00491%** (8.2×) | **5.83** | 0.00211% (7.4×) | 13.55 | 0.68801% | 0.04 |
| `G2a opp8` | `skull_2.0x` | 0.0358% → **0.00316%** (11.3×) | **9.04** | 0.00180% (8.6×) | 15.88 | 0.31344% | 0.09 |
| `G2a opp8` | `scalp_0.7x` | 0.0398% → **0.00276%** (14.4×) | **10.36** | 0.00130% (13.4×) | 22.06 | 0.38169% | 0.07 |
| `G2a opp8` | `scalp_1.4x` | 0.0337% → **0.00206%** (16.3×) | **13.85** | 0.00130% (10.5×) | 22.00 | 0.29695% | 0.10 |
| `G2a opp8` | `ring_z_plus4mm` | 0.0264% → **0.00532%** (5.0×) | **5.38** | 0.00836% (3.2×) | 3.42 | 0.09319% | 0.31 |
| `G2a skip5` | `D1_matched` | 0.0365% → **0.00052%** (70.3×) | **49.77** | 0.00066% (46.4×) | 39.34 | 0.00000% | — |
| `G2a skip5` | `D2_spongiosa` | 0.0368% → **0.00079%** (46.4×) | **32.61** | 0.00099% (15.6×) | 26.15 | 0.07461% | 0.35 |
| `G2a skip5` | `skull_0.5x` | 0.0392% → **0.00486%** (8.1×) | **5.32** | 0.00228% (6.7×) | 11.32 | 0.68320% | 0.04 |
| `G2a skip5` | `skull_2.0x` | 0.0355% → **0.00317%** (11.2×) | **8.14** | 0.00185% (8.3×) | 14.01 | 0.32493% | 0.08 |
| `G2a skip5` | `scalp_0.7x` | 0.0394% → **0.00271%** (14.5×) | **9.54** | 0.00136% (12.5×) | 19.06 | 0.38344% | 0.07 |
| `G2a skip5` | `scalp_1.4x` | 0.0330% → **0.00198%** (16.7×) | **13.09** | 0.00136% (9.8×) | 18.98 | 0.29562% | 0.09 |
| `G2a skip5` | `ring_z_plus4mm` | 0.0256% → **0.00535%** (4.8×) | **4.84** | 0.00863% (3.0×) | 3.00 | 0.09487% | 0.27 |
| `G2b opp8` | `D1_matched` | 0.0769% → **0.00123%** (62.6×) | **32.16** | 0.00074% (143.3×) | 53.39 | 0.00000% | — |
| `G2b opp8` | `D2_spongiosa` | 0.1022% → **0.00224%** (45.6×) | **17.63** | 0.00080% (84.4×) | 49.28 | 0.09738% | 0.41 |
| `G2b opp8` | `skull_0.5x` | 0.1092% → **0.01391%** (7.9×) | **2.84** | 0.00514% (12.8×) | 7.69 | 0.94596% | 0.04 |
| `G2b opp8` | `skull_2.0x` | 0.1006% → **0.00677%** (14.9×) | **5.83** | 0.00437% (15.6×) | 9.04 | 0.40137% | 0.10 |
| `G2b opp8` | `scalp_0.7x` | 0.1095% → **0.00608%** (18.0×) | **6.49** | 0.00288% (24.9×) | 13.69 | 0.49626% | 0.08 |
| `G2b opp8` | `scalp_1.4x` | 0.0859% → **0.00677%** (12.7×) | **5.83** | 0.00985% (6.6×) | 4.01 | 0.40150% | 0.10 |
| `G2b opp8` | `ring_z_plus4mm` | 0.0622% → **0.01500%** (4.1×) | **2.63** | 0.01097% (5.6×) | 3.60 | 0.11893% | 0.33 |

![Exp A Cross-Subject P_perp SAR](plots/expA_cross_subject_pperp_sar.png)

## 3. Exp B — `8-Sector` Localization, Effective Rank & Subtype Separability

*Placements:* `30 mm` spheres (`20 mm` omitted cleanly per CPU wall-time guard) at uniform **`r=50.0 mm`**, `z=56.0 mm` (`+Y/-Y` chirality **`UNVERIFIED`**): `skull=0.0%` on all `8` sectors, `brain_vox=188..212` (`85.1%–96.0%` of nominal sphere), `CSF=4.1%–17.5%` (strictly skipped by GM/WM mask).

![Exp B 8-Sector Coverage and Rank](plots/expB_8sector_coverage_and_rank.png)

![Exp B Localization Curves](plots/expB_localization_curves.png)

### `30 mm` Subtype Phase & Same-Sector Cosine (`G2a opp8`, `J_pos_plus_zprop r=48`)

- **`hem_clot_yang16_cd_wmscaled`:** `fdC_proj` med **`0.0895%`** (min `0.0404%`), `∠proj` mean **`-24.25°`** (`[-27.89°, -21.32°]`), `ret` mean `76.3%`.
- **`gbm_rasool_solid_flat_er15`:** `fdC_proj` med **`0.0627%`** (min `0.0426%`), `∠proj` mean **`-4.70°`** (`[-5.27°, -3.91°]`), `ret` mean `56.0%`.
- **`edema_moderate_030_flat`:** `fdC_proj` med **`0.0636%`** (min `0.0415%`), `∠proj` mean **`-5.49°`** (`[-6.09°, -4.73°]`), `ret` mean `56.8%`.
- **Same-sector pairwise cosine:** `hem_clot_yang16_cd_wmscaled__vs__gbm_rasool_solid_flat_er15` = `-0.604`, `hem_clot_yang16_cd_wmscaled__vs__edema_moderate_030_flat` = `-0.613`, `gbm_rasool_solid_flat_er15__vs__edema_moderate_030_flat` = `0.999`

## 4. Honest Caveats & Artifact Manifest

- single 49 y male MRI (Zenodo 3888381, odc-by, 4.0 mm FVM)
- +Y/-Y chirality UNVERIFIED
- APPROX_DIGITIZED (Yang 2016 rabbit ex vivo 37C)
- CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET (Yang 2017 0.67134x WM)
- PARAMETRIC_MIXING_BRACKET (edema 0.300 S/m flat)
- NEEDS_MANUAL_CITATION_CHECK (GBM/edema human 10/100 kHz)
- single-anatomy parametric cross-subject proxies (skull_0.5x/2.0x, scalp_0.7x/1.4x, D2_spongiosa, ring_z_plus4mm — NOT true multi-subject MRI meshes)
- K=64* ideal white-noise lower bound (-18.06 dB, omits 1/f drift, motion & physiological correlation)

- **CSV/JSON artifacts:** `results/expA_cross_subject_pperp.csv`, `results/expA_center_retention.csv`, `results/expA_projector_svd.json`, `results/expB_8sector_signals.csv`, `results/expB_localization_accuracy.csv`, `results/expB_rank_and_separation.json`, `results/stage3c_cross_subj_loc3d_metrics.json`.
- **Plots (`dpi=150`, total `0.786 MB` SI):** `plots/expA_cross_subject_pperp_sar.png` (209.7 KB), `plots/expB_8sector_coverage_and_rank.png` (298.8 KB), `plots/expB_localization_curves.png` (151.2 KB), `plots/expC_protocol_decision_matrix.png` (126.1 KB)
