# Stage 3B-Explore-fdEIT-3D Report — Complex 3D `fdEIT` (10/100 kHz), 1-Ring vs 2-Ring `8+8`, Jitter & Voxel Convergence

**Date:** 2026-12-26 | **Seed:** `42` | **Compute:** Google Colab CPU (`2` vCPU, `12 GiB` RAM) | **Tag:** `STAGE3B_EXPLORE_FDEIT3D`  
**Anatomy:** WWU DUNEuro `3888381` (`realistic_tet_mesh_6c.msh`, `250,949,058 B`, `md5:247d5f512295fb4fd8fe66031ba059fc`, `odc-by`, single 49 y male MRI, `+Y/-Y` L/R chirality **`UNVERIFIED`**)  
**Dielectrics:** Loaded verbatim from `configs/dielectric_params.json` (`schema 1.1`, `10/100 kHz`, `ε₀ = 8.8541878128e-12 F/m`).  
**Repo Safety:** Zero edits to `src/`, `configs/`, `notebooks/`, `README.md`, `AGENTS.md`, `eit_audit/progress.md`, or prior `eit_audit/stage*/`. No `git commit`/`push`.

---

## 1. Executive Verdict

1. **Combined `3D × fdEIT` (10/100 kHz) SNR Requirements (`skip5_d6`, `D1`, `yang_z`, `center`, unrounded CSV floats):**
   - **`10 mm` lesions (`5` vox, `0.61×` vol):** `GBM*_disp` `fdC_sub = 0.00059%` (**`104.5 dB`** @ `0 dB` / **`114.5 dB`** @ `+10 dB`); `hemorrhage_clotted†` `0.00088%` (**`101.1 dB`** / **`111.1 dB`**). **Not practical for first-gen portable hardware.**
   - **`20 mm` lesions (`54` vox, `0.83×` vol):** `GBM*_disp` `0.00358%` (**`88.9 dB`** @ `0 dB` / **`98.9 dB`** @ `+10 dB`, `K=64` equiv **`70.8 dB`**); `GBM*_flat_sig` `0.00524%` (`85.6 dB`); `vasogenic_edema*` `0.00372%` (**`88.6 dB`**, **`phase = -106.9°`** zero-crossing vs Gabriel GM!); `hemorrhage_clotted†` `0.00892%` (**`81.0 dB`** / **`91.0 dB`**, `phase = -37.9°`; off-center `back` **`0.0311%` / `70.1 dB`**, `right_Y-` **`0.0239%` / `72.4 dB`**).
   - **`30 mm` lesions (`187` vox, `0.85×` vol):** `GBM*_disp` `0.01136%` (**`78.9 dB`** @ `0 dB`, `front` `0.0188%` / **`74.5 dB`**; `flat_sig` `front` **`0.0506%` / `65.9 dB`**); `hemorrhage_clotted†` **`0.0301%` (`70.4 dB`)**.
   - **Key 3D background-dispersion discovery:** In the 6-compartment GM/WM head, Gabriel `WM` (`+17.8%`) and `GM` (`+16.4%`) conductivity already rise from `10` to `100 kHz`. Consequently, `GBM*_disp` (`+25%` σ jump) *partially matches* healthy dispersion and yields **smaller** `fdC_sub` than `GBM*_flat_sig` (`0.375 → 0.375 S/m`), and `vasogenic_edema*` (`0.118 → 0.123 S/m`) flips contrast sign across GM (`0.115 → 0.134 S/m`, `-106.9°`!).
   - **Hardware `#4B` Target Recommendation:** Design the portable AFE (`#4B`) explicitly around **`>= 30 mm` targets (and favorable off-center `20 mm` clotted hematomas)**: with **`G2b`**, `30 mm` `hemorrhage_clotted†` needs **`61.3–65.5 dB`** @ `0 dB` (`+10 dB`: `71.3–75.5 dB`) and `30 mm` `GBM*_disp` needs **`69.8–72.9 dB`** @ `0 dB`.
2. **1-Ring (`G1`) vs 2-Ring Staggered `8+8` (`G2a`, `G2b`) — Same 16-Channel MUX (DECISIVE TRADE-OFF!):**
   - **`G2b` (`z = 36/76 mm`, `Δz = 40 mm`) wins decisively on signal, conditioning, and contact faults:** **`+5.7 dB`** on `20 mm center GBM*_disp` (`0.0036% → 0.0069%`), **`+6.0 dB`** on `30 mm center`, **`front/ctr`** cut `1.46× → 1.21×`, **`z+24mm/ctr`** raised `0.66× → 0.81×`, **`s₁/s₁₀`** improved **`3.75×`** (`75.01 → 19.99` on `skip5_d6`; **`4.6×`** on `hybrid_full`: `60.82 → 13.12`), and **`1-el 5×` dry-contact artifact cut `3.9×`** (`0.1810% → 0.0465%` @ `100 kHz`).
   - **Critical caveat:** `G2b` is **more sensitive to electrode placement jitter** (`yang_z ±0.25°` tangential: `0.1087%` vs `G1` `0.0524%`; `±0.5 mm` axial: `0.1563%` vs `G1` `0.0372%`) because alternating electrodes sit on two rings of different curvature/radius. **Verdict: adopt `G2b` (or ergonomic `G2a` `z=44/68 mm`) ONLY with a semi-rigid/indexed 2-ring shell/helmet, NOT a loose elastic headband!**
3. **Does `42–85×` Simultaneous `fdEIT` Jitter Suppression Survive in 3D?**
   - **`flat_z` tangential `±0.25°` (`G1`, `skip5_d6`):** **`82.9×`** (`1.368% → 0.01649%`) — **matches 2D `84.9×`!**
   - **`yang_z` tangential `±0.25°` (`G1`, `skip5_d6`):** **`26.1×`** (`1.368% → 0.05242%`) — **drops from 2D `41.8×` to `26.1×` under realistic 3D `z_l(ω)`!**
   - **Async `±0.50°` control (`G1`, `yang_z`):** collapses to **`4.115%`** (`0.7×` — simultaneous excitation remains mandatory in 3D!).
   - **Axial `±0.5 mm` (`G1`):** `flat_z` **`24.5×`**, `yang_z` **`5.2×`**.
   - **Dry contact `1-el 5×` (`yang_z`, full nonlinear 3D):** `100 kHz` only hurts **`3.2×`** more than `10 kHz` only (`G1`: `0.1810%` vs `0.0570%`; `G2b`: `0.0465%` vs `0.0145%`). Uniform `0.5×` sweat drop creates **`0.2669%`** (`G1`) / **`0.2566%`** (`G2b`) artifact.
4. **Voxel Convergence (`4.0 mm` vs `3.0 mm`, `G1`, `skip5_d6`):** See Section 6 (statuses: `{'4.0mm': 'OK_REUSED_EXP1', '3.0mm': 'OK', '2.5mm': 'SKIPPED_TIME_OR_RAM_GUARD'}`).

---

## 2. Solver Verification (`A = A^T`, Non-Hermitian Complex Symmetric)

- **Grid:** `55×48×57`, `60,222` active voxels, `174,559` interior faces, `4,070` exposed lateral scalp faces (`z ∈ [16, 100] mm`), `tag=0` (scalp) shifted `+1`.
- **Smooth electrodes (`G1`):** Gaussian surface-weighted Robin kernel, `σ_t = σ_z = 5.0 mm` (`FWHM = 11.77 mm`), `A = 1.0 cm²`.
- **Invariants:** `symmetry_err = 5.647e-19`, `imag_leak = 0.000e+00` (`ε_r=0`), `real_parity = 8.460e-16`.
- **Winner:** `ssor_cocg(w=1.40)` (`29.16 s` cold, `152` max iters, `rel_res = 9.83e-11`, `recip = 1.05e-11`, `gauge = 4.46e-09`, `cons = 4.36e-11`), fused into parallel Numba `ssor_cocg_fast` (`rel_diff = 0.0` vs Python wrapper).
- **Stage 3B-Explore-3D real parity (`Setting A`, discrete belt, `t20_vox = 54`):** `adj_d1 = 0.01334%` (exact match), `skip5_d6 = 0.03116%` (exact match), `opp_unique_d8 = 0.03525%` (exact match).
- **Smooth-patch jitter linearity guard (100 kHz, `yang_z`, zero noise):** tangential `0.50°/0.25° = 2.003`, axial `1.0/0.5 mm = 2.078` (both inside `[1.7, 2.3]`).

---

## 3. Exp 1 — Full 3D `fdEIT` Matrix (`skip5_d6`, `D1`, `yang_z`, `center`)

| Size | Pathology | `td@10k` | `td@100k` | `fdW_sub` | `fdC_sub` | `∠(2,1)` | `2D ref` | `2D/3D` | `SNR 0 dB` | `SNR +10 dB` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10 mm` | `glioblastoma_disp` | `0.0043%` | `0.0049%` | `0.0006%` | `0.00059%` | `-4.8°` | `0.0208%` | `35.1×` | **`104.5 dB`** | **`114.5 dB`** |
| `10 mm` | `glioblastoma_flat_sig` | `0.0057%` | `0.0049%` | `0.0008%` | `0.00077%` | `-4.5°` | `0.0074%` | `9.6×` | **`102.2 dB`** | **`112.2 dB`** |
| `10 mm` | `glioblastoma_nondisp` | `0.0057%` | `0.0049%` | `0.0008%` | `0.00079%` | `-5.3°` | `0.0078%` | `9.9×` | **`102.0 dB`** | **`112.0 dB`** |
| `10 mm` | `vasogenic_edema` | `0.0002%` | `0.0003%` | `0.0004%` | `0.00040%` | `-95.1°` | `0.0110%` | `27.6×` | **`108.0 dB`** | **`118.0 dB`** |
| `10 mm` | `hemorrhage_fresh` | `0.0099%` | `0.0090%` | `0.0009%` | `0.00092%` | `-3.7°` | `0.0038%` | `4.2×` | **`100.7 dB`** | **`110.7 dB`** |
| `10 mm` | `hemorrhage_clotted` | `0.0012%` | `0.0017%` | `0.0009%` | `0.00088%` | `-33.7°` | `0.0307%` | `34.8×` | **`101.1 dB`** | **`111.1 dB`** |
| `20 mm` | `glioblastoma_disp` | `0.0352%` | `0.0384%` | `0.0035%` | `0.00358%` | `-4.4°` | `0.0467%` | `13.0×` | **`88.9 dB`** | **`98.9 dB`** |
| `20 mm` | `glioblastoma_flat_sig` | `0.0436%` | `0.0384%` | `0.0053%` | `0.00524%` | `-4.3°` | `0.0072%` | `1.4×` | **`85.6 dB`** | **`95.6 dB`** |
| `20 mm` | `glioblastoma_nondisp` | `0.0436%` | `0.0385%` | `0.0054%` | `0.00537%` | `-5.0°` | `0.0084%` | `1.6×` | **`85.4 dB`** | **`95.4 dB`** |
| `20 mm` | `vasogenic_edema` | `0.0025%` | `0.0023%` | `0.0037%` | `0.00372%` | `-106.9°` | `0.0298%` | `8.0×` | **`88.6 dB`** | **`98.6 dB`** |
| `20 mm` | `hemorrhage_fresh` | `0.0670%` | `0.0622%` | `0.0051%` | `0.00495%` | `-3.6°` | `0.0182%` | `3.7×` | **`86.1 dB`** | **`96.1 dB`** |
| `20 mm` | `hemorrhage_clotted` | `0.0108%` | `0.0152%` | `0.0088%` | `0.00892%` | `-37.9°` | `0.0944%` | `10.6×` | **`81.0 dB`** | **`91.0 dB`** |
| `30 mm` | `glioblastoma_disp` | `0.1289%` | `0.1392%` | `0.0110%` | `0.01136%` | `-4.4°` | `N/A` | `N/A` | **`78.9 dB`** | **`88.9 dB`** |
| `30 mm` | `glioblastoma_flat_sig` | `0.1579%` | `0.1392%` | `0.0191%` | `0.01910%` | `-4.2°` | `N/A` | `N/A` | **`74.4 dB`** | **`84.4 dB`** |
| `30 mm` | `glioblastoma_nondisp` | `0.1580%` | `0.1393%` | `0.0194%` | `0.01953%` | `-4.9°` | `N/A` | `N/A` | **`74.2 dB`** | **`84.2 dB`** |
| `30 mm` | `vasogenic_edema` | `0.0142%` | `0.0046%` | `0.0128%` | `0.01282%` | `-65.8°` | `N/A` | `N/A` | **`77.8 dB`** | **`87.8 dB`** |
| `30 mm` | `hemorrhage_fresh` | `0.2373%` | `0.2200%` | `0.0180%` | `0.01782%` | `-3.6°` | `N/A` | `N/A` | **`75.0 dB`** | **`85.0 dB`** |
| `30 mm` | `hemorrhage_clotted` | `0.0307%` | `0.0459%` | `0.0298%` | `0.03005%` | `-43.1°` | `N/A` | `N/A` | **`70.4 dB`** | **`80.4 dB`** |

- **Contact & Spongiosa Sensitivity (`20 mm`, `center`, `GBM*_disp`, `skip5_d6`):** `D1 flat_z` = `0.00403%` (`87.9 dB`) vs `D1 yang_z` = `0.00358%` (`88.9 dB`) vs `D2 yang_z` (`bone_cancellous`) = `0.00373%` (`88.6 dB`).
- **Healthy Dispersion & Wrong-Skull Ref Mismatch (`skip5_d6`):** `D1` `10k→100k` healthy raw shift = **`8.71%`** (`fdW` bg residual = `1.43%`). Calibrating healthy `D2` against `D1`'s `c_i` leaves **`0.1194%`** `fdC` residual (`td@10k` `2.54%`, `td@100k` `2.55%`) — **wrong-subject/wrong-skull `c_i` swamps `20–30 mm` lesions!**
- Full 5-protocol × 12-location table: [`results/exp1_3d_fdeit_matrix.csv`](results/exp1_3d_fdeit_matrix.csv) & [`plots/exp1_3d_fdeit_pathology_and_snr.png`](plots/exp1_3d_fdeit_pathology_and_snr.png).

---

## 4. Exp 2 — 1-Ring (`G1`) vs 2-Ring Staggered `8+8` (`G2a`, `G2b`) [Fixed `16` Electrodes]

| Geom | Layout | `ctr` | `front` | `left(Y+)` | `z+24mm` | `frt/ctr` | `z+24/ctr` | `s₁/s₁₀` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `G1` | `1-ring z=56mm` | `0.00358%` | `0.00522%` | `0.00597%` | `0.00237%` | `1.46×` | `0.66×` | `75.01` |
| `G2a` | `2-ring staggered 8+8 z=44/68mm (dz=24mm)` | `0.00496%` | `0.00655%` | `0.00811%` | `0.00348%` | `1.32×` | `0.70×` | `29.91` |
| `G2b` | `2-ring staggered 8+8 z=36/76mm (dz=40mm)` | `0.00692%` | `0.00834%` | `0.01118%` | `0.00560%` | `1.21×` | `0.81×` | `19.99` |

- **30 mm `hemorrhage_clotted†` (`skip5_d6`):** `G1` `ctr = 0.0301%` (`70.4 dB`), `front = 0.0561%` (`65.0 dB`); `G2b` **`ctr = 0.0531%` (`65.5 dB`), `front = 0.0856%` (`61.3 dB`)**.
- **Ergonomic note:** `G2b` lower ring (`z = 36 mm`) is hole-free on `3888381` (`dx=200, dy=184 mm`), slightly widening near the upper pinna/temporal bone; `G2a` (`z = 44/68 mm`) is a safer ergonomic fallback (`+2.8 dB`, `2.5×` better conditioning).
- Full table across `6` protocols × `6` locations × `2` pathologies: [`results/exp2_electrode_geometries.csv`](results/exp2_electrode_geometries.csv), [`results/exp2_conditioning.json`](results/exp2_conditioning.json), and [`plots/exp2_1ring_vs_2ring_staggered.png`](plots/exp2_1ring_vs_2ring_staggered.png).

---

## 5. Exp 3 — 3D Simultaneous `fdEIT` Jitter & Contact `z_l(ω)` (`n=40` draws)

- **Adjoint-vs-nonlinear 3D validation** (`results/exp3_adjoint_vs_nonlinear_check.csv`): `G1` max `fdC` rel error = **`3.53%`** across all levels up to `±1.50° / 2.0 mm` (`<= 0.73%` for `<= 0.50° / 1.0 mm`); `G2b` `±0.50°` tangential = **`1.84%`**, `±1.0 mm` axial = **`11.85%`** (stronger curvature/second-order nonlinearity at large axial step on `G2b` — flagged transparently!).
- **Key `skip5_d6` medians (`SAR` vs `hemorrhage_clotted†` `20/30 mm`):**
  - `G1 flat_z ±0.25°`: `td100 = 1.368%`, `fdC = 0.01649%` (**`82.9×`**), `SAR_h20 = 0.54`, `SAR_h30 = 1.82`
  - `G1 yang_z ±0.25°`: `td100 = 1.368%`, `fdC = 0.05242%` (**`26.1×`**), `SAR_h20 = 0.17`, `SAR_h30 = 0.57`
  - `G1 yang_z ±0.50°`: `td100 = 2.736%`, `fdC = 0.10483%` (**`26.1×`**)
  - `G1 yang_z async ±0.50°`: `fdC = 4.115%` (catastrophic failure!)
  - `G1 yang_z axial ±0.5 mm`: `td100 = 0.194%`, `fdC = 0.03724%` (**`5.2×`**)
  - `G2b yang_z ±0.25°`: `td100 = 1.122%`, `fdC = 0.10868%` (**`10.3×`**)
  - `G2b yang_z axial ±0.5 mm`: `td100 = 1.346%`, `fdC = 0.15632%` (**`8.6×`**)
  - `G1 1-el 5×` (`10k` / `100k` / `both`): raw `0.0570%` / `0.1810%` / `0.1372%`; masked `0.0441%` / `0.1390%` / `0.1054%`.
  - `G2b 1-el 5×` (`10k` / `100k` / `both`): raw `0.0145%` / `0.0465%` / `0.0353%`; masked `0.0116%` / `0.0356%` / `0.0265%`.
  - Uniform `0.5×` sweat drop: `G1` `fdC = 0.2669%`, `G2b` `fdC = 0.2566%`.
- Plot: [`plots/exp3_3d_jitter_and_contact.png`](plots/exp3_3d_jitter_and_contact.png).

---

## 6. Exp 4 — Bounded Voxel Convergence (`G1`, `skip5_d6`, `D1`, `yang_z`)

Statuses: `{'4.0mm': 'OK_REUSED_EXP1', '3.0mm': 'OK', '2.5mm': 'SKIPPED_TIME_OR_RAM_GUARD'}`

| Grid | Case | Voxels | `vol/nom` | `fdC raw` | `fdC vol-norm` | `Δ raw` | `Δ vol-norm` |
|---|---|---:|---:|---:|---:|---:|---:|
| `4.0 mm` | `tumor_10mm_center` | `5` | `0.61×` | `0.00059%` | `0.00097%` | `+0.0%` | `+0.0%` |
| `4.0 mm` | `tumor_20mm_center` | `54` | `0.83×` | `0.00358%` | `0.00434%` | `+0.0%` | `+0.0%` |
| `4.0 mm` | `hemorrhage_clotted_10mm_center` | `5` | `0.61×` | `0.00088%` | `0.00144%` | `+0.0%` | `+0.0%` |
| `4.0 mm` | `hemorrhage_clotted_20mm_center` | `54` | `0.83×` | `0.00892%` | `0.01081%` | `+0.0%` | `+0.0%` |
| `4.0 mm` | `tumor_20mm_front` | `51` | `0.78×` | `0.00522%` | `0.00670%` | `+0.0%` | `+0.0%` |
| `3.0 mm` | `tumor_10mm_center` | `15` | `0.77×` | `0.00061%` | `0.00080%` | `+3.7%` | `-18.0%` |
| `3.0 mm` | `tumor_20mm_center` | `117` | `0.75×` | `0.00312%` | `0.00414%` | `-12.8%` | `-4.6%` |
| `3.0 mm` | `hemorrhage_clotted_10mm_center` | `15` | `0.77×` | `0.00115%` | `0.00149%` | `+30.6%` | `+3.2%` |
| `3.0 mm` | `hemorrhage_clotted_20mm_center` | `117` | `0.75×` | `0.00769%` | `0.01020%` | `-13.7%` | `-5.6%` |
| `3.0 mm` | `tumor_20mm_front` | `119` | `0.77×` | `0.00447%` | `0.00583%` | `-14.4%` | `-13.0%` |

- Plot: [`plots/exp4_voxel_convergence.png`](plots/exp4_voxel_convergence.png).

---

## 7. Honest Scientific Caveats & Provenance

1. **Single adult male head MRI (`3888381`, `odc-by`):** No inter-subject variance; `+Y/-Y` left/right chirality **`UNVERIFIED`** without an MRI header.
2. **Unverified pathology dispersion:** `glioblastoma` and `vasogenic_edema` dual-frequency (`10/100 kHz`) values remain `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK`. `hemorrhage.clotted_blood_yang2016` `ε_r = 5000.0` is `PARAMETRIC_PLACEHOLDER` (conductivity `0.07942 S/m` cited from Yang 2016/2017). `scalp` uses Gabriel 1996c `muscle` proxy (`VERIFIED_PRIMARY_LITERATURE_PROXY_COMPOSITE_TISSUE`).
3. **Contact impedance & electrode geometry:** Yang 2017 areal `z_l(ω)` estimates assume `1.0 cm²` area (`VERIFIED_PRIMARY_LITERATURE_DECADES_INFERRED_FROM_TEXT`). Smooth Gaussian patches (`FWHM = 11.77 mm`) eliminate voxel snapping for jitter linearity but slightly soften sharp electrode-edge current singularities.
4. **No physical hardware / clinical claim:** All SNR margins are forward-physics targets (`STAGE3B_EXPLORE_FDEIT3D`), distinct from `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, or measured AFE specs (`#4B` pending).
