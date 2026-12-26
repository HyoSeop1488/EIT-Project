# Stage 3B-Explore-3D-Mesh Report — WWU DUNEuro `3888381` (6-Compartment MRI Head)

**Date:** 2026-12-26 | **Seed:** `42` | **Compute:** Google Colab CPU (`2` vCPU, `12 GiB` RAM, no GPU used)  
**Dielectric Tag:** `PARAMETRIC_6C_SINGLE_RANGE_APPROX` (Setting A) / `PARAMETRIC_SWEEP_UNVERIFIED_DUAL_FREQ` (Setting B)  
**Repo Safety:** Zero `src/`, `configs/`, or prior `eit_audit/` edits. All `12` dual-frequency slots in `configs/dielectric_params.json` remain strictly `null` (`UNVERIFIED_NEEDS_LITERATURE`). No `git commit`/`push`.

---

## 1. Executive Verdict

1. **Drive-pattern ranking (`skip5_d6` / `opp_unique` / `hybrid_full` > `adj_d1`) SURVIVES BOTH real MRI anatomy AND 3D physics — and gets stronger in 3D.**
   - In 2D MRI-slice CEM (`z = 56 mm`, Setting A): `skip5_d6` / `opp_unique` / `hybrid_full` outperform `adj_d1` by **`+29%` to `+70%`** across all 5 locations (`center`, `front`, `back`, `left_Y+`, `right_Y-`).
   - In 3D MRI-head FVM (`h_z = 16 mm`, `60,222` active voxels): `skip5_d6` and `opp_unique` outperform `adj_d1` by **`2.2×–2.6×`** at the center (`T10_ctr: 0.0040%/0.0045%` vs `0.0019%`; `T20_ctr: 0.0312%/0.0353%` vs `0.0133%`) and **`1.5×–2.0×`** off-center (`T20_left: 0.0593%/0.0636%` vs `0.0303%`).
2. **However, the `~60 dB` target from 2D concentric ellipses DOES NOT survive realistic 3D head physics.**
   - Real 2D MRI-slice shifts for a `10 mm` tumor (`Setting A`, `skip5_d6`) are **`0.144%–0.475%`** (broadly comparable to prior 2D ellipses `0.255%–0.338%`, with a genuine **`3.3×`** frontal-vs-central asymmetry caused by frontal CSF pooling + thicker frontal skull).
   - **3D axial current spread + `1/d³` spherical dipole scaling** (vs 2D infinite cylinder `1/d²`) attenuates signals by **`14.1×–19.9×`** for **`20 mm` (`r=10 mm`)** tumors and **`20.6×–88.9×`** (`~20.6×–54×` volume-normalized) for **`10 mm` (`r=5 mm`)** tumors!
   - Resulting **realistic 3D `skip5_d6` shifts** (Setting A, `z = 56 mm`, `h_z = 16 mm`):
     - **`20 mm` tumor (`3.3–4.7 cm³`):** `0.0312%` (center) to `0.0605%` (front/left) → requires **`~64–70 dB` SNR** just for `0 dB` signal=noise (**`~74–80 dB` for `+10 dB` margin**, or `K=100–400` frame averaging from `50–60 dB` raw hardware!).
     - **`10 mm` tumor (`0.32–0.58 cm³`):** `0.0040%` raw (`~0.0066%` vol-norm, center) to `0.0109%` (left) → requires **`~79–88 dB` SNR** (`0 dB` margin, **`~89–98 dB` for `+10 dB` margin**).
     - **`20 mm` edema (`0.135 S/m`, center):** `0.0053%` → **`~85.5 dB`** (`0 dB` margin).
3. **GM vs WM conductivity contrast is a second critical risk.** Setting B (`spongiosa = 0.025`, `GM = 0.250 S/m`, `WM = 0.107 S/m`) cuts 2D `10 mm` tumor shifts by **`1.2×–5.4×`** (e.g., `skip5_d6` center `0.475% → 0.088%`) because tumor/GM contrast drops from `3.50×` to `1.50×`.

---

## 2. Dataset & Verified `.msh` Inspection (`Zenodo 3888381`)

- **File:** `realistic_tet_mesh_6c.msh` (`250,949,058 B`, `odc-by`, DOI `10.5281/zenodo.3888381`), **`md5:247d5f512295fb4fd8fe66031ba059fc` (`OK`)**. No `< 5 MB` README/doc/conductivity files exist in the record (`realistic_levelsets_6c.zip` and `sep_sef.zip` skipped per spec).
- **Format:** Gmsh **`v2.2 ASCII`** (`data_size=8`), no `$PhysicalNames`.
- **Size & Units:** **`885,214` nodes**, **`5,335,615` tetrahedra** (100% element type `4`), unit = **`mm`** (spans `x=208.7 mm`, `y=182.4 mm`, `z=214.8 mm`), total volume **`3,759.36 cm³`**.
- **Orientation** (verified visually on [exp0_duneuro_6c_ortho_slices.png](plots/exp0_duneuro_6c_ortho_slices.png)): **`+X` = Anterior (`front`)**, **`-X` = Posterior (`back`)**, **`+Z` = Superior**. `+Y`/`-Y` L/R chirality is **unverified without an MRI header** and labeled explicitly as `left_Y+` / `right_Y-`.

| Mesh Tag | Voxel Label | Verified Compartment | Tetrahedra | Mesh Vol (`cm³`) | 2 mm Vox Vol (`cm³`) | Ratio | `r_top` (`mm`) | `z` range (`mm`) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `0` | `1` | Scalp (+ face/neck) | `1,790,022` | `1,348.9` | `1,408.3` | `1.044` | `93.9` | `[-71.4, 142.8]` |
| `1` | `2` | Skull compacta | `1,136,978` | `806.5` | `804.0` | `0.997` | `87.5` | `[-68.9, 135.9]` |
| `2` | `3` | Skull spongiosa (diploë) | `104,157` | `56.3` | `58.0` | `1.031` | `91.1` | `[-19.4, 132.1]` |
| `3` | `4` | CSF (subarachnoid + ventr.) | `486,319` | `309.3` | `311.6` | `1.007` | `70.8` | `[-13.1, 126.9]` |
| `4` | `5` | Gray matter (GM) | `989,899` | `647.2` | `643.8` | `0.995` | `61.9` | `[-8.2, 122.2]` |
| `5` | `6` | White matter (WM) | `828,240` | `591.3` | `592.2` | `1.002` | `58.6` | `[-17.3, 120.7]` |

*Note:* Initial 1-pass voxelization collided mesh `tag=0` (scalp) with background air `0`; corrected in `step1_voxelize_and_plot.py` using `vox_label = mesh_tag + 1`.

---

## 3. Real Anatomical Belt Thickness vs Prior 2D Ellipses (`z = 56.0 mm`)

- **Locked belt plane:** `z = 56.0 mm`, center `(19.79, -0.45) mm`, **`AP = 198.2 mm`**, **`LR = 160.8 mm`**, eccentricity **`a/b = 1.233`** (cleanly above brow/orbits/ears; closed 36/36 skull loop).
- Sampled directly from the 5.33M-tet mesh at **`0.25 mm` ray resolution** (`36` angles, see [exp1_mri_axial_thickness_vs_ellipse.png](plots/exp1_mri_axial_thickness_vs_ellipse.png)):

| Layer | MRI Min (`mm`) | MRI Median (`mm`) | MRI Mean (`mm`) | MRI p90 (`mm`) | MRI Max (`mm`) | Prior 2D Ellipse Bounds (`mm`) |
|---|---:|---:|---:|---:|---:|---|
| Scalp | `3.25` | `6.38` | `6.31` | `9.25` | `9.75` | thin `6.5–7.6` / thick `12.2–14.3` |
| Skull compacta | `4.00` | `7.00` | `6.80` | `8.25` | `9.25` | — |
| Skull spongiosa | `0.00` | `0.00` | `0.40` | `1.88` | `3.50` | — (`7/36` rays hit diploë at `z=56`) |
| **Skull total** | **`4.00`** | **`7.00`** | **`7.20`** | **`9.75`** | **`11.75`** | **`7.3–8.6`** |
| CSF (outer ring) | `0.00` | `1.50` | `3.25` | `6.25` | `35.50`* | `3.2–3.8` |

\*`35.5 mm` spike at `0°` (`+X` anterior) is the interhemispheric fissure; `0.0 mm` occurs where gyri touch the inner skull table in the segmentation.

---

## 4. 2D MRI-Slice CEM Asymmetry (`2,129` nodes, `4,128` tris, `z₀ = 0.01 Ω·m²`)

- Fourier outer boundary max fit error: `0.06 mm`; electrode widths: `7.77–10.15 mm` (`L=16`, 2-edge resolved).
- **Verification:** Setting A `reciprocity = 1.07e-15`, `gauge = 3.55e-15`; Setting B `reciprocity = 8.57e-16`, `gauge = 6.22e-15`.
- **Baseline `||U_6c|| / ||U_hom||`:** Setting A `adj=1.424`, `skip5=1.203`, `opp=1.184`, `hybrid=1.218`; Setting B `adj=1.360`, `skip5=1.068`, `opp=1.045`, `hybrid=1.088`.
- **Brain-Jacobian SVD energy (Setting A):** `skip5_d6` (`top8=82.7%`, `top16=96.1%`, `eff_rank_99=23`), `hybrid_full` (`top8=82.0%`, `top16=95.8%`, `eff_rank_99=24`), `adj_d1` (`top8=82.3%`, `top16=94.6%`, `eff_rank_99=27`).

### Setting A (`scalp=0.33, compacta=0.010, spong=0.010, CSF=1.79, GM=0.107, WM=0.107 S/m`) — `||ΔU||₂/||U_ref||₂ (%)`

| Case | Location (`brain_frac`) | `adj_d1 (208)` | `skip3_d4 (192)` | `skip5_d6 (192)` | `opp_unique (96)` | `hybrid_full (400)` |
|---|---|---:|---:|---:|---:|---:|
| Tumor `10 mm` | `center` (`1.000`) | `0.3100%` | `0.3444%` | `0.4749%` | `0.5272%` | `0.4633%` |
| Tumor `10 mm` | `front +X` (`1.000`) | `0.1112%` | `0.1145%` | `0.1438%` | `0.1529%` | `0.1413%` |
| Tumor `10 mm` | `back -X` (`1.000`) | `0.1479%` | `0.1749%` | `0.2126%` | `0.2221%` | `0.2079%` |
| Tumor `10 mm` | `left_Y+` (`1.000`) | `0.1086%` | `0.1223%` | `0.1568%` | `0.1683%` | `0.1533%` |
| Tumor `10 mm` | `right_Y-` (`1.000`) | `0.1535%` | `0.1875%` | `0.2429%` | `0.2611%` | `0.2366%` |
| Tumor `20 mm` | `center` (`0.769`)* | `0.4439%` | `0.5080%` | `0.7139%` | `0.7972%` | `0.6952%` |
| Tumor `20 mm` | `front +X` (`0.722`)* | `0.2931%` | `0.3139%` | `0.3879%` | `0.4093%` | `0.3809%` |
| Tumor `20 mm` | `back -X` (`0.975`) | `0.6253%` | `0.7685%` | `0.9317%` | `0.9720%` | `0.9099%` |
| Tumor `20 mm` | `left_Y+` (`1.000`) | `0.5895%` | `0.6984%` | `0.9356%` | `1.0199%` | `0.9115%` |
| Tumor `20 mm` | `right_Y-` (`1.000`) | `0.5173%` | `0.6347%` | `0.8417%` | `0.9133%` | `0.8194%` |
| Edema `10 mm` | `center` (`1.000`) | `0.0574%` | `0.0638%` | `0.0880%` | `0.0976%` | `0.0858%` |
| Edema `20 mm` | `center` (`0.769`)* | `0.0915%` | `0.1037%` | `0.1449%` | `0.1615%` | `0.1412%` |

\*Only GM/WM triangles inside the `20 mm` circle were replaced; `center` and `front` overlapped ventricles/interhemispheric CSF (`brain_frac = 0.769, 0.722`). Full Setting B table is in `stage3b_3d_metrics.json` and [exp2_anatomical_2d_cem_asymmetry.png](plots/exp2_anatomical_2d_cem_asymmetry.png).  
Noise reference: `40 dB = 1.000%`, `50 dB = 0.316%`, `60 dB = 0.100%`, `70 dB = 0.032%`.

---

## 5. Bounded 3D Current-Spread Check (`4.0 mm` MRI FVM, `60,222` Active Voxels)

- **Full `885,214`-node / `5.33M`-tet Jacobi-CG probe** (no `splu`!): assembled `13.43M` nnz (`~161 MB`) in `9.95 s`; `60` Jacobi-CG iterations took `9.39 s` (`0.156 s/iter`) with relative residual stalling at `0.044–0.051` (`179:1` CSF/skull contrast without AMG). Full 3D sweep therefore switched cleanly to a **label-preserving `4.0 mm` 3D Cell-Centered Finite Volume (FVM) CEM** (`55×48×57` grid, `60,222` active voxels, harmonic-mean face conductivity, `h_z = 16 mm` belt spanning `z=[50, 66] mm`, `z₀ = 0.01 Ω·m²`).
- **Verification (strict Jacobi-CG, `rtol=1e-9`):** 3D baseline `max_iters=483` (`17.8 s`), `max_rel_res=9.95e-10`, **`reciprocity = 5.82e-10` (`< 1e-6`)**, **`gauge = 9.88e-08` (`< 1e-6`)**. Matched 2D FVM slice (`1,624` cells, `splu`): `reciprocity = 8.53e-16`, `gauge = 1.02e-14`.
- **3D Baseline `||U_6c|| / ||U_hom||`:** `adj_d1 = 1.315`, `skip5_d6 = 1.201`, `opp_unique = 1.191`.

| Case (Setting A, `skip5_d6`) | 3D Vol (`mm³`, nom) | `3D FVM` (`h_z=16 mm`) | `2D FVM` (`h_z=1 m`) | Pure Axial `2D/3D` | `2D CEM` (Step 2) | `SNR` (`0 dB`)* | `SNR` (`+10 dB`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tumor_10mm_center` | `320` (`524`, `0.61×`) | `0.0040%` (`0.0066%` norm) | `0.3588%` | **`88.9×`** (`54×` norm) | `0.4749%` | `87.9 dB` (`83.6`) | `97.9 dB` |
| `tumor_10mm_front` | `448` (`524`, `0.86×`) | `0.0088%` | `0.4060%` | **`46.4×`** | `0.1438%` | `81.2 dB` | `91.2 dB` |
| `tumor_10mm_left` (`+Y`) | `576` (`524`, `1.10×`) | `0.0109%` | `0.2251%` | **`20.6×`** | `0.1568%` | `79.2 dB` | `89.2 dB` |
| `tumor_20mm_center` | `3,456` (`4,189`, `0.83×`) | `0.0312%` | `0.6189%` | **`19.9×`** | `0.7139%` | `70.1 dB` | `80.1 dB` |
| `tumor_20mm_front` | `3,264` (`4,189`, `0.78×`) | `0.0605%` | `1.0228%` | **`16.9×`** | `0.3879%` | `64.4 dB` | `74.4 dB` |
| `tumor_20mm_left` (`+Y`) | `4,672` (`4,189`, `1.12×`) | `0.0593%` | `0.8371%` | **`14.1×`** | `0.9356%` | `64.5 dB` | `74.5 dB` |
| `edema_20mm_center` | `3,456` (`4,189`, `0.83×`) | `0.0053%` | `0.1372%` | **`25.8×`** | `0.1449%` | `85.5 dB` | `95.5 dB` |

\*`SNR_0dB = -20 log₁₀(rel_3d_fvm)`. Electrode height sensitivity (`tumor_20mm_center`, `skip5_d6`): `h_z = 12 mm → 0.0312%`, `16 mm → 0.0312%`, `20 mm → 0.0318%` (spread is dominated by the tall head volume, not belt height!).  
Cross-check (`adj_d1` vs `skip5_d6` vs `opp_unique`): at `tumor_20mm_center`, `adj_d1 = 0.0133%` (`30.5×` atten), `skip5_d6 = 0.0312%` (`19.9×`), `opp_unique = 0.0353%` (`19.6×`). See [exp3_3d_vs_2d_attenuation.png](plots/exp3_3d_vs_2d_attenuation.png).

---

## 6. Key Limitations & Honest Caveats

1. **Coarse `4.0 mm` 3D voxelization:** Resolves `20 mm` spheres accurately (`51–73` voxels, `0.78–1.12×` nominal) and `10 mm` spheres roughly (`5–9` voxels, `0.61–1.10×` nominal, especially `T10_center` at `320/524 mm³` next to CSF ventricles). Volume-normalized figures are shown explicitly above. Staircasing also blurs thin `~1.5–4 mm` CSF/spongiosa layers (explaining why `2D_FVM` front shift differs from `2D_CEM` conformal slice — both `2D_FVM/3D_FVM` and `2D_CEM/3D_FVM` are reported).
2. **Unverified dielectric constants:** All `12` dual-frequency slots in `configs/dielectric_params.json` remain `UNVERIFIED_NEEDS_LITERATURE`. Both Setting A and B are parametric single-range approximations (real tissues also have frequency-dependent dispersion and WM anisotropy, omitted here).
3. **Single adult male subject (49 y):** No population variance, no skull suture/sinus belt placement test (belt stayed cleanly at `z = 56 mm`), and `Y+`/`Y-` L/R chirality unverified without MRI header.
4. **3D `16`-channel patch width (`16–26 mm`):** Slightly wider than real `~10 mm` EEG/EIT Ag/AgCl disks, though `h_z` invariance (`12–20 mm`) shows head-volume axial spreading dominates.
5. **No multi-ring 3D electrodes tested:** Only a single equatorial belt (`z = 56 mm`) was evaluated; multi-ring / 3D hemispherical caps could modestly improve sensitivity for superior/deep targets.

---

## 7. Artifacts Generated (`eit_audit/stage3b_explore_3d/`)

- `scripts/`: `inspect_msh.py`, `step1_voxelize_and_plot.py`, `step2_axial_thickness_and_2d_cem.py`, `step3_3d_current_spread.py`
- `results/`: `msh_inspection.json`, `duneuro_6c_vox2mm.npz` (`75 KB`), `step2_2d_cem.json`, `step3_3d_check.json`
- `plots/` (`659 KB` total, `dpi=150`): `exp0_duneuro_6c_ortho_slices.png`, `exp1_mri_axial_thickness_vs_ellipse.png`, `exp2_anatomical_2d_cem_asymmetry.png`, `exp3_3d_vs_2d_attenuation.png`
- `stage3b_3d_metrics.json`, `stage3b_3d_report.md`
- Archive: `/content/stage3b_3d_results.tar.gz` (excludes `downloads/`)
