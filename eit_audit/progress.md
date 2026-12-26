# EIT Project Audit — Portable Progress & Handoff Log

## 1. Current Snapshot (Updated 2026-12-26)

- **Branch / Remote:** `feat/step3b-1` (branched from `main` at `db1b743`; `origin` → `HyoSeop1488/EIT-Project`, **PUBLIC**)
- **Latest Committed `HEAD`:** `db1b743` (`docs(agents): tighten verified fdEIT SNR margins and paulopinheiro contrast range`)
- **Exploration Checkpoint Commit:** `0a5e530` (`chore(audit): checkpoint stage1c-c and stage3b physics/ml/cem/tinygn/3d/fdeit explorations`)
- **Working Tree State (`Step 3B-1` — `UNCOMMITTED_PENDING_REVIEW`):** Modified `configs/dielectric_params.json`, `src/__init__.py`, `src/features.py`, `eit_audit/progress.md`; new `src/protocols.py`, `src/cem_2d.py`, `src/tinygn.py`, `eit_audit/stage3b_1/`. Stopped before `git add` / `git commit` / `git push`.
- **Core Code Boundary:** Stage 3A baseline (`adj_d1` 208-ch PEM, `23.5 KiB` `MLP int8` bundle) remains fully backward-compatible (`--smoke` `max |diff| = 3.75e-06`). Promoted `Step 3B-1` helpers (`protocols.py`, `cem_2d.py`, `tinygn.py`, `features.py` calibration extensions) and `configs/dielectric_params.json` (`schema 1.1`) sit uncommitted on `feat/step3b-1` pending review. In `configs/dielectric_params.json`, **`8`** core dual-freq (`10/100 kHz`) slots are `VERIFIED_PRIMARY_LITERATURE`, **`1`** is `VERIFIED_PRIMARY_LITERATURE_PROXY_COMPOSITE_TISSUE` (`scalp` → `muscle` proxy), **`1`** is `VERIFIED_PRIMARY_LITERATURE_FRESH_AND_CLOTTED_BRACKET` (`hemorrhage`; clotted `ε_r=5000.0` `PARAMETRIC_PLACEHOLDER`), and **`2`** remain `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK` (`vasogenic_edema`, `glioblastoma`). `README.md` and `notebooks/colab_runner.ipynb` still describe the Stage 3A baseline pending refresh.
- **Repository License:** No `LICENSE` file exists at repo root (`TBD`).
- **Local Environment:** `./.venv_eit` (`Python 3.11.15`; `pyeit==1.2.4` [BSD], `numpy==2.4.6`, `scipy==1.17.1`, `pandas==3.1.2`, `matplotlib==3.11.2`, `scikit-learn==1.9.1`; `torch`/`yaml` absent locally).
- **Locked Project Scope:** Binary anomaly detection (`Normal` vs `Anomaly` + coarse `8`-sector / `4`-quadrant localization; pathology classification deferred); 16-electrode circular belt (`22.5°` spacing); priority modes (1) cranial/head and (2) extremity/soft tissue; target band `10–100 kHz` fdEIT.
- **Quick Links:** [`AGENTS.md`](../AGENTS.md) | [`README.md`](../README.md) | [`configs/baseline_mvp.json`](../configs/baseline_mvp.json) | [`configs/dielectric_params.json`](../configs/dielectric_params.json) | [`proposed_dielectric_params_verified.json`](stage3b_explore_fdeit/results/proposed_dielectric_params_verified.json)

---

## 2. Past Progress — Verified History

### 2.1 Foundation Stages (`Stage 1A` through `Phase 3A` — All `DONE`)

| Stage | Report | Key Verified Outcomes |
|---|---|---|
| `1A` | [`stage1a_report.md`](stage1a/stage1a_report.md) | `Kaggle CLI 2.2.6` verified; `12` list + `2` search queries → `19` unique slugs (`0` Tier A, `4` Tier B). |
| `1A-Broad` | [`stage1a_broad_report.md`](stage1a_broad/stage1a_broad_report.md) | `36` list + `10` search queries; caught `datasets list` `CAPPED_AT_20` pagination trap (`search -t dataset` bypasses it). Total `218` unique Kaggle slugs (`19 + 199`): `0` Tier A, `10` Tier B. |
| `1B` | [`stage1b_report.md`](stage1b/stage1b_report.md) | File-level inspection of `688.98 MB` SI (`657.06 MiB`, gitignored raw downloads). `paulopinheiro` (`unknown` license, `11,264` rows, `150–201×` contrast [`B1–B7` `150–200×`, `B8` `151–201×`], `B8` full-mesh noise, `270` identical Normal rows; `ERTForward.py` static audit only). `tarktunataalt` (`105` deduped of `106` rows, derived features, dup row `60`). `yutingpei` (`120` complex spectra, `0.001–8192 Hz`, `1–3%` noise). `liuxx012` (`100 kHz` arm CV `2.90%`, leg CV `0.91%`, `fs ≈ 20 Hz`). `eehernandez 1022.1` (`723` blocks × `16` el × `2,048` AC ints; Block 0 corrupted up to `30,053`, `0.311%` clipping at `4095`, trailing footer `'Unknown Circles:,0'`, NO empty-tank ref, `128 Hz` metadata conditional / carrier freq `UNVERIFIED`). |
| `1C-A` | [`stage1c_ext_report.md`](stage1c_ext/stage1c_ext_report.md) | Metadata-only external audit via public REST APIs (`zenodo` size `<= 25`, `hf` `limit=100`, `23` queries, `0` truncation): `168` unique records (`56` Zenodo, `112` HF). `0` strict Tier A in metadata, `3` Tier B\* prospects (`14833292`, `24120439`, `18440110`), `30` Tier B (`29` Zenodo incl. `3888381`, `1` HF). |
| `1C-B` | [`stage1c_b_report.md`](stage1c_ext/stage1c_b_report.md) | Downloaded & MD5-verified `13/13` small open-licensed Zenodo files (`61.07 MB` SI, gitignored). All `5` ZIPs passed safety checks; `v0.pkl`/`noise.pkl` passed `pickletools.genops` (`11` safe globals, `has_ext=False`). Promoted `24120439` KIT4 (freq `UNKNOWN`) & `14833292` Nolte tank to Tier A tank proxies; logged `10986692` (KTC2023), `1203914` (FIPS), `16838` (1981 arm, unparsed locally), `25520786` (`50/100/500/1000 kHz` arterial EBI, comma decimals). |
| `2A` | [`stage2a_report.md`](stage2a/stage2a_report.md) | Isolated `./.venv_eit` setup (`pyeit==1.2.4` BSD, `CompatibleMeshCircle` NumPy 2.x fix without editing `site-packages`). Verified complex `perm` requires `complex128` mesh init; PEM-only (no `z_l`); `n_layer=8` train/val vs `n_layer=10` test_mesh/test_multi; `n_el_inc >= 1` guard (`118` misses resampled). Generated `9` `.npz` (`4.89 MB` SI; **`5.85 MB` SI / `5.58 MiB`** incl. `manifest.csv` + `generation_metadata.json`, gitignored). Cranial 2-layer edema med `0.099%` behind skull, tumor med `0.451%`; inter-subject global ref shift med `27.48%` (`train`) / `24.45%` (`test_mesh`). |
| `2B` | [`stage2b_report.md`](stage2b/stage2b_report.md) | Baseline models, `F2_hankel_svd` vs `F1_dv_norm` ablation (`F1` `0.0031 ms/f` vs `F2` `0.6107 ms/f`; `F2` wins linear mixed-polarity `extremity` `LogReg 0.8977` / `Ridge PE/R 0.1422`), `int8` PTQ (`24,024 B` / `23.5 KiB`, `22,800` MACs/f), physical ablations (`±1.5°` jitter `F0` `FPR=1.00`; global cranial ref `LogReg AUROC=0.5146`), `fd_sensitivity_placeholder` smoke test (`PARAMETRIC_PLACEHOLDER`). Real-data checks: `eehernandez 1022.1` (`strided_blk20_5fold` non-leaky CV: `quad4=0.8456`, `sec8=0.7698` [`±1`: `0.9324`], med err `9.76°`), `tarktunataalt` (`car` vs rest `MLP AUROC=0.9732`), `yutingpei` (Hankel top-5 `s₀..s₄` `rel_err med=0.738%`, `r med=0.999992`). |
| `3A` | [`stage3a_report.md`](stage3a/stage3a_report.md) | Reconciled Stage 2B minor seed diffs (`0.9295 vs 0.9170`, `0.7625 vs 0.7525`, `0.5425 vs 0.5575` — identical weights, `|diff_fp32|=1.11e-16` on binary). Recalibrated `cranial K=64` (`base=30 dB` → eff. `48.06 dB`, `Spec=0.955`): overall AUROC `0.8478`, **tumor-only `0.9436` (`77.0%` recall)**, **edema-only `0.7520` (`30.0%` recall)**. Created `configs/`, `src/`, `requirements-colab.txt`, `.gitignore`, `notebooks/colab_runner.ipynb`; `verify_phase3a.py` passed (`max |diff| = 3.75e-06`). |

**Locked Canonical Stage 2B/3A TinyML `int8` Baseline** (`test_mesh` `n_layer=10`, `F1_dv_norm` `208d`, [`configs/baseline_mvp.json`](../configs/baseline_mvp.json), [`tinyml_int8_audit.csv`](stage2b/results/tinyml_int8_audit.csv)):
- `extremity` Binary `MLP(32,16)`: `fp32=0.91696`, `int8=0.91696` (unrounded `Δ = -0.000006`), `30 dB=0.76531`, `7,576 B`, `7,184` MACs.
- `extremity` Sector8 `MLP(64,32)`: `fp32=0.75250`, `int8=0.75000`, `30 dB=0.47500`, `16,448 B`, `15,616` MACs.
- `cranial` Binary `MLP(32,16)`: `fp32=0.76939`, `int8=0.76919`, `30 dB=0.61692`, `7,576 B`, `7,184` MACs.
- `cranial` Sector8 `MLP(64,32)`: `fp32=0.55750`, `int8=0.56000`, `30 dB=0.32250`, `16,448 B`, `15,616` MACs.
- Combined per mode: **`24,024 B` (`23.5 KiB`)**, **`22,800` MACs/frame** (MCU `< 1.5 ms/frame` analytical only; desktop CPU `0.020–0.022 ms`).

### 2.2 Checkpointed Explorations (`Commit 0a5e530`, Read-Only — Not Yet in `src/`/`configs/`)

1. **Stage 1C-C — KIT4/KIT5 & Nolte Real Tank Audit** ([`stage1c_c_report.md`](stage1c_ext/stage1c_c/stage1c_c_report.md), `2026-12-26`, Colab CPU)
   - `12/12` downloads MD5-verified (`1,263.98 MB` SI, not committed). All `4` `.pkl` files passed streaming `pickletools.genops` + `RestrictedUnpickler`.
   - **KIT4 (`24120439`, 16-el, freq `UNKNOWN`):** `208`-ch adj shift `27.99%` (`full 1,264`: `25.18%`).
   - **KIT5 (`24120439`, 32-el 3D head, `1.175×` contrast, freq `UNKNOWN`):** repeatability `0.038%–0.109%`; frontal `non-uniform` cuts skull attenuation (`6.94×` Small / `4.51×` Large vs `skip-1` `11.15×` / `7.00×`).
   - **Nolte (`14833292`, 16-el, `1/500 kHz`):** `pla_target.pkl` is real `float64` (`64×64`, `13,718` rows, dup `7482`); `potato_target.pkl` is `complex128` (`64×64`, `13,717` rows) with `+155.7°` phase, `0.55–2.84×` gain (`p10–p90`), `+3.0%` run 5→6 jump; `voltage_diff` unreliable (`rel_err ≈ 1.0`). Zero-shot `int8` MLP hits **`0.8910`** AUROC (`PLA` vs `mean(|noise|)`) and `S8=0.498` (`±1`: `0.604`) after `(flip_b=True, flip_i=True, shift=0, +180°)` fix (vs `0.026` unshifted). In-domain 5-fold GroupKFold: `potato fdEIT raw` cuts `PE/R` `2.4×` (`0.083 → 0.034`, `S8=0.922`; `4×4` blk `4.48°`, `S8=0.807`). No `500 kHz` empty-tank noise → `fdEIT` binary AUROC omitted.
2. **Stage 3B-Explore-Physics** ([`explore_physics_report.md`](stage3b_explore_physics/explore_physics_report.md), Local CPU, `180.5 s`, `SEED=42`)
   - Verified `dist_exc=8` returns antiparallel duplicates → `opp_unique` (`M=96`).
   - `skip3_d4 (192 ch)` beats `adj_d1 (208 ch)` on 2-layer cranial (`0.912%` vs `0.470%`, `8.95°` vs `17.73°`, `S8=0.695` vs `0.490`) and cuts belt distortion `19.4–23.2%` (`cranial 2L`; `20.1–33.8%` ext jitter/stretch, `6.0–6.6%` ext ellipse).
   - Thin CSF (`Δr=0.04`, `n14`) cuts signal `2.5–2.9×`; thick CSF (`Δr=0.08`) pushes `adj` attenuation to `22.4×`.
   - Jitter aug (`±1.5°`, ext `adj-208`, `40 dB`) cuts `MLP` FPR `0.70 → 0.07` but collapses recall `0.71 → 0.17`. `α`-rescaling restores `+3.0%` jump; `global_l2` beats `channelwise_abs` under white noise; `α_c` aligns parametric `+155.7°` phase (`3.43e-13%` normal vs `0.263%` tumor). *Caveat: PEM-only, no scalp, complex test is `PARAMETRIC_PLACEHOLDER`.*
3. **Stage 3B-Explore-ML** ([`explore_ml_report.md`](stage3b_explore_ml/explore_ml_report.md), Local CPU, `389.6 s`, `SEED=42`)
   - Discovered `rel-order = (m - ex_a) % 16` makes belt rotations exact `np.roll` (`err=0`).
   - `GN_Tikhonov_abs` eliminates black-box radial shrinkage (`r_bias=0.93–0.99`, med `PE/R=0.161` cranial `hybrid_full`, `0.066` ext `hybrid_full` @ `40 dB`).
   - Honest `F2_hankel_svd` verdict: wins on linear mixed-polarity `adj_d1` (`LogReg 0.867`, `Ridge PE/R 0.187`), loses to `F1_signed`/`F_abs` on `skip3_d4`.
   - Pure-NumPy `CircCNN_tiny` (grad-check `2.626e-06`) uses **`2,928 B` (`2.86 KiB`)** combined (`bin+s8`, `30,348` MACs, `skip3_d4`), matching `MLP_SymAug32x` on cranial `40 dB` Binary (`0.889` vs `0.890`), beating it @ `30 dB` (`0.759` vs `0.727`), `max |ΔAUROC| = 0.0004` (`40 dB`) / `0.0005` (`30 dB`). *Caveat: 2D PEM 2-layer; `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`.*
4. **Stage 3B-Explore-CEM-Anatomical** ([`explore_cem_report.md`](stage3b_explore_cem/explore_cem_report.md), Local CPU, `~99 s`, `SEED=42`)
   - Verified saddle-point 2D CEM (`symmetry=0`, `reciprocity=6.935e-15`, `adj J` vs 4th-order FD `7.106e-08`, PEM limit monotone).
   - Static uniform `z_l` (`1e-4` to `1.0 Ω·m²`) cancels strongly. Dynamic `1-el 5×` masking cuts error `2.2–3.3×` but leaves `0.08–0.14%` passive-shunt residual. `2×` sweat drifts `32.7–46.3%` (`5×` shunts away `52–65%` tumor shift).
   - 4-layer elliptical head (`a/b=1.18`, `10 mm` tumor): `skip5_d6` yields **`5.5×`** larger raw `‖ΔU‖` than `adj_d1` (`0.0601` vs `0.0108`, rel `0.255%` vs `0.223%`); `40 dB` localization fails (`PE/R=0.36–0.44`), unclipped `λ=200` `hybrid_full` @ `60 dB` reaches `PE/R=0.121` (`tumor 0.071`, `S8=0.873`). *Caveat: 2D unit-depth `h_z=1 m`, single-range conductivities.*
5. **Stage 3B-Explore-TinyGN** ([`explore_tinygn_report.md`](stage3b_explore_tinygn/explore_tinygn_report.md), `2026-12-26`, Local CPU, `66.48 s`, `SEED=42`)
   - Unclipped `λ` sweep (`p=0.0`, fixed **`th=0.50`**, `60 dB`) finds interior optima at **`λ_rel=50`** (`skip5_d6`: `PE/R=0.152`, `S8=0.690`) and **`200–500`** (`hybrid_full`: `0.1284/0.1279`, `S8=0.757/0.747`). Val-tuned NOSER (`th=0.30`, `60 dB`): `skip5_d6` (`λ=10`, `p=0 → 0.50`) trims deep/mid `PE/R` (`0.155 → 0.123`, `0.146 → 0.119`) but worsens shallow (`0.146 → 0.168`) and `r_bias` (`0.449 → 0.409`); `hybrid_full` (`λ=50`, `p=0.0`, `th=0.30`) wins outright (`PE/R=0.113`, `r_bias=0.612`, `tumor 0.056`).
   - Combined `TinyGN + CircCNN_tiny` fits comfortably under `24 KiB`: **`5,788 B` (`5.65 KiB`, `17,580` MACs)** for `skip5_d6` (`grid96_svd_k12_int8`, `p=0.50`: `PE/R=0.141`, `S8=0.710`, `tumor PE/R=0.072`) and **`5,968 B` (`5.83 KiB`, `25,196` MACs)** for `hybrid_full` (`grid48_svd_k8_int8`, `p=0.00`: `PE/R=0.112`, `S8=0.743`, `tumor PE/R=0.054`). Binary `CircCNN_tiny_int8_sim` AUROC @ `60 dB`: `0.982` (`skip5_d6`) / `0.986` (`hybrid_full`).
   - Thin physiological scalp (`6.5–7.6 mm` vs `12.2–14.3 mm`) lifts `10 mm` tumor `skip5_d6` to `0.338%` (`+0.58 dB` @ `50 dB`, `hybrid_full` `60 dB` `S8=0.765 → 0.840`), but `10 mm` edema remains `−4.43 dB` below `60 dB`.
   - Joint jitter + `1-el 5×` `z_k` combine in quadrature (`ratio_vs_quad = 0.998–0.999`), dominated by jitter (`±0.25°`: `1.05%` `skip5_d6`, `1.47%` `adj_d1`). *Caveat: `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`, 2D slice only.*
6. **Stage 3B-Explore-3D** ([`stage3b_3d_report.md`](stage3b_explore_3d/stage3b_3d_report.md), `2026-12-26`, Colab CPU, `SEED=42`)
   - WWU DUNEuro `3888381` (`realistic_tet_mesh_6c.msh`, `odc-by`, `885,214` nodes, `5.33M` tets, `z=56 mm`, `a/b=1.233`, real medians: scalp `6.38`, skull `7.00`, CSF `1.50` [`p90=6.25`] mm).
   - 2D MRI-slice CEM asymmetry (`3.3×` front vs center) + Setting B risk (`spong=0.025, GM=0.250` cuts `10 mm` 2D shifts `1.19–5.40×` on `skip5_d6`).
   - 3D `4.0 mm` FVM (`60,222` active vox, `h_z=16 mm`, `reciprocity=5.82e-10`, `gauge=9.88e-08`): `skip5_d6`/`opp_unique` lead `adj_d1` by `2.17–2.44×` (`T10_ctr`) / `2.34–2.64×` (`T20_ctr`). Axial spread attenuates `20 mm` tumor **`14.1–19.9×`** (`0.0312–0.0605%` → **`64.4–70.1 dB`** @ `0 dB`, **`74.4–80.1 dB`** @ `+10 dB`); `10 mm` tumor (`5–9` vox) **`20.6–88.9×`** (`79.2–87.9 dB` @ `0 dB`, `T10_ctr` vol-norm `0.0066%`, `83.6 dB`). *Caveat: single 49 y male MRI, `4.0 mm` FVM, `+Y/-Y` chirality unverified, **`tdEIT` only**.*
7. **Stage 3B-Explore-fdEIT-Lit** ([`explore_fdeit_report.md`](stage3b_explore_fdeit/explore_fdeit_report.md), `2026-12-26`, Local CPU, `39.96 s`, `SEED=42`)
   - Primary-literature proposal ([`proposed_dielectric_params_verified.json`](stage3b_explore_fdeit/results/proposed_dielectric_params_verified.json)): `9` Gabriel (1996c)/IFAC App. C tissues verified (`11` raw Cole–Cole entries; `scalp` uses `muscle` proxy), `hemorrhage` verified fresh (`0.700 S/m`) vs clotted (`0.07942 S/m`, Yang 2016/2017; parametric `ε_r`), `vasogenic_edema`/`glioblastoma` kept `PARAMETRIC_PATHOLOGY_BRACKET` (`NEEDS_MANUAL_CITATION_CHECK`). Yang 2017 *PLoS ONE* `z_l(ω)` anchor (`420−430j → 96−26j Ω`).
   - Verified `complex128` 2D CEM (`real_err <= 2.80e-15`, `imag_leak=0`, `reciprocity <= 3.63e-14`).
   - Pathology separation (`thin`, `skip5_d6`, `ddv_fd_c_pct`, dB from unrounded CSV floats): `0.02–0.09%` (`60.9–74.0 dB` @ `0 dB`) spans dispersive `10–20 mm` cases (`0.0208%–0.0944%`, plus `20 mm` `hemorrhage_fresh` `0.0182%` ≈ `74.8 dB`; clotted blood flips phase **`+110.44°`** [`20 mm`] / **`+112.06°`** [`10 mm`]), excluding weaker `10 mm` (`edema*` `0.0110%` ≈ `79.2 dB`, `flat_sig*` `0.0074%` ≈ `82.6 dB`, `nondisp*` `0.0078%` ≈ `82.1 dB`, `hemorrhage_fresh` `0.0038%` ≈ `88.3 dB`) and `20 mm` `flat_sig*` (`0.0072%` ≈ `82.8 dB`) / `nondisp*` (`0.0084%` ≈ `81.5 dB`).
   - **Simultaneous `10/100 kHz` `c_i`-calibrated `fdEIT` (`skip5_d6`)** suppresses `±0.25°` jitter **`84.9×`** (`flat_z`: `1.038% → 0.0122%`) / **`41.8×`** (`yang_z`: `0.0248%`); async `±0.50°` worsens to **`2.924%`** (`hybrid_full`: `2.980%`). `1-el 5×` dry contact at `100 kHz` only (`0.238%`) hurts `4.3×` more than at `10 kHz` only (`0.055%`). Per-channel `c_i` clears Nolte-modeled AFE mismatch (`159.80% → 1.19e-14%`). *Caveat: **2D slice (`h_z=1 m`) only; `fdEIT` 3D `NOT_YET_TESTED`.***

### 2.3 Promoted Modular Core (`Step 3B-1`, `feat/step3b-1` — `UNCOMMITTED_PENDING_REVIEW`)

- **Report & Verification:** [`stage3b_1_report.md`](stage3b_1/stage3b_1_report.md) | [`verify_step3b1.json`](stage3b_1/results/verify_step3b1.json) (`ALL_PASS`, `8.137 s`, `0` frozen/protected edits, `0` hygiene hits).
- **Dielectric Promotion ([`configs/dielectric_params.json`](../configs/dielectric_params.json), schema `1.1`):** Preserved `verified_pdf_single_range_10_100kHz` and `assumptions_currently_used_in_stage2a` verbatim vs `HEAD`. Populated `12` core dual-freq (`10/100 kHz`) slots (`8` `VERIFIED_PRIMARY_LITERATURE`, `1` `scalp` `muscle` proxy, `1` `hemorrhage` fresh/clotted bracket with clotted `ε_r=5000.0` `PARAMETRIC_PLACEHOLDER`, `2` `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK` for `vasogenic_edema` & `glioblastoma`), plus `contact_impedance_anchor_yang2017` and `11` raw Cole–Cole sensitivity entries.
- **Modular `src/` Helpers:** Added [`src/protocols.py`](../src/protocols.py) (`8` protocols incl. `adj_d1=208`, `skip5_d6=192`, `opp_unique_d8=96`, `hybrid_budget=200`, `hybrid_full=400`, `rel-order`, `flip+180°`, exact axis-flip maps), [`src/cem_2d.py`](../src/cem_2d.py) (real `float64` & non-Hermitian symmetric `complex128` 2D CEM, `h_z=1.0 m` slice, `tag_offset`/`shift_tags_for_air`, 4th-order FD check), [`src/tinygn.py`](../src/tinygn.py) (unclipped Tikhonov/NOSER `TinyGN`, polar grid + SVD, simulated `int8`, `TinyCircular1DCNN`), and non-destructive extensions in [`src/features.py`](../src/features.py) (`extract_f_abs`, `normalize_global_l2`, `rescale_alpha_real`, `align_alpha_complex`, `calibrate_ci_complex`).
- **Key Verified Checks:** Stage 3A `--smoke` parity `max |diff| = 3.75e-06` (`<= 1e-5`); `opp_unique_d8` `0` antiparallel dups; `rel-order` `45°` `np.roll` `4.66e-15`; CEM real `rec=4.47e-15`, `J_fd4=6.89e-08`; CEM complex `real_par=1.14e-15`, `imag_leak=0.0`, `rec=6.67e-15`, `J_fd4=2.40e-08`; `c_i` Nolte-profile normal residual `9.73e-15%` (`skip5_d6`, raw `163.46%`); `TinyCircular1DCNN` grad check `2.63e-06`; `ESTIMATED_INT8_BYTES` combined `5,788 B` (`skip5_d6`, `17,580` MACs) / `5,968 B` (`hybrid_full`, `25,196` MACs). *Caveat: 2D unit-depth slice (`h_z=1 m`), `ESTIMATED_INT8_BYTES` / `SIMULATED_INT8_EVAL` / `DESKTOP_CPU_TIMING_ONLY`; `3D fdEIT` `NOT_YET_TESTED`.*

---

## 3. Verified Open Caveats & Evidence Gaps

| Area | Verified Status | Open Gap / Required Label |
|---|---|---|
| `configs/dielectric_params.json` | Schema `1.1` on `feat/step3b-1` (`UNCOMMITTED_PENDING_REVIEW`): single-range intact + `8` verified + `1` `scalp` proxy + `1` `hemorrhage` bracket promoted | `vasogenic_edema` & `glioblastoma` remain `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK`; clotted `ε_r=5000.0` `PARAMETRIC_PLACEHOLDER` |
| Pathology dispersion (`GBM*`, `edema*`) | Single-range anchors + sensitivity brackets | Dual-freq `σ`/`ε_r` `NEEDS_MANUAL_CITATION_CHECK` (primary human tables) |
| Clotted blood `ε_r` | `σ=0.07942 S/m` @ `50 kHz` (Yang 2016/2017) | `ε_r=5000` is `PARAMETRIC_PLACEHOLDER` |
| 3D `fdEIT` attenuation | `tdEIT` 3D FVM tested (`64.4–70.1 dB` `20 mm`) | Non-Hermitian complex 3D `fdEIT` solver **`NOT_YET_TESTED`** |
| AFE hardware & SNR (`#4B`) | Analytical/simulation targets only | Candidate AFE/MUX datasheets, SNR budgets, safety limits **`UNVERIFIED`** (audit not run) |
| MCU footprint & latency | `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY` | Physical MCU Flash/SRAM/latency **`NOT_YET_TESTED`** |
| KIT4/KIT5 (`24120439`) | HDF5 matrices & attenuation verified | Excitation frequency **`UNKNOWN`** |
| WWU DUNEuro (`3888381`) | 6-comp mesh & `z=56 mm` geometry verified | Single 49 y male, `4.0 mm` FVM, `+Y/-Y` L/R chirality **`UNVERIFIED`** |
| `colab_runner.ipynb` header | Runs `--smoke` cleanly (`4` code cells) | Header mentions `T4 GPU` while `README.md` notes `CPU Python 3` suffices for `--smoke` |
| Repo `LICENSE` | Dataset licenses audited | No root `LICENSE` file yet (`TBD`) |

---

## 4. Future Plans & Improvements (Ordered Roadmap)

1. **`Step 3B-1` (`feat/step3b-1`, `DONE` — `UNCOMMITTED_PENDING_REVIEW`):**
   - Promoted the `9` verified Gabriel (1996c)/IFAC App. C tissues (`8` strict + `scalp` `muscle` proxy) + dual-state `hemorrhage` bracket from `proposed_dielectric_params_verified.json` into `configs/dielectric_params.json` (kept `glioblastoma`/`vasogenic_edema` tagged `NEEDS_MANUAL_CITATION_CHECK`, clotted `ε_r=5000.0` `PARAMETRIC_PLACEHOLDER`).
   - Added `src/protocols.py`, `src/cem_2d.py`, `src/tinygn.py`, and calibration extensions in `src/features.py`; verified via `eit_audit/stage3b_1/scripts/verify_step3b1.py` (`ALL_PASS`, `8.137 s`, `--smoke` `max |diff| = 3.75e-06`). Awaiting user review & commit on `feat/step3b-1`.
2. **Hardware AFE Reference Audit (`#4B`):** Audit candidate AFE/MUX datasheets, SNR budgets (`lock-in` / matched filtering + `K`-frame averaging), simultaneous `10/100 kHz` excitation feasibility, `z_l` pre-scan gating, and patient-safety current limits before locking prototype BOM.
3. **Optional 3D `fdEIT` & Robustness Upgrade:** Run non-Hermitian complex 3D solver on `3888381` (plus finer voxelization / multi-subject head variance, larger lesion brackets, and optional multi-ring/hemispherical electrode check).
4. **Primary Literature Check (`GBM*` & `vasogenic_edema*`):** Manually verify peer-reviewed human multi-frequency (`10/100 kHz`) conductivity & permittivity data.
5. **Phase 3C (Colab T4):** Train PyTorch `CircCNN` / `ResNet1D` / `ComplexCNN` on `c_i`-calibrated simultaneous `fdEIT` inputs, run QAT, and export compressed `TinyGN` SVD + `int8` weights.
6. **Phase 4 (Lab & Hardware):** Bench AFE tests, dispersive phantom acquisition with empty-tank reference, sim-to-real fine-tuning, C-header deployment, and real MCU Flash/SRAM/latency measurement.
7. **Repo & Docs Hygiene:** Choose root `LICENSE`, align `notebooks/colab_runner.ipynb` header (`CPU Python 3` vs `T4 GPU`), refresh `README.md` post-`Step 3B-1`, and keep `eit_audit/progress.md` current at every milestone.

---

## 5. Open Team Decisions

- **Phase 3C default protocol:** `skip5_d6` (`192 ch`, `5.65 KiB`, faster scan) vs `hybrid_full` (`400 ch`, `5.83 KiB`, stronger `60 dB` localization).
- **Prototype excitation mode:** Simultaneous `10/100 kHz` `fdEIT` (beats jitter wall `42–85×`, needs `60.5–73.6 dB` @ `0 dB` / `70.5–83.6 dB` @ `+10 dB` 2D SNR for dispersive `10–20 mm` mid-brain cases; higher for weaker/non-dispersive cases) vs semi-rigid-belt `tdEIT` for initial demo.
- **Target MCU:** `ESP32-S3` vs `STM32 Cortex-M4`.
- **Root repository `LICENSE`:** Currently omitted (`TBD`).
- **3D `fdEIT` gate:** Whether to run complex 3D `fdEIT` on `3888381` before stating 3D `fdEIT` SNR margins.

---

## 6. Changelog

| Date | Scope / Files Changed | Verified Result / Artifact | Commit / Status |
|---|---|---|---|
| 2026-12-25 | Foundation pipeline & audits (`Stage 1A`–`3A`) | `src/`, `configs/`, `notebooks/`, `requirements-colab.txt`, `eit_audit/stage1a..3a/` | `699ed98` |
| 2026-12-25 | `.gitignore` & `README.md` tightening | Baseline deltas, limitations, TBD license note | `bab6c08` |
| 2026-12-26 | Colab runtime docs | `README.md` Colab instructions update | `883e1d0` |
| 2026-12-26 | Stage 1C Zenodo/HF metadata triage | `.gitignore`, `eit_audit/stage1c_ext/`, `manifest_zenodo_selected.json` | `2c39452` |
| 2026-12-26 | 7 read-only explorations checkpoint | `stage1c_ext/stage1c_c/` + 6 `stage3b_explore_*/` + `.gitignore` | `0a5e530` |
| 2026-12-26 | `README.md` exploration summary | Summary table, caveats, open items | `0561331` |
| 2026-12-26 | `README.md` precision & rounding pass | Verified `dB`, `SI/MiB`, links, Colab cell notes | `5ab385d` |
| 2026-12-26 | `AGENTS.md` (new) & `eit_audit/progress.md` (updated) | Operational rules, verified landmines, full Stage 1A–3B handoff log | `dc3370e` |
| 2026-12-26 | Precision micro-fix on `AGENTS.md` & `eit_audit/progress.md` | Verified `fdEIT` 2D SNR margins (`60.5–73.6 dB` @ `0 dB` / `70.5–83.6 dB` @ `+10 dB`) and `paulopinheiro` `150–201×` contrast (`B1–B7` `150–200×`, `B8` `151–201×`); confirmed `5.5×` raw `‖ΔU‖` ratio (`5.541656×`) OK | `db1b743` |
| 2026-12-26 | `Step 3B-1` on `feat/step3b-1`: `configs/dielectric_params.json`, `src/{__init__,protocols,cem_2d,features,tinygn}.py`, `eit_audit/stage3b_1/` | Schema `1.1` promoted (`8+1+1` cited/proxy/bracket, `2` `NEEDS_MANUAL_CITATION_CHECK`, clotted `ε_r` `PARAMETRIC_PLACEHOLDER`); `verify_step3b1.py` `ALL_PASS` (`8.137 s`, Stage 3A `--smoke` `max |diff| = 3.75e-06`, `0` hygiene hits / `0` frozen edits) | `UNCOMMITTED_PENDING_REVIEW` |
