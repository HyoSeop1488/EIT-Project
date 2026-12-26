# Stage 2A Report — Isolated `pyEIT` Setup, Solver Capability Audit & Verified Synthetic Dataset Generation

- **Date / Environment:** `2026-12-25 19:54 +07:00` | `LOCAL_MACHINE` | Working dir: `/home/hyo_seop1488/Documents/Programming/AI-ML_Engineer/EIT-Project`
- **Compliance:** Installed strictly inside isolated `./.venv_eit` (`Python 3.11.15`; global Python untouched). Zero edits to `stage1a/`, `stage1a_broad/`, `stage1b/`, `site-packages`, or `.ipynb` files. Zero secrets read. `paulopinheiro`'s `ERTForward.py` was **NOT** executed and its CSVs are **NOT** used for training or redistribution. Zero model training performed (deferred to Stage 2B).

---

## 1. Environment, Venv, Python & `pyEIT` Capability Summary

Logs: `./eit_audit/stage2a/logs/step0_install.txt`, `./eit_audit/stage2a/logs/pyeit_capabilities.txt`

- **Python & Venv:** Selected `/home/hyo_seop1488/.local/bin/python3.11` (`Python 3.11.15`) over system `Python 3.15.3` for wheel compatibility. Created `./.venv_eit` (`pip 24.0`).
- **Installed packages (inside `./.venv_eit` only):** `pyeit==1.2.4`, `numpy==2.4.6`, `scipy==1.17.1`, `pandas==3.1.2`, `matplotlib==3.11.2`, `scikit-learn==1.9.1`, `shapely==2.2.0`, `trimesh==5.2.6` *(installed via network outside sandbox after sandboxed pip returned no index)*.
- **License & Metadata:** `pyeit` `1.2.4` (`pyeit.__version__` attribute absent; metadata version `1.2.4`), **BSD** (`pyeit-1.2.4.dist-info/licenses/LICENSE.txt`: *(new) BSD license, Copyright (c) 2015-2017, Benyuan Liu*).
- **Verified API (`pyeit 1.2.4`):** Uses `PyEITMesh` + `pyeit.eit.protocol.create(n_el=16, dist_exc=1, step_meas=1, parser_meas="std")` + `EITForward(mesh, protocol).solve_eit(perm=...)` (`16` exc × `13` meas = **`208` measurements/frame**). Electrode ordering places `e0` at `0°` (`x+`), advancing **clockwise** (`-22.5°` per step).
- **Electrode Model Verdict:** **PEM (Point Electrode Model)** — verified directly in `pyeit/eit/fem.py` L85–L86 (`"Currently, only simple electrode model is supported, CEM (complete electrode model) is under development."`), Neumann BC `b[self.mesh.el_pos[ex_line]] = [1, -1]`. No contact impedance model.
- **NumPy 2.x Compatibility Finding:** Calling `pyeit.mesh.layer_circle()` directly fails under `numpy 2.4.6` due to removed alias `np.int` in `pyeit/mesh/mesh_circle.py:62` (8 deprecated alias lines found across `pyeit`, only 1 in `mesh/`). Worked around cleanly via a `CompatibleMeshCircle` subclass overriding `_get_electrodes` with `dtype=int` — **zero edits to `site-packages`**.
- **Reference Protocol Sanity Check (vs Stage 1B `paulopinheiro`, read-only):**
  - `n_layer=4` (`81` nodes, `128` elems): `v0` `[0.012361, 0.105389]`, **`pearson_r = 1.00000000`**, **`max|diff| = 4.718e-16`**.
  - `n_layer=8` (`289` nodes, `512` elems): `v0` `[0.012357, 0.097732]`, **`pearson_r = 1.00000000`**.
  - Linearity check `max|V(2*perm) - 0.5*V(perm)| = 0.000e+00`.
- **Complex-Conductivity Verdict:** **`COMPLEX_SUPPORTED` (with initialization trap caught!)**
  - *Trap:* Passing complex `perm` into a **real-initialized** `PyEITMesh` silently casts away `.imag` (`v_a.dtype = float64`, 16 `ComplexWarning`s).
  - *Verified pass:* Initializing `PyEITMesh(..., perm=complex128_array)` yields `dtype=complex128`, homogeneous scaling error **`1.257e-16`**, exact phase `-5.7106°` for `1+0.1j`, and `max|phase_inc - phase_bg| = 2.5965°` for localized `2+0.5j`.
- **Electrode-Position Jitter Verdict:** **`FIXED_INDICES_ONLY` on `el_pos`** (float `el_pos` raises `IndexError` at solve; discrete minimum step = `11.25°` / `50%` on `n_layer=4`, `7.50°` / `33.3%` on `n_layer=6`, `5.625°` / `25.0%` on `n_layer=8`, `4.50°` / `20.0%` on `n_layer=10`). **Workaround verified:** rotating `mesh.node[el_pos]` directly on a copy supports continuous angular perturbation (`±1.5°` = `±6.7%` spacing → finite, induces **`13.607%`** `||dV||/||V||` baseline shift!).
- **Mesh Ring-Resolution & Runtime Benchmark (`n_layer` ∈ `{4, 6, 8, 10, 12}`):**
  - `n_layer=4`: `81` nodes / `128` elems | `skull [0.75,0.85)`: `24` (`3`/sec) | `7.64 ms/frame`
  - `n_layer=6`: `169` nodes / `288` elems | `skull [0.75,0.85)`: `40` (`5`/sec) | `11.88 ms/frame`
  - `n_layer=8`: `289` nodes / `512` elems | `skull [0.75,0.85)`: `104` (`13`/sec) | **`21.61 ms/frame`**
  - `n_layer=10`: `441` nodes / `800` elems | `skull [0.75,0.85)`: `128` (`16`/sec) | **`35.58 ms/frame`**
  - `n_layer=12`: `625` nodes / `1152` elems | `skull [0.75,0.85)`: `152` (`19`/sec) | `60.74 ms/frame`
  - **Chosen pair:** **`train n_layer = 8`** (`512` elems; `224` skull elems for `r >= 0.75`, `28`/sector) and **mesh-independent `test n_layer = 10`** (`800` elems; `352` skull elems for `r >= 0.75`, `44`/sector). Both are visually confirmed continuous with zero skull-ring pinholes in `plots/mesh_and_skull_ring.png`.

---

## 2. Generated Dataset Manifest (`./eit_audit/stage2a/data/`)

Generator: `./eit_audit/stage2a/scripts/generate_eit_dataset.py` (deterministic `SEED=42`, runtime **`204.91 s`**).  
Logs: `./eit_audit/stage2a/logs/generation_log.txt`, `./eit_audit/stage2a/logs/data_audit.txt`, `./eit_audit/stage2a/data/generation_metadata.json`.  
**Total disk usage (`./eit_audit/stage2a/data/`): `5,854,055` B (`5.58 MiB` / `5.85 MB` SI).**

### Physical Assumptions & Honest Tags
- **Solver domain:** Unit circular disk (`r = 1.0`, `16` PEM electrodes). Geometric scaling notes only: `r_inc/R ∈ [0.04, 0.15]` corresponds to **`4.0–15.0 mm`** diameter on a `R=50 mm` forearm or **`7.2–27.0 mm`** diameter on a `R=90 mm` head.
- **`extremity` mode (`ASSUMED_SOFT_TISSUE_HOMOGENEOUS_PROXY`):** Homogeneous `σ_bg = 0.25 S/m`; single-inclusion anomalies balanced across `low_pos_edema` (`1.10–1.50×`), `high_pos_tumor` (`2.30–4.70×`, mirroring PDF `0.25–0.50 / 0.107`), and `neg_contrast` (`0.50–0.80×`).
- **`cranial` mode (`2-layer skull+brain proxy; scalp & CSF omitted`):** `r_brain = 0.75`. Per-subject randomized `σ_skull ∈ [0.0043, 0.018] S/m` (nominal `0.010`) and `σ_brain ∈ [0.090, 0.120] S/m` (nominal `0.107`) — same background distribution for Normal & Anomaly frames! Anomalies strictly inside brain (`r_center ∈ [0.12, r_brain - r_inc - 0.04]`), balanced 50/50 between `low_pos_edema` (`[max(0.118, 1.05·σ_brain), 0.160] S/m`) and `high_pos_tumor` (`[0.250, 0.500] S/m`).
- **Stored signals (NO noise baked in!):** Each `.npz` stores `V` `(N, 208)`, `V_ref` `(208,)` nominal, **`V_ref_subj` `(N, 208)`** per-subject baseline, **`dV = V - V_ref_subj`** `(N, 208)` (`float32`), `label`, `mesh_nodes`, `mesh_elements`, `el_pos`, `skull_mask`.
- **`fd_sensitivity_placeholder.npz` (`PARAMETRIC_PLACEHOLDER` ONLY):** Abstract 2-frequency complex sensitivity smoke test (`bg_f1 = 1.0+0.05j`, `bg_f2 = 1.05+0.15j`, dispersive inclusion shifts). **NOT clinical dual-frequency tissue dielectric values** — exists strictly to test complex-array pipelines in Stage 2B.

### Verified Split Inventory (`manifest.csv`: `7,200` rows, `955,950` B)

| File | Bytes | `n_layer` | Shape & Dtype | Normal / Anom | Subtypes / Balance | `min_hit` (`n_el_inc`) | Resamples | Integrity (`NaN/Inf`, `dup_dV`, `dV_err`) |
|---|---:|---:|---|---|---|---|---:|---|
| `extremity_train.npz` | `1,051,488` | `8` | `(2000, 208)` `float32` | `1000 / 1000` | `neg=334, ede=333, tum=333`; `sec8=125×8` | `1` | `24` | `0`, `0`, `0.00` |
| `extremity_val.npz` | `318,025` | `8` | `(600, 208)` `float32` | `300 / 300` | `neg=100, ede=100, tum=100`; `sec8=37–38` | `1` | `8` | `0`, `0`, `0.00` |
| `extremity_test_mesh.npz` | `431,710` | `10` | `(800, 208)` `float32` | `400 / 400` | `neg=134, ede=133, tum=133`; `sec8=50×8` | `1` | `2` | `0`, `0`, `0.00` |
| `extremity_test_multi.npz` | `218,372` | `10` | `(200, 208)` `float32` | `0 / 200` | `multi2=200` (OOD 2-inclusion) | `1` & `1` | `18` | `0`, `0`, `0.00` |
| `cranial_train.npz` | `1,375,519` | `8` | `(2000, 208)` `float32` | `1000 / 1000` | `ede=500, tum=500`; `sec8=125×8` | `1` | `23` | `0`, `0`, `0.00` |
| `cranial_val.npz` | `416,837` | `8` | `(600, 208)` `float32` | `300 / 300` | `ede=150, tum=150`; `sec8=37–38` | `1` | `3` | `0`, `0`, `0.00` |
| `cranial_test_mesh.npz` | `557,656` | `10` | `(800, 208)` `float32` | `400 / 400` | `ede=200, tum=200`; `sec8=50×8` | `1` | `1` | `0`, `0`, `0.00` |
| `cranial_test_multi.npz` | `241,238` | `10` | `(200, 208)` `float32` | `0 / 200` | `multi2=200` (OOD 2-inclusion) | `1` & `1` | `39` | `0`, `0`, `0.00` |
| `fd_sensitivity_placeholder.npz` | `283,396` | `10` | `(200, 208)` `complex64` | `100 / 100` | `PARAMETRIC_PLACEHOLDER` (`max\|Im(dV_fd)\|=0.00844`) | `1` | — | `finite=True` |
| `manifest.csv` + `generation_metadata.json` | `959,814` | — | `7,200` rows | — | Full ground truth (`cx, cy, radius, sector8, σ, n_el_inc`) | — | — | `dup_params=0` |

*(Bug guard verified: `118` tiny-circle centroid misses were resampled automatically across all splits — zero mislabeled `dV == 0` anomalies remain!)*

---

## 3. Empirical Physics & Noise-Floor Findings (Pre-Training Check)

### 3.1 Skull-Ring Attenuation vs Project PDF (`8–11×`)
- **Same-background (`0.107 S/m`) skull-only `V_ref` peak ratio:** **`7.29×`** (`n_layer=8`) / **`5.82×`** (`n_layer=10`) vs PDF reference `8–11×`. *(Raw `cran/ext` ratio is `17.04×` / `13.59×` because `extremity` uses `σ_bg = 0.25 S/m`.)*
- **Relative anomaly signal attenuation (`ext / cran` on `mean ||dV||₂ / ||V_ref_subj||₂`):**
  - `train` (`n_layer=8`): Tumor `3.642%` → `0.560%` (**`6.51×` attenuation**); Edema `0.782%` → `0.123%` (**`6.35×` attenuation**).
  - `test_mesh` (`n_layer=10`): Tumor `3.908%` → `0.697%` (**`5.61×` attenuation**); Edema `0.944%` → `0.187%` (**`5.05×` attenuation**).
- **Inter-subject baseline dominance (`cranial` Normal):** `||V - V_ref_nominal||₂ / ||V_ref_nominal||₂` spans **`0.09%–116.81%`** (median **`27.48%`** on `train`, **`24.45%`** on `test_mesh`) purely from skull conductivity variation (`0.0043–0.018 S/m`) — **~50× larger** than a typical tumor signal! Proves quantitatively that **subject-referenced `tdEIT` or `fdEIT` baseline cancellation** is physically required for cranial screening.

### 3.2 Exact PDF Conductivity Point Check (`σ_brain = 0.107`, `σ_skull = 0.010`)
- `n_layer=8` deep `(0.25,0), r=0.10` (`n_el=6`): `edema_0.118 = 0.0251%` | `tumor_0.250 = 0.2186%` | `tumor_0.500 = 0.3719%`
- `n_layer=8` shallow `(0.52,0), r=0.15` (`n_el=10`): `edema_0.118 = 0.1026%` | `tumor_0.250 = 0.8485%` | `tumor_0.500 = 1.4245%`
- `n_layer=10` deep `(0.25,0), r=0.10` (`n_el=8`): `edema_0.118 = 0.0266%` | `tumor_0.250 = 0.2392%` | `tumor_0.500 = 0.4352%`
- `n_layer=10` shallow `(0.52,0), r=0.15` (`n_el=18`): `edema_0.118 = 0.1940%` | `tumor_0.250 = 1.5813%` | `tumor_0.500 = 2.5756%`

### 3.3 Signal-to-Noise Floor Table (`||dV||₂ / ||V_ref_subj||₂` across all splits, `%`)

| Mode / Subtype | `n` | `p10` | `median` | `p90` | `max` | `>0.91%` (`liuxx012` leg) | `>1.00%` (`40 dB`) | `>2.90%` (`liuxx012` arm) | `>3.16%` (`30 dB`) | `>10.0%` (`20 dB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ext** `neg_contrast` | `568` | `0.214%` | `0.886%` | `3.086%` | `7.605%` | `48.6%` | `45.4%` | `12.3%` | `9.2%` | `0.0%` |
| **Ext** `low_pos_edema` | `566` | `0.135%` | `0.509%` | `1.929%` | `4.580%` | `30.6%` | `27.9%` | `3.4%` | `2.3%` | `0.0%` |
| **Ext** `high_pos_tumor` | `566` | `0.715%` | `2.692%` | `8.393%` | `14.246%` | `84.6%` | `82.7%` | `46.1%` | `43.3%` | `5.3%` |
| **Ext** `multi2` (OOD) | `200` | `0.657%` | `2.075%` | `6.186%` | `11.438%` | `82.0%` | `80.0%` | `38.0%` | `34.0%` | `1.0%` |
| **Cran** `low_pos_edema` | `850` | `0.023%` | `0.099%` | `0.327%` | `0.924%` | **`0.1%`** | **`0.0%`** | `0.0%` | `0.0%` | `0.0%` |
| **Cran** `high_pos_tumor` | `850` | `0.135%` | `0.451%` | `1.245%` | `2.905%` | `19.6%` | `16.8%` | `0.1%` | `0.0%` | `0.0%` |
| **Cran** `multi2` (OOD) | `200` | `0.113%` | `0.571%` | `1.759%` | `3.945%` | `29.0%` | `27.5%` | `3.5%` | `2.0%` | `0.0%` |

*(`test_mesh`-only medians: `Ext neg=1.000%, ede=0.686%, tum=3.054%`; `Cran ede=0.127%, tum=0.519%`.)*

---

## 4. Diagnostic Plot Paths (`./eit_audit/stage2a/plots/`)

- `./eit_audit/stage2a/plots/mesh_and_skull_ring.png` — Side-by-side `train` (`n_layer=8`) vs `test_mesh` (`n_layer=10`) circular meshes, `16` electrode positions, and continuous skull ring (`r >= 0.75`).
- `./eit_audit/stage2a/plots/sample_dv_profiles.png` — Representative median-amplitude `208`-measurement `ΔV` waveforms (Normal, `edema`, `tumor`, `neg_contrast`) for both modes.
- `./eit_audit/stage2a/plots/signal_vs_noise_floor.png` — Log-scale distribution of relative `||ΔV||₂ / ||V_ref_subj||₂` vs `liuxx012` (`0.91%`, `2.90%`) and AWGN (`40/30/20 dB`) thresholds.

---

## 5. Go / Caution Notes for Stage 2B

- **GO — Extremity MVP:** Strong physical headroom; tumors (`med 2.69%`, `84.6% > 0.91%`, `46.1% > 2.90%`) and `multi2` OOD cases (`med 2.08%`) are cleanly detectable even against `liuxx012`-scale motion noise, and Stage 2B should sweep **SNR = ∞, 50, 40, 35, 30, 20 dB** plus `liuxx012`-scale `0.9% / 2.9%` noise.
- **CAUTION — Cranial Detection Limits (report honestly!):**
  - Subtle **cranial edema (`0.118–0.160 S/m`) behind skull** sits at median **`0.099%`** (`~9×` below `liuxx012` leg CV, `~29×` below arm CV) — a **genuine physical detection limit** without multi-frame averaging, low-noise front-ends (`≥ 50–60 dB` SNR), or matched-filter coherent gain!
  - **Cranial tumors (`0.250–0.500 S/m`)** sit at median **`0.451%`** (shallow large tumors reach `1.4%–2.9%`) — evaluate **both** single-norm thresholding and **208-dim coherent ML/linear classifiers** (which can recover sub-1% patterns via spatial correlation across `208` channels!).
  - **Cranial baseline caveat:** Always report results on **`dV = V - V_ref_subj`** (ideal baseline-subtracted upper bound) and note explicitly that inter-subject skull variation produces `~27%` median shift against a global nominal reference (justifying future dual-frequency `fdEIT`!).
  - **Electrode-jitter sensitivity:** Stage 2B should run a quick ablation showing how `±1.5°` belt slip (`13.6%` baseline shift!) degrades uncompensated performance vs differential/calibrated inputs.
- **Unmodeled Physics (Document in MTIC Paper):** 2D slice only, PEM (no contact impedance), cranial 2-layer proxy (scalp & CSF omitted), and dual-frequency clinical `(σ(10 kHz), σ(100 kHz), ε_r)` values still require literature citation before replacing `PARAMETRIC_PLACEHOLDER`.
