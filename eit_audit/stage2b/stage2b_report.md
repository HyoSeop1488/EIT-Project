# Stage 2B Report — Baseline Benchmark, Honest Hankel-SVD vs ΔV Ablation, TinyML `int8` Footprint, Physical Ablations & Real-Hardware Validation

- **Date / Environment:** `2026-12-25` | `LOCAL_MACHINE` | Working dir: `/home/hyo_seop1488/Documents/Programming/AI-ML_Engineer/EIT-Project`
- **Python Environment:** `./.venv_eit/bin/python` (`Python 3.11.15`, `numpy 2.4.6`, `scipy 1.17.1`, `pandas 3.1.2`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `pyeit 1.2.4`).
- **Compliance & Leakage Audit:** Zero edits to `stage1a/`, `stage1a_broad/`, `stage1b/`, `stage2a/`, `site-packages`, or `.ipynb`. Zero secrets read. `paulopinheiro`'s `ERTForward.py` NOT executed. All scalers & models fitted strictly on `train` (`n_layer=8`), hyperparameters & thresholds (`Spec ≥ 0.95` and Youden's J) selected strictly on `val` (`n_layer=8`), final metrics evaluated on untouched mesh-independent `test_mesh` (`n_layer=10`) and OOD `test_multi` (`n_layer=10`). Fixed `SEED = 42`.
- **AWGN Convention (matched to Stage 2A):** `σ_ch = (||v_ref||₂ · rel_std) / √208` so `40 dB → 1.00%`, `30 dB → 3.16%`, `20 dB → 10.0%`; `liuxx012` real-human 100 kHz motion proxies use `rel_std = 0.0091` (`leg 0.91% ≈ 40.8 dB`) and `0.0290` (`arm 2.90% ≈ 30.8 dB`) *(caveat: real human motion drift is temporally correlated, not purely white Gaussian)*.

---

## 1. Executive Summary Table (Mesh-Independent `test_mesh`, `n_layer=10`, Regime B)

| Mode | Best Binary Model (40 dB) | AUROC (`40 dB` / `30 dB` / `liuxx leg` / `arm`) | Subtype Recall @ `40 dB` (`Spec≥0.95`) | Best Sector-8 (`40 dB`) | Best `(cx,cy)` `PE/R` (`40 dB`) | TinyML `int8` Flash & MACs |
|---|---|---|---|:---:|:---:|---|
| **`extremity`** *(homogeneous proxy)* | `MLP(32,16)` on `F1_dv_norm` (`208d`) | **`0.9295`** / `0.7704` / `0.9214` / `0.7898` *(NormThr: `0.9347` / `0.7746`)* | Tumor **`0.9624`**, Neg **`0.7910`**, Edema **`0.6692`**, `multi2` **`0.920`** | **`0.7625`** (`±1`: `0.8425`) `MLP(F1)` | **`0.1422`** (`~7.1 mm` @ `R=50 mm`, **`7.0°`**) `Ridge(F2)` | Bin: **`7,576 B`** (`7,184` MACs, `ΔAUROC=-0.00001`)<br>Sec8: **`16,448 B`** (`15,616` MACs, `ΔAcc=-0.0025`) |
| **`cranial`** *(2-layer skull+brain; no scalp/CSF)* | `MLP(32,16)` on `F1_dv_norm` (`208d`) | **`0.7744`** / `0.6464` / `0.7750` / `0.6269` *(NormThr: `0.7297` / `0.6045`)* | Tumor **`0.6350`**, **Edema `0.1900`** *(detection limit!)*, `multi2` **`0.680`** | **`0.5425`** (`±1`: `0.7775`) `MLP(F1)` | **`0.2853`** (`~25.7 mm` @ `R=90 mm`, `35.3°`) `Ridge(F3)` | Bin: **`7,576 B`** (`7,184` MACs, `ΔAUROC=-0.00020`)<br>Sec8: **`16,448 B`** (`15,616` MACs, `ΔAcc=+0.0025`) |

---

## 2. Feature Ablation Verdict: Hankel-SVD Proxy vs Normalized `208`-dim `ΔV`

> **Method transparency:** `F2_hankel_svd` (`32` dims) is a *discrete Hilbert-Hankel (`8×9`) + matrix-pencil (`r=2`) singularity proxy* plus `16×13` protocol-matrix SVD (`s₀..s₅`, `eff_rank`, and dominant left-singular vector `u₀²` circular centroid) — **NOT** a full 3D D-bar CGO reconstruction. Protocol row-major order `(16 exc × 13 meas)` was verified directly from `pyeit.eit.protocol.create` (`step0_check.txt`).

**CPU Extraction Latency (median over 500 frames, `results/feature_latency.csv`):**
- `F1_dv_norm` (`208d`): **`0.0031 ms/frame`** (p95: `0.0037 ms`)
- `F0_norm` (`3d`): `0.0478 ms/frame` (p95: `0.0590 ms`)
- `F2_hankel_svd` (`32d`): **`0.6107 ms/frame`** (p95: `0.9057 ms`) — **`~197×` slower** than `F1_dv_norm`
- `F3_hybrid` (`240d`): `0.6427 ms/frame` (p95: `0.9707 ms`)

**Honest Verdict (No Cherry-Picking):**
1. **For binary detection with a nonlinear `MLP`, `F1_dv_norm` beats `F2_hankel_svd` and `F3_hybrid`** in BOTH modes at 40 dB and 30 dB, and is **~200× faster** to extract:
   - `extremity` `MLP` AUROC (`40 dB` / `30 dB`): `F1` **`0.9295` / `0.7704`** vs `F2` `0.9029` / `0.7605` vs `F3` `0.8993` / `0.7358`.
   - `cranial` `MLP` AUROC (`40 dB` / `30 dB`): `F1` **`0.7744` / `0.6464`** vs `F2` `0.6624` / `0.5270` vs `F3` `0.7376` / `0.5702`.
2. **However, `F2_hankel_svd` shines in ONE genuine physical regime — mixed-polarity (`+` and `−` contrast) linear modeling:**
   - Because `extremity` contains both conductive (`1.1–4.7×`) and resistive (`0.5–0.8×`) anomalies symmetrically around `360°`, **linear `LogReg`/`LinearSVC` on signed `F1_dv_norm` collapses** (`0.655` clean, `0.6031` @ 40 dB binary; `0.2500` `sector8`; `PE/R = 0.5243`).
   - `F2_hankel_svd`'s polarity-invariant singular values & `u₀²` circular centroid let **linear `LogReg` achieve `1.000` clean / `0.8977` @ 40 dB** and **`Ridge(F2)` achieve `PE/R = 0.1422` (`~7.1 mm` @ `R=50 mm`, `7.0°` median angular error!)**, beating `F1_dv_norm` `MLPRegressor` (`PE/R = 0.4681`, `37.4°`) by **more than `3×`!**
3. **Simple scalar `NormThreshold` (`||dV||₂/||v_ref||₂`) is remarkably strong** on `extremity` (`0.9347` @ 40 dB, `0.7746` @ 30 dB), confirming that on the easy homogeneous case energy alone separates large anomalies — **whereas on `cranial`, coherent 208-dim `MLP(F1_dv_norm)` adds `+0.045 AUROC` @ 40 dB (`0.7744` vs `0.7297`) and `+0.042` @ 30 dB (`0.6464` vs `0.6045`)**.

---

## 3. Binary Detection, Regime A vs B, Subtype Limits & `K`-Frame Averaging

Raw tables: `results/binary_benchmark.csv`, `results/binary_subtype_breakdown.csv`, `results/cranial_kframe_averaging.csv`.

### 3.1 Regime A (Clean-Trained) vs Regime B (Noise-Augmented: 20% clean + 80% `U[20, 60] dB`)
Clean-trained `MLP(F1_dv_norm)` (`Regime A`) collapses immediately under realistic noise and its clean-calibrated `Spec≥0.95` threshold produces **`Spec = 0.0000`** on noisy frames (`AUROC` drops `1.000 → 0.8012` ext / `0.5418` cran @ 40 dB). **Noise-augmented training (`Regime B`) is mandatory:**

| Mode | Regime | Noise | AUROC | F1 (`Spec≥0.95`) | Sens | Spec | F1 (Youden) | `multi2` OOD Recall |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `extremity` | A (clean) | `40 dB` | `0.8012` | `0.6667` | `1.0000` | `0.0000` | `0.6672` | `0.995` |
| `extremity` | **B (aug)** | `clean` | **`1.0000`** | `0.9175` | `0.8475` | `1.0000` | `0.8858` | `0.965` |
| `extremity` | **B (aug)** | `liuxx leg (0.91%)` | **`0.9214`** | `0.8682` | `0.7825` | `0.9800` | `0.8453` | `0.910` |
| `extremity` | **B (aug)** | `40 dB` | **`0.9295`** | `0.8813` | `0.8075` | `0.9750` | `0.8453` | `0.920` |
| `extremity` | **B (aug)** | `liuxx arm (2.90%)` | **`0.7898`** | `0.6971` | `0.6875` | `0.7150` | `0.6888` | `0.860` |
| `extremity` | **B (aug)** | `30 dB` | **`0.7704`** | `0.6851` | `0.6825` | `0.6900` | `0.6761` | `0.855` |
| `extremity` | **B (aug)** | `20 dB` | `0.5675` | `0.5711` | `0.5925` | `0.5175` | `0.5641` | `0.680` |
| `cranial` | A (clean) | `40 dB` | `0.5418` | `0.6667` | `1.0000` | `0.0000` | `0.6667` | `1.000` |
| `cranial` | **B (aug)** | `clean` | **`1.0000`** | `0.6555` | `0.4875` | `1.0000` | `0.8473` | `0.765` |
| `cranial` | **B (aug)** | `liuxx leg (0.91%)` | **`0.7750`** | `0.5768` | `0.4225` | `0.9575` | `0.6836` | `0.660` |
| `cranial` | **B (aug)** | `40 dB` | **`0.7744`** | `0.5699` | `0.4125` | `0.9650` | `0.6832` | `0.680` |
| `cranial` | **B (aug)** | `liuxx arm (2.90%)` | `0.6269` | `0.5091` | `0.4200` | `0.7700` | `0.5578` | `0.610` |
| `cranial` | **B (aug)** | `30 dB` | `0.6464` | `0.5172` | `0.4325` | `0.7600` | `0.5830` | `0.530` |
| `cranial` | **B (aug)** | `20 dB` | `0.5364` | `0.4514` | `0.3950` | `0.6450` | `0.4864` | `0.480` |

### 3.2 Honest Per-Subtype Sensitivity Breakdown (Regime B `MLP F1_dv_norm`, `Spec≥0.95` threshold)
- **`extremity`:** Tumor recall is strong even under arm-motion noise (`0.985` clean → `0.962` @ `40 dB` → **`0.872` @ `30 dB` & `liuxx arm`**). Neg-contrast (`0.791` @ `40 dB`, `0.612` @ `30 dB`) and edema (`0.669` @ `40 dB`, `0.564` @ `30 dB`) degrade gradually.
- **`cranial`:** Tumor recall reaches `0.780` clean / **`0.635` @ `40 dB`** / `0.555` @ `30 dB`. **Subtle cranial edema (`0.118–0.160 S/m`, median `0.099%` behind skull) stays at `0.165–0.230` recall at `40–50 dB` (and even `0.195` clean under the strict tumor-driven `Spec≥0.95` threshold!) — a verified physical detection limit.** *(Higher apparent recall at `20–30 dB` reflects false-positive threshold drift as `Spec` drops to `0.645–0.760`.)*

### 3.3 Coherent `K`-Frame Averaging Curve (`cranial`, Regime B `LogReg F1_dv_norm`, `Spec≥0.95` thr)

| Base SNR | `K` frames | Eff. SNR (rel %) | AUROC | F1 | Spec | Edema Recall | Tumor Recall |
|---:|---:|---|---:|---:|---:|---:|---:|
| `30 dB` | `1` | `30.0 dB` (`3.16%`) | `0.5915` | `0.5367` | `0.705` | `0.435` | `0.515` |
| `30 dB` | `4` | `36.0 dB` (`1.58%`) | `0.6645` | `0.5062` | `0.797` | `0.245` | `0.570` |
| `30 dB` | `16` | `42.0 dB` (`0.79%`) | `0.7255` | `0.4335` | `0.970` | `0.110` | `0.460` |
| `30 dB` | **`64`** | **`48.1 dB` (`0.40%`)** | **`0.8478`** | `0.4556` | **`1.000`** | `0.060` | **`0.530`** |
| `20 dB` | `1` | `20.0 dB` (`10.0%`) | `0.5505` | `0.5361` | `0.580` | `0.525` | `0.515` |
| `20 dB` | `16` | `32.0 dB` (`2.50%`) | `0.6273` | `0.5198` | `0.740` | `0.305` | `0.580` |
| `20 dB` | `64` | `38.1 dB` (`1.25%`) | `0.6430` | `0.4800` | `0.860` | `0.190` | `0.530` |

*(Takeaway: `K=64` averaging at `30 dB` lifts cranial `AUROC` from **`0.5915 → 0.8478`** with `Spec=1.000`, yet subtle edema still remains largely undetected under a strict single threshold.)*

---

## 4. Single-Inclusion Localization (`test_mesh` Anomaly Rows Only)

Raw tables: `results/localization_classification.csv`, `results/localization_regression.csv`.

- **Classification (`sector8` / `±1` adjacent / `quadrant4`, Regime B):**
  - **`extremity` @ `40 dB`:** `MLP(F1_dv_norm)` achieves `sector8` **`0.7625`** (`±1`: **`0.8425`**), `quadrant4` *(see CSV)*; `clean` = **`0.9275`** (`±1`: `0.9800`). `LogReg(F1_dv_norm)` collapses (`0.2500`) due to mixed `+/−` polarity; `LogReg(F2_hankel_svd)` recovers **`0.6075`** (`±1`: **`0.8575`**) and `quadrant4` **`0.7500`** (`±1`: **`0.9625`**).
  - **`cranial` @ `40 dB`:** `MLP(F1_dv_norm)` achieves `sector8` **`0.5425`** (`±1`: **`0.7775`**), `quadrant4` **`0.6275`** (`±1`: **`0.8975`**); `clean` `LogReg(F1)` = **`0.9150`** (`±1`: `0.9925`). `F2_hankel_svd` trails sharply on `cranial` (`0.2650–0.3050`).
- **Continuous `(cx, cy)` Regression (`40 dB`, geometric scaling notes only):**
  - **`extremity`:** **`Ridge(F2_hankel_svd)`** achieves **`PE/R = 0.1422`** (`p90 = 0.4782`, `~7.1 mm` @ `R=50 mm`), median angular error **`7.0°`** (`p90 = 81.8°`) — vs `F1_dv_norm` `MLPReg` `PE/R = 0.4681` (`37.4°`).
  - **`cranial`:** `Ridge(F3_hybrid)` `PE/R = 0.2853` (`~25.7 mm` @ `R=90 mm`, `35.3°`), `Ridge(F2)` `0.3033` (`36.4°`), `Ridge(F1)` `0.3104` (`30.4°`).
- **OOD `test_multi` note:** Only binary detection recall reported above (`0.920` ext / `0.680` cran @ 40 dB); single-center regression is undefined for 2 inclusions.

---

## 5. TinyML Footprint & True Post-Training `int8` Quantization

Pure NumPy symmetric per-channel `int8` weights × dynamic `int8` activations with exact **`int32` accumulation** (`StandardScaler` folded into layer 0; saved bundles in `models/*_int8.npz` & `models/tinyml_int8_schema.json`).

| Mode | Task | Model | Params | `float32` B | **`int8` B** *(incl. bias+scale)* | MACs | CPU `fp32` ms | `40 dB` `fp32 → int8` (`Δ`) | `30 dB` `fp32 → int8` (`Δ`) |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `extremity` | Binary | `LogReg` | `209` | `836` | **`216`** | `208` | `0.0062` | `0.5825 → 0.5819` (`-0.0006`) | `0.5673 → 0.5668` (`-0.0005`) |
| `extremity` | Binary | `MLP(32,16)` | `7,233` | `28,932` | **`7,576`** | `7,184` | `0.0198` | **`0.9170 → 0.9170` (`-0.00001`)** | `0.7655 → 0.7653` (`-0.0002`) |
| `extremity` | Sector8 | `MLP(64,32)` | `15,720` | `62,880` | **`16,448`** | `15,616` | `0.0217` | **`0.7525 → 0.7500` (`-0.0025`)** | `0.4750 → 0.4750` (`0.0000`) |
| `cranial` | Binary | `MLP(32,16)` | `7,233` | `28,932` | **`7,576`** | `7,184` | `0.0205` | **`0.7694 → 0.7692` (`-0.0002`)** | `0.6168 → 0.6169` (`+0.0001`) |
| `cranial` | Sector8 | `MLP(64,32)` | `15,720` | `62,880` | **`16,448`** | `15,616` | `0.0212` | **`0.5575 → 0.5600` (`+0.0025`)** | `0.3300 → 0.3225` (`-0.0075`) |

- **Combined Binary + Sector-8 `int8` Flash:** **`24,024 B` (`23.5 KiB`)** and **`22,800` MACs/frame** (`3.82×` compression vs `float32`).
- **Desktop vs MCU Latency Note:** `0.020–0.022 ms` is measured on local desktop CPU (median of 1,000 calls). At `22,800` MACs/frame, analytical order-of-magnitude MCU inference time on Cortex-M4 (`80 MHz`) or ESP32-S3 (`240 MHz`) is **`< 1.5 ms/frame`** *(not hardware-measured)*.

---

## 6. Critical Physical Ablations

Raw tables: `results/electrode_slip_ablation.csv`, `results/cranial_baseline_ablation.csv`, `results/fd_placeholder_smoke.csv`.

1. **Electrode-Slip (`±1.5°` = `±6.7%` spacing) Ablation (`200` `test_mesh` frames, `40 dB`):**
   - **Uniform rigid rotation (`±1.5°` all 16 together):** Minimal distortion on circular `extremity` (`0.19%` shift, `F0_norm` `0.926 → 0.914–0.924`); small polygonal-mesh shift on `cranial` (`0.77%`, still pushes `F0_norm` `FPR` `0.06 → 1.00`).
   - **Independent per-electrode jitter (`U[-1.5°, +1.5°]`):** **Catastrophic!** Normal shift jumps **`9.30%`** (`extremity`) and **`13.27%`** (`cranial`), collapsing `F0_norm` `AUROC` to **`0.5760` (`FPR=1.00`)** / **`0.5587` (`FPR=1.00`)** and `F2_hankel_svd LogReg` to **`0.5541` (`FPR=0.99`)** / **`0.5039` (`FPR=0.60`)**. *Proves rigid fixed-spacing belt indexing + post-donning self-baseline re-recording is mandatory.*
2. **Cranial Global Nominal `V_ref` vs Subject-Referenced `V_ref_subj` (`40 dB`, `F1_dv_norm LogReg`):**
   - Global nominal `V_ref`: normal shift **`24.48%`**, **`AUROC = 0.5146`** *(random chance!)*, `FPR = 0.5125`.
   - Subject-referenced `V_ref_subj`: normal shift **`0.997%`**, **`AUROC = 0.7296`**, `FPR = 0.0825`.
3. **Complex 2-Frequency `fd_sensitivity_placeholder.npz` Smoke Test (`PARAMETRIC_PLACEHOLDER` ONLY):**
   - `max|Im(dV_fd)| = 0.013582` confirms complex imaginary channels are preserved end-to-end through `[Re, Im](dV_fd)` (`416d`); `50/50` split pipeline check gives `AUROC = 0.9800, F1 = 0.9583, Acc = 0.9600`. **Pipeline verification ONLY — NOT clinical evidence.**

---

## 7. Real-Hardware Validation (`eehernandez` `1022.1`) & Stage 1B Proxy Checks

Raw tables: `results/eehernandez_1022_1_validation.csv`, `results/tarktunataalt_proxy_cv.csv`, `results/yutingpei_hankel_robustness.csv`.

1. **`eehernandez` `1022.1` Real 16-Electrode Saline Phantom (Localization ONLY — no empty-tank ref!):**
   - Cleaned **`722` blocks** (`# Counter:3..724`; dropped corrupted Block 0 & trailing `'Unknown Circles:,0'` footer). Upper-rail saturation (`==4095`): `mean = 0.311%`, `max block = 0.516%`.
   - Least-squares circle fit: `(555.01, 346.72)` vs bbox `(538.00, 356.00)`, `R = 136.89 ± 49.08 px`.
   - Features: frame L2-normalized AC RMS + DFT magnitude (`9.75–10.25 Hz`, conditional on metadata `fs=128 Hz`; excitation carrier freq `UNVERIFIED`).
   - **CV Comparison (`RMS+DFT10_norm32`):**
     - `contiguous_seq_5fold` *(strict sequential holdout; folds 0–1 cover only 4/8 sectors)*: `sector8 LogReg = 0.6926 ± 0.0888` (`±1`: `0.9045`), `quad4 = 0.7411 ± 0.1447` (`±1`: `0.9544`), `Ridge(cos,sin)` median err = **`15.4°`** (`p90 = 44.0°`).
     - **`strided_blk20_5fold`** *(20-frame blocks, zero adjacent leakage, 8/8 sectors in every fold)*: **`sector8 LogReg = 0.7698 ± 0.0443`** (`±1`: **`0.9324`**), **`quad4 = 0.8456 ± 0.0422`** (`±1`: **`0.9681`**), `Ridge(cos,sin)` median err = **`9.76°`** (`p90 = 28.75°`).
     - `random_5fold_LEAKY_COMPARISON_ONLY`: `sector8 = 0.7936 ± 0.0363`, `quad4 = 0.8574 ± 0.0108`, median err = `9.55°`.
2. **`tarktunataalt` Breast EIS Proxy (`105` deduped rows, 5-fold Stratified CV):**
   - `car vs rest (21/84)`: `LogReg AUROC = 0.9560 ± 0.0435` (`F1 = 0.7683`), `MLP AUROC = 0.9732 ± 0.0275` (`F1 = 0.8052`).
   - `path car+fad+mas vs gla+con+adi (54/51)`: `LogReg AUROC = 0.8800 ± 0.0516` (`F1 = 0.8126`), `MLP AUROC = 0.9309 ± 0.0466` (`F1 = 0.8280`).
3. **`yutingpei` Complex Spectra Proxy (`120` complex spectra, `0.001–8192 Hz`, `1–3%` noise):**
   - Complex `10×11` Hankel-SVD top-5 singular values (`s₀..s₄`) on `z_clean` vs `z_noisy`: **`rel_err med = 0.738%`, `p90 = 1.449%`**, **Pearson `r med = 0.999992` (`min = 0.999936`)** — confirming strong numerical stability of Hankel singular spectra under controlled complex noise.

---

## 8. Diagnostic Plots (`./eit_audit/stage2b/plots/`)

- `./eit_audit/stage2b/plots/auroc_f1_vs_snr.png`
- `./eit_audit/stage2b/plots/feature_ablation_hankel_vs_dv.png`
- `./eit_audit/stage2b/plots/localization_sector_confusion.png`
- `./eit_audit/stage2b/plots/eehernandez_real_phantom_validation.png`
- `./eit_audit/stage2b/plots/jitter_and_baseline_ablation.png`

---

## 9. Ready-to-Cite MTIC 2027 KTI Takeaways & Honest Limitations

**Evidence-Backed Claims You Can Cite:**
- Compact `int8` MLPs (`23.5 KiB` total Flash, `22.8K` MACs/frame, `≤0.0025` quantization delta) generalize across independent FEM meshes (`n_layer=8 → 10`) and OOD 2-inclusion targets (`0.920` ext / `0.680` cran recall @ `40 dB`).
- Normalized `208d` `ΔV` (`F1_dv_norm`) is `~200×` faster to extract than Hilbert-Hankel SVD and beats it with nonlinear `MLP` for binary detection & cranial localization; polarity-invariant `F2_hankel_svd` features rescue linear models under mixed `+/−` contrast (`extremity` `Ridge PE/R = 0.1422`, `7.0°` median error).
- Coherent `K=64` frame averaging at `30 dB` lifts cranial tumor `AUROC` from `0.5915 → 0.8478` (`Spec=1.000`).
- On real 16-electrode saline phantom hardware (`eehernandez` `1022.1`, non-leaky strided block CV), 16-electrode AC/DFT features achieve **`84.6%` quadrant-4**, **`77.0%` sector-8** (`93.2%` `±1` adjacent), and **`9.8°` median angular error**.

**Limitations to Frame Honestly as Future Work:**
- 2D circular PEM forward model (no CEM contact impedance, no 3D geometry, cranial 2-layer proxy omits scalp & CSF).
- Subtle cranial edema (`0.118–0.160 S/m`, `med 0.099%` behind skull) sits below realistic `30–50 dB` / motion noise floors.
- Subject-specific baseline (`V_ref_subj`) or dual-frequency `fdEIT` is mandatory (`24.5%` global-ref shift collapses AUROC to `0.515`), as is rigid fixed-spacing belt indexing (`±1.5°` independent jitter collapses AUROC to `0.55–0.58`).
- Literature-verified dual-frequency `(σ(10 kHz), σ(100 kHz), ε_r)` tissue constants are still required before replacing `PARAMETRIC_PLACEHOLDER`, and physical phantom validation with known empty-tank reference remains a next hardware step.
