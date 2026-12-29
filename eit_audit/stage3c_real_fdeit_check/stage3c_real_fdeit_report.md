# Stage 3C-Real-fdEIT-Check — Empirical Real-Data Sanity Check (`18407993` & `19934632`)

**Date:** `2026-12-27`  
**Branch / Base Commit:** `feat/step3b-1` (`92b8594`)  
**Scope:** Local CPU, **zero network downloads**, **zero edits** to `src/`, `configs/`, `notebooks/`, `README.md`, `AGENTS.md`, `eit_audit/progress.md`, or prior frozen `eit_audit/stage*/` archives.  
**Data Sources:** Cached open-licensed (`cc-by-4.0`) Zenodo archives in `eit_audit/stage4b_afe_audit/lit_cache/ext_4b/` safely extracted (`.csv`/`.txt` only; zero code execution) into ignored `lit_cache/extracted/`.  
**Artifacts:** [`stage3c_real_fdeit_metrics.json`](results/stage3c_real_fdeit_metrics.json) | [`18407993_summary.csv`](results/18407993_summary.csv) | [`19934632_snr_linearity.csv`](results/19934632_snr_linearity.csv) | [`19934632_dispersion.csv`](results/19934632_dispersion.csv) | [`step0_schema.txt`](logs/step0_schema.txt) | `4` PNGs (`875.2 KiB` total).

> **Mandatory Honesty & Physical-Scope Caveats**
> - **Non-cranial targets:** Breast-shaped phantom (`18407993`) and *ex vivo* meat (`19934632`: beef/chicken/pork) — **no skull, CSF, scalp, or intracranial hemorrhage/tumor**. Do **not** equate contrast ratios (`5–39%`) with 3D cranial lesions (`0.007–0.05%`).
> - **`18407993` limits:** `MAGNITUDE_ONLY` (`col0` units `UNVERIFIED`; `col1` is a `1/1024`-quantized secondary channel anti-correlated with `col0`, `r = -0.9755..-0.8380`, **NOT** phase); `PAIR_ORDER_UNVERIFIED` (`104` rows, no pair labels — no `16×13` reshape or `F2_hankel_svd`); **`MISSING_100KHZ`** (`10, 50, 500, 1000 kHz` only); `SinHeader_DT_L1/Med_1M_CALI.csv` is a corrupted `3`-column sheet (`col0 ≈ Vacio`, `col1 == E1`, `col2 == log10(c1/c0)`); `Read_Me2.txt` names `E16` while CSV filenames use `E1`.
> - **`19934632` limits:** `104` unordered non-adjacent pairs (`1<=i<j<=16, j-i>=2`, **incl. `1--16`, excl. `14--16`** — **not** standard 4-wire `208` `adj_d1` or `96` `opp_unique_d8`); integer-quantized `Magnitud` (`Conductividad == 1/Magnitud` to `4.9e-10`, matching EIE `|Z|` in `Ω`) and **integer-degree `Fase` (`1°` LSB → `45.95 dB` phase-quantization ceiling)**; **`reference_material` is `N=1` per voltage** (MD5 byte-identical across Beef/Chicken/Pig folders); **`TINY_N`** (`N=48` all 4 runs / `N=36` settled runs 2–4 across **3 static meat samples**); `eie_beef_vs_drug` `run_01 == run_02` (MD5 `13bd55ea`).

---

## 1. Step 0 — Extraction & Schema Audit

- **`.gitignore` guard:** Verified `.gitignore:56:**/lit_cache/` ignores `eit_audit/stage3c_real_fdeit_check/lit_cache/`.
- **Archive safety (`unrar lt`):** `0` traversal (`..`), `0` leading `/`, `0` symlinks.
  - `18407993` (`data_repository.rar`, `2.23 MB` uncompressed, `89` entries): extracted `51` allowed files (`47` `.csv`, `4` `.txt`).
  - `19934632` (`Tissues_measurements.rar` + `Tissues_measurements_EIE.rar`, `2.54 MB` uncompressed, `74` entries): extracted `74` `.csv` files (`60` EIT `1040`-row CSVs + `14` EIE `41`-freq CSVs).

---

## 2. Dataset `18407993` — `tdEIT` vs `fdEIT`, Background Floor & Cross-Level Collapse

- **Empirical `ADC DR` (all `47` CSVs):** `min = 8.01 dB`, `median = 13.15 dB`, `max = 16.96 dB` (slightly below `G2a opp_unique_d8` `17.11 dB`!).
- **Repeatability & DF self-baseline:**
  - `DF_L1_E6_1M` vs `1M_2`: **`0.683%`** (`corr = 0.9999`, `max ch diff = 1.5%`, equivalent single-run SNR = **`43.31 dB`**).
  - `DF CALI_10k` vs `Med_10k` self-baseline: **`0.69–1.87%`**.
  - `DT 1M E6` vs `E6_2`: **`17.30%` (`L0`) / `21.92%` (`L1`)** (`max ch diff = 54.5–60.4%`, `corr = 0.85–0.93` — likely inclusion repositioning or disturbance, not pure electronics noise).

| Mode / Level | Freq / Span | Target Mean Shift (`%`) | Same-Level BG (`%`) | Same-Level `SAR` | Cross-Level `L0↔L1` BG (`%`) | Cross-Level `SAR` |
|---|---|---:|---:|---:|---:|---:|
| `DT tdEIT` `L0` | `50 kHz` | `33.23` (`E1 34.68`, `E6 31.78`) | `1.22` | **`27.27`** | `29.02` | **`1.14`** |
| `DT tdEIT` `L0` | `500 kHz` | `35.10` (`E1 31.57`, `E6 38.63`) | `2.97` | **`11.82`** | `33.07` | **`1.06`** |
| `DT tdEIT` `L0` | `1 MHz` | `25.97` (`E1 25.92`, `E6 26.01`) | `0.70` | **`36.95`** | `29.55` | **`0.88`** |
| `DT tdEIT` `L1` | `50 kHz` | `28.55` (`E1 26.61`, `E6 30.48`) | `1.09` | **`26.09`** | `34.58` | **`0.83`** |
| `DT tdEIT` `L1` | `500 kHz` | `32.72` (`E1 36.31`, `E6 29.12`) | `0.89` | **`36.92`** | `40.55` | **`0.81`** |
| `DF fdW` `L0` | `10 → 50 kHz` *(no 100k)* | `5.02` (`E1 5.17`, `E6 4.86`) | `1.36` | `4.21` (`2.77 / 5.65`) | — | — |
| `DF fdW` `L0` | `10 → 500 kHz` | `15.26` (`E1 15.81`, `E6 14.71`) | `1.36` | `12.79` (`8.47 / 17.10`) | — | — |
| `DF fdW` `L0` | `10 → 1 MHz` | `18.71` (`E1 19.05`, `E6 18.36`) | `1.36` | `15.78` (`10.21 / 21.35`) | — | — |
| `DT fdC (c_i)` `L0` | `50 → 500 kHz` | `24.26` (`E1 29.66`, `E6 18.86`) | `3.14` | **`7.74`** | `14.21` | **`1.93`** |
| `DT fdC (c_i)` `L0` | `50 → 1 MHz` | `35.08` (`E1 42.57`, `E6 27.60`) | `1.23` | **`28.54`** | `22.19` | **`1.56`** |
| `DT fdC (c_i)` `L1` | `50 → 500 kHz` | `20.81` (`E1 27.84`, `E6 13.77`) | `1.20` | **`17.32`** | `9.15` | **`2.26`** |

*Key `18407993` takeaway:* Cross-level ring shift (`L0 ↔ L1`, `28.5–32.7%` empty-tank difference) **collapses `tdEIT` `SAR` from `11.8–36.9` down to `0.81–1.14` (`~10–45×` drop!)**, while same-session **`fdC` (`c_i`) retains `SAR = 1.56–2.26`** even across the mismatched ring height — empirically echoing our `stage3c` `d1_ci` cross-subject/ring-shift warning (and confirming why a semi-rigid indexed helmet + online `c_i`/`z_l(ω)` matters). `E1` vs `E6` separation in `104`-ch space: `cos = +0.209` (`L0 50k`), `+0.432` (`L0 500k`), `-0.169` (`L0 1M`), `+0.490` (`L0 fdC 50→500k`).

![18407993 tdEIT vs fdEIT](plots/exp1_18407993_tdeit_vs_fdeit.png)

---

## 3. Dataset `19934632` — Empirical SNR, Drift, Nonlinearity & `10→100 kHz` Dispersion

1. **Major settling-jump artifact (`run01` vs `run02–04`):** In **every** `(material, voltage)` set, `run01` sits **`15.6%–197.6%`** higher in `|Z|` (and `~1.5–2.8×` higher in phase) than `run02–04` (e.g., `beef 2 V 100 kHz`: `1840 → 619 → 602.5 → 587.5 Ω`, `26° → 9° → 9° → 9°`). Runs `2–4` still drift monotonically by **`-1.93%` to `-11.51%`** at `100 kHz`.
2. **Empirical `100 kHz` single-run vector SNR (Bessel-corrected):**
   - **All 4 runs (`run01–04`, incl. settle jump):** `3.21–17.67 dB` (`median = 7.31 dB`).
   - **Settled `run02–04` raw:** `23.47–38.48 dB` (`median = 29.48 dB`).
   - **Settled `run02–04` `α_c`-aligned:** `29.63–44.45 dB`.
   - **Settled `run02–04` linear-detrended complex:** `29.36–45.43 dB` (`median = 38.43 dB`, **hitting the `45.95 dB` `1°` integer-phase quantization ceiling!**).
   - **Settled `run02–04` linear-detrended magnitude-only:** `32.47–56.61 dB` (proving `1°` phase export truncates true SNR by `> 10 dB`!).
   - **`10 kHz` summary:** `all4 = 4.24–21.07 dB`, `r2–4 raw = 24.93–39.49 dB`, `r2–4 detrend = 30.45–48.56 dB`.
3. **Inter-channel residual correlation (anti-white-noise proof!):**
   - `all4`: `mean_r = +0.963` (`10 kHz`) / `+0.955` (`100 kHz`) vs white-noise expectation `0.116`.
   - `runs 2–4` (after dropping `run01`!): **`mean_r = +0.740` (`10 kHz`) / `+0.830` (`100 kHz`)** vs white-noise expectation **`0.135`**, `p95|r| = 0.940–0.941`. This **directly proves** real repeat error is common-mode drift, **not** i.i.d. white noise.
4. **Excitation-voltage nonlinearity & `20 kHz` artifact:**
   - At `10 kHz`, `ref` median `|Z|` jumps **`1240 → 1723 → 2342 → 2715 Ω` (`2.19×`)** while phase drops `20° → 8°` across `200 mV → 2 V` (strong electrode/nonlinear polarization dependence!); at `100 kHz`, `ref` stays nearly flat (`3222 → 3405 Ω`, `1.06×`).
   - All `1 V` normalized spectra show a sharp **`20 kHz` spike** (`1.50×` on `ref`, `1.12–1.18×` on meat), likely an analyzer range-switch or front-end resonance artifact.
5. **Cross-voltage `c_i` transfer & `TINY_N` classification:**
   - `reference_material` `c_i` fails severely across voltages (**`16.1%–133.4%`** error; `1 V → 200 mV = 54.66%`, `1 V → 400 mV = 30.26%`, `1 V → 2 V = 18.54%`), reflecting both `10 kHz` nonlinearity and `ref` being `run01`-like (`3222–3405 Ω`, `20–42°`) relative to settled meat (`588–1242 Ω`).
   - **3-tissue check (`N=48` / `N=36`, 3 static pieces — DO NOT generalize clinically!):**
     - `fdC` (corrupted by `run01`-like `N=1` ref): `LORO/LOVO logreg` `train 100.0% / val 83.3% / 81.2%`; `centroid` **`37.5–43.8%`**.
     - `fdW` (self-referenced `v_100k - α_c v_10k`, zero external ref): **`100.0%`** (`train` & `val`) across `LOVO` and `LORO` (`all4` and `runs 2–4`) — note this reflects distinct static spatial/spectral signatures of **3 individual meat pieces**, **not** multi-subject pathology classification.
6. **EIE `1 Hz–10 kHz` cross-check (`10 kHz` row):** `beef 296.7 Ω (8.0°)`, `chicken 378.1 Ω (8.0°)`, `pork 300.2 Ω (10.5°)` — corroborating `EIT` `Magnitud` is in `Ω` (with higher electrode/geometry series impedance).

![19934632 Empirical SNR & Linearity](plots/exp2_19934632_empirical_snr_linearity.png)

![19934632 10-100 kHz Dispersion](plots/exp2_19934632_tissue_dispersion_10_100k.png)

---

## 4. Real Empirical Benchmarks vs `#4B Option C` `G2a opp_unique_d8` Envelope

| Metric | `19934632` Real (`104` non-adj) | `18407993` Real (`104` mag-only) | `#4B` `G2a opp_unique_d8` (`96 ch` 3D FVM) | `#4B` `G2b opp_unique_d8` (`96 ch` 3D FVM) |
|---|---:|---:|---:|---:|
| **`ADC DR` (`dB`)** | `ref 3.4` / `meat 100k 7.8` (med) | `8.0–17.0` (`med 13.15`) | **`17.11`** | **`31.91`** |
| **Single-Run Repeat SNR (`dB`)** | `7.3` (`all4`), `29.5` (`r2–4`), `38.4` (`det. z`), `56.6` (max `det. mag`) | `43.31` (`DF L1 E6 1M rep`) | `K=64* +10 dB`: **`64.55–74.80`** (`K=1 0 dB`: `66.6–82.9`) | `K=64* +10 dB`: **`61.14–71.58`** |
| **Signal Shift (`%`)** | `3.3–15.0%` (`fdW`), `10.8–29.7%` (`fdC`) | `5.0%` (`10→50k`), `24.3%` (`50→500k`), `33.2%` (`td 50k`) | **`0.007–0.047%`** (`30 mm` non-ischemic `post-P⊥`) | **`0.010–0.065%`** |
| **Cross-Config BG Floor (`%`)** | `16.1–133.4%` (cross-`V` `ref c_i`) | `28.5–32.7%` (`L0↔L1` `td`) / `9.2–22.2%` (`fdC`) | `D1→D2`: `0.096–0.625` (`SAR`) | `D1→D2`: `0.107–0.666` (`SAR`) |

![Real vs Simulated Envelope](plots/exp3_real_vs_sim_envelope.png)

### Bottom-Line Design Implications for `#4B Option C` & Phase 3C

1. **Both real benchmarks are `~21–36 dB` noisier than our cranial `G2a opp_unique_d8` `30 mm` target** (`38.4–43.3 dB` real repeatability vs `64.6–74.8 dB` `Cons K=64* +10 dB`), **confirming** we cannot reuse commodity integer-quantized bioimpedance modules for `0.01–0.04%` cranial `fdEIT`.
2. **Concrete firmware/AFE guards validated empirically:**
   - **Never quantize phase to integer degrees** (`1°` LSB caps SNR at **`45.95 dB`**); retain full float32 I/Q from coherent dual-tone DFT.
   - **Enforce an electrode-settling / `z_l(ω)` warm-up gate** before locking `c_i` (preventing `19934632`-style `1.5–3.1×` `run01` jumps and `-2 to -12%` monotonic drift).
   - **Never extrapolate `c_i` across drive amplitudes** (`16–133%` error from `10 kHz` nonlinear contact polarization) and **avoid switching PGA gain mid-sweep** (`20 kHz` spike).
   - **Keep `K=64*` explicitly tagged as an ideal white-noise lower bound** — real repeat errors show **`mean_r = +0.74..+0.83`** common-mode drift even after dropping `run01`.
   - **Self-referenced `fdW` beats a mismatched `N=1` external `c_i` ref**, echoing `18407993` (`L0↔L1` `tdEIT` collapse to `SAR 0.81–1.14`) and `stage3c` (`d1_ci` `SAR 0.04–0.41`).
