# Stage 4B — Portable AFE Reference Audit & Read-Only Dataset Gap Check

**Date:** `2026-12-27`  
**Branch / Base Commit:** `feat/step3b-1` (`5c02e10`)  
**Scope:** Hardware reference audit (read-only; zero edits to `src/`, `configs/`, `progress.md`, or prior `eit_audit/stage*/` archives).  
**Target Anchor:** [`stage3b_pathsens3d_metrics.json`](../stage3b_explore_pathsens3d/results/stage3b_pathsens3d_metrics.json) (`4.0 mm` 3D FVM `3888381`, `D1`, `yang_z`, `post-P⊥` `J_pos_plus_zprop r=48`).  
**Supporting Artifacts:** [`afe_comparison.json`](results/afe_comparison.json) | [`afe_budget_calcs.json`](results/afe_budget_calcs.json) | [`cli_dataset_gap_check.csv`](results/cli_dataset_gap_check.csv) | [`step0_targets.txt`](logs/step0_targets.txt).

> **Verification & Honesty Tags:** `TI_PDF_VERIFIED` = read directly from downloaded TI datasheet PDF (`lit_cache/CD74HC4067_datasheet.pdf`, `SCHS209D` rev. Dec 2024). `VERIFIED_BOM_ZENODO_*` = read directly from cached Zenodo BOM/PDF (`lit_cache/`). `NEEDS_MANUAL_DATASHEET_PDF_CHECK` = Analog Devices PDF downloads timed out; sourced from official `analog.com` web pages / search summaries with noted ambiguities. `NEEDS_MANUAL_STANDARD_CHECK` = secondary citations of IEC 60601-1 (ed. 3 / 3.2). `APPROX_ESTIMATE_2026-12-27` = distributor web-search unit pricing (subject to stock/currency/shipping).

---

## 1. Locked `pathsens3d` Design Envelope (30 mm Non-Ischemic, `post-P⊥`)

| Geometry (`96 ch` `opp_unique_d8`) | Ring Planes (`mm`) | `ADC DR` (`100 kHz`) | `K=1` `0 dB` (`+10 dB`) | `Cons K=64*` `0 dB` (`+10 dB`) | Excl. `GBM WM-match` `K=64* +10 dB` |
|---|---:|---:|---:|---:|---:|
| **`G2a` (Primary Finalist)** | `z = 44 / 68` | **`17.11 dB`** | `66.59–82.86` (`76.59–92.86`) | `54.55–64.80` (**`64.55–74.80`**) | **`69.38–69.82 dB`** |
| **`G2b` (Max-Sensitivity)** | `z = 36 / 76` | **`31.91 dB`** | `63.76–79.64` (`73.76–89.64`) | `51.14–61.58` (**`61.14–71.58`**) | **`66.45–67.72 dB`** |

*Hard architectural constraints from `fdeit3d`/`comp3d`/`pathsens3d`:*
1. **Simultaneous `10 kHz + 100 kHz` excitation** (asynchronous `±0.50°` jitter causes `3.28–4.12%` 3D artifact, destroying `0.01–0.05%` lesions).
2. **`1–5 kΩ` clinical contact-impedance headroom** per electrode up to `100 kHz` (`R_total = 2 × 5 kΩ + 300 Ω head = 10.3 kΩ` worst-case design point).
3. **Per-electrode `z_l(ω)` pre-scan/gating** (`<= 2%` error for `model_ci_zhat`, or blind 4-wire LS for sweat/dry contact).
4. **Semi-rigid indexed 2-ring shell/helmet** (not a loose elastic headband).
5. *Caveat:* **`K=16/64*`** (`-12.04 / -18.06 dB`) are **ideal white-noise lower bounds** omitting `1/f` drift, motion, physiological correlation, and AFE nonlinearity.

---

## 2. Read-Only `zenodo` & `kaggle` CLI Gap Check

- **`zenodo` CLI status:** Not installed (`ZENODO_MISSING`); fell back cleanly to public `https://zenodo.org/api/records` (`size=20 <= 25`).
- **`kaggle` CLI status:** `Kaggle CLI 2.2.6` (run outside sandbox due to read-only `~/.config/kaggle`). `kaggle search -t dataset --page-size 50` returned **`No matches found`** for `AD5940`, `MAX30009`, `fdEIT`, and `Howland bioimpedance`; `multi-frequency EIT` (`1` hit) and `electrical impedance tomography` (`4` hits) returned **`0` new slugs** vs Stage 1A/1A-Broad (`218` known slugs).
- **Consolidated gap-check table:** [`cli_dataset_gap_check.csv`](results/cli_dataset_gap_check.csv) (`18` curated rows: `14` Zenodo, `4` Kaggle; **`9` new Zenodo hardware/publication records** vs Stage 1C-A, **`0` new Kaggle datasets**).

### Key Open-Hardware Zenodo References Found & Inspected

| Zenodo ID | Date / License | Files Inspected (`lit_cache/`) | Verified Hardware Architecture & Key Finding | Relevance to Stage 4B |
|---|---|---|---|---|
| **`21359298`** (`Farnham et al., HardwareX 2026 e00832`) | `2025-12-02` / `cc-by-4.0` | `EIT-DAQ-BOM-Details.xlsx`, `EIT-AFE-Schematics.pdf`, `64Ch-MUX-AFE-Schematics.pdf` | `100 Hz – 1 MHz`, **`$650.20 USD`** total BOM (incl. `$121` Artix-7 + `$145` carrier). Uses `THS5671AIPW` (14-bit 125 MSPS DAC, `$27.99`), `AD8421ARMZ` (`$8.66`), `OPA2810IDR` (`$5.48`), `3× LTC2387CUH-16` (`$145.89`), `12× Nexperia 74HC4067BQ,118` (`$12.32`). Optional **Howland VCCS** for loads `> 1 kΩ`. PMC abstract cites `> 80 dB SNR` w/ averaging. | **HIGH (Top Modern Reference)** — validates `AD8421`, `74HC4067` low-cap choice, and IEC `10 mA / 100 Ω R_sense` sensing! |
| **`22838688`** (`de Goes et al., EITduino`) | `2026-09-28` / `cc-by-4.0` | Full PDF (`522 KB`) | LTspice `10–100 kHz`, `100 Ω–3 kΩ`, `1%` mismatch, `750 pF` parasitic cap: **2-op-amp buffered Improved Howland (`TL072`, `±9 V`)** sustains `685–702 kHz` BW and `±1.5%` current deviation vs `TL071` (`538 kHz` under `20 kΩ`) and `AD623` (`800 kHz` GBW roll-off). | **HIGH (VCCS Reference)** — direct justification for buffered Improved Howland! |
| **`5898565`** | `2022-01-05` / `cc-by-4.0` | `EIT_BOM.pdf`, `EITHardware16E_Schematics.pdf` (`Additional_tests.pdf` `6.07 MB` skipped) | RS Components UK basket (Jan 2022): `£272.07` ex-VAT / `£326.48` inc-VAT (excl. MCU/DAC/ADC/PCB). Uses `3× OPA37GP`, `3× TL071ACP`, `2× INA217AIP`, `1× AD630ADZ` (`£54.14`, single-freq analog lock-in), `4× DG506ACJ+` (`£76.88`). | **MEDIUM (Legacy Baseline)** — shows discrete single-freq analog demod costs more and blocks dual-tone. |
| **`18440110`** (`Deng, 2026`) | `2026-01-31` / `cc-by-4.0` | Metadata only (`1.42 GB` zip skipped) | `MAX30009 + ADG706`, **single-freq `49.984 kHz`**, `1.28 mA_rms`, `16 el` (`200k` EIDORS sims + `79` tank frames). | **LOW for fdEIT** — validates `MAX30009+ADG706` works on low-Z tanks, NOT simultaneous `10/100 kHz`. |
| **`14225438`** (`oki-aryawan/EIT-esp32: v1.0`) | `2024-11-26` / `cc-by-4.0` | Metadata only (`0.33 MB`) | Low-cost ESP32 EIT repository (code not inspected/executed). | **MEDIUM (Flagged NEW)** — potential firmware/UI reference. |
| **`22838627`** | `2026-09-28` / `cc-by-4.0` | Metadata only (`25.96 MB` skipped) | *Development of an EIT System Using an ESP32-Based DAQ Architecture*. | **MEDIUM (Flagged NEW)** — companion to `22838688`. |
| **`23314454`** | `2026-06-16` / `cc-by-4.0` | Metadata only (`62.25 MB` skipped) | Wearable `MAX30009` BIA validation vs `InBody770`. | **LOW** — non-tomographic BIA reference. |
| **`5040246`** | `2021-06-29` / `cc-by-4.0` | Metadata only (`18.4 KB` `.asc`) | LTspice time-domain step-response circuits (not executed). | **LOW** — out of scope (td step-response). |

*Note:* Previously audited `24120439` (KIT4/KIT5, freq `UNKNOWN`) and `14833292` (Nolte, `1/500 kHz`, `cc-by-4.0`) remain unchanged.

---

## 3. AFE Topology Comparison (Options A vs B vs C)

| Criterion | **Option A: `AD5940` / `AD5941`** | **Option B: `MAX30009`** | **Option C: Discrete Buffered Howland + INA + Coherent Dual-Tone I/Q** |
|---|---|---|---|
| **Simultaneous `10 + 100 kHz`?** | **NO** — single waveform gen & single DFT engine; sequential sweep only | **NO** — single PLL tone per config (simultaneous I/Q ADCs for **one** tone only) | **YES** — composite `A₁sin(2π·10k·t) + A₂sin(2π·100k·t)` on one DAC; zero inter-freq jitter! |
| **Max excitation `f`** | `200 kHz` (HSDAC) | `500 kHz` (BIA/BIS up to `806 kHz`) | Limited by DAC/op-amp/INA GBW (easily `>= 500 kHz` w/ `OPA2810` + `AD8421`/`INA849`) |
| **Noise / SNR** | ADC `80 dB` typ (`20 kHz, 200 kSPS, G=1–2`); `100 dB` DFT headline @ `50 kHz` | `17-bit` eff. res; **`1.1 Ω_P-P` vs `1.1 µV_P-P` unresolved** in web snippets (`NEEDS_PDF`) | `16-bit 1 MSPS` (`ADS8860`: `93 dB` SNR, `MCP33131D-10`: `~$5.02`, PDF SNR check) + **DFT lock-in gain `+27.0 to +37.0 dB`** (`T_int = 1–10 ms`)! |
| **Drive / Compliance (`10.3 kΩ` load)** | `±0.607 V_pk` (`2.8–3.6 V`) → max `~59 µA_pk`! | `1.71–2.0 V` (`1.8 V` nom) → `< ~0.6 V_pk` class; `1.28 mA_rms` needs `18.64 V_pk`! | **`±12 V` to `±15 V` rails** → `±10..12 V_pk` handles `dual 2×0.25–0.35 mA_rms` (`7.28–10.20 V_pk`) across `2×5 kΩ`! |
| **Host Interface / MCU** | SPI (`6 kB` FIFO) | SPI | SPI/SAI/DMA to **`STM32H723` (`550 MHz`, `~$14.72`)** or **`ESP32-S3` (`~$6.76`)** |
| **Core IC Unit Price (`APPROX_ESTIMATE_2026-12-27`)** | `~$15.21` (`AD5940BCBZ-RL`) | `~$16.88` (`MAX30009ENA+T`) | DAC `~$11.76–27.99` + `AD8421` `~$8.66` + ADC `~$5.02–22.04` + op-amps + HV MUX |
| **Spec Verification Tag** | `NEEDS_MANUAL_DATASHEET_PDF_CHECK` | `NEEDS_MANUAL_DATASHEET_PDF_CHECK` | `PARTIAL_BOM_VERIFIED` (`21359298` / `22838688`) + `NEEDS_MANUAL_DATASHEET_PDF_CHECK` |
| **Verdict (MTIC 2027)** | **NO-GO** as main `fdEIT` AFE (OK for `z_l` helper / low-Z demo) | **NO-GO** for simultaneous cranial `fdEIT` (OK for `50 kHz` `tdEIT`) | **RECOMMENDED (GO)** — **only** topology meeting simultaneous `10/100 kHz`, `5 kΩ` compliance & `65–75 dB` envelope! |

### 3.1 Instrumentation Amplifier (INA) Sub-Check for Option C

- **`AD8421ARMZ`** (`~$8.38–8.66`, used in `21359298`): `~3 nV/√Hz` (`3.2 max @ 1 kHz`), `10 MHz` BW (`G=1`), `2 MHz` (`G=100`), DC CMRR `>= 94 dB` (`G=1`). AC CMRR tables emphasize up to `20 kHz` (`80 dB min G=1`) → `100 kHz` CMRR `NEEDS_MANUAL_DATASHEET_PDF_CHECK`.
- **`INA849`** (`PRICE_UNVERIFIED`): `1 nV/√Hz` typ, `28 MHz` (`G=1`), `8 MHz` (`G=100`) — strongest wideband margin for `100 kHz` if cost/availability permits.
- **`INA828`** (`PRICE_UNVERIFIED`): `7 nV/√Hz`, `260 kHz` (`G=100`) — **marginal/too narrow** at high gain for `100 kHz`.

---

## 4. 16-Channel MUX Comparison

| MUX Part | Supply (`V`) | `R_ON` typ (`Ω`) | `R_FLAT` (`Ω`) | Capacitance (`pF`) | Off-Isolation / Crosstalk | Price (`1 pc`) | Verification & Suitability |
|---|---|---:|---:|---|---|---:|---|
| **`ADG1606`** | `3.3–16` single / **`±3.3..±8` dual** | `4.5` | `1.1` | `C_S(off)=18`, `C_D(off)=240–248`, `C_ON=263–271` | `-62 dB` @ `1 MHz` (`50 Ω`) | `~$6.54–11.35` | `NEEDS_PDF` (minor snippet diff). Best `R_ON`/flatness at `±8 V`, **check `C_D(off) ~245 pF` loading at `100 kHz` w/ `5 kΩ`** (`X_C ≈ 6.5 kΩ`!). |
| **`ADG706`** | `1.8–5.5` single / `±2.5` dual | `2.5` or `6` (diff) | `0.5` | `C_S(off)=13`, `C_D(off)=180`, `C_ON=200` | `-80 dB` @ `1 MHz`, `-60 dB` @ `10 MHz` | `~$9.73` | `NEEDS_PDF`. Too low voltage (`±2.5 V`) for `7.3–10.2 V_pk` across `5 kΩ`! |
| **`CD74HC4067`** | **`2.0–6.0` single** | `70` (`4.5 V`) / `60` (`6 V`); table `90 typ / 180 max` (`25°C, 4.5 V`) | High / nonlinear near rails (`ΔR_ON=10 Ω`) | `C_I=5` (ctrl); switch `~45 pF` (Farnham 2026) | **`-75 dB` OFF feedthrough** (`4.5 V, 4 V_pp`) | `$1.03–1.15` | **`TI_PDF_VERIFIED` (`SCHS209D`)**. Cheapest & low cap, but **`6 V` max** clips `5 kΩ` loads! |

> **Critical MUX Takeaway:** None of the three handles **`±12..15 V` (`20–29 V_pp`)** directly! For a `±12..15 V` Howland **transmit** MUX across `5 kΩ/el`, evaluate **high-voltage low-`C_off` 16:1 or 8:1/SPDT switches** (e.g., `±15 V` `ADG1406`/`ADG5406`/`TMUX6208` — *to audit in Phase 4 bench design*, `NOT_YET_AUDITED`), **OR** cap `I_drive` so `V_pk <= 7 V` inside `ADG1606` (`±8 V` supply, `0.24 mA_rms/tone` = `6.99 V_pk` across `10.3 kΩ`)! Also note `C_D(off) ~245 pF` at `100 kHz` has reactance `|X_C| ≈ 6.5 kΩ`, so buffer sense lines directly near the electrode shell (active electrodes) to eliminate cable/MUX RC phase shift!

---

## 5. IEC 60601-1 Patient Auxiliary Current & Compliance Voltage Math

*(Tagged **`NEEDS_MANUAL_STANDARD_CHECK`** — secondary citations of IEC 60601-1 ed. 3 / 3.2 Table 3 & Clause 8.7.3 e.)*

- **Type B / BF AC Limits (`1 kHz – 100 kHz`):** `I_NC = 0.1 mA × (f / 1 kHz)` (capped at `10 mA_rms`); `I_SFC = 0.5 mA × (f / 1 kHz)` (capped at `10 mA_rms`).
  - **`10 kHz`:** `NC = 1.0 mA_rms`, `SFC = 5.0 mA_rms`.
  - **`100 kHz`:** `NC = 10.0 mA_rms`, `SFC = 10.0 mA_rms` (hard cap).
- **Simultaneous dual-tone conservative check** (`I_10k / 1.0 + I_100k / 10.0 <= 1.0`):

| Equal Drive (`mA_rms / tone`) | Total `I_rms` (`mA`) | Worst-Case `I_pk` (`mA`) | `NC` Linear Ratio | `V_pk` @ `5 kΩ/el` (`10.3 kΩ`) | `±5 V` (`3.5 V_pk`) | `±12 V` (`10 V_pk`) | `±15 V` (`12 V_pk`) |
|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| `0.25` | `0.354` | `0.707` | `0.275` (`PASS`) | **`7.28 V`** | NO | **YES** | **YES** |
| `0.35` | `0.495` | `0.990` | `0.385` (`PASS`) | **`10.20 V`** | NO | NO | **YES** |
| `0.50` | `0.707` | `1.414` | `0.550` (`PASS`) | **`14.57 V`** | NO | NO | NO |
| `0.90` | `1.273` | `2.546` | `0.990` (`PASS`) | **`26.22 V`** | NO | NO | NO |

*Note:* Using **asymmetric drive** (e.g., `0.20 mA @ 10 kHz + 0.40 mA @ 100 kHz`) exploits the `10×` higher IEC ceiling at `100 kHz` while capping `V_pk`! Always include **DC-blocking series capacitors** on patient leads (`DC NC = 10 µA`, `SFC = 50 µA`) and **medical-grade isolated power/data barrier** (e.g., `2 MOPP`, battery-powered enclosure). Note also the equal-split dual-tone DAC amplitude penalty is **`-6.02 dB`** vs full-scale single-tone.

---

## 6. Coherent Lock-In SNR & `96-ch` Frame-Rate Budget (`opp_unique_d8`)

*(From [`afe_budget_calcs.json`](results/afe_budget_calcs.json), `f_s = 1 MSPS`, sequential `96 ch`, `t_settle = 0.2 ms/ch`; ideal white-noise processing gain `PG = 10·log10(N/2)`.)*

| `T_int` (`ms/ch`) | `N` samples | Cycles (`10k / 100k`) | `ENBW` (`Hz`) | Ideal DFT `PG` (`dB`) | `T_frame` `K=1` (`ms`) | `fps` (`K=1`) | `T_avg` `K=16` (`s`) | `T_avg` `K=64` (`s`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1.0`** | `1,000` | `10 / 100` | `1,000` | **`+26.99`** | `115.2` | **`8.68`** | `1.84` | **`7.37`** |
| **`2.0`** | `2,000` | `20 / 200` | `500` | **`+30.00`** | `211.2` | **`4.73`** | `3.38` | **`13.52`** |
| **`5.0`** | `5,000` | `50 / 500` | `200` | **`+33.98`** | `499.2` | **`2.00`** | `7.99` | **`31.95`** |
| **`10.0`** | `10,000` | `100 / 1,000` | `100` | **`+36.99`** | `979.2` | **`1.02`** | `15.67` | **`62.67`** |

*Reality check:* With an ADC delivering `80–90 dB` dynamic SNR (`1 MSPS`) minus `-6 dB` dual-tone split, **`T_int = 2–5 ms`** theoretically exceeds `100 dB` per-channel white-noise SNR **even at `K=1`** — meaning **real-world bench SNR will be dominated by INA/Howland thermal noise, `R_contact` thermal noise (`√(4kTRΔf) ≈ 13 nV/√Hz` per `10 kΩ`), power-supply ripple, MUX charge injection, and physiological `1/f`/cardiac/respiratory drift**, NOT ADC quantization! At `T_int = 2 ms`, a `K=64` triage sweep takes **`13.5 s`** (`~4.7 fps` continuous monitoring at `K=1`!). Adding a `16-ch` `z_l` pre-scan (`~35 ms`) is negligible (`< 0.3%` overhead).

---

## 7. Concrete Recommendation (MTIC 2027 MVP vs Post-Competition v2)

1. **Recommended MVP Architecture (`GO` — Option C Scaled):**
   - **Excitation:** Dual-tone simultaneous `10 kHz + 100 kHz` DAC (`0.25–0.35 mA_rms/tone` inside `IEC NC`) → **2-op-amp buffered Improved Howland VCCS** (per `22838688`, `0.1%` matched thin-film resistors, `±12 V` to `±15 V` battery-isolated split rails + DC-blocking caps + `100 Ω` `R_sense` monitor per `21359298`).
   - **Switching:** **`±15 V` low-`C_off` HV MUX** (to select in Phase 4 bench BOM — avoid `CD74HC4067` / `ADG706` for `5 kΩ` compliance) **OR** `ADG1606` (`±8 V`) if `I_drive <= 0.24 mA_rms/tone`; add local unity-gain voltage-follower buffers inside the semi-rigid 2-ring shell (`G2a`: `z = 44/68 mm`, `8+8` indexed electrodes) to cut cable/MUX parasitic shunting.
   - **Acquisition & DSP:** **`AD8421`** (or `INA849`) → anti-alias filter → **`16-bit 1 MSPS` SAR ADC** (`ADS8860` / `MCP33131D-10`, check PDF SNR before PCB) → **`STM32H723`** (`550 MHz` DP-FPU, `~$14.72`) running integer-cycle simultaneous `10/100 kHz` coherent I/Q lock-in (`T_int = 2–5 ms`, `K = 16–64` for triage; `K = 1` continuous monitoring) + `z_l` pre-scan (`<= 2%` gate) + `TinyGN + CircCNN_tiny` (`~5.7 KiB` `ESTIMATED_INT8_BYTES`).
   - **Rough Core Electronics BOM Band (`APPROX_ESTIMATE_2026-12-27`, excl. PCB/enclosure/battery/shell):** **`~$80–160 USD`** (`STM32H7` + DAC + op-amps + `AD8421` + `16-bit ADC` + `4×` HV MUXes + isolated DC-DC + passives) — far below Farnham 2026's `$650.20` (which includes `$266` Artix-7 FPGA boards + `$146` `3× 15 MSPS` ADCs).
2. **Post-Competition v2 Upgrades:**
   - **Active electrode pods** (`INA`/buffer at each contact), **parallel 8–16 ADC channels** (cuts `K=64` scan from `13.5 s` to `~1.1 s`!), **licensed IEC 60601-1 ed. 3.2 compliance test**, and **cross-subject `P⊥` evaluation** (`Phase 3C`).
3. **Why NOT Option A (`AD5940`) or Option B (`MAX30009`) for the main `fdEIT` AFE:** Neither generates simultaneous `10+100 kHz` tones (violating our async jitter requirement) and neither has sufficient voltage compliance (`±0.6 V_pk`) for `1–5 kΩ` clinical dry/gel scalp contacts. Keep `AD5940`/`MAX30009` only as optional low-cost *reference* single-freq `tdEIT` bench comparators (e.g., matching Zenodo `18440110`).
4. **Immediate Next Verification Before PCB Freeze:** (i) Manually download & verify official PDFs for `AD8421` `100 kHz` CMRR, `MCP33131D-10` SNR, `ADG1406`/`ADG5406`/`TMUX6208` HV MUX options, and `MAX30009` noise; (ii) run LTspice sim of buffered Improved Howland + `±15 V` rails into `10.3 kΩ || 250 pF` at `10/100 kHz`; (iii) confirm licensed IEC 60601-1 ed. 3.2 limits before any human contact; (iv) execute **Phase 3C** cross-subject `P⊥` & localization check (`opp_unique_d8` vs `skip5_d6` vs `hybrid_full`).
