# Primary-Literature Dielectric Audit — Pathology Slots (`10/100 kHz`)

**Date:** `2026-12-27` | **Mode:** Read-only audit (`configs/`, `src/`, `eit_audit/progress.md`, and Git untouched)  
**Backing JSON:** [`results/pathology_lit_verification.json`](results/pathology_lit_verification.json) | **OA Cache:** `lit_cache/` (gitignored, `~9.6 MB`, `< 15 MB`)

> [!IMPORTANT]
> **Key Headline:** None of the three slots can be upgraded to `VERIFIED_PRIMARY_LITERATURE` at **both `10 kHz` and `100 kHz` in humans** from accessible primary sources. However, this audit closes three major ambiguities: (1) human GBM `σ` and `ε_r` magnitudes are anchored by `Rasool (2023)` (`200 kHz`, *ex vivo*, `n=204` measurements), (2) `vasogenic_edema = 0.118 S/m` traces to `Abboud et al. (2021)` at **`140 Hz`** (not `10–100 kHz`), while `0.71 S/m` in TTFields papers is an **unmeasured blood-plasma proxy**, and (3) `Yang et al. (2016)` `Fig 4a–d` (`ex vivo` rabbit clot, `37 °C`, `APPROX_DIGITIZED`) yields **`ε_r ≈ 3,994 → 3,320` (`cd`) / `4,386 → 3,852` (`4ab`)** (`10 → 100 kHz`), meaning the `5000.0` placeholder is **~25–51% high** and flat (`-2.7` to `-3.6 dB` amplitude impact on `fdEIT`).

---

## 1. Healthy Reference Anchors ([`configs/dielectric_params.json`](../../configs/dielectric_params.json))

| Tissue (Gabriel 1996c / IFAC App. C) | `σ(10k)` [S/m] | `ε_r(10k)` | `σ(100k)` [S/m] | `ε_r(100k)` | `σ(200k)`* [S/m] | `ε_r(200k)`* | `σ₁₀₀/σ₁₀` | `ε₁₀₀/ε₁₀` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `white_matter` | `0.069483` | `12,468` | `0.081846` | `2,108` | `0.086766` | `1,289` | `1.178` | `0.169` |
| `gray_matter` | `0.114870` | `22,241` | `0.133668` | `3,222` | `0.140637` | `2,010` | `1.164` | `0.145` |
| `blood` (fresh liquid) | `0.700038` | `5,248` | `0.702922` | `5,120` | `0.710338` | `4,925` | `1.004` | `0.976` |
| `csf` | `2.000` | `109` | `2.000` | `109` | `2.000` | `109` | `1.000` | `1.000` |

*\*Evaluated from the raw 4-pole Cole–Cole parameters in `configs/dielectric_params.json` (`10.1088/0031-9155/41/11/003`).*

---

## 2. Side-by-Side Comparison: Current Config vs Primary-Literature Evidence

| Slot | Current Config (`10 → 100 kHz`) | Primary-Lit Evidence (Exact Freq, Species, `n`, Temp) | Verdict on Current Config | Recommended Tag |
|---|---|---|---|---|
| **`glioblastoma`** | `σ`: `0.300 → 0.375` S/m (`+25.0%`, `4.32–4.58×` WM)<br>`ε_r`: `33,362 → 4,833` (`1.50×` GM) | **Rasool (2023)**, *ex vivo* human, **`200 kHz`**, RT (n.s. vs `35 °C`, `p=0.823`), `204` meas (`Table 2`: `n=39` GBM; text `54` pts — discrepancy noted): mean **`σ = 0.353 ± 0.133` S/m** (solid `0.369`, perinecrotic `0.260`, `p=0.0008`), mean **`ε_r = 3,897 ± 2,462`** (`1.94×` GM@`200k`; solid `4,383` = `2.18×`, perinecrotic `2,917` = `1.45×`; thesis unit typo `"Farad/m"`).<br>**Abboud (2021)**, *in vivo* human, **`140 Hz`**, `n=33` GBM: enhancing `5.0±1.0 Ω·m` (`0.200` S/m), necrotic `3.9±1.1 Ω·m` (`0.256` S/m).<br>**Latikka (2001)**, *in vivo* human, **`50 kHz`**, `n=9` mixed: tumors `2.30–9.70 Ω·m` (`0.103–0.435` S/m). | **`σ` magnitude:** **SUPPORTED**<br>**`ε_r` magnitude:** Plausible, slightly **understated** vs `200 kHz` solid GBM (`2.18×` vs `1.50×` GM)<br>**`10→100 kHz` `σ` slope:** **`UNVERIFIED`** | Keep `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK` |
| **`vasogenic_edema`** | `σ`: `0.118 → 0.123` S/m (`+4.2%`, `1.70–1.50×` WM)<br>`ε_r`: `12,468 → 2,108` (`1.00×` WM) | **Abboud (2021)**, *in vivo* human, **`140 Hz`**, `n=92`: WM in peritumoral edema **`8.5±1.6 Ω·m` (`0.118` S/m, `±1 SD [0.099, 0.145]`)** vs WM outside **`13.3±1.7 Ω·m` (`0.075` S/m; `1.56×` ratio)**.<br>**Lok (2023)** (`PMC9723310`): `0.71` S/m is a **blood-plasma modeling proxy**, NOT a tissue measurement.<br>**Yang (2016)** (`APPROX_DIGITIZED`, *ex vivo* rabbit, `37 °C`, `n=10`): photothrombotic **cytotoxic/ischemic GM** lesion `σ = 0.127–0.128 → 0.144–0.146` S/m (`+14.2%`), `ε_r = 17,903–19,615 → 2,973–3,360` (**`−20%` vs normal GM** — do NOT conflate with vasogenic WM edema!). | **`0.118` S/m origin:** Traced to **`140 Hz`** human WM edema (NOT `10–100 kHz`!)<br>**`ε_r` & `10→100 kHz` dispersion:** **`UNVERIFIED`** | Keep `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK` (add `140 Hz` note) |
| **`hemorrhage.clotted_blood_yang2016`** | `σ`: `0.07942 → 0.07942` S/m (flat)<br>`ε_r`: `5,000 → 5,000` (flat, `PARAMETRIC_PLACEHOLDER`) | **Yang (2016)** (`PMC5134601`, `APPROX_DIGITIZED` Fig 4a–d, `300 DPI`), *ex vivo* rabbit ICH retracted clot (`~280 mm³`, `~40 min` in vivo, `<15 min` post-mortem), `37 °C`, `n=10`:<br>• `10 kHz`: `σ = 0.0782–0.0797` S/m (`SD [0.063, 0.094]`), **`ε_r = 3,994 ± 116` (`cd`) / `4,386 ± 676` (`4b`)**<br>• `50 kHz`: `σ = 0.0792–0.0808` (`Yang 2017 Table 1`: **`0.07942`** exact), `ε_r = 3,448–3,498`<br>• `100 kHz`: `σ = 0.0809–0.0827` (`+3.5–3.8%`), **`ε_r = 3,320 ± 13` (`cd`) / `3,852 ± 68` (`4b`, `SD [2,771, 3,919]`)**<br>**Fuse (2015)** (`bovine`, RT): normalized `ε'*` only (rises with clot volume/RBC density over `100 kHz–1 MHz`).<br>**Takamatsu (2022)** (`human`, paywalled abstract): "small" `σ` shift on coagulation (likely un-retracted serum-retained blood vs retracted clot). | **`σ` magnitude:** **SUPPORTED** (retracted rabbit clot)<br>**`ε_r = 5,000` flat:** **~25–51% OVERSTATED** and misses `-12% to -17%` dispersion; order of magnitude (`~10³`) is right.<br>**Human clot `ε_r`:** **`UNVERIFIED`** | Keep `PARAMETRIC_PLACEHOLDER` until human check (or test `APPROX_DIGITIZED` rabbit bracket in sensitivity sweeps) |

### Verification Note on `Yang (2016) Fig 4` Digitization

- `Yang 2016 Fig 4c/d` y-axis prints `(Ωcm)`, **but the plotted values are `Ω·mm` (`10×` axis-label typo)**. Converting by `1000` matches `Yang 2017 Table 1` (`50 kHz`) to **`0.28%`** (`WM: 0.1179 vs 0.1183`), **`0.35%`** (`GM: 0.1722 vs 0.17281`), and **`0.28%`** (`clot: 0.0792 vs 0.07942`).
- Cross-checking digitized `ε_r` against `Gabriel (1996c)` `Table 1`: `WM` `13,859 vs 12,468` (`10 kHz`, `+11%`) and `2,231–2,406 vs 2,108` (`100 kHz`, `+6–14%`); `GM` `21,357 vs 22,241` (`10 kHz`, `−4.0%`) and `2,871 vs 3,222` (`100 kHz`, `−10.9%`).
- `±1 px` digitization precision for `clotted_blood` `ε_r`: `±116` (`10 kHz`) / `±13` (`100 kHz`) from `4c/d`, much tighter than `4b` (`±676` / `±68`).

---

## 3. Qualitative Impact on `G2a opp_unique_d8` `30 mm` Targets

Analytical single-sphere Maxwell–Wagner polarizability proxy `ΔC = C(100 kHz) − C(10 kHz)` with `C = (γ − γ_bg)/(γ + 2γ_bg)` (NOT a 3D FVM rerun; baseline `comp3d` `G2a opp_unique_d8` `30 mm center`: `hem_clot† = 0.04443%` [`67.05 dB` @ `0 dB`], `GBM*_disp = 0.01798%` [`74.90 dB`], `edema* = 0.01893%` [`74.46 dB`]):

| Case (vs Gabriel WM) | `\|ΔC_WM\|` | Phase (`∠ΔC_WM`) | `Δ` vs Current Config | Qualitative Impact on `G2a opp_unique_d8` `30 mm` |
|---|---:|---:|---:|---|
| `hem_clot` current (`ε_r=5000` flat, `σ=0.07942`) | `0.0964` | `+114.5°` | `0.00 dB` | Reference (`0.04443%`, `67.05 dB` @ `0 dB`) |
| `hem_clot` `Yang 2016 cd` (`0.0782/3994 → 0.0809/3320`) | `0.0641` | `+125.8°` | **`−3.54 dB`** | Phase flip **preserved**; est. **`~0.0295%` (`~70.6 dB` @ `0 dB`)** |
| `hem_clot` `Yang 2016 4ab` (`0.0797/4386 → 0.0827/3852`) | `0.0705` | `+119.4°` | **`−2.72 dB`** | Phase flip **preserved**; est. **`~0.0325%` (`~69.8 dB` @ `0 dB`)** |
| `GBM` current disp (`0.300→0.375`, `1.5×` GM `ε_r`) | `0.0206` | `−29.9°` | `0.00 dB` | Reference (`0.01798%`, `74.90 dB` @ `0 dB`) |
| `GBM` `Rasool` WM-matched (`0.300→0.353`, `+17.7%`) | `0.0085` | `−99.9°` | **`−7.69 dB`** | **Severe cancellation** if GBM dispersion matches WM/GM! |
| `GBM` flat (`0.369` solid / `0.375` / `0.260` perinec.) | `0.0519–0.0585` | `−171.5° to −174.1°` | **`+8.03 to +9.07 dB`** | **Large boost + phase flip** (`−30° → −173°`) if flat! |
| `edema` current (`0.118→0.123`, WM `ε_r`) | `0.0462` | `−177.3°` | `0.00 dB` | Reference (`0.01893%`, `74.46 dB` @ `0 dB`) |
| `edema` plasma proxy (`0.71` flat, WM `ε_r`) | `0.0377` | `−163.9°` | `−1.77 dB` | Small `fdEIT` change (saturation); huge `tdEIT` jump |
| `ischemic/cytotoxic` `Yang 2016 cd` (**vs GM**) | `0.0081` | `+136.5°` | — | **`~5.7×` weaker** than vasogenic WM bracket (different entity!) |

---

## 4. Paywalled & Unverified Gaps (`NEEDS_MANUAL_CITATION_CHECK`)

1. **Human GBM `10` & `100 kHz` spectra:** `Rasool (2023)` tabulates `200 kHz` only (no `10/100 kHz` despite `20 Hz–1 MHz` LCR sweep); `Proescholdt et al. (2019, 2023)` *Neuro-Oncology* abstracts lack numerical tables; `Abboud et al. (2021)` (`10.1016/j.brs.2021.08.023`, Elsevier, **`140 Hz`**) and `Latikka et al. (2001)` (`50 kHz`, IOP) are paywalled; `Lu et al. (1992)` measures `5–500 MHz`.
2. **Human vasogenic edema `10` & `100 kHz` `σ`/`ε_r`:** `Abboud et al. (2021)` full text is paywalled (`140 Hz`, no `ε_r`); `McCann et al. (2019)` (`PMC6708046`) has `0` edema and `0` clot/hemorrhage entries; `Lok et al. (2023)` (`0.71 S/m`) is an unmeasured blood-plasma proxy.
3. **Human retracted ICH clot `10` & `100 kHz` `σ`/`ε_r`:** `Yang et al. (2016)` is *ex vivo* **rabbit** (`APPROX_DIGITIZED`); `Takamatsu et al. (2022)` (`10.1002/tee.23549`, Wiley) is paywalled and covers untreated fresh human whole blood (coagulation protocol / retraction state unverified).
4. **No `3D FVM` rerun performed:** Impact estimates in §3 use a single-sphere Maxwell–Wagner dipole proxy. Update `configs/dielectric_params.json` only after explicit review (and consider adding a `hem_clot_yang2016_approx` sensitivity bracket alongside `5000.0` before `#4B`).
