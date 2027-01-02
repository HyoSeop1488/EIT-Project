# Design — QUICK-EIT Prototype Display (Locked v6, Tokenized)

## Context

This document captures the **locked v6** design specification for `design-research-and-figcraft`, implemented and tokenized live in `App/design/quick-eit-base-layout.figcraft` (Page 1: `8` `QUICK-EIT_v6_*` frames + untouched `ui.shadcn.com_` reference node `[88]`; Page 2: `Components`).

**Current Gate:** Pre-Gate A visual & spec lock. **No application code** (`App/backend/`, `App/frontend/`, `App/tests/`) has been written yet.

## Evolution from i1 Draft (`D1`–`D8`) to Locked v6

Earlier `i1` decisions proposed a light TFT (`#F4F6F7`), dual `Heat / Grid` toggle, `SOURCE` bezel panel, `S0`–`S7` indexing, and a `D5-A` ratio gauge (`vs Cal. th`). User reviews (`v2`–`v6`) superseded those with a calmer, doctor- and patient-ready dark hardware display:

| Dimension | Locked v6 Decision | Rationale |
|---|---|---|
| **Palette & Housing** | `B1` Soft Charcoal bezel (`#262626`/`#171717`/`#404040`) + `#0A0A0A` dark TFT (sampled from `ui.shadcn.com_` node `[88]`) | Eliminates white-bezel glare around the dark display; monochrome restraint avoids SaaS/AI slop. |
| **Display Aspect** | `480×320` (`3:2` logical TFT) inside `680×416` outer chassis | Clean room for 8-sector ring + 4 compact readout cards + right hardware keycap; no final panel/MCU BOM claimed. |
| **Visual Mode** | **Single `Grid` (8-Sector Colored Ring) only** | Removes `Heat` false-precision ambiguity on coarse 8-sector EIT; cleaner for both doctors and patients. |
| **Sector Indexing** | **`S1`–`S8`** (`display_sector = sec8 + 1`, CCW from `0° / E1`) | Human 1-based numbering matching `S1` (`0°–45°`) and `S3` (`90°–135°`); `Orientation unverified` kept outside ring. |
| **Readout Gauge** | **`F1` `ΔL` Margin Band (`pw[-3.0, +6.0]`)** — **no ratio `×` or `%`** | Avoids `47.4×` threshold ceiling bias (`1.93×` cranial vs `91.54×` thigh) and `%` saturation / prosecutor's fallacy. |
| **Typography** | `App/Pix32.ttf` (`UPM 1200`), native `12 px` (`1×`) / `24 px` (`2×`), selective uppercase | Razor-sharp pixel grid; `0` lowercase `g`/`p`/`q` eliminates `g→9` / `p→P` glyph quirks. |
| **Scan Area Copy** | Uppercase **TA2 / FIPAT** (`REGIO FEMORALIS`, etc.) | Clinically precise anatomical terminology fitting cleanly inside `Card/ScanArea`. |
| **Honesty Split (`§5`)** | In-frame `PROTOTYPE · NON-CLINICAL` + **external essay caption** with full `§5` tags & raw numbers | Keeps device legible to patients/doctors while preserving full scientific transparency in essays. |
| **CVD-Safe Pair** | `#38BDF8` solid (`HIGHER COND.`) vs `#F97316` hatched (`LOWER COND.`) | Dark-safe contrast (`>= 7.06:1` vs `#0A0A0A`) + diagonal `#0A0A0A` hatch guarantees grayscale print separation. |
| **Runtime States** | **8 frames** (`Standby`, `NoAnomaly`, `Borderline`, `AnomalyResistive`, `AnomalyConductive`, `OverflowCap`, `SensorFault`, `InvalidCal`) | Explicitly covers borderline `NEAR LIMIT` band, overflow clamp, loose-contact fault, and invalid calibration. |

## MCP Design References Used (Read-Only)

- **`shadcn/ui` theming convention** (`ui.shadcn.com`, verified via `search_web` + `shadcn` MCP metadata `view_items_in_registries` for `@shadcn/button`, `@shadcn/badge`, `@shadcn/progress` — no `components.json` created): informed semantic `surface`/`foreground` Variable pair naming (`--background`, `--foreground`, `--card`, `--muted`, `--muted-foreground`).
- **`21st.dev` MCP (`find` read-only — zero `create`, zero unlocks spent):**
  - `interfaces-badge` (`id 11844`) & `heroui-chip` (`id 13844`) — variant/status taxonomy.
  - `nsui-progress-hatch` (`id 52131`) & `staged-progress-bar` (`id 37549`) — hatched engineering meter & named-zone bar structure.
  - `ericts-status-button` (`id 49611`) — idle/active/fault action-button state taxonomy.
  - `darkmatter` theme — dark neutral layering reference.
- Zero external assets overrode locked v6 hexes, `Pix32.ttf` `12/24 px`, copy, layout, or `F1` `ΔL` bar math.

## Semantic Variables (`quick-eit` Collection, `dark` Mode — `27` Total)

All `1,066` fill, stroke, uniform `cornerRadius`, and `fontSize` bindings across the 8 frames reference this single collection (`codeSyntax.WEB` CSS custom properties baked into FigCraft):

| Group | Variable Name | Value | CSS (`WEB`) | Primary Usage |
|---|---|---|---|---|
| Color | `color/background` | `#0A0A0A` | `--background` | TFT bg, ring void, bar track, hatch strokes |
| Color | `color/foreground` | `#E5E5E5` | `--foreground` | Primary UI text, `Start`/`Stop`/`Fault` button `▷` icon |
| Color | `color/foreground-peak` | `#FCFCFC` | `--foreground-peak` | Peak hero text, `LIMIT` tick, `E1` tick, anomaly banner |
| Color | `color/foreground-secondary` | `#D4D4D4` | `--foreground-secondary` | Legend labels, `Type_Sub`, `E1` label |
| Color | `color/card` | `#171717` | `--card` | TFT cards, status banner background |
| Color | `color/card-border` | `#262626` | `--card-border` | Card hairlines, banner divider, inactive sector fill |
| Color | `color/surface-elevated` | `#1E1E1E` | `--surface-elevated` | `NEAR` band background, idle skirt |
| Color | `color/muted` | `#525252` | `--muted` | Inactive sector stroke, bar border, inner tick, `Locked` button `▷` icon |
| Color | `color/muted-foreground` | `#A3A3A3` | `--muted-foreground` | Muted labels, `Ready`/`NO CAL`, footer (`>=6.0:1`) |
| Color | `color/chassis` | `#262626` | `--chassis` | `B1` outer hardware bezel housing |
| Color | `color/chassis-recess` | `#171717` | `--chassis-recess` | TFT recess frame, button seat, footer strip |
| Color | `color/chassis-border` | `#404040` | `--chassis-border` | Outer bezel, recess, button seat, footer hairline |
| Color | `color/control-surface` | `#404040` | `--control-surface` | Active `Stop` / `Fault` keycap fill |
| Color | `color/control-idle` | `#2E2E2E` | `--control-idle` | Idle `Start` keycap fill |
| Color | `color/control-locked` | `#1E1E1E` | `--control-locked` | Locked `InvalidCal` keycap fill |
| Color | `color/control-skirt` | `#282828` | `--control-skirt` | Active keycap bevel skirt |
| Color | `color/control-border` | `#737373` | `--control-border` | Keycap border, inactive icon, `BELOW` fill, `NEAR` notch |
| Color | `color/status-active` | `#4ADE80` | `--status-active` | `● SCANNING` dot & active keycap LED |
| Color | `color/status-warning` | `#F0B100` | `--status-warning` | Amber alert triangle, `NEAR LIMIT`, `NO DATA`, `FAULT`/`NO CAL` |
| Color | `color/anomaly-conductive` | `#38BDF8` | `--anomaly-conductive` | `HIGHER COND.` solid fill & legend swatch |
| Color | `color/anomaly-resistive` | `#F97316` | `--anomaly-resistive` | `LOWER COND.` hatched fill & legend swatch |
| Number | `radius/xs` / `sm` / `md` / `lg` | `1` / `4` / `8` / `12` | `--radius-*` | Alert bang (`1`), TFT/track/pill (`4`), cards/keycap (`8`), chassis/footer (`12`) |
| Number | `font/size-sm` / `lg` | `12` / `24` | `--text-pix-*` | Native `Pix32` `1×` and `2×` grid sizes |

*(Note: non-uniform bottom-only footer radius `[0, 0, 12, 12]` remains un-aliased to preserve exact pixel parity.)*

## Reusable FigCraft Components (`Page 2: Components` — `7` Units / `22` Variants / `56` Instances)

| Component / Set | Type | Variants / Props | Instances (Page 1) |
|---|---|---|---|
| **`ChassisFooter`** | Single (`680×36`) | — | `8` (`PROTOTYPE · NON-CLINICAL`) |
| **`Card/ScanArea`** | Single (`224×44`) | Text `Value` | `8` (`REGIO FEMORALIS`) |
| **`BezelStatus`** | Set (`4` variants) | `State=Ready \| Scanning \| Fault \| NoCal` | `1 + 5 + 1 + 1 = 8` |
| **`Button/StartStop`** | Set (`4` variants) | `State=Start \| Stop \| Fault \| Locked` (centered `▷` icon + top-right LED; no text label, `|`, or `□`) | `1 + 5 + 1 + 1 = 8` |
| **`StatusBanner`** | Set (`4` variants) | `State=Ready \| NoAnomaly \| PossibleAnomaly \| Anomaly`; text `Title` | `1 + 1 + 1 + 5 = 8` |
| **`Card/Location`** | Set (`3` variants) | `Tone=Muted \| Resistive \| Conductive`; text `Value` | `4 + 3 + 1 = 8` |
| **`Card/Type`** | Set (`5` variants) | `Kind=Standby \| None \| Resistive \| Conductive \| Error`; text `Value`, `Sub` | `1 + 1 + 3 + 1 + 2 = 8` |

*(Intentional exception: `Zone_Ring_Card` and `Card_Score` remain variable-bound frames directly on Page 1 so clipped hatch vectors, arc geometries, and dynamic `ΔL` fill widths stay exact without fragile nested overrides. Unifying `StatusBanner` `State=Anomaly` also propagated `radius/xs = 1 px` onto `SensorFault`/`InvalidCal`'s exclamation stem/dot — `24 px` diff strictly inside the `4×18 px` glyph.)*

## `F1` `ΔL` Margin Band Formula (`Card_Score`, `200 px` Track)

Given raw model probability `s ∈ (0, 1)` and calibrated threshold `th_val` (`W3a_wn_q95_max`):

1. **Invalid Guard:** If `th_val <= 0` or `s`/`th_val` is non-finite -> enter `INVALID CAL.` (`bar_w = 0`, locked keycap).
2. **Logit Margin:** `ΔL = logit(s) − logit(th_val)`.
3. **Piecewise Track Position (`pw[-3.0, +6.0]`, `w_track = 200 px`):**
   - If `ΔL <= 0.0`: `w_px = 100 * clamp((ΔL + 3.0) / 3.0, 0.0, 1.0)` (`−3.0 → 0 px`, `0.0 → 100 px / 50%`)
   - If `ΔL > 0.0`: `w_px = 100 + 100 * clamp(ΔL / 6.0, 0.0, 1.0)` (`NEAR [0.0, +1.5) → 100..125 px`, `MAX >= +6.0 → 200 px` + `>` chevron)
4. **Why `F1` instead of `D5-A` ratio `×` or `%`:**
   - `max_ratio = 1 / th_val` spans `47.4×` (`1.93×` on `cranial_ring opp_unique_d8`, `th=0.518141` vs `91.54×` on `thigh_ring skip5_d6`, `th=0.010924`).
   - Raw `sigmoid%`, conformal `(1−p)%`, and posterior `P(anomaly|x)%` fail calibration honesty under bimodal outputs, small null sets (`n_va_null = 64`), and `1.5×–2.0×` white-noise shifts.

### Locked v6 State Matrix (`8` Frames)

| Frame | Header Dot / Label | Banner | `TYPE` / `LOC` | `SIGNAL` (`ΔL → w_px`) | Button |
|---|---|---|---|---|---|
| `Standby` | `○ Ready` | `READY TO SCAN` | `None` / `—` | `—` (`0 px` hidden) | `Start` (`▷`, hollow LED) |
| `NoAnomaly` | `● SCANNING` (`#4ADE80`) | `NO ANOMALY DETECTED` | `None` / `—` | `BELOW LIMIT` (`−1.50 → 50 px` `#737373`) | `Stop` (`▷`, `#4ADE80` LED) |
| `Borderline` | `● SCANNING` (`#4ADE80`) | `POSSIBLE ANOMALY` | `Resistive` / `S1` | `NEAR LIMIT` (`+0.75 → 113 px` hatched) | `Stop` (`▷`, `#4ADE80` LED) |
| `AnomalyResistive` | `● SCANNING` (`#4ADE80`) | `ANOMALY DETECTED` | `Resistive` / `S1` | `ABOVE LIMIT` (`+4.50 → 175 px` hatched) | `Stop` (`▷`, `#4ADE80` LED) |
| `AnomalyConductive` | `● SCANNING` (`#4ADE80`) | `ANOMALY DETECTED` | `Conductive` / `S3` | `ABOVE LIMIT` (`+3.30 → 155 px` solid) | `Stop` (`▷`, `#4ADE80` LED) |
| `OverflowCap` | `● SCANNING` (`#4ADE80`) | `ANOMALY DETECTED` | `Resistive` / `S1` | `ABOVE LIMIT` (`>=+6.0 → 200 px` + `>`) | `Stop` (`▷`, `#4ADE80` LED) |
| `SensorFault` | `■ FAULT` (`#F0B100`) | `CONTACT FAULT` | `Fault` / `—` | `NO DATA` / `CHECK ELECTRODES` (`0 px`) | `Fault` (`▷`, `#F0B100` LED) |
| `InvalidCal` | `□ NO CAL` (`#F0B100`) | `CALIBRATION ERROR` | `Error` / `—` | `INVALID CAL.` / `LIMIT INVALID` (`0 px`) | `Locked` (dim `▷`, hollow `#F0B100` LED) |

*(Note: illustrative values `ΔL = +4.50`, `+3.30`, `+0.75`, `−1.50` sit visually separated across each band and must be flagged `MOCKUP_ILLUSTRATIVE` in external essay captions.)*

## TA2 Anatomical Scan-Area Mapping

| Pipeline Key | Uppercase TA2 Label (`SCAN AREA`) |
|---|---|
| `thigh_ring` | `REGIO FEMORALIS` |
| `calf_ring` | `REGIO CRURALIS` |
| `forearm_ring` | `REGIO ANTEBRACHII` |
| `thorax_ring` | `REGIO THORACIS` |
| `cranial_ring` | `REGIO CRANII` |

## Hardware & Print Implementation Notes

- **`RGB565` even-`g6` rounding:** On physical 16-bit TFT panels, 8-bit dark grays (`#171717`, `#1E1E1E`, `#262626`, `#282828`, `#2E2E2E`) quantize unevenly across `5-6-5` channels (`g6` has twice the resolution of `r5/b5`), risking faint green/magenta tinting or collapsed contrast steps. Audit quantized `RGB565` values before embedded flashing.
- **Essay print width (`>= 170 mm`):** Render 2-column multi-frame grids at `>= 170 mm` width so `12 px` `Pix32` text and `#0A0A0A` diagonal hatches remain crisp in grayscale print.
- **Pre-existing micro-notes kept as-is (per v6 lock):** `design.audit` flags `55 low` items (`30` `color.border-opacity`, `17` `copy.trailing-period`, `8` `token.hardcoded-number`), `0 high`, `0 medium`, `score 73.0`.

## Pipeline & Data Caveats (Verified Read-Only)

- **Actual `ring_g2a` `.npz` provenance** (`allow_pickle=False`):
  - `cranial_ring` (`opp_unique_d8`, `skip5_d6`): `SAH262_REAL_3D_HEAD|ITIS_V5_0_MW_BORN`
  - `thorax_ring` (`opp_unique_d8`, `skip5_d6`): `ZENODO_11047831_TORSO_MSH|ITIS_V5_0_MW_BORN`
  - `calf_ring`, `thigh_ring`, `forearm_ring` (`opp_unique_d8`, `skip5_d6`): `BODYPARTS3D_{CALF,THIGH,FOREARM}|ITIS_V5_0_MW_BORN`
- **Coordinate convention:** `eidors_pipeline/generate_gate0_dual.py` `L385-387` computes 0-indexed `sector8` CCW from `0.0°` (`idx 0 = 0°`); display maps `display_sector = sec8 + 1` (`S1`–`S8`).
- **Unapplied synthetic perturbations:** `afe_gain1/2` and `d_th`/`d_z` are not applied to `V10_o`/`V100_o`/`V10_s`/`V100_s` (only `cm_scale` and white noise are applied).
- **No saved model weights on disk:** `eidors_pipeline/run_gate0_dual_eval.py` retrains from scratch (`epochs=65`, `batch_size=32`, `lr=4e-3`, `seed=42`). Single-frame `.csv`/`.json` uploads require `V_ref_10k`, `V_ref_100k`, `protocol`, and `anatomy` context.
- **Verified footprint string (external essay caption):** `1.68 KiB (1,716 B) ESTIMATED_INT8_BYTES · 14,944 MACs · W3a +0 B / +0 MACs` (excludes SRAM activation buffers and MCU runtime overhead).
