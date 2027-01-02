# App Requirements Specification (`app_requirements_specification.md`)

**Project:** QUICK-EIT — Prototype Device UI (`ring_g2a` TinyML Pipeline Wrapper)  
**Status:** Locked v6 Design Specification (Tokenized in FigCraft; Pre-App-Code Gate A)  
**Repository Baseline:** `feat/prototype-app` (`HEAD: 9d4bd95`, `CircCNN_shared_H8` with opt-in `B1_w15` + `W3a_wn_q95_max`)

> **Disclaimer:** This application is a **prototype created for essay presentation, visual demonstration, and offline pipeline validation**. It is **not** intended for immediate clinical use, live patient diagnosis, or direct production deployment. All underlying metrics originate from local simulation (`SANDBOX_SINGLE_GEOMETRY`, `NON_CLINICAL_PHANTOM`, `SIMULATED_INT8_EVAL`, `ESTIMATED_INT8_BYTES`, `MCU_NOT_YET_TESTED`).

---

## 1. Objective & Scope

Wrap the existing QUICK-EIT `ring_g2a` TinyML pipeline (electrode measurement inputs -> preprocessing / `P⊥` / `rho_perp` -> `CircCNN_shared_H8` inference -> calibrated `W3a_wn_q95_max` decision) into **one cohesive, minimal prototype application** intelligible to **both doctors and patients** — not engineers.

- **In-Scope:**
  - Single-screen embedded medical-instrument UI (`680×416` outer hardware bezel housing a `480×320` `3:2` logical dark TFT).
  - **Single visual mode:** Low-resolution colored **8-Sector Ring (`Grid`, `S1`–`S8`)** with `display_sector = sec8 + 1` (CCW from `0° / E1`).
  - Compact plain-language readouts (`TYPE`, `LOCATION`, `SIGNAL`, `SCAN AREA`) paired with `8` explicit runtime states.
  - Replay/upload input flow behind a clean `FrameSource` adapter (`FileReplaySource` + future `SerialStreamSource` slot) — acquisition controls stay outside the patient/doctor-facing minimal bezel mockup unless enabled for future app playback mode.
- **Out-of-Scope:**
  - `breast_planar`, all `*_planar` pairs (`calf_planar`, `thigh_planar`, `forearm_planar`), and `thorax_hr.npz`.
  - Multi-page dashboards, user auth, cloud backend, or SaaS-style web chrome.
  - Dual `Heat / Grid` toggle (removed in v2+; single `Grid` 8-sector view locked).
  - High-resolution CT/MRI-like reconstruction imagery.
  - Live hardware driver/BLE/firmware integration (kept future-ready via adapter interface).
  - Application code (`App/backend/`, `App/frontend/`) until Gate A approval.

---

## 2. Platform, Palette & Typography (Locked v6)

- **Aesthetic & Geometry:** Minimalist monochrome hardware aesthetic anchored to sampled `ui.shadcn.com` dark neutrals — `B1` Soft Charcoal outer bezel (`#262626` housing, `#171717` recess/footer/button seat, `#404040` hairlines) framing a `#0A0A0A` TFT display (`480×320` logical, `3:2`, `radius/sm = 4 px`, cards `radius/md = 8 px`, outer chassis `radius/lg = 12 px`).
- **Color Palette (CVD-Safe & Grayscale-Safe):**
  - Neutrals: `#0A0A0A` (background), `#171717` (card), `#1E1E1E` (elevated `NEAR` band), `#262626` (card border / inactive sector), `#525252` (bar border / sector dividers), `#A3A3A3` (muted text, `>= 6.0:1` vs `#262626`, `7.11:1` vs `#171717`, `7.85:1` vs `#0A0A0A`), `#D4D4D4` (secondary), `#E5E5E5` (primary), `#FCFCFC` (peak hero / `LIMIT` tick).
  - Anomaly class pair (mandatory non-color cue): **`#38BDF8`** (`HIGHER COND.` / `Conductive`, solid fill) vs **`#F97316`** (`LOWER COND.` / `Resistive`, diagonal `#0A0A0A` hatch fill).
  - Status indicators: `#4ADE80` (`● SCANNING` dot & active keycap LED; hollow ring `○ Ready` in standby), `#F0B100` (amber alert triangle, `POSSIBLE ANOMALY`, `NEAR LIMIT`, `NO DATA`, `FAULT` / `NO CAL`).
- **Typography:** `App/Pix32.ttf` (`UPM 1200`), strictly native integer pixel sizes **`12 px` (`1×`)** and **`24 px` (`2×`)**, with selective uppercase across labels so **zero** lowercase `g`, `p`, or `q` appear in any rendered text node. (Keep `App/Pix32.ttf` uncommitted.)
- **Color/Print Considerations:** Check `RGB565` even-`g6` quantization rounding when porting to physical MCU TFT panels; target `>= 170 mm` 2-column print width for essay figures containing multi-frame grids so `12 px` `Pix32` text and diagonal hatches remain sharp.

---

## 3. Anomaly Visualization & Readouts (Single `Grid` Mode)

- **8-Sector Colored Ring (`Grid` only):**
  - Discrete 8-wedge cross-section labeled **`S1`–`S8`** (`display_sector = sec8 + 1`, where `sec8` is 0-indexed CCW from `0° / E1`: `S1 = 0°–45°`, `S3 = 90°–135°`).
  - Orientation micro-label **`Orientation unverified`** below legend swatches; no unverified `Anterior`/`Posterior`/`L`/`R` labels.
  - Legend keys with vector swatches: `HIGHER COND.` (solid `#38BDF8`) and `LOWER COND.` (hatched `#F97316`).
- **Side-by-Side Compact Readouts (Doctor & Patient Copy):**
  - **Status Banner:** `READY TO SCAN`, `NO ANOMALY DETECTED`, `POSSIBLE ANOMALY`, `ANOMALY DETECTED`, `CONTACT FAULT`, or `CALIBRATION ERROR`.
  - **`TYPE`:** `None` (`NO SIGNAL` / `WITHIN LIMIT`), `Resistive` (`LOWER COND.` + hatched swatch), `Conductive` (`HIGHER COND.` + solid swatch), `Fault` (`CHECK BELT`), or `Error` (`RE-CALIBRATE`).
  - **`LOCATION`:** Dominant sector (`S1`–`S8`) **only** — no sector confidence `%` inside device — or `—` when idle/no-anomaly/fault/invalid.
  - **`SIGNAL` (`F1` `ΔL` margin band, no ratio `×` or `%`):**
    - Logit margin `ΔL = logit(s) − logit(th_val)` mapped piecewise on the `200 px` track (`pw[-3.0, +6.0]`):
      - `ΔL <= 0.0`: `w_px = 100 * clamp((ΔL + 3.0) / 3.0, 0, 1)` (`LIMIT` anchored at exact `100 px / 50%`)
      - `ΔL > 0.0`: `w_px = 100 + 100 * clamp(ΔL / 6.0, 0, 1)` (`NEAR [0.0, +1.5)` = `25 px`; `MAX >= +6.0` = `200 px` + `>` chevron)
    - Hero text: `—`, `BELOW LIMIT`, `NEAR LIMIT`, `ABOVE LIMIT`, `NO DATA`, or `INVALID CAL.`.
    - Why no ratio `×` or `%`: `max_ratio = 1 / th_val` spans `47.4×` (`1.93×` on `cranial_ring` vs `91.54×` on `thigh_ring`), and raw/conformal `%` variants suffer saturation and prosecutor's fallacy under small null sets (`n_va_null = 64`) and `1.5×–2.0×` white-noise shift.
  - **`SCAN AREA` (uppercase TA2/FIPAT):** `REGIO FEMORALIS` (`thigh_ring`), `REGIO CRURALIS` (`calf_ring`), `REGIO ANTEBRACHII` (`forearm_ring`), `REGIO THORACIS` (`thorax_ring`), `REGIO CRANII` (`cranial_ring`).
- **8 Runtime States (All Tokenized in FigCraft):**
  1. `QUICK-EIT_v6_Standby` (`○ Ready`, `Button/StartStop` `State=Start`: centered `▷` + hollow LED)
  2. `QUICK-EIT_v6_NoAnomaly` (`● SCANNING`, `BELOW LIMIT`, `ΔL = −1.50 → 50 px`, `State=Stop`: `▷` + `#4ADE80` LED)
  3. `QUICK-EIT_v6_Borderline` (`● SCANNING`, `POSSIBLE ANOMALY`, `NEAR LIMIT`, `ΔL = +0.75 → 113 px`, `State=Stop`: `▷` + `#4ADE80` LED)
  4. `QUICK-EIT_v6_AnomalyResistive` (`● SCANNING`, `S1` hatched `#F97316`, `ABOVE LIMIT`, `ΔL = +4.50 → 175 px`, `State=Stop`: `▷` + `#4ADE80` LED)
  5. `QUICK-EIT_v6_AnomalyConductive` (`● SCANNING`, `S3` solid `#38BDF8`, `ABOVE LIMIT`, `ΔL = +3.30 → 155 px`, `State=Stop`: `▷` + `#4ADE80` LED)
  6. `QUICK-EIT_v6_OverflowCap` (`● SCANNING`, `S1` hatched, `ABOVE LIMIT`, `ΔL >= +6.0 → 200 px` + `>` chevron, `State=Stop`: `▷` + `#4ADE80` LED)
  7. `QUICK-EIT_v6_SensorFault` (amber `FAULT`, `CONTACT FAULT`, `CHECK ELECTRODES`, `State=Fault`: `▷` + `#F0B100` LED)
  8. `QUICK-EIT_v6_InvalidCal` (amber hollow `NO CAL`, `CALIBRATION ERROR`, `LIMIT INVALID`, `State=Locked`: dim `▷` + hollow `#F0B100` LED)

---

## 4. Input Flow & Pipeline Integration

- **Architecture (unchanged):** Primary = **Offline Replay / File Upload (`.npz` / `.csv` / `.json`)** behind a `FrameSource` interface (`FileReplaySource` + future `SerialStreamSource` placeholder). Single-frame `.csv`/`.json` uploads require `V_ref_10k`, `V_ref_100k`, `protocol`, and `anatomy` context.
- **Model & Configuration:** `CircCNN_shared_H8` with opt-in `B1_w15` (`ci_clip_abs=1.2`, `use_rho_perp=True`, `rho_clip=5.0`, `w_2cls=1.5`) and `W3a_wn_q95_max` (`max(conformal_95(va_null), Q_0.95(wn_cal[n=500]))`).
- **Two-Tier Scientific Honesty Split (`AGENTS-App.md` §5):**
  - **On-device outer chassis footer:** `PROTOTYPE · NON-CLINICAL` (keeps UI uncluttered for doctors/patients).
  - **Mandatory external essay caption** accompanying every exported figure: full `§5` tags (`SIMULATED_INT8_EVAL`, `NON_CLINICAL_PHANTOM`, `MCU_NOT_YET_TESTED`, `SANDBOX_SINGLE_GEOMETRY`), footprint (`1.68 KiB (1,716 B) ESTIMATED_INT8_BYTES · 14,944 MACs · W3a +0 B / +0 MACs`), underlying raw `ΔL` / `score` / `th_val` values, `1.93×` vs `91.54×` ratio-ceiling note, and illustrative mockup disclosure where sample values are shown.

---

## 5. Acceptance Criteria (Done When)

- [x] Locked v6 visual layout across all 8 runtime states (`App/design/quick-eit-base-layout.figcraft`), verified at `2×` PNG + grayscale.
- [x] `27` semantic Variables (`quick-eit` collection, `dark` mode, `codeSyntax.WEB` CSS custom properties) and `7` reusable Components (`22` variants, `56` live instances) bound in FigCraft with verified pixel parity (`6/8` exact `0 px`; `2/8` alert-bang `24 px` `radius/xs` unification).
- [ ] User visual review + Gate A sign-off before writing `App/backend/` or `App/frontend/`.
- [ ] Local web app wraps real `ring_g2a` TinyML pipeline (`B1_w15` + `W3a_wn_q95_max`) behind `FrameSource` with zero dashboard clutter.
- [ ] Hygiene scan returns `0` local paths, emails, tokens, secrets, or phone numbers across `App/`.
