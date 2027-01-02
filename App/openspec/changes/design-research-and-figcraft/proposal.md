# Proposal

## Why

The earlier static light-TFT draft was rejected because it felt generic ("AI slop"), used engineer-facing jargon (`SOURCE`, `Heat / Grid`, `vs Cal. th`, raw decimals, and `§5` enum dumps inside the device), and missed clear visual tokens. Through iterative live FigCraft rounds (`v1` -> `v6`), we converged on a doctor- and patient-friendly dark embedded monitor anchored to `ui.shadcn.com` neutrals, `App/Pix32.ttf`, a single 8-sector `Grid` view, and the statistically honest `F1` `ΔL` margin band — now tokenized with `27` semantic Variables and `7` reusable Components (`22` variants, `56` live instances) inside `App/design/quick-eit-base-layout.figcraft`.

## What Changes

- **Locked v6 Display Design (`App/design/quick-eit-base-layout.figcraft`):**
  - `B1` Soft Charcoal bezel (`#262626` / `#171717` / `#404040`) framing a `#0A0A0A` dark TFT (`480×320` logical `3:2`, outer `680×416`).
  - **Single visual mode:** Colored **8-Sector Ring (`Grid`, `S1`–`S8`)** with `display_sector = sec8 + 1` (CCW from `0° / E1`), `#38BDF8` solid (`HIGHER COND.`) vs `#F97316` hatched (`LOWER COND.`), and `Orientation unverified`.
  - **Honest `F1` `ΔL` margin bar (`SIGNAL`):** Piecewise `pw[-3.0, +6.0]` on `ΔL = logit(s) − logit(th_val)` with `LIMIT` at exact `100 px (50%)`, `NEAR LIMIT` band `[0, +1.5)` (`25 px`), `MAX` chevron at `+6.0` (`200 px`), and zero ratio `×` or `%`.
  - **Uppercase TA2 anatomical labels** (`REGIO FEMORALIS`, `REGIO CRURALIS`, `REGIO ANTEBRACHII`, `REGIO THORACIS`, `REGIO CRANII`).
  - **8 matched runtime states:** `Standby`, `NoAnomaly`, `Borderline`, `AnomalyResistive`, `AnomalyConductive`, `OverflowCap`, `SensorFault`, `InvalidCal`.
  - **FigCraft Tokenization:** `27` semantic Variables (`quick-eit` collection, `dark` mode, `codeSyntax.WEB`, `1,066` bindings) + `7` reusable Components (`22` variants, `56` live instances on Page 1; mains on Page 2 `Components`).
- **Synced Documentation (`App/Rules/` & `App/openspec/`):** Updated requirements, operational rules, OpenSpec config, proposal, design spec, and delta spec to match locked v6.
- **Two-Tier `§5` Honesty Split:** Quiet chassis footer `PROTOTYPE · NON-CLINICAL` in-frame; full `§5` tags, footprint, raw `ΔL`/`score`/`th_val`, and `1.93×` vs `91.54×` rationale in the external essay caption.

## Confirmed Requirements (Locked v6)

- Single-screen embedded monitor (`680×416` outer, `480×320` TFT) with harmonized icon-only tactile `Button/StartStop` keycap (`State=Start | Stop | Fault | Locked`: centered `▷` icon + top-right LED; no text label, vertical divider, or `□` icon) and `#4ADE80` `● SCANNING` vs `○ Ready` / `FAULT` / `NO CAL` status indicator.
- Single `Grid` 8-sector view (`S1`–`S8`), `Pix32.ttf` `12/24 px` (`0` lowercase `g/p/q`), CVD-safe `#38BDF8` vs `#F97316` hatch.
- `F1` `ΔL` `pw[-3.0, +6.0]` bar across all 8 states (no `%`, no `×` ratio).
- Offline replay / upload architecture (`FrameSource`: `FileReplaySource` + future `SerialStreamSource`) preserved for app implementation phase.

## Explicitly Excluded

- `breast_planar`, `*_planar`, and `thorax_hr.npz`.
- Dual `Heat / Grid` toggle and on-bezel `SOURCE` selector inside the locked v6 visual mockups.
- High-resolution CT/MRI reconstruction imagery, live hardware/BLE/USB drivers, multi-page dashboards, auth, cloud backend.
- Application code (`App/backend/`, `App/frontend/`) prior to Gate A approval.
- Edits outside `App/` (including pre-existing `M .gitignore`) and committing `App/Pix32.ttf`.

## Capabilities

### New Capabilities

- `device-display-design`: Locked v6 tokenized FigCraft specification (`8` frames, `27` Variables, `7` Components/`22` variants/`56` instances, `F1` `ΔL` math, TA2 labels, `S1`–`S8`, two-tier `§5` split, `RGB565`/print notes).

### Modified Capabilities

- None (updated in place prior to Gate A archive).

## Impact

- Writable files strictly under `App/` (`App/design/`, `App/Rules/`, `App/openspec/`).
- Zero impact on `src/`, `configs/`, `eidors_pipeline/`, `tests/`, `eit_audit/`, `kti_mtic2027/`, root docs, or pre-existing `M .gitignore`.
- No new packages or dependencies installed.
