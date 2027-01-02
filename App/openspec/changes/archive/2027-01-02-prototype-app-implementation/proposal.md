# Proposal

## Why

The visual design for QUICK-EIT (`App/openspec/changes/design-research-and-figcraft/`) is locked at v6 inside `App/design/quick-eit-base-layout.figcraft` (`8` runtime states, `27` semantic Variables, `7` reusable Components / `22` variants / `56` instances, `App/Pix32.ttf`, and the `"SIGNAL"` `F1` `ΔL` margin band). However, no runnable application exists yet to feed real `ring_g2a` measurement frames through `CircCNN_shared_H8` (`B1_w15` + `W3a_wn_q95_max`) and drive all 8 locked display states interactively. This change specifies a minimal, dependency-free local prototype app strictly inside `App/` before any application code is written.

## What Changes

- **Add `App/backend/` (Python `3.11.15` stdlib + existing NumPy/SciPy in `./.venv_eit/bin/python`):**
  - Offline model cache builder (`App/backend/prepare_models.py`) that trains and parity-checks all `10` `ring_g2a` bundles (`5` anatomies × `2` protocols: `opp_unique_d8`, `skip5_d6`) using read-only `src/` modules and stores uncommitted `.npz` artifacts (`allow_pickle=False`) under `App/backend/cache/`.
  - Real inference engine reusing `compute_calibrated_fd_features`, `reorder_std_to_rel_if_needed`, `apply_pperp_real`, `compute_dataset_rho_perp_2d`, `make_ring_tensor`, `SharedEquivCircCNN.forward_int8_sim`, and `W3a_wn_q95_max` thresholds read-only from `src/`.
  - Safe `FrameSource` adapter (`FileReplaySource` + reserved `SerialStreamSource` slot) supporting local `ring_g2a` `.npz` replay, validated `.npz` uploads (`<= 25 MB`, `allow_pickle=False`), and explicit-context single-frame `.csv` / `.json` uploads.
  - Explicit runtime state classifier mapping inference outputs and fault/validity guards onto all `8` locked v6 states without using raw `p05` `energy_floor` as a false-fault trigger.
  - Localhost-only stdlib HTTP server serving REST JSON endpoints, static vanilla frontend assets, and uncommitted local `App/Pix32.ttf` via `@font-face`.
- **Add `App/frontend/` (vanilla HTML/CSS/SVG/JS, zero build step):**
  - Pixel-faithful `680×416` `B1` Soft Charcoal chassis + `480×320` `3:2` dark TFT display mirroring the locked v6 FigCraft Variables (`codeSyntax.WEB`), Components, `"SIGNAL"` `F1` `ΔL` bar, uppercase TA2 scan-area labels, `S1`–`S8` 8-sector `Grid` ring, and icon-only `Button/StartStop`.
  - Collapsible host workbench drawer placed strictly *outside* the hardware chassis for dataset/frame selection, upload, playback controls, optional fault/invalid simulation triggers, and the mandatory external `§5` scientific honesty telemetry panel.
- **Add `App/tests/` & `App/README.md`:**
  - Automated parity, upload-security, state-mapping, API, and frontend/hygiene verification scripts run via `./.venv_eit/bin/python`.
  - Usage and scope documentation covering setup, offline bundle generation, `FrameSource` extension, and two-tier `§5` honesty disclosures.

## Confirmed Decisions (D1–D7)

- **D1 — Separate OpenSpec Change:** Create `App/openspec/changes/prototype-app-implementation/` and leave `App/openspec/changes/design-research-and-figcraft/` untouched as the locked v6 design archive.
- **D2 — Pure Chassis + Outside Workbench Drawer:** Keep the `680×416` hardware chassis pure (footer `PROTOTYPE · NON-CLINICAL` only); mount replay, upload, anatomy/protocol switching, and full `§5` telemetry inside a collapsible workbench drawer outside the chassis.
- **D3 — Offline Model Bundle Cache:** Train and parity-check the `10` `ring_g2a` `B1_w15 + W3a_wn_q95_max` bundles once via `App/backend/prepare_models.py` into uncommitted `App/backend/cache/*.npz` (`allow_pickle=False`). Missing or corrupt cache fails closed into `InvalidCal` (never fakes predictions).
- **D4 — Runtime State Mapping & Explicit `SensorFault`:** Use `ΔL < 0.0` (`NoAnomaly`), `0.0 <= ΔL < +1.5` (`Borderline`), `ΔL >= +1.5` (`Anomaly`; `>= +6.0` clamps `200 px` with `>` chevron). Trigger `SensorFault` strictly on explicit `contact_fault` flag, open/dead raw frame, or extreme saturation spike — never raw `p05` `energy_floor`. Trigger `InvalidCal` on `th_val <= 0`, non-finite inputs, missing refs, `M not in {96, 192}`, or missing/corrupt bundle cache.
- **D5 — Icon-Only `Button/StartStop` Interactions:** Centered `▷` + top-right LED toggles `Standby` (`Start`) ↔ active scanning (`Stop`); `Fault` initiates single-frame re-check or stops back to `Standby`; `Locked` (`InvalidCal`) is disabled.
- **D6 — Strict Upload Validation:** `.npz` uploads require `allow_pickle=False`, `<= 25 MB`, `validate_gate0_dataset()`, and `ring_g2a` with `M in {96, 192}` (reject `*_planar*`, `breast_planar`, `thorax_hr.npz`). Single-frame `.csv` / `.json` uploads require explicit `V_10k`, `V_100k`, `V_ref_10k`, `V_ref_100k`, `protocol`, and `anatomy` / `sub_anatomy`.
- **D7 — Zero-Install Local Stack & Font Serving:** Use Python `3.11.15` stdlib (`http.server`) + vanilla HTML/CSS/SVG/JS with existing `./.venv_eit/bin/python` packages (`numpy`, `scipy`). Serve uncommitted local `App/Pix32.ttf` from `127.0.0.1` via `@font-face` (`12/24 px`, zero lowercase `g/p/q`).

## Explicitly Excluded

- Modifying anything outside `App/` (including `src/`, `configs/`, `eidors_pipeline/`, `tests/`, root docs, or pre-existing `M .gitignore`).
- Archiving or editing `App/openspec/changes/design-research-and-figcraft/`.
- Committing `App/Pix32.ttf` or generated `App/backend/cache/*.npz` model binaries.
- `breast_planar`, all `*_planar` datasets (`calf_planar`, `thigh_planar`, `forearm_planar`), and `thorax_hr.npz`.
- Dual `Heat / Grid` toggle, on-bezel `SOURCE` selector, ratio `×` multipliers, `%` confidence displays, or multi-page SaaS dashboards.
- Live USB/BLE/serial hardware drivers, user authentication, cloud backends, or third-party package installs (`pip`/`npm`).
- Writing any application code (`App/backend/`, `App/frontend/`, `App/tests/`) prior to separate **Gate A** user approval of these 4 OpenSpec artifacts.

## Capabilities

### New Capabilities

- `backend-inference-pipeline`: Offline `ring_g2a` `B1_w15 + W3a_wn_q95_max` bundle cache builder, parity checks against verified summary JSON, real `SharedEquivCircCNN` `SIMULATED_INT8_EVAL` inference, `ΔL` margin computation, and 8-state classification.
- `frame-source-adapter`: `FrameSource` interface with `FileReplaySource` (repo `ring_g2a` replay + validated `.npz`/`.csv`/`.json` uploads) and reserved `SerialStreamSource` placeholder.
- `device-display-ui`: Locked v6 `680×416` / `480×320` vanilla HTML/CSS/SVG hardware UI driven by `quick-eit` CSS variables, `Pix32.ttf` `12/24 px`, `S1`–`S8` `Grid` ring, `"SIGNAL"` `F1` `ΔL` bar, uppercase TA2 labels, and icon-only `Button/StartStop`.
- `host-workbench-and-honesty`: Outside-chassis collapsible workbench drawer, localhost HTTP API serving contract, two-tier `§5` scientific honesty telemetry, and uncommitted local asset hygiene.

### Modified Capabilities

- None (`App/openspec/changes/design-research-and-figcraft/` remains untouched).

## Impact

- Planned new paths strictly under `App/`: `App/backend/`, `App/frontend/`, `App/tests/`, `App/README.md` (created only after Gate A sign-off).
- Current step writes only inside `App/openspec/changes/prototype-app-implementation/`.
- Zero changes to `src/`, `configs/`, `eidors_pipeline/`, `App/design/`, `App/Rules/`, `App/openspec/changes/design-research-and-figcraft/`, or pre-existing `M .gitignore`.
- Zero new dependencies installed.
