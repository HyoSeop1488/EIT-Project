# Tasks — QUICK-EIT Prototype Application Implementation

> **Gate A (MANDATORY HOLD):** Stop after validating this OpenSpec change (`proposal.md`, `specs/`, `design.md`, `tasks.md`). Do **NOT** create `App/backend/`, `App/frontend/`, or `App/tests/` until the user explicitly approves **Gate A**.

## 0. Gate A — OpenSpec Review & Sign-Off

- [x] 0.1 User reviews `proposal.md`, `specs/*/spec.md`, `design.md`, and `tasks.md` inside `App/openspec/changes/prototype-app-implementation/`.
- [x] 0.2 User explicitly approves starting implementation strictly inside `App/` (leaving `App/design/`, `App/Rules/`, `App/openspec/changes/design-research-and-figcraft/`, `src/`, `eidors_pipeline/`, and `M .gitignore` untouched).

## 1. Backend Inference Engine & Offline Bundle Cache (`App/backend/`)

- [x] 1.1 Create `App/backend/__init__.py` and `App/backend/constants.py` (TA2 mapping, `10` allowed `ring_g2a` pairs/protocols, `pw[-3.0, +6.0]` constants, `§5` scope tags, footprint string, upload `25 MB` cap).
- [x] 1.2 Create `App/backend/state_mapper.py` implementing clamped `ΔL = logit(s) - logit(th_val)`, piecewise `pw[-3.0, +6.0]` `bar_px` math, explicit `InvalidCal` / `SensorFault` guards (never raw `p05` `energy_floor`), and deterministic 8-state mapping (`display_sector = sec8 + 1`).
- [x] 1.3 Create `App/backend/prepare_models.py` offline CLI (`--pairs`, `--verify-only`, `--out-dir`) reusing `src/` read-only with locked `B1_w15 + W3a_wn_q95_max` hyperparameters, saving uncommitted `App/backend/cache/<pair>_<protocol>.npz` (`allow_pickle=False`) + `manifest.json` parity report against `eidors_pipeline/demo_outputs/gate0_ring_b1_w15_w3a_post_apply_summary.json`.
- [x] 1.4 Create `App/backend/inference.py` loading cached `.npz` bundles safely (`allow_pickle=False`, `set_params(..., input_scale=...)`), running single-frame `SIMULATED_INT8_EVAL` inference via `src/` read-only, and failing closed into `InvalidCal` (`CACHE_MISSING` / `CACHE_INVALID`) when a bundle is absent or invalid.
- [x] 1.5 Run `prepare_models.py` on at least `thigh_ring` (smoke) and all `10` `ring_g2a` runs, verifying parity deltas against `gate0_ring_b1_w15_w3a_post_apply_summary.json`.

## 2. `FrameSource` Adapter & Localhost Stdlib Server (`App/backend/`)

- [x] 2.1 Create `App/backend/frame_source.py` implementing `FrameSource` ABC, `FileReplaySource` (repo `ring_g2a` read-only replay + validated `.npz` / `.csv` / `.json` upload parsing with `allow_pickle=False`, `<= 25 MB`, `*_planar*` / `thorax_hr.npz` rejection, and explicit single-frame context validation), and `SerialStreamSource` placeholder (`NotImplementedError`).
- [x] 2.2 Create `App/backend/server.py` (Python stdlib `http.server` bound strictly to `127.0.0.1`) serving `/api/health`, `/api/sources`, `/api/source/select`, `/api/source/upload`, `/api/infer`, static `App/frontend/` assets, and `/assets/Pix32.ttf` with path-traversal and `413` body-size guards. Ensure API responses contain logical IDs only (zero local paths).

## 3. Frontend Locked-v6 Display & Outside Workbench (`App/frontend/`)

- [x] 3.1 Create `App/frontend/tokens.css` mirroring all `27` `quick-eit` Variables (`codeSyntax.WEB`), `@font-face` for `/assets/Pix32.ttf` (`12px` / `24px` crisp rendering), and layout styles for the pure `680×416` chassis + `480×320` TFT.
- [x] 3.2 Create `App/frontend/index.html` implementing the locked v6 chassis components (`BezelStatus`, icon-only `Button/StartStop` with centered `▷` + LED, `ChassisFooter` `PROTOTYPE · NON-CLINICAL`, `StatusBanner`, SVG 8-sector `S1`–`S8` `Grid` ring with `#0A0A0A` diagonal hatch `<pattern>`, `Card/Type`, `Card/Location`, `"SIGNAL"` `F1` `ΔL` bar, `Card/ScanArea`) and a separate collapsible outside-chassis workbench drawer.
- [x] 3.3 Create `App/frontend/app.js` driving all `8` runtime states from `/api/infer`, `Button/StartStop` transitions (`Start` ↔ `Stop`, `Fault` re-check/stop, `Locked` disabled), playback/stepping, upload form with friendly errors, `DEMO_OVERRIDE` preview buttons, and full `§5` telemetry + ratio-ceiling rationale.

## 4. Verification, Documentation & Gate C Handover

- [x] 4.1 Create `App/tests/` suite executed via `./.venv_eit/bin/python` covering:
  - `ΔL` / `pw[-3.0, +6.0]` boundary math and exact 8-state precedence (including clean null below `p05` `energy_floor` NOT triggering `SensorFault`).
  - Single-sample vs batch `forward_int8_sim()` parity (`<= 1e-6`) across cached `ring_g2a` bundles.
  - Upload validation (valid `.npz`, valid `.csv`/`.json` with context, reject oversized `>25 MB`, pickled `.npz`, `NaN`/`Inf`, `breast_planar`/`*_planar`/`thorax_hr.npz`, missing single-frame refs/protocol/anatomy).
  - HTTP API integration tests (`127.0.0.1` ephemeral port): `/api/health`, `/api/sources`, `/api/infer`, `/assets/Pix32.ttf`, path traversal `403/404`, and `CACHE_MISSING` → `InvalidCal`.
- [x] 4.2 Perform live visual check of all `8` rendered states in the browser (plus grayscale contrast check on `#38BDF8` solid vs `#F97316` hatched, `Pix32` `12/24px`, zero lowercase `g`/`p`/`q`, exact `"SIGNAL"` header, zero clipping/overlap, and pure collapsed chassis view). *(Manual browser QA confirmed sufficient by user; automated headless browser not run in CLI — no `chromium`, `firefox`, or `playwright` installed.)*
- [x] 4.3 Create `App/README.md` documenting launch commands, offline cache build, `FrameSource` extension, scope tags, and test results.
- [x] 4.4 Run hygiene scan across all files under `App/` (`0` local paths, emails, tokens, secrets, phone numbers), check `openspec validate --all --strict` inside `App/`, confirm `git status --short` shows only `M .gitignore` (untouched) and `?? App/`, and stop for **Gate C** user review before any git commit/push.
