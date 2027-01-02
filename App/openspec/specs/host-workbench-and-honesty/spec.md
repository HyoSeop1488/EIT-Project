# host-workbench-and-honesty Specification

## Purpose

Defines the collapsible outside-chassis workbench drawer, the localhost-only Python stdlib HTTP API (`App/backend/server.py`), scientific honesty / `§5` telemetry placement outside the device frame, and safe demo-override labeling for the QUICK-EIT v6 prototype application.

## Requirements

### Requirement: Outside-Chassis Collapsible Workbench Drawer
Acquisition, source selection, playback, diagnostic simulation, and scientific telemetry controls SHALL live inside a collapsible workbench drawer positioned strictly *outside* the `680×416` hardware chassis (default collapsed option or cleanly separated below/beside the device frame so screenshots of the chassis alone remain uncluttered).

#### Scenario: Source selection and frame stepping
- **WHEN** the user opens the workbench drawer
- **THEN** they can select any of the `10` bundled `ring_g2a` datasets (`5` anatomies × `opp_unique_d8` / `skip5_d6`), filter split (`test` `sid=4` default vs `all`), step `Prev` / `Next` / frame slider, adjust replay interval, upload `.npz`/`.csv`/`.json` files, or trigger non-destructive UI preview tests (`Simulate Fault`, `Simulate InvalidCal`) clearly badged as `DEMO_OVERRIDE`

#### Scenario: Isolated clean screenshot view
- **WHEN** the workbench drawer is collapsed
- **THEN** the viewport shows the pure `680×416` locked v6 chassis centered on a neutral canvas without overlapping controls

### Requirement: Localhost-Only Stdlib HTTP API
`App/backend/server.py` SHALL bind strictly to `127.0.0.1` (configurable port, e.g., `8000`) using Python stdlib `http.server` with zero external web frameworks, returning strict `application/json` for API endpoints and `font/ttf` for `/assets/Pix32.ttf`.

#### Scenario: Core API surface
- **WHEN** the frontend communicates with `App/backend/server.py`
- **THEN** the server handles:
  - `GET /api/health` (server status, cache readiness count `0..10`, scope tags)
  - `GET /api/sources` (list of bundled `ring_g2a` sources, cache status, uploaded sources, TA2 labels)
  - `POST /api/source/select` (switch active dataset/subject filter)
  - `POST /api/source/upload` (validated `.npz` / `.csv` / `.json` upload)
  - `POST /api/infer` (infer one frame by `source_id` + `frame_index`, or inline validated frame payload; returns state payload + external telemetry)
  - `GET /assets/Pix32.ttf` (serves local uncommitted `App/Pix32.ttf` directly; rejects path traversal)

#### Scenario: Path traversal and oversize request protection
- **WHEN** a client requests `/../` paths or sends a request body exceeding `25 MB` + header overhead
- **THEN** the server returns `403`/`404` or `413` cleanly without reading files outside `App/frontend/`, `App/Pix32.ttf`, or `App/backend/cache/uploads/`

### Requirement: Two-Tier `§5` Scientific Honesty Telemetry
Alongside the quiet on-device footer (`PROTOTYPE · NON-CLINICAL`), the outside-chassis workbench drawer MUST display the full `App/Rules/AGENTS-App.md` §5 disclosure, footprint, and per-frame raw telemetry.

#### Scenario: Scope badges, footprint, and raw telemetry fields
- **WHEN** a user inspects the telemetry block inside the workbench drawer
- **THEN** it shows `SIMULATED_INT8_EVAL · NON_CLINICAL_PHANTOM · MCU_NOT_YET_TESTED · SANDBOX_SINGLE_GEOMETRY · ESTIMATED_INT8_BYTES` (plus `DESKTOP_CPU_TIMING_ONLY` if timing appears), `1.68 KiB (1,716 B) ESTIMATED_INT8_BYTES · 14,944 MACs · W3a +0 B / +0 MACs`, `ΔL`, `p_bin`, `th_val`, `th_binding_source`, `p_2cls`, `sec8` vs `display_sector`, `subject_id` + split tag, `below_energy_floor`, and `MOCKUP_ILLUSTRATIVE` when demo overrides run

#### Scenario: Ratio-ceiling disclosure note
- **WHEN** a user inspects the telemetry disclosure inside the workbench drawer
- **THEN** it states why no `×` ratio or `%` confidence appears on-device (`1.93×` `cranial_ring` vs `91.54×` `thigh_ring` ceiling disparity and uncalibrated sigmoid/small-null caveats)

### Requirement: Uncommitted Asset and Public-Repo Hygiene
Generated model caches (`App/backend/cache/`), temporary uploads, and `App/Pix32.ttf` MUST stay uncommitted locally without modifying pre-existing `M .gitignore`. Source files, JSON responses, SVGs, and docs inside `App/` MUST contain zero Unix/Windows absolute local paths, emails, tokens, secrets, or phone numbers.

#### Scenario: Hygiene scan gate
- **WHEN** implementation verification runs across `App/`
- **THEN** a pattern scan finds `0` absolute local paths, emails, tokens, secrets, or phone numbers, and `git status --short` shows only `M .gitignore` (untouched) and `?? App/`
