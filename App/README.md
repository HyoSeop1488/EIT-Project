# QUICK-EIT v6 Prototype App (`App/`)

Localhost-only, zero-new-dependency prototype application wrapping the locked `ring_g2a` `B1_w15 + W3a_wn_q95_max` inference pipeline behind the locked v6 `680×416` (`480×320` TFT) display and a collapsible outside-chassis workbench drawer.

> **Simulation Boundary:** All predictions and footprint figures are non-clinical research prototypes (`SIMULATED_INT8_EVAL`, `ESTIMATED_INT8_BYTES`, `DESKTOP_CPU_TIMING_ONLY`, `SANDBOX_SINGLE_GEOMETRY`, `NON_CLINICAL_PHANTOM`, `MCU_NOT_YET_TESTED`).

## Layout

| Path | Purpose |
| --- | --- |
| [`backend/constants.py`](backend/constants.py) | Shared `ring_g2a` run list (`10` runs), TA2 labels, `pw[-3.0, +6.0]` bar constants, `§5` tags, `25 MB` upload cap |
| [`backend/prepare_models.py`](backend/prepare_models.py) | Offline CLI to train, cache (`allow_pickle=False`), and parity-check bundles into `App/backend/cache/` |
| [`backend/inference.py`](backend/inference.py) | Safe bundle loader and single-frame `SIMULATED_INT8_EVAL` wrapper reusing `src/` read-only |
| [`backend/state_mapper.py`](backend/state_mapper.py) | Clamped `ΔL` logit margin, `pw[-3.0, +6.0]` `bar_px` math, explicit `InvalidCal`/`SensorFault` guards, 8-state mapping |
| [`backend/frame_source.py`](backend/frame_source.py) | `FrameSource` ABC, `FileReplaySource` (repo replay + validated `.npz`/`.csv`/`.json` uploads), `SerialStreamSource` stub |
| [`backend/server.py`](backend/server.py) | Python stdlib `ThreadingHTTPServer` bound strictly to `127.0.0.1` |
| [`frontend/tokens.css`](frontend/tokens.css) | Mirrors all `27` `quick-eit` Variables (`codeSyntax.WEB`), `@font-face` for `/assets/Pix32.ttf`, pure chassis layout |
| [`frontend/index.html`](frontend/index.html) | Pure locked-v6 `680×416` chassis (`Grid` ring only, `"SIGNAL"` `F1` `ΔL` bar, icon-only `Button/StartStop`) + collapsed outside workbench |
| [`frontend/app.js`](frontend/app.js) | Vanilla JS 8-state renderer, `S1`–`S8` SVG wedge generator, replay/upload/override client |
| [`tests/`](tests/) | Stdlib `unittest` suite (`33` tests) covering math, cache parity, upload security, API, and locked v6 contract |
| [`design/`](design/) | Locked v6 FigCraft master (`quick-eit-base-layout.figcraft`) and `8` reference preview PNGs |
| [`Rules/`](Rules/) | App-scoped operational rules (`AGENTS-App.md`) and requirements specification |
| [`openspec/`](openspec/) | Design archive (`design-research-and-figcraft`) and implementation spec (`prototype-app-implementation`) |

## Quick Start

Use the project's existing virtual environment (`Python 3.11.15`, `numpy 2.4.6`, `scipy 1.17.1`; no extra packages required).

### 1. Build or Verify the Offline Model Cache

Generated `.npz` bundles and `manifest.json` stay **uncommitted** under `App/backend/cache/`.

```bash
# Dry-run planned targets (10 ring_g2a runs)
./.venv_eit/bin/python -m App.backend.prepare_models --dry-run

# Verify existing cached bundles against reference summary JSON
./.venv_eit/bin/python -m App.backend.prepare_models --verify-only

# Train one anatomy quickly (2 protocols) or all 10 runs (~1 min CPU)
./.venv_eit/bin/python -m App.backend.prepare_models --pairs thigh_ring
./.venv_eit/bin/python -m App.backend.prepare_models
```

If a requested `(pair, protocol)` bundle is missing or corrupt, the backend **fails closed** into `InvalidCal` (`CACHE_MISSING` / `CACHE_INVALID`) and never retrains on the request thread.

### 2. Launch the Localhost Server

```bash
./.venv_eit/bin/python -m App.backend.server --port 8000
```

Open `http://127.0.0.1:8000` in a browser. The server rejects any `--host` value other than `127.0.0.1`.

Available endpoints:

- `GET /api/health` — readiness count (`0..10`), scope tags, footprint string
- `GET /api/sources` — `10` bundled `ring_g2a` sources plus uploaded sources and TA2 labels
- `POST /api/source/select` — switch active `source_id` and `split_filter` (`test` default, `all`, `train`, `val`)
- `POST /api/source/upload` — validated `.npz`, `.csv`, or `.json` upload (`<= 25 MB`, `allow_pickle=False`)
- `POST /api/infer` — infer one frame by `source_id` + `frame_index`, or validated inline frame JSON; supports `demo_override` (`"fault"`, `"invalid_cal"`)
- `GET /assets/Pix32.ttf` — serves local uncommitted `App/Pix32.ttf` (`font/ttf`)

### 3. Run the Test Suite

```bash
./.venv_eit/bin/python -m unittest discover -s App/tests -v
```

Latest verified run (this workspace): **`33/33` tests OK** (`5.900 s`), covering:

- `ΔL` clamping, `pw[-3.0, +6.0]` half-up `bar_px` math (`ΔL=+0.75 → 113 px`), 8-state precedence, `below_energy_floor` non-fault behavior, `display_sector = sec8 + 1`, TA2 labels, and zero lowercase `g/p/q` copy (`test_state_mapper.py`).
- All `10/10` cached bundle parity checks against [`manifest.json`](backend/cache/manifest.json) and `../eidors_pipeline/demo_outputs/gate0_ring_b1_w15_w3a_post_apply_summary.json` (`0.0` deltas), single-sample vs batch `forward_int8_sim()` parity (`<= 1e-6`), and fail-closed `CACHE_MISSING`/`CACHE_INVALID` guards (`test_inference_parity.py`).
- `SerialStreamSource` stub, `FileReplaySource` split/stepping/order preservation, valid `.npz`/`.csv`/`.json` uploads, and rejection of `> 25 MB`, empty, pickled `.npz`, `NaN`/`Inf`, excluded `*_planar`/`breast_planar`/`thorax_hr.npz`, missing context/refs, and mismatched channel counts (`test_uploads_and_sources.py`).
- Ephemeral `127.0.0.1` HTTP API checks (`/api/health`, `/api/sources`, `/api/source/select`, `/api/infer`, static assets + `Pix32.ttf`, path traversal `403/404`, `411`/`413`, multipart upload, and `CACHE_MISSING → InvalidCal`) (`test_server_api.py`).
- Static contract verification matching all `27/27` CSS variables in [`frontend/tokens.css`](frontend/tokens.css) to [`design/quick-eit-base-layout.figcraft`](design/quick-eit-base-layout.figcraft), icon-only `Button/StartStop`, `"SIGNAL"` label, and zero lowercase `g/p/q` in static chassis text (`test_frontend_contract.py`).

## Extending `FrameSource`

Live hardware drivers are intentionally out of scope. To add a serial/USB/BLE source later, subclass `FrameSource` in [`backend/frame_source.py`](backend/frame_source.py) (replacing the `SerialStreamSource` stub that raises `NotImplementedError`) and yield `FrameData` objects carrying:

- Complex arrays `V_10k`, `V_100k`, `V_ref_10k`, `V_ref_100k` of shape `(M,)` (`M=96` for `opp_unique_d8`, `M=192` for `skip5_d6`)
- Explicit metadata: `anatomy` (`RING_PAIRS`), `protocol` (`PROTOCOLS`), `sensor_type="ring_g2a"`, `input_rel_order` (`False` for raw `std` ordering), and `contact_fault`

Keep preprocessing and `SharedEquivCircCNN` inference decoupled behind `InferenceEngine.infer_frame()`.

## Scope, Telemetry & Uncommitted Assets

- **In-chassis footer:** `PROTOTYPE · NON-CLINICAL` only.
- **Outside-chassis workbench drawer (default collapsed):** Full `§5` tags, footprint (`1.68 KiB (1,716 B) ESTIMATED_INT8_BYTES · 14,944 MACs · W3a +0 B / +0 MACs`), raw `ΔL`, `p_bin`, `th_val`, `th_binding_source`, `p_2cls`, `sec8` vs `S1–S8`, `subject_id` + split tag, `below_energy_floor`, `MOCKUP_ILLUSTRATIVE` badge for demo overrides, and the ratio-ceiling note (`1.93×` `cranial_ring opp_unique_d8` vs `91.54×` `thigh_ring skip5_d6`).
- **Excluded datasets:** `breast_planar`, all `*_planar` / `planar_4x4`, and `thorax_hr.npz`.
- **Uncommitted local assets:** `App/Pix32.ttf` (`5.3 MiB` / `5,467,032 B`) and `App/backend/cache/` (`.npz` bundles, `manifest.json`, and bounded `uploads/`).
- **Live browser QA (`4.2`):** Manual browser QA confirmed sufficient by the user (automated headless browser check not run in this CLI environment — no `chromium`, `firefox`, or `playwright` binary installed).
