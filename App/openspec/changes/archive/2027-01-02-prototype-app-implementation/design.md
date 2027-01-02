# Design — QUICK-EIT Prototype Application Implementation

## Context

This change turns the locked v6 visual specification (`App/openspec/changes/design-research-and-figcraft/`, `App/design/quick-eit-base-layout.figcraft`) into a runnable, zero-dependency local prototype strictly inside `App/`. All modeling, preprocessing, and simulated quantization math is reused **read-only** from `src/` using the existing `./.venv_eit/bin/python` environment (`Python 3.11.15`, `numpy 2.4.6`, `scipy 1.17.1`).

**Gate Status:** Pre-Gate A specification. **No code** (`App/backend/`, `App/frontend/`, `App/tests/`) is written until the user approves `proposal.md`, `specs/`, `design.md`, and `tasks.md`.

## Goals / Non-Goals

- **Goals:**
  - Faithfully render all `8` locked v6 states (`680×416` chassis, `480×320` TFT, `27` CSS variables, `Pix32.ttf` `12/24 px`, `S1`–`S8` `Grid` ring, `"SIGNAL"` `F1` `ΔL` bar, uppercase TA2 labels, icon-only `Button/StartStop`).
  - Run real `CircCNN_shared_H8` `B1_w15 + W3a_wn_q95_max` `SIMULATED_INT8_EVAL` inference across all `10` `ring_g2a` datasets (`5` anatomies × `opp_unique_d8` / `skip5_d6`) with verified parity against `eidors_pipeline/demo_outputs/gate0_ring_b1_w15_w3a_post_apply_summary.json`.
  - Keep acquisition, upload, diagnostics, and full `§5` honesty telemetry cleanly outside the hardware chassis in a collapsible workbench drawer.
  - Maintain a strict zero-new-dependency stack (Python stdlib + vanilla HTML/CSS/SVG/JS) strictly inside `App/`.
- **Non-Goals:**
  - No edits to `src/`, `configs/`, `eidors_pipeline/`, `App/design/`, `App/Rules/`, `App/openspec/changes/design-research-and-figcraft/`, or pre-existing `M .gitignore`.
  - No live hardware/USB/BLE drivers, auth, cloud backend, or `*_planar` / `thorax_hr.npz` support.
  - No committing `App/Pix32.ttf` or generated `App/backend/cache/*.npz` files.

## Architecture Overview

```text
Browser (127.0.0.1:8000)
├── App/frontend/index.html + styles.css + app.js + icons/ring SVG
│   ├── Pure Locked-v6 Chassis (680×416 -> 480×320 TFT, PROTOTYPE · NON-CLINICAL)
│   └── Collapsible Outside-Chassis Workbench Drawer (§5 tags, replay, upload, raw ΔL)
│
└── HTTP JSON + /assets/Pix32.ttf (Python stdlib http.server)
    └── App/backend/server.py
        ├── App/backend/frame_source.py   (FrameSource, FileReplaySource, SerialStreamSource stub)
        ├── App/backend/state_mapper.py   (ΔL logit margin, pw[-3.0,+6.0], explicit SensorFault/InvalidCal)
        ├── App/backend/inference.py      (load uncommitted cache, call src/ read-only)
        └── App/backend/prepare_models.py (offline CLI -> App/backend/cache/*.npz + manifest.json)
```

## Key Technical Decisions

### 1. Offline Model Cache (`D3`)
No pre-trained `ring_g2a` model weights exist in the repo, and retraining on startup/request would block UX (`locked_wall_s ≈ 221.69 s` across 10 runs in `gate0_ring_b1_w15_w3a_post_apply_summary.json`). Therefore:
- `App/backend/prepare_models.py` runs once offline (with CLI flags `--pairs`, `--dry-run`, `--verify-only`).
- For each of the `10` `ring_g2a` datasets under `eidors_pipeline/data/gate0_dual/`, it follows `eidors_pipeline/run_gate0_dual_eval.py` identically (`train_sids=(0,1,2)`, `val_sids=(3,)`, `test_sids=(4,)`, `seed=42`, `epochs=65`, `batch_size=32`, `lr=4e-3`, `ci_clip_abs=1.2`, `rho_clip=5.0`, `w_2cls=1.5`, `alpha=0.05`, `wn_cal_n=500`, `cal_seed=55442`).
- Saves each bundle to `App/backend/cache/<pair>_<protocol>.npz` (`allow_pickle=False`) with:
  - All `SharedEquivCircCNN.get_params()` arrays + scalar `input_scale` (so `set_params(params, input_scale=...)` restores exact forward parity)
  - `U_nuis`, `rho_mu`, `rho_sd`, `xy_scale`, `cx_ref`, `cy_ref`
  - `th_val`, `th_conformal_95`, `th_wn_cal_q95`, `th_binding_source`, `noise_std`, `energy_floor`
  - Metadata: `pair`, `protocol`, `C_in`, `extra_2cls_dim`, `feature_contract` (`DUAL_FD_PLUS_ALPHA_V2_RES`)
- Records parity deltas against `eidors_pipeline/demo_outputs/gate0_ring_b1_w15_w3a_post_apply_summary.json` in `App/backend/cache/manifest.json`.
- **Fail-closed runtime:** If a bundle is missing or corrupt, `inference.py` returns `InvalidCal` (`CACHE_MISSING` / `CACHE_INVALID`) rather than retraining on the HTTP thread or returning dummy scores.

### 2. Verified Preprocessing & Single-Frame Inference Flow
For one incoming `ring_g2a` frame `(V_10k, V_100k, V_ref_10k, V_ref_100k)` with `protocol`:
1. Validate shape `(M,)` (`96` for `opp_unique_d8`, `192` for `skip5_d6`), finite values, non-empty reference arrays, and explicit `SensorFault` checks before preprocessing.
2. Compute `calibrate_ci_complex` with `ci_clip_abs=1.2` + `to_real(wi * ddv_fd_c / max(||V_ref_100k||, 1e-30))` (reusing `compute_calibrated_fd_features` on a 1-sample `Gate0Dataset` or direct `src/` call with identical output — verify `1e-12` parity in unit tests).
3. Reorder channels via `reorder_std_to_rel_if_needed(..., protocol=protocol, sensor_type="ring_g2a", input_rel_order=frame.input_rel_order)`.
4. Project via `apply_pperp_real(X, U_nuis)` and build tensor via `make_ring_tensor(X_proj, protocol=protocol, normalize_l2=False)`.
5. Compute `rho_perp` via `compute_rho_perp_2d(..., clip_abs=1.2, rho_clip=5.0)` and standardize with `(rho - rho_mu) / rho_sd` (note: `rho_perp` enters `2cls` head only; `bin` head never sees `X_extra`).
6. Run `model.forward_int8_sim(R, X_extra=rho_s)` (`SIMULATED_INT8_EVAL`).
7. Clamp `p_bin` and `th_val` to `[1e-7, 1 - 1e-7]`, compute `ΔL = logit(p_bin) - logit(th_val)`, map onto `pw[-3.0, +6.0]` (`200 px`), and assign one of the `8` locked v6 states.

### 3. Explicit `SensorFault` & `InvalidCal` Precedence (`D4`)
- **`InvalidCal`** (checked first): missing/corrupt bundle cache, `th_val <= 0` or `>= 1`, non-finite inputs, missing refs, `M not in {96, 192}`, unsupported `protocol`/`anatomy`.
- **`SensorFault`** (checked second, before NN inference):
  - Explicit `contact_fault=True` flag on the frame metadata, OR
  - Dead/open-circuit raw frame (`max(|V_10k|, |V_100k|) <= 1e-12` or `std(|V_10k|) == 0` / `std(|V_100k|) == 0`), OR
  - Extreme saturation/rail spike (`max(|V_10k|, |V_100k|) >= 1e6`).
  - *Why NOT raw `p05` `energy_floor`:* By definition `energy_floor` is the 5th percentile of training null norms, so gating on it would falsely trigger `SensorFault` on ~5% of healthy clean null frames. Instead, `below_energy_floor` is surfaced purely as informational telemetry in the external workbench drawer.
- **Scanning States** (`Standby` when idle, else):
  - `ΔL < 0.0` → `NoAnomaly`
  - `0.0 <= ΔL < +1.5` → `Borderline` (`NEAR LIMIT`, `POSSIBLE ANOMALY`, `#F0B100` `S#` pill border)
  - `+1.5 <= ΔL < +6.0` → `AnomalyResistive` (`p_2cls < 0.5`) or `AnomalyConductive` (`p_2cls >= 0.5`)
  - `ΔL >= +6.0` → `OverflowCap` (`bar_px = 200`, `>` chevron)

### 4. `FrameSource` & Upload Security (`D6`)
- `FileReplaySource` supports:
  1. Repo datasets (`eidors_pipeline/data/gate0_dual/gate0_<pair>.npz`, read-only, default filter `subject_id == 4`).
  2. Uploaded `.npz` (`<= 25 MB`, `allow_pickle=False`, `validate_gate0_dataset()`, reject `*_planar*`, `breast_planar`, `thorax_hr.npz`, `M not in {96, 192}`).
  3. Uploaded single-frame `.csv` or `.json` requiring explicit `V_10k`, `V_100k`, `V_ref_10k`, `V_ref_100k`, `protocol`, and `anatomy`.
- `SerialStreamSource` is defined as an unimplemented adapter stub raising `NotImplementedError`.

### 5. Frontend Fidelity & Workbench Split (`D2`, `D5`, `D7`)
- `App/frontend/tokens.css` mirrors all `27` `quick-eit` Variables (`--background`, `--foreground`, `--card`, `--chassis`, `--anomaly-conductive`, `--anomaly-resistive`, `--status-active`, `--status-warning`, `--radius-*`, `--text-pix-*`) directly from `App/openspec/changes/design-research-and-figcraft/design.md`.
- `App/Pix32.ttf` served from `GET /assets/Pix32.ttf` (`font/ttf`, safe absolute-path containment check inside server; repo-relative references everywhere in code/docs).
- All text uses selective uppercase matching locked v6 (`0` lowercase `g`/`p`/`q`); card header uses `"SIGNAL"` everywhere.
- `Button/StartStop` is icon-only (`▷` + top-right LED across `Start`/`Stop`/`Fault`/`Locked` variants).
- Outside-chassis `<details>` / collapsible drawer holds dataset picker, split selector (`TEST sid=4` vs `ALL`), frame slider + `Prev`/`Next`/Auto-play, upload form, `DEMO_OVERRIDE` triggers (`Fault`, `InvalidCal`), and full `§5` telemetry (`1.68 KiB (1,716 B) ESTIMATED_INT8_BYTES · 14,944 MACs · W3a +0 B / +0 MACs`, `ΔL`, `p_bin`, `th_val`, `th_binding_source`, `p_2cls`, `sec8` vs `S1–S8`, `1.93×` vs `91.54×` note).

## Risks / Trade-offs

- **No committed weights:** First-time users must run `prepare_models.py` (~`4–5 min` CPU total across 10 runs, or `--pairs thigh_ring` for a fast ~`45 s` single-anatomy run) before live inference works. Mitigated by clear `CACHE_MISSING` status and `InvalidCal` fallback with exact CLI hint in the external workbench drawer.
- **Browser font anti-aliasing:** Some browsers smooth TTF strokes at DPR != 1. Mitigated by integer `12px`/`24px` sizes, `-webkit-font-smoothing: none`, `font-smooth: never`, and visual verification at `1×` and `2×`.
- **Single-sample `p_2cls` vs `bin`:** On `NoAnomaly` frames, `p_2cls` is still computed by the model but is suppressed on-device (`TYPE=None`, `WITHIN LIMIT`) and shown only in the external workbench drawer with a `POS-only head` note.
- **Uploaded `.npz` storage hygiene:** Bounded in `App/backend/cache/uploads/` (uncommitted), auto-pruned on overwrite/exit or `--clean-uploads`.
- **Hygiene risk in JSON paths:** API responses return logical source IDs (e.g., `thigh_ring:skip5_d6`) — never local filesystem paths.
