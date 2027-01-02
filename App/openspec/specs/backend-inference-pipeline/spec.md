# backend-inference-pipeline Specification

## Purpose

Defines the read-only `ring_g2a` `B1_w15 + W3a_wn_q95_max` inference pipeline wrapper, offline `.npz` model cache contract with fail-closed validation, parity checks against the reference summary JSON, and deterministic `8`-state mapping (`pw[-3.0, +6.0]` `ΔL` margin and explicit `InvalidCal`/`SensorFault` guards) inside `App/backend/`.

## Requirements

### Requirement: Read-Only Reuse of Real `ring_g2a` Pipeline
`App/backend/` SHALL import and reuse the existing `src/` pipeline helpers read-only (no copied or altered math) with `B1_w15` (`ci_clip_abs=1.2`, `use_rho_perp=True`, `rho_clip=5.0`, `w_2cls=1.5`) and `W3a_wn_q95_max`.

#### Scenario: Reused `src/` symbols
- **WHEN** `App/backend/` preprocesses or runs inference on a `ring_g2a` frame
- **THEN** it calls `compute_calibrated_fd_features`, `reorder_std_to_rel_if_needed`, `apply_pperp_real`, `compute_dataset_rho_perp_2d`, `make_ring_tensor(..., normalize_l2=False)`, `SharedEquivCircCNN` (`hidden_ch=8`, `include_xy=True`, `extra_2cls_dim=2`), `fit_w3a_wn_q95_max_threshold`, and `forward_int8_sim` directly from `src/`

#### Scenario: Locked split and hyperparameter parity
- **WHEN** `App/backend/prepare_models.py` builds a bundle for any of the `10` `ring_g2a` datasets (`{cranial,thorax,calf,thigh,forearm}_ring` × `{opp_unique_d8,skip5_d6}`)
- **THEN** it trains strictly with `train_sids=(0,1,2)`, `val_sids=(3,)`, `test_sids=(4,)`, `seed=42`, `epochs=65`, `batch_size=32`, `lr=4e-3`, `w_2cls=1.5`, `alpha=0.05`, `wn_cal_n=500`, `cal_seed=55000 + 4*100 + 42` (`55442`), and `rho_perp` scaler fit strictly on training positives (`m_tr & (label_bin == 1)`)

#### Scenario: Verified summary JSON parity gate
- **WHEN** `prepare_models.py` completes training a `ring_g2a` bundle
- **THEN** it checks `th_val`, `auroc_i8`, `recall_cal`, `spec_cal`, `bal2_i8`, `sector8_acc`, `sector8_pm1`, and `pe_median_mm` against the corresponding entry in `eidors_pipeline/demo_outputs/gate0_ring_b1_w15_w3a_post_apply_summary.json` and records exact deltas in the bundle manifest (flagging non-zero drift beyond rounding tolerance)

### Requirement: Offline Uncommitted Model Cache (`App/backend/cache/`)
Trained bundles SHALL be serialized offline to uncommitted `App/backend/cache/<pair>_<protocol>.npz` (`allow_pickle=False`) with a `manifest.json` summary; missing or invalid bundles MUST fail closed.

#### Scenario: Required bundle fields and safe loading
- **WHEN** the backend saves or loads a cached `.npz` bundle
- **THEN** it opens strictly with `allow_pickle=False`, validates keys/shapes/finiteness via `SharedEquivCircCNN.set_params(..., input_scale=...)`, and stores `get_params()`, `input_scale`, `U_nuis`, `rho_mu`, `rho_sd`, `xy_scale`, `cx_ref`, `cy_ref`, `th_val`, `th_conformal_95`, `th_wn_cal_q95`, `th_binding_source`, `noise_std`, `energy_floor` (info only), `C_in`, `extra_2cls_dim`, `protocol`, `pair`, and `feature_contract`

#### Scenario: Missing or corrupt cache fails closed
- **WHEN** a requested `(pair, protocol)` bundle is missing from `App/backend/cache/` or fails validation
- **THEN** the backend MUST NOT silently retrain on the HTTP request thread or fabricate predictions; it returns runtime state `InvalidCal` with explicit error reason (`CACHE_MISSING` or `CACHE_INVALID`)

### Requirement: `ΔL` Logit Margin Calculation
Because `forward_int8_sim()` returns post-sigmoid probabilities, the backend MUST clamp `s = clip(p_bin, 1e-7, 1-1e-7)` and `t = clip(th_val, 1e-7, 1-1e-7)`, compute `ΔL = logit(s) - logit(t)`, and map onto `pw[-3.0, +6.0]` (`200 px` track).

#### Scenario: Piecewise bar width formula
- **WHEN** computing `bar_px` on the `200 px` `"SIGNAL"` track
- **THEN** `ΔL <= 0.0` maps to `round(100.0 * clamp((ΔL + 3.0) / 3.0, 0.0, 1.0))` (`LIMIT` at `100 px`) and `ΔL > 0.0` maps to `round(100.0 + 100.0 * clamp(ΔL / 6.0, 0.0, 1.0))` (`NEAR` band `[0, +1.5)` → `100..125 px`, `MAX >= +6.0` → `200 px`)

#### Scenario: Single-sample equivalence with `forward_int8_sim`
- **WHEN** any `test_sids=(4,)` frame from `eidors_pipeline/data/gate0_dual/gate0_<pair>.npz` is inferred via the backend
- **THEN** `p_bin`, `p_2cls`, `argmax(s8)`, and `ΔL` match batch evaluation through `SharedEquivCircCNN.forward_int8_sim()` within `1e-6`

### Requirement: Explicit 8-State Precedence Rules
The backend MUST assign runtime states in strict order: `InvalidCal`, `SensorFault`, `Standby`, `NoAnomaly`, `Borderline`, `OverflowCap`, then `AnomalyResistive` / `AnomalyConductive`, without using raw `p05` `energy_floor` as a fault gate.

#### Scenario: `InvalidCal` and explicit `SensorFault` guards
- **WHEN** `th_val <= 0` or `>= 1`, non-finite values, missing refs, `M not in {96, 192}`, unsupported `protocol`/`anatomy`, or missing/invalid cache occur
- **THEN** the backend returns `InvalidCal`; otherwise, if `contact_fault=True`, open/dead raw frame (`max <= 1e-12` or zero std), or extreme saturation (`max >= 1e6`) occurs, it returns `SensorFault`

#### Scenario: Clean null frame below `p05` `energy_floor`
- **WHEN** a clean simulated null frame passes explicit fault checks with `||X_proj|| < energy_floor`
- **THEN** the backend classifies it normally by `ΔL` and exposes `below_energy_floor=True` as informational telemetry only in the external workbench drawer

#### Scenario: Active scanning `ΔL` bands
- **WHEN** the session is scanning on a valid, fault-free frame
- **THEN** `ΔL < 0.0` returns `NoAnomaly` (`TYPE=None`, `LOCATION=—`, `BELOW LIMIT`), `0.0 <= ΔL < +1.5` returns `Borderline` (`POSSIBLE ANOMALY`, `NEAR LIMIT`, `display_sector = argmax(s8) + 1`), `+1.5 <= ΔL < +6.0` returns `AnomalyResistive` (`p_2cls < 0.5`) or `AnomalyConductive` (`p_2cls >= 0.5`), and `ΔL >= +6.0` returns `OverflowCap` (`bar_px=200`, `overflow=True`)
