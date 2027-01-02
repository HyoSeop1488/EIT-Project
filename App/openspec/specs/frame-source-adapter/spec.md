# frame-source-adapter Specification

## Purpose

Defines the `FrameSource` adapter interface decoupling acquisition from inference, the built-in `FileReplaySource` for read-only `ring_g2a` replay and validated `.npz`/`.csv`/`.json` uploads (`<= 25 MB`, `allow_pickle=False`, excluding planar and `thorax_hr.npz` datasets), and the reserved `SerialStreamSource` stub inside `App/backend/`.

## Requirements

### Requirement: `FrameSource` Adapter Interface
`App/backend/` SHALL define an abstract `FrameSource` interface decoupling acquisition from preprocessing and inference, exposing frame metadata (`source_id`, `frame_index`, `frame_count`, `anatomy`, `protocol`, `sensor_type`, `subject_id`, `contact_fault`) and complex dual-frequency arrays (`V_10k`, `V_100k`, `V_ref_10k`, `V_ref_100k` of length `M`).

#### Scenario: Built-in `FileReplaySource`
- **WHEN** the user selects any of the `10` bundled `ring_g2a` datasets under `eidors_pipeline/data/gate0_dual/`
- **THEN** `FileReplaySource` loads the dataset read-only with `allow_pickle=False`, exposes deterministic frame stepping (`prev`, `next`, `seek`, `play/pause`), and defaults to held-out `subject_id == 4` frames while optionally allowing all subjects with explicit split tag (`TRAIN` / `VAL` / `TEST`) in the external workbench drawer

#### Scenario: Reserved `SerialStreamSource` placeholder
- **WHEN** a caller inspects or attempts to instantiate `SerialStreamSource`
- **THEN** the class exists behind the same `FrameSource` contract and raises `NotImplementedError("Live serial/USB/BLE streaming is out of scope for the v6 prototype")` without importing hardware driver packages

### Requirement: Strict Upload Security and Format Validation
Uploaded files accepted by `FileReplaySource` MUST pass strict allowlist validation in memory or temporary sandboxed storage inside `App/backend/cache/uploads/` (cleared or bounded, uncommitted) before inference runs.

#### Scenario: Valid `.npz` upload
- **WHEN** a user uploads an `.npz` file `<= 25 MB` containing required `Gate0Dataset` fields with `sensor_type == "ring_g2a"`, `protocol in {"opp_unique_d8", "skip5_d6"}`, matching `M` (`96` for `opp_unique_d8`, `192` for `skip5_d6`), finite complex/real arrays, and passing `validate_gate0_dataset()`
- **THEN** the backend accepts it using `np.load(..., allow_pickle=False)` and registers it as an active replay source

#### Scenario: Rejected `.npz` upload (unsafe, oversized, or excluded scope)
- **WHEN** an uploaded `.npz` exceeds `25 MB`, requires pickle deserialization, fails `validate_gate0_dataset()`, contains `NaN`/`Inf`, has `M not in {96, 192}`, or represents an excluded dataset (`breast_planar`, any `*_planar` / `planar_4x4`, or `thorax_hr.npz`)
- **THEN** the backend rejects the upload with HTTP `400` / `413` and a plain-language structured error reason (never falling back to pickle or crashing the server)

#### Scenario: Single-frame `.csv` or `.json` upload with explicit context
- **WHEN** a user uploads a single-frame `.csv` or `.json` file
- **THEN** the payload MUST explicitly supply `V_10k`, `V_100k`, `V_ref_10k`, `V_ref_100k` (real+imag pairs or complex values of length `M`), `protocol` (`opp_unique_d8` or `skip5_d6`), and `anatomy` (`cranial_ring`, `thorax_ring`, `calf_ring`, `thigh_ring`, or `forearm_ring`); missing context fields return HTTP `400` (or drive `InvalidCal` if passed directly to inference)

### Requirement: Order-Preserving Channel Basis
The adapter MUST preserve raw `std` channel ordering metadata so `reorder_std_to_rel_if_needed(..., input_rel_order=False)` executes once inside the inference pipeline.

#### Scenario: No double-reordering on `ring_g2a`
- **WHEN** a frame is loaded from `eidors_pipeline/data/gate0_dual/*.npz` or uploaded with `std` ordering
- **THEN** `input_rel_order` is declared explicitly (`False` by default, `True` only when explicitly marked in JSON metadata) so channel permutation is applied exactly once
