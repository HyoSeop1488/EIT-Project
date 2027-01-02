"""Shared constants for the QUICK-EIT prototype backend (`App/backend/`).

All paths are repo-relative strings resolved dynamically against the repository
root at runtime so no machine-specific local paths are ever embedded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
APP_DIR: Path = Path(__file__).resolve().parents[1]

# Repo-relative locations (used in manifests, logs, and API messages)
GATE0_DATA_REL: str = "eidors_pipeline/data/gate0_dual"
SUMMARY_JSON_REL: str = (
    "eidors_pipeline/demo_outputs/gate0_ring_b1_w15_w3a_post_apply_summary.json"
)
DEFAULT_CACHE_REL: str = "App/backend/cache"

# Allowed ring_g2a datasets and protocols (10 total runs; planar/thorax_hr excluded)
RING_PAIRS: Tuple[str, ...] = (
    "cranial_ring",
    "thorax_ring",
    "calf_ring",
    "thigh_ring",
    "forearm_ring",
)
PROTOCOLS: Tuple[str, ...] = ("opp_unique_d8", "skip5_d6")
PROTOCOL_FILE_SUFFIX: Dict[str, str] = {
    "opp_unique_d8": "",
    "skip5_d6": "_skip5",
}
PROTOCOL_CHANNELS: Dict[str, int] = {
    "opp_unique_d8": 96,
    "skip5_d6": 192,
}
ALLOWED_CHANNEL_COUNTS: Tuple[int, ...] = (96, 192)
RING_TENSOR_C_IN: int = 24
SENSOR_TYPE_RING: str = "ring_g2a"

ALLOWED_RUNS: Tuple[Tuple[str, str], ...] = tuple(
    (pair, proto) for pair in RING_PAIRS for proto in PROTOCOLS
)

# Uppercase TA2/FIPAT labels (zero lowercase g/p/q for Pix32.ttf parity)
TA2_LABELS: Dict[str, str] = {
    "thigh_ring": "REGIO FEMORALIS",
    "calf_ring": "REGIO CRURALIS",
    "forearm_ring": "REGIO ANTEBRACHII",
    "thorax_ring": "REGIO THORACIS",
    "cranial_ring": "REGIO CRANII",
}

# Locked B1_w15 + W3a_wn_q95_max configuration
# Verified against gate0_ring_b1_w15_w3a_post_apply_summary.json
MODEL_NAME: str = "CircCNN_shared_H8"
RING_MODE: str = "b1_w15"
TH_POLICY: str = "w3a_wn_q95_max"
FEATURE_CONTRACT: str = "DUAL_FD_PLUS_ALPHA_V2_RES"

TRAIN_SIDS: Tuple[int, ...] = (0, 1, 2)
VAL_SIDS: Tuple[int, ...] = (3,)
TEST_SIDS: Tuple[int, ...] = (4,)
LOCKED_SEED: int = 42

CI_CLIP_ABS: float = 1.2
USE_RHO_PERP: bool = True
RHO_CLIP: float = 5.0
PPERP_MAX_RANK: int = 12

HIDDEN_CH: int = 8
INCLUDE_XY: bool = True
EXTRA_2CLS_DIM: int = 2

EPOCHS: int = 65
BATCH_SIZE: int = 32
LEARNING_RATE: float = 4e-3
W_2CLS: float = 1.5

ALPHA: float = 0.05
WN_CAL_N: int = 500
WN_AUDIT_SAMPLES: int = 2000
CAL_SEED: int = 55000 + TEST_SIDS[0] * 100 + LOCKED_SEED
AUDIT_SEED: int = 9000 + TEST_SIDS[0] * 100 + LOCKED_SEED
UNSEEN_SEED: int = 29000 + TEST_SIDS[0] * 100 + LOCKED_SEED

# Bundle serialization contract
BUNDLE_SCHEMA_VERSION: str = "quick_eit_ring_bundle_v1"
MANIFEST_SCHEMA_VERSION: str = "quick_eit_ring_manifest_v1"
PARAM_KEY_PREFIX: str = "param__"
REQUIRED_BUNDLE_SCALAR_KEYS: Tuple[str, ...] = (
    "schema_version",
    "pair",
    "protocol",
    "sensor_type",
    "model_name",
    "ring_mode",
    "th_policy",
    "feature_contract",
    "C_in",
    "hidden_ch",
    "include_xy",
    "extra_2cls_dim",
    "input_scale",
    "xy_scale",
    "cx_ref",
    "cy_ref",
    "th_val",
    "th_val_q95",
    "th_conformal_95",
    "th_wn_cal_q95",
    "th_binding_source",
    "noise_std",
    "energy_floor",
    "ci_clip_abs",
    "rho_clip",
    "w_2cls",
    "seed",
    "wn_cal_n",
    "cal_seed",
    "audit_seed",
    "unseen_seed",
)
REQUIRED_BUNDLE_ARRAY_KEYS: Tuple[str, ...] = (
    "U_nuis",
    "rho_mu",
    "rho_sd",
)

# Parity check tolerances (matching rounding precision in summary JSON)
PARITY_TOLERANCES: Dict[str, float] = {
    "th_val": 1e-6,
    "auroc_i8": 1e-4,
    "recall_cal": 1e-4,
    "spec_cal": 1e-4,
    "bal2_i8": 1e-4,
    "sector8_acc": 1e-4,
    "sector8_pm1": 1e-4,
    "pe_median_mm": 1e-2,
}

# ΔL logit margin and pw[-3.0, +6.0] SIGNAL bar constants (200 px track)
DELTA_L_EPS: float = 1e-7
DL_LEFT_SPAN: float = 3.0
DL_NEAR_MAX: float = 1.5
DL_RIGHT_MAX: float = 6.0
SIGNAL_TRACK_PX: int = 200
SIGNAL_LIMIT_PX: int = 100
SIGNAL_NEAR_END_PX: int = 125

# Explicit SensorFault thresholds (never raw p05 energy_floor)
FAULT_OPEN_MAX_ABS: float = 1e-12
FAULT_SAT_MAX_ABS: float = 1e6

# Upload guardrail (Section 2 FrameSource reuses this cap)
MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024

# Locked v6 runtime state names
STATE_STANDBY: str = "Standby"
STATE_NO_ANOMALY: str = "NoAnomaly"
STATE_BORDERLINE: str = "Borderline"
STATE_ANOMALY_RESISTIVE: str = "AnomalyResistive"
STATE_ANOMALY_CONDUCTIVE: str = "AnomalyConductive"
STATE_OVERFLOW_CAP: str = "OverflowCap"
STATE_SENSOR_FAULT: str = "SensorFault"
STATE_INVALID_CAL: str = "InvalidCal"

ALL_RUNTIME_STATES: Tuple[str, ...] = (
    STATE_STANDBY,
    STATE_NO_ANOMALY,
    STATE_BORDERLINE,
    STATE_ANOMALY_RESISTIVE,
    STATE_ANOMALY_CONDUCTIVE,
    STATE_OVERFLOW_CAP,
    STATE_SENSOR_FAULT,
    STATE_INVALID_CAL,
)

# Error codes
ERR_CACHE_MISSING: str = "CACHE_MISSING"
ERR_CACHE_INVALID: str = "CACHE_INVALID"
ERR_UNSUPPORTED_PAIR: str = "UNSUPPORTED_PAIR"
ERR_UNSUPPORTED_PROTOCOL: str = "UNSUPPORTED_PROTOCOL"
ERR_INVALID_SHAPE: str = "INVALID_SHAPE"
ERR_MISSING_REF: str = "MISSING_REF"
ERR_NON_FINITE: str = "NON_FINITE"
ERR_INVALID_THRESHOLD: str = "INVALID_THRESHOLD"
ERR_CONTACT_FAULT_FLAG: str = "CONTACT_FAULT_FLAG"
ERR_OPEN_OR_DEAD_FRAME: str = "OPEN_OR_DEAD_FRAME"
ERR_ZERO_STD_FRAME: str = "ZERO_STD_FRAME"
ERR_EXTREME_SATURATION: str = "EXTREME_SATURATION"

# Scientific honesty tags & locked v6 copy (zero lowercase g/p/q in UI strings)
SCOPE_TAGS: Tuple[str, ...] = (
    "ESTIMATED_INT8_BYTES",
    "SIMULATED_INT8_EVAL",
    "DESKTOP_CPU_TIMING_ONLY",
    "SANDBOX_SINGLE_GEOMETRY",
    "NON_CLINICAL_PHANTOM",
    "MCU_NOT_YET_TESTED",
)
EVAL_SCOPE_TAG: str = "SIMULATED_INT8_EVAL"
BYTES_SCOPE_TAG: str = "ESTIMATED_INT8_BYTES"
FOOTPRINT_STRING: str = (
    "1.68 KiB (1,716 B) ESTIMATED_INT8_BYTES · 14,944 MACs · W3a +0 B / +0 MACs"
)
RATIO_CEILING_NOTE: str = (
    "1/th_val spans 47.4x (1.93x cranial_ring opp_unique_d8 vs 91.54x thigh_ring skip5_d6); "
    "F1 ΔL logit margin avoids ratio-ceiling bias."
)
FOOTER_TEXT: str = "PROTOTYPE · NON-CLINICAL"
ORIENTATION_NOTE: str = "Orientation unverified"
SIGNAL_CARD_LABEL: str = "SIGNAL"
DASH_NONE: str = "—"


def dataset_filename(pair: str, protocol: str) -> str:
    """Return the repo `gate0_dual` `.npz` filename for a `(pair, protocol)` run."""
    if pair not in RING_PAIRS:
        raise ValueError(f"Unsupported pair {pair!r}; expected one of {RING_PAIRS}")
    if protocol not in PROTOCOL_FILE_SUFFIX:
        raise ValueError(f"Unsupported protocol {protocol!r}; expected one of {PROTOCOLS}")
    return f"gate0_{pair}{PROTOCOL_FILE_SUFFIX[protocol]}.npz"


def bundle_filename(pair: str, protocol: str) -> str:
    """Return the cached bundle filename `<pair>_<protocol>.npz`."""
    if pair not in RING_PAIRS:
        raise ValueError(f"Unsupported pair {pair!r}; expected one of {RING_PAIRS}")
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unsupported protocol {protocol!r}; expected one of {PROTOCOLS}")
    return f"{pair}_{protocol}.npz"


def to_repo_relative(path: Path) -> str:
    """Format `path` as a POSIX repo-relative path without exposing local roots."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.name
