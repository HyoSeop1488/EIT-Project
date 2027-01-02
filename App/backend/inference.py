"""Safe cache loading and single-frame `SIMULATED_INT8_EVAL` inference engine.

Reuses `src/` preprocessing and `SharedEquivCircCNN.forward_int8_sim()` read-only.
Missing or invalid model bundles fail closed to `InvalidCal` (`CACHE_MISSING` /
`CACHE_INVALID`) and never trigger retraining on the request thread.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from App.backend.constants import (
    ALLOWED_RUNS,
    DEFAULT_CACHE_REL,
    ERR_CACHE_INVALID,
    ERR_CACHE_MISSING,
    ERR_NON_FINITE,
    ERR_UNSUPPORTED_PAIR,
    ERR_UNSUPPORTED_PROTOCOL,
    FEATURE_CONTRACT,
    PARAM_KEY_PREFIX,
    PROTOCOL_CHANNELS,
    PROTOCOLS,
    REPO_ROOT,
    REQUIRED_BUNDLE_ARRAY_KEYS,
    REQUIRED_BUNDLE_SCALAR_KEYS,
    RING_PAIRS,
    RING_TENSOR_C_IN,
    SENSOR_TYPE_RING,
    bundle_filename,
)
from App.backend.state_mapper import (
    check_invalid_cal,
    check_raw_sensor_fault,
    map_runtime_state,
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.circ_cnn_shared import SharedEquivCircCNN, make_ring_tensor
from src.dataset_schema import Gate0Dataset
from src.multimode_pipeline import (
    apply_pperp_real,
    compute_calibrated_fd_features,
    compute_dataset_rho_perp_2d,
    reorder_std_to_rel_if_needed,
)


class BundleLoadError(RuntimeError):
    """Raised when a cached model bundle is absent or fails strict validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class LoadedBundle:
    """Validated in-memory `ring_g2a` bundle ready for single-frame inference."""

    pair: str
    protocol: str
    feature_contract: str
    model: SharedEquivCircCNN
    qparams: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]
    U_nuis: np.ndarray
    rho_mu: np.ndarray
    rho_sd: np.ndarray
    xy_scale: float
    cx_ref: float
    cy_ref: float
    th_val: float
    th_val_q95: float
    th_conformal_95: float
    th_wn_cal_q95: float
    th_binding_source: str
    noise_std: float
    energy_floor: float
    ci_clip_abs: float
    rho_clip: float
    w_2cls: float
    seed: int
    wn_cal_n: int
    cal_seed: int
    audit_seed: int
    unseen_seed: int


def _scalar_str(val: np.ndarray) -> str:
    arr = np.asarray(val)
    if arr.dtype.kind == "O":
        raise BundleLoadError(ERR_CACHE_INVALID, "Object dtype forbidden in bundle")
    if arr.ndim == 0:
        return str(arr.item())
    if arr.size == 1:
        return str(arr.reshape(-1)[0])
    raise BundleLoadError(ERR_CACHE_INVALID, f"Expected scalar string, got shape {arr.shape}")


def _scalar_float(val: np.ndarray, name: str) -> float:
    arr = np.asarray(val)
    if arr.dtype.kind == "O" or arr.dtype.kind == "b":
        raise BundleLoadError(ERR_CACHE_INVALID, f"Invalid dtype for scalar {name}")
    f = float(arr.item())
    if not np.isfinite(f):
        raise BundleLoadError(ERR_CACHE_INVALID, f"Non-finite scalar {name}")
    return f


def _scalar_int(val: np.ndarray, name: str) -> int:
    arr = np.asarray(val)
    if arr.dtype.kind == "O" or arr.dtype.kind == "b":
        raise BundleLoadError(ERR_CACHE_INVALID, f"Invalid dtype for integer {name}")
    return int(arr.item())


def _scalar_bool(val: np.ndarray, name: str) -> bool:
    arr = np.asarray(val)
    if arr.dtype.kind == "O":
        raise BundleLoadError(ERR_CACHE_INVALID, f"Invalid dtype for bool {name}")
    return bool(arr.item())


def resolve_cache_dir(cache_dir: Optional[Path | str] = None) -> Path:
    """Resolve the model bundle cache directory."""
    if cache_dir is None:
        return REPO_ROOT / DEFAULT_CACHE_REL
    return Path(cache_dir)


def load_bundle(
    pair: str,
    protocol: str,
    *,
    cache_dir: Optional[Path | str] = None,
) -> LoadedBundle:
    """Load and validate a cached `.npz` bundle strictly with `allow_pickle=False`."""
    if pair not in RING_PAIRS:
        raise BundleLoadError(ERR_UNSUPPORTED_PAIR, f"Unsupported pair: {pair}")
    if protocol not in PROTOCOLS:
        raise BundleLoadError(ERR_UNSUPPORTED_PROTOCOL, f"Unsupported protocol: {protocol}")

    path = resolve_cache_dir(cache_dir) / bundle_filename(pair, protocol)
    if not path.is_file():
        raise BundleLoadError(
            ERR_CACHE_MISSING,
            f"Missing bundle for {pair}:{protocol}; run prepare_models.py offline.",
        )

    try:
        data = np.load(str(path), allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        raise BundleLoadError(
            ERR_CACHE_INVALID,
            f"Failed to load bundle safely for {pair}:{protocol}: {exc.__class__.__name__}",
        ) from exc

    with data:
        keys = set(data.files)
        missing = [
            k
            for k in (*REQUIRED_BUNDLE_SCALAR_KEYS, *REQUIRED_BUNDLE_ARRAY_KEYS)
            if k not in keys
        ]
        if missing:
            raise BundleLoadError(
                ERR_CACHE_INVALID,
                f"Bundle missing required keys: {missing}",
            )

        for k in keys:
            if data[k].dtype.kind == "O":
                raise BundleLoadError(
                    ERR_CACHE_INVALID,
                    f"Bundle key {k!r} uses forbidden object dtype",
                )

        file_pair = _scalar_str(data["pair"])
        file_proto = _scalar_str(data["protocol"])
        file_sensor = _scalar_str(data["sensor_type"])
        feature_contract = _scalar_str(data["feature_contract"])
        if file_pair != pair or file_proto != protocol:
            raise BundleLoadError(
                ERR_CACHE_INVALID,
                f"Bundle identity mismatch: expected {pair}:{protocol}, got {file_pair}:{file_proto}",
            )
        if file_sensor != SENSOR_TYPE_RING:
            raise BundleLoadError(ERR_CACHE_INVALID, f"Unsupported sensor_type {file_sensor!r}")
        if feature_contract != FEATURE_CONTRACT:
            raise BundleLoadError(
                ERR_CACHE_INVALID,
                f"Unexpected feature_contract {feature_contract!r}",
            )

        c_in = _scalar_int(data["C_in"], "C_in")
        hidden_ch = _scalar_int(data["hidden_ch"], "hidden_ch")
        include_xy = _scalar_bool(data["include_xy"], "include_xy")
        extra_2cls_dim = _scalar_int(data["extra_2cls_dim"], "extra_2cls_dim")
        if c_in != RING_TENSOR_C_IN or hidden_ch != 8 or not include_xy or extra_2cls_dim != 2:
            raise BundleLoadError(
                ERR_CACHE_INVALID,
                f"Unexpected model geometry: C_in={c_in}, H={hidden_ch}, xy={include_xy}, extra={extra_2cls_dim}",
            )

        input_scale = _scalar_float(data["input_scale"], "input_scale")
        th_val = _scalar_float(data["th_val"], "th_val")
        if input_scale <= 0.0:
            raise BundleLoadError(ERR_CACHE_INVALID, "input_scale must be > 0")
        if th_val <= 0.0 or th_val >= 1.0:
            raise BundleLoadError(ERR_CACHE_INVALID, "th_val must lie strictly inside (0, 1)")

        u_nuis = np.asarray(data["U_nuis"], dtype=np.float64)
        expected_2m = 2 * PROTOCOL_CHANNELS[protocol]
        if u_nuis.ndim != 2 or u_nuis.shape[0] != expected_2m or not np.all(np.isfinite(u_nuis)):
            raise BundleLoadError(
                ERR_CACHE_INVALID,
                f"U_nuis must be finite 2D array with {expected_2m} rows, got {u_nuis.shape}",
            )

        rho_mu = np.asarray(data["rho_mu"], dtype=np.float64)
        rho_sd = np.asarray(data["rho_sd"], dtype=np.float64)
        if (
            rho_mu.shape != (1, extra_2cls_dim)
            or rho_sd.shape != (1, extra_2cls_dim)
            or not np.all(np.isfinite(rho_mu))
            or not np.all(np.isfinite(rho_sd))
            or np.any(rho_sd <= 0.0)
        ):
            raise BundleLoadError(ERR_CACHE_INVALID, "Invalid rho_mu/rho_sd scaler arrays")

        param_keys = sorted(k for k in keys if k.startswith(PARAM_KEY_PREFIX))
        if not param_keys:
            raise BundleLoadError(ERR_CACHE_INVALID, "Bundle contains no model parameters")
        params: Dict[str, np.ndarray] = {
            k[len(PARAM_KEY_PREFIX) :]: np.asarray(data[k], dtype=np.float64).copy()
            for k in param_keys
        }

        seed = _scalar_int(data["seed"], "seed")
        model = SharedEquivCircCNN(
            C_in=c_in,
            hidden_ch=hidden_ch,
            include_xy=include_xy,
            extra_2cls_dim=extra_2cls_dim,
            seed=seed,
        )
        try:
            model.set_params(params, input_scale=input_scale)
        except Exception as exc:  # noqa: BLE001
            raise BundleLoadError(
                ERR_CACHE_INVALID,
                f"Model parameter validation failed: {exc}",
            ) from exc

        ci_clip_abs = _scalar_float(data["ci_clip_abs"], "ci_clip_abs")
        rho_clip = _scalar_float(data["rho_clip"], "rho_clip")
        if ci_clip_abs <= 0.0 or rho_clip <= 0.0:
            raise BundleLoadError(ERR_CACHE_INVALID, "Clip constants must be > 0")

        xy_scale = _scalar_float(data["xy_scale"], "xy_scale")
        if xy_scale <= 0.0:
            raise BundleLoadError(ERR_CACHE_INVALID, "xy_scale must be > 0")

        qparams = model.quantize_int8_sim()
        return LoadedBundle(
            pair=pair,
            protocol=protocol,
            feature_contract=feature_contract,
            model=model,
            qparams=qparams,
            U_nuis=u_nuis.copy(),
            rho_mu=rho_mu.copy(),
            rho_sd=rho_sd.copy(),
            xy_scale=xy_scale,
            cx_ref=_scalar_float(data["cx_ref"], "cx_ref"),
            cy_ref=_scalar_float(data["cy_ref"], "cy_ref"),
            th_val=th_val,
            th_val_q95=_scalar_float(data["th_val_q95"], "th_val_q95"),
            th_conformal_95=_scalar_float(data["th_conformal_95"], "th_conformal_95"),
            th_wn_cal_q95=_scalar_float(data["th_wn_cal_q95"], "th_wn_cal_q95"),
            th_binding_source=_scalar_str(data["th_binding_source"]),
            noise_std=_scalar_float(data["noise_std"], "noise_std"),
            energy_floor=_scalar_float(data["energy_floor"], "energy_floor"),
            ci_clip_abs=ci_clip_abs,
            rho_clip=rho_clip,
            w_2cls=_scalar_float(data["w_2cls"], "w_2cls"),
            seed=seed,
            wn_cal_n=_scalar_int(data["wn_cal_n"], "wn_cal_n"),
            cal_seed=_scalar_int(data["cal_seed"], "cal_seed"),
            audit_seed=_scalar_int(data["audit_seed"], "audit_seed"),
            unseen_seed=_scalar_int(data["unseen_seed"], "unseen_seed"),
        )


def _single_sample_dataset(
    V_10k: np.ndarray,
    V_100k: np.ndarray,
    V_ref_10k: np.ndarray,
    V_ref_100k: np.ndarray,
    *,
    protocol: str,
) -> Gate0Dataset:
    """Wrap one validated frame in a lightweight `Gate0Dataset` for `src/` calls."""
    v1 = np.asarray(V_10k, dtype=np.complex128).reshape(1, -1)
    v2 = np.asarray(V_100k, dtype=np.complex128).reshape(1, -1)
    vr1 = np.asarray(V_ref_10k, dtype=np.complex128).reshape(1, -1)
    vr2 = np.asarray(V_ref_100k, dtype=np.complex128).reshape(1, -1)
    return Gate0Dataset(
        V_10k=v1,
        V_100k=v2,
        V_ref_10k=vr1,
        V_ref_100k=vr2,
        label_bin=np.zeros((1,), dtype=np.int64),
        sector8=np.full((1,), -1, dtype=np.int64),
        lesion_xyz_r=np.zeros((1, 4), dtype=np.float64),
        mask_3d=np.zeros((1, 1, 1), dtype=np.uint8),
        anatomy_slice=np.zeros((1, 1), dtype=np.uint8),
        meta_shift=np.zeros((1, 3), dtype=np.float64),
        subject_id=np.zeros((1,), dtype=np.int64),
        mode="ring_inference",
        protocol=protocol,
        sensor_type=SENSOR_TYPE_RING,
    )


class InferenceEngine:
    """Lazy-loading single-frame inference wrapper around uncommitted `.npz` bundles."""

    def __init__(self, cache_dir: Optional[Path | str] = None) -> None:
        self.cache_dir: Path = resolve_cache_dir(cache_dir)
        self._bundles: Dict[Tuple[str, str], LoadedBundle] = {}

    def clear_cache(self) -> None:
        """Drop in-memory bundle references (does not touch disk)."""
        self._bundles.clear()

    def get_bundle(self, pair: str, protocol: str) -> LoadedBundle:
        """Load and memoize a validated bundle for `(pair, protocol)`."""
        key = (pair, protocol)
        if key not in self._bundles:
            self._bundles[key] = load_bundle(pair, protocol, cache_dir=self.cache_dir)
        return self._bundles[key]

    def list_cached_bundles(self) -> List[Dict[str, Any]]:
        """Report logical status for all 10 allowed `ring_g2a` runs (no local paths)."""
        rows: List[Dict[str, Any]] = []
        for pair, protocol in ALLOWED_RUNS:
            status = "ready"
            error_code: Optional[str] = None
            th_val: Optional[float] = None
            th_binding_source: Optional[str] = None
            try:
                bundle = self.get_bundle(pair, protocol)
                th_val = round(bundle.th_val, 6)
                th_binding_source = bundle.th_binding_source
            except BundleLoadError as exc:
                status = "missing" if exc.code == ERR_CACHE_MISSING else "invalid"
                error_code = exc.code
            rows.append(
                {
                    "id": f"{pair}:{protocol}",
                    "pair": pair,
                    "protocol": protocol,
                    "status": status,
                    "error_code": error_code,
                    "th_val": th_val,
                    "th_binding_source": th_binding_source,
                }
            )
        return rows

    def infer_frame(
        self,
        *,
        pair: str,
        protocol: str,
        V_10k: Optional[np.ndarray],
        V_100k: Optional[np.ndarray],
        V_ref_10k: Optional[np.ndarray],
        V_ref_100k: Optional[np.ndarray],
        scanning: bool = True,
        input_rel_order: bool = False,
        contact_fault: bool = False,
        frame_meta: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run strict guarded single-frame inference and map onto a locked v6 state."""
        meta: Dict[str, Any] = dict(frame_meta) if frame_meta else {}

        try:
            bundle = self.get_bundle(pair, protocol)
        except BundleLoadError as exc:
            return map_runtime_state(
                pair=pair,
                protocol=protocol,
                scanning=scanning,
                invalid_cal_code=exc.code,
                extra_telemetry={**meta, "error_message": str(exc)},
            )

        # 1. InvalidCal validation (inputs + calibration)
        invalid_code = check_invalid_cal(
            pair=pair,
            protocol=protocol,
            V_10k=V_10k,
            V_100k=V_100k,
            V_ref_10k=V_ref_10k,
            V_ref_100k=V_ref_100k,
            th_val=bundle.th_val,
        )
        if invalid_code is not None:
            return map_runtime_state(
                pair=pair,
                protocol=protocol,
                scanning=scanning,
                th_val=bundle.th_val,
                th_binding_source=bundle.th_binding_source,
                energy_floor=bundle.energy_floor,
                invalid_cal_code=invalid_code,
                extra_telemetry=meta,
            )

        # 2. Explicit SensorFault guard (never raw p05 energy_floor)
        fault_code = check_raw_sensor_fault(
            V_10k,
            V_100k,
            contact_fault=contact_fault,
        )
        if fault_code is not None:
            return map_runtime_state(
                pair=pair,
                protocol=protocol,
                scanning=scanning,
                th_val=bundle.th_val,
                th_binding_source=bundle.th_binding_source,
                energy_floor=bundle.energy_floor,
                sensor_fault_code=fault_code,
                extra_telemetry=meta,
            )

        # 3. Standby short-circuit when idle
        if not scanning:
            return map_runtime_state(
                pair=pair,
                protocol=protocol,
                scanning=False,
                th_val=bundle.th_val,
                th_binding_source=bundle.th_binding_source,
                energy_floor=bundle.energy_floor,
                extra_telemetry=meta,
            )

        # 4. Exact read-only src/ preprocessing + SIMULATED_INT8_EVAL forward pass
        assert V_10k is not None and V_100k is not None
        assert V_ref_10k is not None and V_ref_100k is not None
        ds_1 = _single_sample_dataset(
            V_10k,
            V_100k,
            V_ref_10k,
            V_ref_100k,
            protocol=protocol,
        )
        X_1 = reorder_std_to_rel_if_needed(
            compute_calibrated_fd_features(ds_1, ci_clip_abs=bundle.ci_clip_abs),
            protocol=protocol,
            sensor_type=SENSOR_TYPE_RING,
            input_rel_order=input_rel_order,
        )
        X_proj = apply_pperp_real(X_1, bundle.U_nuis)
        energy_norm = float(np.linalg.norm(X_proj[0]))
        below_energy_floor = energy_norm < bundle.energy_floor

        R_1 = make_ring_tensor(X_proj, protocol=protocol, normalize_l2=False)
        rho_1 = compute_dataset_rho_perp_2d(
            ds_1,
            clip_abs=bundle.ci_clip_abs,
            rho_clip=bundle.rho_clip,
        )
        rho_s = (rho_1 - bundle.rho_mu) / bundle.rho_sd

        if not (np.all(np.isfinite(R_1)) and np.all(np.isfinite(rho_s))):
            return map_runtime_state(
                pair=pair,
                protocol=protocol,
                scanning=scanning,
                th_val=bundle.th_val,
                th_binding_source=bundle.th_binding_source,
                energy_norm=energy_norm,
                energy_floor=bundle.energy_floor,
                below_energy_floor=below_energy_floor,
                invalid_cal_code=ERR_NON_FINITE,
                extra_telemetry=meta,
            )

        out = bundle.model.forward_int8_sim(R_1, qparams=bundle.qparams, X_extra=rho_s)
        xy_norm = out["xy"][0] if "xy" in out else None
        extra_out = {
            **meta,
            "th_val_q95": round(bundle.th_val_q95, 6),
            "th_conformal_95": round(bundle.th_conformal_95, 6),
            "th_wn_cal_q95": round(bundle.th_wn_cal_q95, 6),
            "noise_std": bundle.noise_std,
            "input_rel_order": bool(input_rel_order),
        }
        return map_runtime_state(
            pair=pair,
            protocol=protocol,
            scanning=True,
            p_bin=float(out["bin"][0]),
            p_2cls=float(out["2cls"][0]),
            s8_probs=out["s8"][0],
            xy_norm=xy_norm,
            th_val=bundle.th_val,
            th_binding_source=bundle.th_binding_source,
            energy_norm=energy_norm,
            energy_floor=bundle.energy_floor,
            below_energy_floor=below_energy_floor,
            extra_telemetry=extra_out,
        )
