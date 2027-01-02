"""Deterministic ΔL logit-margin math and locked v6 8-state mapping."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

import numpy as np

from App.backend.constants import (
    ALLOWED_CHANNEL_COUNTS,
    BYTES_SCOPE_TAG,
    DASH_NONE,
    DELTA_L_EPS,
    DL_LEFT_SPAN,
    DL_NEAR_MAX,
    DL_RIGHT_MAX,
    ERR_CONTACT_FAULT_FLAG,
    ERR_EXTREME_SATURATION,
    ERR_INVALID_SHAPE,
    ERR_INVALID_THRESHOLD,
    ERR_MISSING_REF,
    ERR_NON_FINITE,
    ERR_OPEN_OR_DEAD_FRAME,
    ERR_UNSUPPORTED_PAIR,
    ERR_UNSUPPORTED_PROTOCOL,
    ERR_ZERO_STD_FRAME,
    EVAL_SCOPE_TAG,
    FAULT_OPEN_MAX_ABS,
    FAULT_SAT_MAX_ABS,
    FOOTER_TEXT,
    FOOTPRINT_STRING,
    ORIENTATION_NOTE,
    PROTOCOL_CHANNELS,
    PROTOCOLS,
    RATIO_CEILING_NOTE,
    RING_PAIRS,
    SCOPE_TAGS,
    SIGNAL_CARD_LABEL,
    SIGNAL_LIMIT_PX,
    SIGNAL_TRACK_PX,
    STATE_ANOMALY_CONDUCTIVE,
    STATE_ANOMALY_RESISTIVE,
    STATE_BORDERLINE,
    STATE_INVALID_CAL,
    STATE_NO_ANOMALY,
    STATE_OVERFLOW_CAP,
    STATE_SENSOR_FAULT,
    STATE_STANDBY,
    TA2_LABELS,
)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _round_half_up(value: float) -> int:
    """Round non-negative value half-up so ΔL=+0.75 maps to 113 px (locked v6 spec)."""
    return int(math.floor(value + 0.5))


def _logit_clamped(prob: float, eps: float = DELTA_L_EPS) -> float:
    p = float(prob)
    if not math.isfinite(p):
        raise ValueError(f"Probability must be finite, got {prob!r}")
    pc = _clamp(p, eps, 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def compute_delta_l(score: float, th_val: float, *, eps: float = DELTA_L_EPS) -> float:
    """Compute ΔL = logit(clamp(score)) - logit(clamp(th_val)).

    `SharedEquivCircCNN.forward_int8_sim()` returns post-sigmoid probabilities,
    so clamping both `score` and `th_val` to `[1e-7, 1 - 1e-7]` prevents infinities.
    """
    return _logit_clamped(score, eps=eps) - _logit_clamped(th_val, eps=eps)


def compute_bar_px(delta_l: float) -> int:
    """Map ΔL onto the 200 px piecewise `pw[-3.0, +6.0]` SIGNAL track.

    - ΔL <= 0.0: half-up round of `100.0 * clamp((ΔL + 3.0) / 3.0, 0.0, 1.0)`
    - ΔL > 0.0: half-up round of `100.0 + 100.0 * clamp(ΔL / 6.0, 0.0, 1.0)`
    """
    dl = float(delta_l)
    if not math.isfinite(dl):
        raise ValueError(f"delta_l must be finite, got {delta_l!r}")
    half = float(SIGNAL_LIMIT_PX)
    if dl <= 0.0:
        frac = _clamp((dl + DL_LEFT_SPAN) / DL_LEFT_SPAN, 0.0, 1.0)
        return int(_clamp(_round_half_up(half * frac), 0, SIGNAL_LIMIT_PX))
    frac = _clamp(dl / DL_RIGHT_MAX, 0.0, 1.0)
    return int(_clamp(_round_half_up(half + half * frac), SIGNAL_LIMIT_PX, SIGNAL_TRACK_PX))


def _is_finite_array(arr: Optional[np.ndarray]) -> bool:
    if arr is None:
        return False
    a = np.asarray(arr)
    if a.size == 0:
        return False
    if np.iscomplexobj(a):
        return bool(np.all(np.isfinite(a.real)) and np.all(np.isfinite(a.imag)))
    return bool(np.all(np.isfinite(a)))


def check_invalid_cal(
    *,
    pair: str,
    protocol: str,
    V_10k: Optional[np.ndarray] = None,
    V_100k: Optional[np.ndarray] = None,
    V_ref_10k: Optional[np.ndarray] = None,
    V_ref_100k: Optional[np.ndarray] = None,
    th_val: Optional[float] = None,
    cache_error: Optional[str] = None,
) -> Optional[str]:
    """Return an `InvalidCal` error code if inputs/calibration fail closed, else None."""
    if cache_error:
        return str(cache_error)
    if pair not in RING_PAIRS:
        return ERR_UNSUPPORTED_PAIR
    if protocol not in PROTOCOLS:
        return ERR_UNSUPPORTED_PROTOCOL

    expected_m = PROTOCOL_CHANNELS[protocol]
    if V_ref_10k is None or V_ref_100k is None:
        return ERR_MISSING_REF
    vr1 = np.asarray(V_ref_10k)
    vr2 = np.asarray(V_ref_100k)
    if vr1.size == 0 or vr2.size == 0:
        return ERR_MISSING_REF
    if vr1.ndim != 1 or vr2.ndim != 1 or vr1.shape != vr2.shape:
        return ERR_INVALID_SHAPE
    if int(vr1.shape[0]) not in ALLOWED_CHANNEL_COUNTS or int(vr1.shape[0]) != expected_m:
        return ERR_INVALID_SHAPE
    if not _is_finite_array(vr1) or not _is_finite_array(vr2):
        return ERR_NON_FINITE

    if V_10k is None or V_100k is None:
        return ERR_INVALID_SHAPE
    v1 = np.asarray(V_10k)
    v2 = np.asarray(V_100k)
    if v1.ndim != 1 or v2.ndim != 1 or v1.shape != v2.shape:
        return ERR_INVALID_SHAPE
    if int(v1.shape[0]) not in ALLOWED_CHANNEL_COUNTS or int(v1.shape[0]) != expected_m:
        return ERR_INVALID_SHAPE
    if not _is_finite_array(v1) or not _is_finite_array(v2):
        return ERR_NON_FINITE

    if th_val is None or isinstance(th_val, (bool, np.bool_)):
        return ERR_INVALID_THRESHOLD
    try:
        th_f = float(th_val)
    except (TypeError, ValueError):
        return ERR_INVALID_THRESHOLD
    if not math.isfinite(th_f) or th_f <= 0.0 or th_f >= 1.0:
        return ERR_INVALID_THRESHOLD

    return None


def check_raw_sensor_fault(
    V_10k: Optional[np.ndarray],
    V_100k: Optional[np.ndarray],
    *,
    contact_fault: bool = False,
) -> Optional[str]:
    """Explicit electrode/signal fault check (never uses raw p05 `energy_floor`)."""
    if bool(contact_fault):
        return ERR_CONTACT_FAULT_FLAG
    if V_10k is None or V_100k is None:
        return ERR_OPEN_OR_DEAD_FRAME

    m1 = np.abs(np.asarray(V_10k))
    m2 = np.abs(np.asarray(V_100k))
    if m1.size == 0 or m2.size == 0:
        return ERR_OPEN_OR_DEAD_FRAME

    max_abs = float(max(np.max(m1), np.max(m2)))
    if not math.isfinite(max_abs):
        return ERR_EXTREME_SATURATION
    if max_abs <= FAULT_OPEN_MAX_ABS:
        return ERR_OPEN_OR_DEAD_FRAME
    if float(np.std(m1)) == 0.0 or float(np.std(m2)) == 0.0:
        return ERR_ZERO_STD_FRAME
    if max_abs >= FAULT_SAT_MAX_ABS:
        return ERR_EXTREME_SATURATION
    return None


def _base_telemetry(
    *,
    pair: str,
    protocol: str,
    delta_l: Optional[float] = None,
    p_bin: Optional[float] = None,
    p_2cls: Optional[float] = None,
    sec8: Optional[int] = None,
    display_sector: Optional[int] = None,
    xy_norm: Optional[list[float]] = None,
    th_val: Optional[float] = None,
    th_binding_source: Optional[str] = None,
    energy_norm: Optional[float] = None,
    energy_floor: Optional[float] = None,
    below_energy_floor: Optional[bool] = None,
    error_code: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "pair": pair,
        "protocol": protocol,
        "delta_l": round(float(delta_l), 6) if delta_l is not None else None,
        "p_bin": round(float(p_bin), 6) if p_bin is not None else None,
        "p_2cls": round(float(p_2cls), 6) if p_2cls is not None else None,
        "sec8": int(sec8) if sec8 is not None else None,
        "display_sector": int(display_sector) if display_sector is not None else None,
        "xy_norm": xy_norm,
        "th_val": round(float(th_val), 6) if th_val is not None else None,
        "th_binding_source": th_binding_source,
        "energy_norm": round(float(energy_norm), 8) if energy_norm is not None else None,
        "energy_floor": round(float(energy_floor), 8) if energy_floor is not None else None,
        "below_energy_floor": bool(below_energy_floor) if below_energy_floor is not None else None,
        "error_code": error_code,
        "eval_scope": EVAL_SCOPE_TAG,
        "bytes_scope": BYTES_SCOPE_TAG,
        "scope_tags": list(SCOPE_TAGS),
        "footprint": FOOTPRINT_STRING,
        "ratio_ceiling_note": RATIO_CEILING_NOTE,
    }
    if extra:
        out.update(dict(extra))
    return out


def _display_payload(
    *,
    state: str,
    header_status: str,
    header_dot: str,
    button_variant: str,
    banner_title: str,
    banner_tone: str,
    type_value: str,
    type_sub: str,
    type_swatch: str,
    location_text: str,
    signal_hero: str,
    signal_tone: str,
    bar_px: int,
    bar_tone: str,
    overflow: bool,
    active_sector: Optional[int],
    sector_tone: str,
    pair: str,
) -> Dict[str, Any]:
    return {
        "state": state,
        "header_status": header_status,
        "header_dot": header_dot,
        "button_variant": button_variant,
        "banner_title": banner_title,
        "banner_tone": banner_tone,
        "type_value": type_value,
        "type_sub": type_sub,
        "type_swatch": type_swatch,
        "location_text": location_text,
        "signal_label": SIGNAL_CARD_LABEL,
        "signal_hero": signal_hero,
        "signal_tone": signal_tone,
        "bar_px": int(bar_px),
        "bar_track_px": SIGNAL_TRACK_PX,
        "bar_limit_px": SIGNAL_LIMIT_PX,
        "bar_tone": bar_tone,
        "overflow": bool(overflow),
        "active_sector": int(active_sector) if active_sector is not None else None,
        "sector_tone": sector_tone,
        "scan_area": TA2_LABELS.get(pair, "UNKNOWN"),
        "orientation_note": ORIENTATION_NOTE,
        "footer_text": FOOTER_TEXT,
    }


def map_runtime_state(
    *,
    pair: str,
    protocol: str,
    scanning: bool = True,
    p_bin: Optional[float] = None,
    p_2cls: Optional[float] = None,
    s8_probs: Optional[np.ndarray] = None,
    xy_norm: Optional[np.ndarray] = None,
    th_val: Optional[float] = None,
    th_binding_source: Optional[str] = None,
    energy_norm: Optional[float] = None,
    energy_floor: Optional[float] = None,
    below_energy_floor: Optional[bool] = None,
    invalid_cal_code: Optional[str] = None,
    sensor_fault_code: Optional[str] = None,
    extra_telemetry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Assign locked v6 runtime state using strict precedence order.

    Precedence:
      1. InvalidCal
      2. SensorFault
      3. Standby
      4. NoAnomaly (ΔL < 0.0)
      5. Borderline (0.0 <= ΔL < +1.5)
      6. OverflowCap (ΔL >= +6.0)
      7. AnomalyResistive (p_2cls < 0.5) / AnomalyConductive (p_2cls >= 0.5)
    """
    xy_list: Optional[list[float]] = None
    if xy_norm is not None:
        xy_arr = np.asarray(xy_norm, dtype=np.float64).reshape(-1)
        if xy_arr.size >= 2 and np.all(np.isfinite(xy_arr[:2])):
            xy_list = [round(float(xy_arr[0]), 6), round(float(xy_arr[1]), 6)]

    # 1. InvalidCal (checked first, fail closed)
    if invalid_cal_code:
        return {
            "state": STATE_INVALID_CAL,
            "display": _display_payload(
                state=STATE_INVALID_CAL,
                header_status="NO CAL",
                header_dot="hollow_amber",
                button_variant="Locked",
                banner_title="CALIBRATION ERROR",
                banner_tone="amber",
                type_value="Error",
                type_sub="RE-CALIBRATE",
                type_swatch="none",
                location_text=DASH_NONE,
                signal_hero="INVALID CAL.",
                signal_tone="amber",
                bar_px=0,
                bar_tone="none",
                overflow=False,
                active_sector=None,
                sector_tone="none",
                pair=pair,
            ),
            "telemetry": _base_telemetry(
                pair=pair,
                protocol=protocol,
                th_val=th_val,
                th_binding_source=th_binding_source,
                energy_norm=energy_norm,
                energy_floor=energy_floor,
                below_energy_floor=below_energy_floor,
                error_code=invalid_cal_code,
                extra=extra_telemetry,
            ),
        }

    # 2. SensorFault (explicit rule, never raw p05 energy_floor)
    if sensor_fault_code:
        return {
            "state": STATE_SENSOR_FAULT,
            "display": _display_payload(
                state=STATE_SENSOR_FAULT,
                header_status="FAULT",
                header_dot="solid_amber",
                button_variant="Fault",
                banner_title="CONTACT FAULT",
                banner_tone="amber",
                type_value="Fault",
                type_sub="CHECK BELT",
                type_swatch="none",
                location_text=DASH_NONE,
                signal_hero="NO DATA",
                signal_tone="amber",
                bar_px=0,
                bar_tone="none",
                overflow=False,
                active_sector=None,
                sector_tone="none",
                pair=pair,
            ),
            "telemetry": _base_telemetry(
                pair=pair,
                protocol=protocol,
                th_val=th_val,
                th_binding_source=th_binding_source,
                energy_norm=energy_norm,
                energy_floor=energy_floor,
                below_energy_floor=below_energy_floor,
                error_code=sensor_fault_code,
                extra=extra_telemetry,
            ),
        }

    # 3. Standby
    if not scanning:
        return {
            "state": STATE_STANDBY,
            "display": _display_payload(
                state=STATE_STANDBY,
                header_status="Ready",
                header_dot="hollow_muted",
                button_variant="Start",
                banner_title="READY TO SCAN",
                banner_tone="muted",
                type_value="None",
                type_sub="NO SIGNAL",
                type_swatch="none",
                location_text=DASH_NONE,
                signal_hero=DASH_NONE,
                signal_tone="muted",
                bar_px=0,
                bar_tone="none",
                overflow=False,
                active_sector=None,
                sector_tone="none",
                pair=pair,
            ),
            "telemetry": _base_telemetry(
                pair=pair,
                protocol=protocol,
                th_val=th_val,
                th_binding_source=th_binding_source,
                energy_norm=energy_norm,
                energy_floor=energy_floor,
                below_energy_floor=below_energy_floor,
                extra=extra_telemetry,
            ),
        }

    # Guard numeric model outputs before computing ΔL
    if (
        p_bin is None
        or p_2cls is None
        or s8_probs is None
        or th_val is None
        or not math.isfinite(float(p_bin))
        or not math.isfinite(float(p_2cls))
        or not math.isfinite(float(th_val))
        or float(th_val) <= 0.0
        or float(th_val) >= 1.0
    ):
        return map_runtime_state(
            pair=pair,
            protocol=protocol,
            scanning=scanning,
            th_val=th_val,
            th_binding_source=th_binding_source,
            invalid_cal_code=ERR_NON_FINITE,
            extra_telemetry=extra_telemetry,
        )

    s8_arr = np.asarray(s8_probs, dtype=np.float64).reshape(-1)
    if s8_arr.size != 8 or not np.all(np.isfinite(s8_arr)):
        return map_runtime_state(
            pair=pair,
            protocol=protocol,
            scanning=scanning,
            th_val=th_val,
            th_binding_source=th_binding_source,
            invalid_cal_code=ERR_INVALID_SHAPE,
            extra_telemetry=extra_telemetry,
        )

    p_bin_f = float(p_bin)
    p_2cls_f = float(p_2cls)
    th_f = float(th_val)
    sec8 = int(np.argmax(s8_arr))
    display_sector = sec8 + 1
    delta_l = compute_delta_l(p_bin_f, th_f)
    bar_px = compute_bar_px(delta_l)
    is_conductive = p_2cls_f >= 0.5

    type_value = "Conductive" if is_conductive else "Resistive"
    type_sub = "HIGHER COND." if is_conductive else "LOWER COND."
    swatch = "conductive_solid" if is_conductive else "resistive_hatch"
    class_tone = "conductive" if is_conductive else "resistive"

    # 4. NoAnomaly (ΔL < 0.0)
    if delta_l < 0.0:
        return {
            "state": STATE_NO_ANOMALY,
            "display": _display_payload(
                state=STATE_NO_ANOMALY,
                header_status="SCANNING",
                header_dot="solid_green",
                button_variant="Stop",
                banner_title="NO ANOMALY DETECTED",
                banner_tone="primary",
                type_value="None",
                type_sub="WITHIN LIMIT",
                type_swatch="none",
                location_text=DASH_NONE,
                signal_hero="BELOW LIMIT",
                signal_tone="primary",
                bar_px=bar_px,
                bar_tone="neutral",
                overflow=False,
                active_sector=None,
                sector_tone="none",
                pair=pair,
            ),
            "telemetry": _base_telemetry(
                pair=pair,
                protocol=protocol,
                delta_l=delta_l,
                p_bin=p_bin_f,
                p_2cls=p_2cls_f,
                sec8=sec8,
                display_sector=display_sector,
                xy_norm=xy_list,
                th_val=th_f,
                th_binding_source=th_binding_source,
                energy_norm=energy_norm,
                energy_floor=energy_floor,
                below_energy_floor=below_energy_floor,
                extra=extra_telemetry,
            ),
        }

    # 5. Borderline (0.0 <= ΔL < +1.5)
    if delta_l < DL_NEAR_MAX:
        return {
            "state": STATE_BORDERLINE,
            "display": _display_payload(
                state=STATE_BORDERLINE,
                header_status="SCANNING",
                header_dot="solid_green",
                button_variant="Stop",
                banner_title="POSSIBLE ANOMALY",
                banner_tone="amber",
                type_value=type_value,
                type_sub=type_sub,
                type_swatch=swatch,
                location_text=f"S{display_sector}",
                signal_hero="NEAR LIMIT",
                signal_tone="amber",
                bar_px=bar_px,
                bar_tone="amber",
                overflow=False,
                active_sector=display_sector,
                sector_tone="borderline_amber",
                pair=pair,
            ),
            "telemetry": _base_telemetry(
                pair=pair,
                protocol=protocol,
                delta_l=delta_l,
                p_bin=p_bin_f,
                p_2cls=p_2cls_f,
                sec8=sec8,
                display_sector=display_sector,
                xy_norm=xy_list,
                th_val=th_f,
                th_binding_source=th_binding_source,
                energy_norm=energy_norm,
                energy_floor=energy_floor,
                below_energy_floor=below_energy_floor,
                extra=extra_telemetry,
            ),
        }

    # 6. OverflowCap (ΔL >= +6.0)
    if delta_l >= DL_RIGHT_MAX:
        return {
            "state": STATE_OVERFLOW_CAP,
            "display": _display_payload(
                state=STATE_OVERFLOW_CAP,
                header_status="SCANNING",
                header_dot="solid_green",
                button_variant="Stop",
                banner_title="ANOMALY DETECTED",
                banner_tone="amber",
                type_value=type_value,
                type_sub=type_sub,
                type_swatch=swatch,
                location_text=f"S{display_sector}",
                signal_hero="ABOVE LIMIT",
                signal_tone="primary",
                bar_px=SIGNAL_TRACK_PX,
                bar_tone=class_tone,
                overflow=True,
                active_sector=display_sector,
                sector_tone=class_tone,
                pair=pair,
            ),
            "telemetry": _base_telemetry(
                pair=pair,
                protocol=protocol,
                delta_l=delta_l,
                p_bin=p_bin_f,
                p_2cls=p_2cls_f,
                sec8=sec8,
                display_sector=display_sector,
                xy_norm=xy_list,
                th_val=th_f,
                th_binding_source=th_binding_source,
                energy_norm=energy_norm,
                energy_floor=energy_floor,
                below_energy_floor=below_energy_floor,
                extra=extra_telemetry,
            ),
        }

    # 7. AnomalyResistive / AnomalyConductive (+1.5 <= ΔL < +6.0)
    state_name = STATE_ANOMALY_CONDUCTIVE if is_conductive else STATE_ANOMALY_RESISTIVE
    return {
        "state": state_name,
        "display": _display_payload(
            state=state_name,
            header_status="SCANNING",
            header_dot="solid_green",
            button_variant="Stop",
            banner_title="ANOMALY DETECTED",
            banner_tone="amber",
            type_value=type_value,
            type_sub=type_sub,
            type_swatch=swatch,
            location_text=f"S{display_sector}",
            signal_hero="ABOVE LIMIT",
            signal_tone="primary",
            bar_px=bar_px,
            bar_tone=class_tone,
            overflow=False,
            active_sector=display_sector,
            sector_tone=class_tone,
            pair=pair,
        ),
        "telemetry": _base_telemetry(
            pair=pair,
            protocol=protocol,
            delta_l=delta_l,
            p_bin=p_bin_f,
            p_2cls=p_2cls_f,
            sec8=sec8,
            display_sector=display_sector,
            xy_norm=xy_list,
            th_val=th_f,
            th_binding_source=th_binding_source,
            energy_norm=energy_norm,
            energy_floor=energy_floor,
            below_energy_floor=below_energy_floor,
            extra=extra_telemetry,
        ),
    }
