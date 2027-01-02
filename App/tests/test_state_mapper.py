"""Unit tests for ΔL logit-margin math, pw[-3.0,+6.0] bar scaling, and 8-state mapping."""

from __future__ import annotations

import math
import unittest

import numpy as np

from App.backend.constants import (
    ALL_RUNTIME_STATES,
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
    FOOTER_TEXT,
    ORIENTATION_NOTE,
    RING_PAIRS,
    SIGNAL_CARD_LABEL,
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
from App.backend.state_mapper import (
    check_invalid_cal,
    check_raw_sensor_fault,
    compute_bar_px,
    compute_delta_l,
    map_runtime_state,
)


def _prob_for_delta_l(delta_l: float, th_val: float = 0.25) -> float:
    th_logit = math.log(th_val / (1.0 - th_val))
    z = th_logit + delta_l
    return 1.0 / (1.0 + math.exp(-z))


def _s8_one_hot(sec8: int) -> np.ndarray:
    arr = np.full((8,), 0.01, dtype=np.float64)
    arr[sec8] = 0.93
    return arr


def _has_lower_gpq(text: str) -> bool:
    return any(ch in ("g", "p", "q") for ch in text)


class TestDeltaLAndBarMath(unittest.TestCase):
    def test_delta_l_clamping_and_zero_point(self) -> None:
        self.assertAlmostEqual(compute_delta_l(0.25, 0.25), 0.0, places=12)
        dl_lo = compute_delta_l(0.0, 0.5)
        dl_hi = compute_delta_l(1.0, 0.5)
        self.assertTrue(math.isfinite(dl_lo) and dl_lo < -15.0)
        self.assertTrue(math.isfinite(dl_hi) and dl_hi > 15.0)
        with self.assertRaises(ValueError):
            compute_delta_l(float("nan"), 0.5)
        with self.assertRaises(ValueError):
            compute_delta_l(0.5, float("inf"))

    def test_pw_bar_px_boundaries_and_half_up_rounding(self) -> None:
        cases = [
            (-5.0, 0),
            (-3.0, 0),
            (-1.5, 50),
            (-0.001, 100),
            (0.0, 100),
            (0.75, 113),  # 100 + 12.5 -> half-up rounds to 113
            (1.5, 125),
            (3.0, 150),
            (6.0, 200),
            (12.0, 200),
        ]
        for dl, expected_px in cases:
            with self.subTest(delta_l=dl):
                self.assertEqual(compute_bar_px(dl), expected_px)

        sweep = np.linspace(-4.0, 8.0, 241)
        px_vals = [compute_bar_px(float(x)) for x in sweep]
        self.assertEqual(px_vals, sorted(px_vals))
        self.assertEqual(min(px_vals), 0)
        self.assertEqual(max(px_vals), 200)

        with self.assertRaises(ValueError):
            compute_bar_px(float("nan"))


class TestGuards(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        self.v10 = rng.normal(1.0, 0.1, size=(192,)) + 1j * rng.normal(0.0, 0.05, size=(192,))
        self.v100 = rng.normal(1.0, 0.1, size=(192,)) + 1j * rng.normal(0.0, 0.05, size=(192,))
        self.r10 = self.v10.copy()
        self.r100 = self.v100.copy()

    def test_invalid_cal_checks(self) -> None:
        self.assertIsNone(
            check_invalid_cal(
                pair="thigh_ring",
                protocol="skip5_d6",
                V_10k=self.v10,
                V_100k=self.v100,
                V_ref_10k=self.r10,
                V_ref_100k=self.r100,
                th_val=0.05,
            )
        )
        self.assertEqual(
            check_invalid_cal(pair="thigh_ring", protocol="skip5_d6", cache_error="CACHE_MISSING"),
            "CACHE_MISSING",
        )
        self.assertEqual(
            check_invalid_cal(pair="breast_planar", protocol="skip5_d6"),
            ERR_UNSUPPORTED_PAIR,
        )
        self.assertEqual(
            check_invalid_cal(pair="thigh_ring", protocol="skip3_d4"),
            ERR_UNSUPPORTED_PROTOCOL,
        )
        self.assertEqual(
            check_invalid_cal(
                pair="thigh_ring",
                protocol="skip5_d6",
                V_10k=self.v10,
                V_100k=self.v100,
                V_ref_10k=None,
                V_ref_100k=self.r100,
                th_val=0.05,
            ),
            ERR_MISSING_REF,
        )
        self.assertEqual(
            check_invalid_cal(
                pair="thigh_ring",
                protocol="opp_unique_d8",
                V_10k=self.v10,
                V_100k=self.v100,
                V_ref_10k=self.r10,
                V_ref_100k=self.r100,
                th_val=0.05,
            ),
            ERR_INVALID_SHAPE,
        )
        bad_v = self.v10.copy()
        bad_v[5] = complex(float("nan"), 0.0)
        self.assertEqual(
            check_invalid_cal(
                pair="thigh_ring",
                protocol="skip5_d6",
                V_10k=bad_v,
                V_100k=self.v100,
                V_ref_10k=self.r10,
                V_ref_100k=self.r100,
                th_val=0.05,
            ),
            ERR_NON_FINITE,
        )
        for bad_th in (None, False, 0.0, -0.1, 1.0, 1.2, float("nan")):
            with self.subTest(th_val=bad_th):
                self.assertEqual(
                    check_invalid_cal(
                        pair="thigh_ring",
                        protocol="skip5_d6",
                        V_10k=self.v10,
                        V_100k=self.v100,
                        V_ref_10k=self.r10,
                        V_ref_100k=self.r100,
                        th_val=bad_th,  # type: ignore[arg-type]
                    ),
                    ERR_INVALID_THRESHOLD,
                )

    def test_explicit_sensor_fault_checks(self) -> None:
        self.assertIsNone(check_raw_sensor_fault(self.v10, self.v100, contact_fault=False))
        self.assertEqual(
            check_raw_sensor_fault(self.v10, self.v100, contact_fault=True),
            ERR_CONTACT_FAULT_FLAG,
        )
        self.assertEqual(
            check_raw_sensor_fault(np.zeros((96,)), np.zeros((96,))),
            ERR_OPEN_OR_DEAD_FRAME,
        )
        self.assertEqual(
            check_raw_sensor_fault(np.full((96,), 1e-13), np.full((96,), 1e-13)),
            ERR_OPEN_OR_DEAD_FRAME,
        )
        self.assertEqual(
            check_raw_sensor_fault(np.ones((96,)), np.ones((96,))),
            ERR_ZERO_STD_FRAME,
        )
        sat = self.v10.copy()
        sat[0] = 1e6 + 0j
        self.assertEqual(
            check_raw_sensor_fault(sat, self.v100),
            ERR_EXTREME_SATURATION,
        )


class TestEightStatePrecedenceAndCopy(unittest.TestCase):
    def test_precedence_order(self) -> None:
        # InvalidCal beats SensorFault and Standby
        r_inv = map_runtime_state(
            pair="thigh_ring",
            protocol="skip5_d6",
            scanning=False,
            invalid_cal_code="CACHE_MISSING",
            sensor_fault_code=ERR_CONTACT_FAULT_FLAG,
        )
        self.assertEqual(r_inv["state"], STATE_INVALID_CAL)
        self.assertEqual(r_inv["display"]["button_variant"], "Locked")

        # SensorFault beats Standby
        r_flt = map_runtime_state(
            pair="thigh_ring",
            protocol="skip5_d6",
            scanning=False,
            sensor_fault_code=ERR_OPEN_OR_DEAD_FRAME,
        )
        self.assertEqual(r_flt["state"], STATE_SENSOR_FAULT)
        self.assertEqual(r_flt["display"]["button_variant"], "Fault")

        # Standby when scanning=False and no errors
        r_std = map_runtime_state(pair="thigh_ring", protocol="skip5_d6", scanning=False)
        self.assertEqual(r_std["state"], STATE_STANDBY)
        self.assertEqual(r_std["display"]["button_variant"], "Start")

    def test_clean_null_below_energy_floor_is_not_sensor_fault(self) -> None:
        th = 0.25
        res = map_runtime_state(
            pair="thigh_ring",
            protocol="skip5_d6",
            scanning=True,
            p_bin=_prob_for_delta_l(-1.2, th),
            p_2cls=0.8,
            s8_probs=_s8_one_hot(2),
            th_val=th,
            energy_norm=0.0001,
            energy_floor=0.0003,
            below_energy_floor=True,
        )
        self.assertEqual(res["state"], STATE_NO_ANOMALY)
        self.assertTrue(res["telemetry"]["below_energy_floor"])
        self.assertIsNone(res["telemetry"]["error_code"])
        self.assertEqual(res["display"]["type_value"], "None")
        self.assertEqual(res["display"]["location_text"], "—")

    def test_all_delta_l_bands_and_sectors(self) -> None:
        th = 0.25
        # Borderline at exact 0.0
        r_b0 = map_runtime_state(
            pair="thigh_ring",
            protocol="skip5_d6",
            scanning=True,
            p_bin=th,
            p_2cls=0.2,
            s8_probs=_s8_one_hot(0),
            th_val=th,
        )
        self.assertEqual(r_b0["state"], STATE_BORDERLINE)
        self.assertEqual(r_b0["display"]["bar_px"], 100)
        self.assertEqual(r_b0["display"]["sector_tone"], "borderline_amber")
        self.assertEqual(r_b0["display"]["location_text"], "S1")
        self.assertEqual(r_b0["telemetry"]["sec8"], 0)
        self.assertEqual(r_b0["telemetry"]["display_sector"], 1)

        # AnomalyResistive at exact +1.5
        r_res = map_runtime_state(
            pair="calf_ring",
            protocol="opp_unique_d8",
            scanning=True,
            p_bin=_prob_for_delta_l(1.5, th),
            p_2cls=0.499,
            s8_probs=_s8_one_hot(7),
            th_val=th,
        )
        self.assertEqual(r_res["state"], STATE_ANOMALY_RESISTIVE)
        self.assertEqual(r_res["display"]["bar_px"], 125)
        self.assertEqual(r_res["display"]["type_value"], "Resistive")
        self.assertEqual(r_res["display"]["type_sub"], "LOWER COND.")
        self.assertEqual(r_res["display"]["type_swatch"], "resistive_hatch")
        self.assertEqual(r_res["display"]["location_text"], "S8")
        self.assertEqual(r_res["display"]["scan_area"], "REGIO CRURALIS")

        # AnomalyConductive at +3.0
        r_cond = map_runtime_state(
            pair="forearm_ring",
            protocol="skip5_d6",
            scanning=True,
            p_bin=_prob_for_delta_l(3.0, th),
            p_2cls=0.5,
            s8_probs=_s8_one_hot(2),
            th_val=th,
        )
        self.assertEqual(r_cond["state"], STATE_ANOMALY_CONDUCTIVE)
        self.assertEqual(r_cond["display"]["bar_px"], 150)
        self.assertEqual(r_cond["display"]["type_value"], "Conductive")
        self.assertEqual(r_cond["display"]["type_sub"], "HIGHER COND.")
        self.assertEqual(r_cond["display"]["type_swatch"], "conductive_solid")
        self.assertEqual(r_cond["display"]["location_text"], "S3")
        self.assertEqual(r_cond["display"]["scan_area"], "REGIO ANTEBRACHII")

        # OverflowCap at exact +6.0
        r_ovf = map_runtime_state(
            pair="thorax_ring",
            protocol="skip5_d6",
            scanning=True,
            p_bin=_prob_for_delta_l(6.0, th),
            p_2cls=0.1,
            s8_probs=_s8_one_hot(4),
            th_val=th,
        )
        self.assertEqual(r_ovf["state"], STATE_OVERFLOW_CAP)
        self.assertTrue(r_ovf["display"]["overflow"])
        self.assertEqual(r_ovf["display"]["bar_px"], 200)
        self.assertEqual(r_ovf["display"]["banner_title"], "ANOMALY DETECTED")
        self.assertEqual(r_ovf["display"]["signal_hero"], "ABOVE LIMIT")

        # All 8 sectors map display_sector = sec8 + 1
        for sec8 in range(8):
            out = map_runtime_state(
                pair="cranial_ring",
                protocol="opp_unique_d8",
                scanning=True,
                p_bin=_prob_for_delta_l(2.0, th),
                p_2cls=0.9,
                s8_probs=_s8_one_hot(sec8),
                th_val=th,
            )
            self.assertEqual(out["telemetry"]["sec8"], sec8)
            self.assertEqual(out["telemetry"]["display_sector"], sec8 + 1)
            self.assertEqual(out["display"]["active_sector"], sec8 + 1)
            self.assertEqual(out["display"]["location_text"], f"S{sec8 + 1}")

    def test_locked_v6_text_and_ta2_invariants(self) -> None:
        self.assertEqual(set(TA2_LABELS.keys()), set(RING_PAIRS))
        for label in TA2_LABELS.values():
            self.assertEqual(label, label.upper())
            self.assertFalse(_has_lower_gpq(label), f"Unexpected g/p/q in {label!r}")

        th = 0.25
        payloads = [
            map_runtime_state(pair="thigh_ring", protocol="skip5_d6", scanning=False),
            map_runtime_state(
                pair="thigh_ring",
                protocol="skip5_d6",
                scanning=True,
                p_bin=_prob_for_delta_l(-1.5, th),
                p_2cls=0.2,
                s8_probs=_s8_one_hot(0),
                th_val=th,
            ),
            map_runtime_state(
                pair="thigh_ring",
                protocol="skip5_d6",
                scanning=True,
                p_bin=_prob_for_delta_l(0.75, th),
                p_2cls=0.2,
                s8_probs=_s8_one_hot(0),
                th_val=th,
            ),
            map_runtime_state(
                pair="thigh_ring",
                protocol="skip5_d6",
                scanning=True,
                p_bin=_prob_for_delta_l(3.0, th),
                p_2cls=0.2,
                s8_probs=_s8_one_hot(0),
                th_val=th,
            ),
            map_runtime_state(
                pair="thigh_ring",
                protocol="skip5_d6",
                scanning=True,
                p_bin=_prob_for_delta_l(3.0, th),
                p_2cls=0.9,
                s8_probs=_s8_one_hot(2),
                th_val=th,
            ),
            map_runtime_state(
                pair="thigh_ring",
                protocol="skip5_d6",
                scanning=True,
                p_bin=_prob_for_delta_l(8.0, th),
                p_2cls=0.2,
                s8_probs=_s8_one_hot(0),
                th_val=th,
            ),
            map_runtime_state(
                pair="thigh_ring",
                protocol="skip5_d6",
                scanning=True,
                sensor_fault_code=ERR_CONTACT_FAULT_FLAG,
            ),
            map_runtime_state(
                pair="thigh_ring",
                protocol="skip5_d6",
                scanning=True,
                invalid_cal_code="CACHE_MISSING",
            ),
        ]
        seen = {p["state"] for p in payloads}
        self.assertEqual(seen, set(ALL_RUNTIME_STATES))

        text_fields = (
            "header_status",
            "banner_title",
            "type_value",
            "type_sub",
            "location_text",
            "signal_label",
            "signal_hero",
            "scan_area",
            "orientation_note",
            "footer_text",
        )
        for payload in payloads:
            disp = payload["display"]
            self.assertEqual(disp["signal_label"], SIGNAL_CARD_LABEL)
            self.assertEqual(disp["footer_text"], FOOTER_TEXT)
            self.assertEqual(disp["orientation_note"], ORIENTATION_NOTE)
            for field in text_fields:
                val = str(disp[field])
                self.assertNotIn("SIGNAL vs LIMIT", val)
                self.assertFalse(
                    _has_lower_gpq(val),
                    f"State {payload['state']} field {field} has lowercase g/p/q: {val!r}",
                )


if __name__ == "__main__":
    unittest.main()
