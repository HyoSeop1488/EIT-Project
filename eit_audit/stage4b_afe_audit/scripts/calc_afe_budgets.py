#!/usr/bin/env python3
"""Exact analytical calculations for Stage 4B Portable AFE Reference Audit.

Computes:
1. IEC 60601-1 patient auxiliary current AC limits (10 kHz, 100 kHz, dual-tone check).
2. Compliance voltage headroom across 1-5 kOhm contact impedance per electrode + R_head.
3. Coherent lock-in SNR & ADC sampling/averaging budgets anchored on pathsens3d G2a/G2b.
4. 96-channel frame-rate (fps) budgets across integration window T_int & K=1/16/64.
"""
from __future__ import annotations

import json
import math
import pathlib

OUT_JSON = pathlib.Path("eit_audit/stage4b_afe_audit/results/afe_budget_calcs.json")


def iec60601_aux_ac_limit_ma(freq_hz: float, condition: str = "NC") -> float:
    """IEC 60601-1 (3rd ed.) Table 3 / Clause 8.7.3 frequency-scaled AC limit (Type B/BF).

    Below 1 kHz: 0.1 mA (NC), 0.5 mA (SFC).
    1 kHz to 100 kHz: scaled by (f / 1000 Hz), capped at 10 mA rms (Clause 8.7.3 e).
    Tagged NEEDS_MANUAL_STANDARD_CHECK until verified against licensed IEC copy.
    """
    base_ma = 0.1 if condition == "NC" else 0.5
    if freq_hz <= 1000.0:
        return base_ma
    scaled = base_ma * (freq_hz / 1000.0)
    return min(scaled, 10.0)


def main() -> None:
    # 1. IEC 60601-1 patient auxiliary current limits (Type B/BF)
    iec = {}
    for f_hz in [1000, 10000, 50000, 100000]:
        iec[f"{f_hz}_Hz"] = {
            "NC_mA_rms": iec60601_aux_ac_limit_ma(f_hz, "NC"),
            "SFC_mA_rms": iec60601_aux_ac_limit_ma(f_hz, "SFC"),
        }
    # Simultaneous dual-tone (10 kHz + 100 kHz) conservative check:
    # Weighted sum rule: I1/L1 + I2/L2 <= 1.0 (or RMS weighted <= 1.0)
    # Example safe equal-amplitude dual-tone choices:
    dual_tone_examples = []
    for i_each_ma_rms in [0.25, 0.35, 0.50, 0.70, 0.90, 1.00]:
        l10_nc = iec60601_aux_ac_limit_ma(10000, "NC")   # 1.0 mA rms
        l100_nc = iec60601_aux_ac_limit_ma(100000, "NC") # 10.0 mA rms
        total_rms = math.sqrt(2.0) * i_each_ma_rms
        # Crest factor of in-phase/worst-case sum of two equal sines = 2*sqrt(2) * I_each_rms
        i_peak_sum = 2.0 * math.sqrt(2.0) * i_each_ma_rms
        weighted_linear_nc = i_each_ma_rms / l10_nc + i_each_ma_rms / l100_nc
        weighted_rss_nc = math.sqrt((i_each_ma_rms / l10_nc) ** 2 + (i_each_ma_rms / l100_nc) ** 2)
        dual_tone_examples.append({
            "I_each_mA_rms": i_each_ma_rms,
            "I_total_mA_rms": round(total_rms, 4),
            "I_peak_worst_case_mA": round(i_peak_sum, 4),
            "NC_linear_weighted_ratio": round(weighted_linear_nc, 4),
            "NC_rss_weighted_ratio": round(weighted_rss_nc, 4),
            "passes_NC_linear": weighted_linear_nc <= 1.0,
        })

    # 2. Compliance voltage check for R_contact in [1k, 2k, 3k, 5k] per electrode + R_head
    r_head_ohm = 300.0  # parametric typical scalp/skull/head load placeholder
    compliance_rows = []
    # Single-tone (e.g. 1.0 mA rms, 1.28 mA rms MAX30009 max, 0.5 mA rms)
    # and simultaneous dual-tone worst-case peak (two equal tones adding in phase: I_pk = 2*sqrt(2)*I_each_rms)
    drive_cases = [
        ("single_0.25mA_rms", 0.25e-3 * math.sqrt(2.0), 0.25e-3),
        ("single_0.50mA_rms", 0.50e-3 * math.sqrt(2.0), 0.50e-3),
        ("single_1.00mA_rms", 1.00e-3 * math.sqrt(2.0), 1.00e-3),
        ("single_1.28mA_rms_MAX30009_max", 1.28e-3 * math.sqrt(2.0), 1.28e-3),
        ("dual_2x0.25mA_rms", 2.0 * 0.25e-3 * math.sqrt(2.0), math.sqrt(2.0) * 0.25e-3),
        ("dual_2x0.35mA_rms", 2.0 * 0.35e-3 * math.sqrt(2.0), math.sqrt(2.0) * 0.35e-3),
        ("dual_2x0.50mA_rms", 2.0 * 0.50e-3 * math.sqrt(2.0), math.sqrt(2.0) * 0.50e-3),
        ("dual_2x0.90mA_rms", 2.0 * 0.90e-3 * math.sqrt(2.0), math.sqrt(2.0) * 0.90e-3),
    ]
    for r_el_k in [0.5, 1.0, 2.0, 3.0, 5.0]:
        r_total = 2.0 * (r_el_k * 1000.0) + r_head_ohm
        for label, i_pk, i_rms in drive_cases:
            v_pk = i_pk * r_total
            v_pp = 2.0 * v_pk
            compliance_rows.append({
                "R_contact_per_el_kOhm": r_el_k,
                "R_total_Ohm_incl_300_head": r_total,
                "drive_case": label,
                "I_rms_mA": round(i_rms * 1e3, 4),
                "I_pk_mA": round(i_pk * 1e3, 4),
                "V_pk_V": round(v_pk, 3),
                "V_pp_V": round(v_pp, 3),
                "fits_AD5940_0.607Vpk": v_pk <= 0.607,
                "fits_MAX30009_1.8V_est_0.6Vpk": v_pk <= 0.60,
                "fits_dual_5V_3.5Vpk": v_pk <= 3.5,
                "fits_dual_12V_10Vpk": v_pk <= 10.0,
                "fits_dual_15V_12Vpk": v_pk <= 12.0,
            })

    # 3. Coherent lock-in SNR gain from ADC fs and integration window T_int
    # Theoretical processing gain = 10*log10(N_samples / 2) for real sinusoidal tone vs white Nyquist noise
    # Equivalent noise bandwidth ENBW = 1/T_int (rectangular window).
    lockin_rows = []
    for fs_hz in [500_000, 1_000_000]:
        for t_ms in [0.5, 1.0, 2.0, 5.0, 10.0]:
            n_samp = int(fs_hz * (t_ms / 1000.0))
            cycles_10k = 10_000 * (t_ms / 1000.0)
            cycles_100k = 100_000 * (t_ms / 1000.0)
            pg_db = 10.0 * math.log10(n_samp / 2.0)  # real tone DFT single-bin SNR gain vs broadband white noise
            enbw_hz = 1000.0 / t_ms
            # Effective channel SNR at K=1 for example ADC SNRs (78 dB MCP33131D / 90 dB ADS8860 w/ overhead)
            lockin_rows.append({
                "fs_kSPS": fs_hz // 1000,
                "T_int_ms": t_ms,
                "N_samples": n_samp,
                "cycles_10k": cycles_10k,
                "cycles_100k": cycles_100k,
                "ENBW_Hz": enbw_hz,
                "DFT_processing_gain_dB": round(pg_db, 2),
                "total_SNR_if_ADC80dB_K1": round(80.0 + pg_db, 2),
                "total_SNR_if_ADC90dB_K1": round(90.0 + pg_db, 2),
            })

    # 4. 96-channel (opp_unique_d8) frame-rate budget
    # Multiplexed sequential 96 channels (Wait: 8 excitations x 12 diff pairs = 96 sequential measurements;
    # or 8 excitations with parallel ADC could be 12x faster, baseline single-INA MUX = 96 ch/frame)
    # Include settling time t_settle per switch (0.1 ms, 0.2 ms, 0.5 ms) + optional z_l pre-scan
    frame_rows = []
    for n_ch in [96, 192]:
        for t_int_ms in [1.0, 2.0, 5.0, 10.0]:
            for t_settle_ms in [0.1, 0.2, 0.5]:
                t_frame_k1_ms = n_ch * (t_int_ms + t_settle_ms)
                fps_k1 = 1000.0 / t_frame_k1_ms
                t_k16_s = 16.0 * t_frame_k1_ms / 1000.0
                t_k64_s = 64.0 * t_frame_k1_ms / 1000.0
                frame_rows.append({
                    "N_ch": n_ch,
                    "T_int_ms": t_int_ms,
                    "t_settle_ms": t_settle_ms,
                    "T_frame_K1_ms": round(t_frame_k1_ms, 2),
                    "fps_K1": round(fps_k1, 2),
                    "T_avg_K16_s": round(t_k16_s, 3),
                    "T_avg_K64_s": round(t_k64_s, 3),
                })

    # 5. Pathsens3d anchor verification (pulled directly from metrics JSON)
    ps_path = pathlib.Path("eit_audit/stage3b_explore_pathsens3d/results/stage3b_pathsens3d_metrics.json")
    ps = json.loads(ps_path.read_text(encoding="utf-8"))
    env_summary = []
    for r in ps["envelope_4b"]:
        env_summary.append({
            "geometry": r["geometry"],
            "envelope_group": r["envelope_group"],
            "adc_dr_100k_dB": round(r["adc_dr_100k_dB"], 2),
            "opt_0dB": round(r["opt_snr0p_0db"], 2),
            "opt_p10dB": round(r["opt_snr0p_p10"], 2),
            "con_0dB": round(r["con_snr0p_0db"], 2),
            "con_p10dB": round(r["con_snr0p_p10"], 2),
            "con_K16_p10dB": round(r["con_K16_p10"], 2),
            "con_K64_0dB": round(r["con_K64_0db"], 2),
            "con_K64_p10dB": round(r["con_K64_p10"], 2),
        })

    # 6. Dual-tone simultaneous requirement note + K=64 analytical SNR penalty for equal split
    # If DAC/drive compliance is V_pk_max fixed and split equally across 2 tones (A1 = A2 = V_pk_max/2),
    # each tone loses 6.02 dB vs full-scale single-tone drive!
    out = {
        "iec_60601_1_type_b_bf_limits": {
            "status": "NEEDS_MANUAL_STANDARD_CHECK",
            "note": "Secondary-source Table 3 / Clause 8.7.3 formula; verify licensed IEC 60601-1 ed 3.2 copy before human use.",
            "single_tone_limits": iec,
            "dual_tone_10k_100k_examples": dual_tone_examples,
        },
        "compliance_voltage_matrix": compliance_rows,
        "dual_tone_headroom_penalty_dB_equal_split": round(-20.0 * math.log10(0.5), 2),
        "lockin_coherent_gain": lockin_rows,
        "frame_rate_budget": frame_rows,
        "pathsens3d_target_envelope": env_summary,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", OUT_JSON)
    print("\n--- IEC 60601-1 Dual-Tone Examples (10 kHz + 100 kHz) ---")
    for ex in dual_tone_examples:
        print(f"  {ex['I_each_mA_rms']:.2f} mA rms/tone | total={ex['I_total_mA_rms']:.3f} mA rms | I_pk_wc={ex['I_peak_worst_case_mA']:.3f} mA | NC_lin={ex['NC_linear_weighted_ratio']:.3f} (pass={ex['passes_NC_linear']})")
    print("\n--- Compliance Voltage (R_el = 5 kOhm/el -> R_tot = 10.3 kOhm) ---")
    for r in compliance_rows:
        if r["R_contact_per_el_kOhm"] == 5.0:
            print(f"  {r['drive_case']:<32} | V_pk={r['V_pk_V']:6.2f} V | V_pp={r['V_pp_V']:6.2f} V | dual5V={r['fits_dual_5V_3.5Vpk']} | dual12V={r['fits_dual_12V_10Vpk']} | dual15V={r['fits_dual_15V_12Vpk']}")
    print("\n--- 96-ch Frame Rate (t_settle=0.2 ms) ---")
    for r in frame_rows:
        if r["N_ch"] == 96 and r["t_settle_ms"] == 0.2:
            print(f"  T_int={r['T_int_ms']:4.1f} ms | T_frame={r['T_frame_K1_ms']:6.1f} ms ({r['fps_K1']:5.2f} fps) | K=16: {r['T_avg_K16_s']:.2f} s | K=64: {r['T_avg_K64_s']:.2f} s")
    print("\n--- Coherent Lock-in Gain (1 MSPS) ---")
    for r in lockin_rows:
        if r["fs_kSPS"] == 1000:
            print(f"  T_int={r['T_int_ms']:4.1f} ms | N={r['N_samples']:5d} | cyc(10k/100k)={r['cycles_10k']:.0f}/{r['cycles_100k']:.0f} | PG=+{r['DFT_processing_gain_dB']:.2f} dB | ENBW={r['ENBW_Hz']:.0f} Hz")


if __name__ == "__main__":
    main()
