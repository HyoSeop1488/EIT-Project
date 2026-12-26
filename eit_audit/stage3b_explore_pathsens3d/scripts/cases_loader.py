#!/usr/bin/env python3
"""Dynamic loader for the 15 Stage 3B-Explore-PathSens3D pathology brackets.

Reads strictly from:
  - configs/dielectric_params.json (schema 1.1)
  - eit_audit/stage3b_explore_lit_pathology/results/pathology_lit_verification.json
No hard-coded substitutions for values available in those ground-truth JSONs.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_DIR = Path("/content/EIT-Project")
DIEL_JSON = REPO_DIR / "configs" / "dielectric_params.json"
LIT_JSON = REPO_DIR / "eit_audit" / "stage3b_explore_lit_pathology" / "results" / "pathology_lit_verification.json"


@dataclass
class PathologyCase:
    case_id: str
    group: str
    is_anchor: bool
    anchor_id: str
    sigma_f1: float
    eps_r_f1: float
    sigma_f2: float
    eps_r_f2: float
    source_tag: str
    note: str
    dipole_bg_tissue: str = "WM"


def admittivity(sigma: float, eps_r: float, freq_hz: float, eps0: float) -> complex:
    return complex(sigma, 2.0 * np.pi * freq_hz * eps0 * eps_r)


def mw_dipole_delta_c(
    s1: float, e1: float, s2: float, e2: float,
    bg1: Tuple[float, float], bg2: Tuple[float, float],
    f1: float, f2: float, eps0: float,
) -> Dict[str, float]:
    """Single-sphere Maxwell-Wagner polarizability shift dC = C(f2) - C(f1)."""
    g1 = admittivity(s1, e1, f1, eps0)
    g2 = admittivity(s2, e2, f2, eps0)
    gb1 = admittivity(bg1[0], bg1[1], f1, eps0)
    gb2 = admittivity(bg2[0], bg2[1], f2, eps0)
    c1 = (g1 - gb1) / (g1 + 2.0 * gb1)
    c2 = (g2 - gb2) / (g2 + 2.0 * gb2)
    dc = c2 - c1
    return {
        "abs_dC": float(abs(dc)),
        "phase_dC_deg": float(np.degrees(np.angle(dc))),
        "re_dC": float(dc.real),
        "im_dC": float(dc.imag),
        "abs_C_f1": float(abs(c1)),
        "abs_C_f2": float(abs(c2)),
    }


def load_all_15_cases(
    diel_path: Path = DIEL_JSON,
    lit_path: Path = LIT_JSON,
) -> Tuple[List[PathologyCase], Dict]:
    diel = json.loads(diel_path.read_text())
    lit = json.loads(lit_path.read_text())

    slots = diel["dual_frequency_slots_for_phase3b"]
    eps0 = float(slots["physical_constants"]["eps0_F_m"])
    f1 = float(slots["f1_hz"])
    f2 = float(slots["f2_hz"])
    t = slots["tissues"]

    wm = t["white_matter"]
    gm = t["gray_matter"]
    blood = t["blood"]
    gbm_cfg = t["glioblastoma"]
    edema_cfg = t["vasogenic_edema"]
    hem_clot_cfg = t["hemorrhage"]["clotted_blood_yang2016"]

    wm_s1, wm_s2 = float(wm["sigma_f1"]), float(wm["sigma_f2"])
    wm_e1, wm_e2 = float(wm["eps_r_f1"]), float(wm["eps_r_f2"])
    gm_e1, gm_e2 = float(gm["eps_r_f1"]), float(gm["eps_r_f2"])
    gm_s1, gm_s2 = float(gm["sigma_f1"]), float(gm["sigma_f2"])

    wm_sig_ratio = wm_s2 / wm_s1  # ~1.1779284...

    # Dynamic pulls from pathology_lit_verification.json
    lit_hem = lit["slots"]["hemorrhage_clotted_blood_yang2016"]
    yb = lit_hem["verified_bracket_rabbit_ex_vivo_37C"]
    y10, y100 = yb["10kHz"], yb["100kHz"]

    # Find Yang 2017 Table 1 entry dynamically
    y2017_rep = None
    for ev in lit_hem["primary_evidence"]:
        if "2017" in ev.get("citation", "") and "reported_values" in ev:
            y2017_rep = ev["reported_values"]
            break
    assert y2017_rep is not None, "Could not locate Yang 2017 Table 1 reported_values in lit JSON"
    clot_50k = float(y2017_rep["clotted_blood_50kHz_S_m"])
    wm_50k = float(y2017_rep["wm_50kHz_S_m"])
    clot_over_wm_50k = clot_50k / wm_50k  # ~0.67134404...

    lit_gbm = lit["slots"]["glioblastoma"]
    rasool_rep = None
    for ev in lit_gbm["primary_evidence"]:
        if "Rasool" in ev.get("citation", ""):
            rasool_rep = ev["reported_values"]
            break
    assert rasool_rep is not None, "Could not locate Rasool 2023 reported_values in lit JSON"
    gm_200k_er = float(lit["anchors_from_config"]["gray_matter_gabriel1996c"]["eps_r_200kHz_cole_cole"])
    gbm_solid_s = float(rasool_rep["gbm_solid_sigma_S_m"]["mean"])
    gbm_solid_er_200k = float(rasool_rep["gbm_solid_eps_r"]["mean"])
    gbm_perinec_s = float(rasool_rep["gbm_perinecrotic_sigma_S_m"]["mean"])
    gbm_perinec_er_200k = float(rasool_rep["gbm_perinecrotic_eps_r"]["mean"])
    er_mult_218 = gbm_solid_er_200k / gm_200k_er
    er_mult_145 = gbm_perinec_er_200k / gm_200k_er

    lit_ed = lit["slots"]["vasogenic_edema"]
    isch_tab = lit_ed["verified_bracket"]["cytotoxic_ischemic_rabbit_37C_S_m_eps_r"]
    isch_10, isch_100 = isch_tab["10kHz"], isch_tab["100kHz"]
    plasma_s = float(lit_ed["verified_bracket"]["modeling_plasma_proxy_S_m"]["value"])

    # Exact 1.50x GM as stored in configs/dielectric_params.json for parity anchor
    gbm_er15_f1 = float(gbm_cfg["eps_r_f1"])
    gbm_er15_f2 = float(gbm_cfg["eps_r_f2"])

    cases: List[PathologyCase] = [
        # --- Group 1: hemorrhage_clotted (5 cases) ---
        PathologyCase(
            case_id="hem_clot_cur_5000",
            group="hemorrhage_clotted",
            is_anchor=True,
            anchor_id="hem_clot_cur_5000",
            sigma_f1=float(hem_clot_cfg["sigma_f1"]),
            eps_r_f1=float(hem_clot_cfg["eps_r_f1"]),
            sigma_f2=float(hem_clot_cfg["sigma_f2"]),
            eps_r_f2=float(hem_clot_cfg["eps_r_f2"]),
            source_tag="PARAMETRIC_PLACEHOLDER",
            note="Current config anchor (Yang 2017 50kHz sigma flat; eps_r=5000 flat placeholder)",
        ),
        PathologyCase(
            case_id="hem_clot_yang16_cd_abs",
            group="hemorrhage_clotted",
            is_anchor=False,
            anchor_id="hem_clot_cur_5000",
            sigma_f1=float(y10["sigma_cd_S_m"]),
            eps_r_f1=float(y10["eps_r_cd"]),
            sigma_f2=float(y100["sigma_cd_S_m"]),
            eps_r_f2=float(y100["eps_r_cd"]),
            source_tag="APPROX_DIGITIZED",
            note="Yang 2016 Fig 4c/d monotonic (ex vivo rabbit 37C, n=10; Ohm*cm->Ohm*mm bug fixed)",
        ),
        PathologyCase(
            case_id="hem_clot_yang16_4ab_abs",
            group="hemorrhage_clotted",
            is_anchor=False,
            anchor_id="hem_clot_cur_5000",
            sigma_f1=float(y10["sigma_4a_S_m"]),
            eps_r_f1=float(y10["eps_r_4b"]),
            sigma_f2=float(y100["sigma_4a_S_m"]),
            eps_r_f2=float(y100["eps_r_4b"]),
            source_tag="APPROX_DIGITIZED",
            note="Yang 2016 Fig 4a/b upper bracket (ex vivo rabbit 37C, n=10)",
        ),
        PathologyCase(
            case_id="hem_clot_yang16_cd_wmscaled",
            group="hemorrhage_clotted",
            is_anchor=False,
            anchor_id="hem_clot_cur_5000",
            sigma_f1=clot_over_wm_50k * wm_s1,
            eps_r_f1=float(y10["eps_r_cd"]),
            sigma_f2=clot_over_wm_50k * wm_s2,
            eps_r_f2=float(y100["eps_r_cd"]),
            source_tag="CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET",
            note=f"Yang 2017 Table 1 ratio ({clot_50k}/{wm_50k}={clot_over_wm_50k:.5f}x) * Gabriel WM sigma(f), Yang16 cd eps_r",
        ),
        PathologyCase(
            case_id="hem_fresh_gabriel",
            group="hemorrhage_clotted",
            is_anchor=False,
            anchor_id="hem_clot_cur_5000",
            sigma_f1=float(blood["sigma_f1"]),
            eps_r_f1=float(blood["eps_r_f1"]),
            sigma_f2=float(blood["sigma_f2"]),
            eps_r_f2=float(blood["eps_r_f2"]),
            source_tag="VERIFIED_PRIMARY_LITERATURE",
            note="Gabriel 1996c Table 1 fresh liquid blood (verbatim from dielectric_params.json)",
        ),
        # --- Group 2: glioblastoma (6 cases) ---
        PathologyCase(
            case_id="gbm_cur_disp_p25_er15",
            group="glioblastoma",
            is_anchor=True,
            anchor_id="gbm_cur_disp_p25_er15",
            sigma_f1=float(gbm_cfg["sigma_f1"]),
            eps_r_f1=gbm_er15_f1,
            sigma_f2=float(gbm_cfg["sigma_f2"]),
            eps_r_f2=gbm_er15_f2,
            source_tag="PARAMETRIC_PATHOLOGY_BRACKET / NEEDS_MANUAL_CITATION_CHECK",
            note="Current config anchor (0.300->0.375 +25%, 1.50x GM eps_r)",
        ),
        PathologyCase(
            case_id="gbm_rasool_wm_matched_er15",
            group="glioblastoma",
            is_anchor=False,
            anchor_id="gbm_cur_disp_p25_er15",
            sigma_f1=0.300,
            eps_r_f1=gbm_er15_f1,
            sigma_f2=0.300 * wm_sig_ratio,
            eps_r_f2=gbm_er15_f2,
            source_tag="NEEDS_MANUAL_CITATION_CHECK",
            note=f"WM-matched sigma slope (+{(wm_sig_ratio-1)*100:.2f}%, Gabriel WM ratio), 1.50x GM eps_r",
        ),
        PathologyCase(
            case_id="gbm_rasool_wm_matched_er218",
            group="glioblastoma",
            is_anchor=False,
            anchor_id="gbm_cur_disp_p25_er15",
            sigma_f1=0.300,
            eps_r_f1=er_mult_218 * gm_e1,
            sigma_f2=0.300 * wm_sig_ratio,
            eps_r_f2=er_mult_218 * gm_e2,
            source_tag="NEEDS_MANUAL_CITATION_CHECK",
            note=f"WM-matched sigma slope (+{(wm_sig_ratio-1)*100:.2f}%), Rasool 2023 solid eps_r {er_mult_218:.4f}x GM ({gbm_solid_er_200k}/{gm_200k_er})",
        ),
        PathologyCase(
            case_id="gbm_rasool_solid_flat_er15",
            group="glioblastoma",
            is_anchor=False,
            anchor_id="gbm_cur_disp_p25_er15",
            sigma_f1=gbm_solid_s,
            eps_r_f1=gbm_er15_f1,
            sigma_f2=gbm_solid_s,
            eps_r_f2=gbm_er15_f2,
            source_tag="NEEDS_MANUAL_CITATION_CHECK",
            note="Rasool 2023 200kHz solid flat sigma (0.369), 1.50x GM eps_r",
        ),
        PathologyCase(
            case_id="gbm_rasool_solid_flat_er218",
            group="glioblastoma",
            is_anchor=False,
            anchor_id="gbm_cur_disp_p25_er15",
            sigma_f1=gbm_solid_s,
            eps_r_f1=er_mult_218 * gm_e1,
            sigma_f2=gbm_solid_s,
            eps_r_f2=er_mult_218 * gm_e2,
            source_tag="NEEDS_MANUAL_CITATION_CHECK",
            note=f"Rasool 2023 200kHz solid flat sigma (0.369), {er_mult_218:.4f}x GM eps_r",
        ),
        PathologyCase(
            case_id="gbm_rasool_perinec_flat_er145",
            group="glioblastoma",
            is_anchor=False,
            anchor_id="gbm_cur_disp_p25_er15",
            sigma_f1=gbm_perinec_s,
            eps_r_f1=er_mult_145 * gm_e1,
            sigma_f2=gbm_perinec_s,
            eps_r_f2=er_mult_145 * gm_e2,
            source_tag="NEEDS_MANUAL_CITATION_CHECK",
            note=f"Rasool 2023 200kHz perinecrotic flat sigma (0.260), {er_mult_145:.4f}x GM eps_r ({gbm_perinec_er_200k}/{gm_200k_er})",
        ),
        # --- Group 3: vasogenic_edema + ischemic/cytotoxic control (4 cases) ---
        PathologyCase(
            case_id="edema_cur_140hz_anchor",
            group="edema_ischemic",
            is_anchor=True,
            anchor_id="edema_cur_140hz_anchor",
            sigma_f1=float(edema_cfg["sigma_f1"]),
            eps_r_f1=float(edema_cfg["eps_r_f1"]),
            sigma_f2=float(edema_cfg["sigma_f2"]),
            eps_r_f2=float(edema_cfg["eps_r_f2"]),
            source_tag="PARAMETRIC_PATHOLOGY_BRACKET / NEEDS_MANUAL_CITATION_CHECK",
            note="Current config anchor; 0.118 S/m traces to Abboud 2021 at 140 Hz (NOT 10-100 kHz), 1.00x WM eps_r",
        ),
        PathologyCase(
            case_id="edema_moderate_030_flat",
            group="edema_ischemic",
            is_anchor=False,
            anchor_id="edema_cur_140hz_anchor",
            sigma_f1=0.300,
            eps_r_f1=wm_e1,
            sigma_f2=0.300,
            eps_r_f2=wm_e2,
            source_tag="PARAMETRIC_MIXING_BRACKET",
            note="Moderate vasogenic edema mixing bracket (0.300 flat S/m, 1.00x WM eps_r)",
        ),
        PathologyCase(
            case_id="edema_plasma_proxy_071",
            group="edema_ischemic",
            is_anchor=False,
            anchor_id="edema_cur_140hz_anchor",
            sigma_f1=plasma_s,
            eps_r_f1=wm_e1,
            sigma_f2=plasma_s,
            eps_r_f2=wm_e2,
            source_tag="MODELING_PROXY_ONLY",
            note="Lok 2023 blood plasma conductivity proxy (0.710 flat S/m, 1.00x WM eps_r — NOT measured brain edema)",
        ),
        PathologyCase(
            case_id="ischemic_cytotoxic_yang16_cd",
            group="edema_ischemic",
            is_anchor=False,
            anchor_id="edema_cur_140hz_anchor",
            sigma_f1=float(isch_10["sigma_cd"]),
            eps_r_f1=float(isch_10["eps_r_cd"]),
            sigma_f2=float(isch_100["sigma_cd"]),
            eps_r_f2=float(isch_100["eps_r_cd"]),
            source_tag="APPROX_DIGITIZED_CYTOTOXIC_ISCHEMIC_RABBIT_GM_CONTROL",
            note="Yang 2016 Fig 4c/d photothrombotic ischemic/cytotoxic GM lesion (rabbit ex vivo 37C) — DO NOT label as vasogenic!",
            dipole_bg_tissue="GM",
        ),
    ]

    meta = {
        "eps0": eps0,
        "f1_hz": f1,
        "f2_hz": f2,
        "wm": ((wm_s1, wm_e1), (wm_s2, wm_e2)),
        "gm": ((gm_s1, gm_e1), (gm_s2, gm_e2)),
        "wm_sig_ratio_100k_10k": wm_sig_ratio,
        "clot_over_wm_50k_yang2017": clot_over_wm_50k,
        "er_mult_218": er_mult_218,
        "er_mult_145": er_mult_145,
        "gm_200k_er_cole_cole": gm_200k_er,
        "lit_dipole_quoted": {
            "hem_clot_cur_5000": {"abs_dC_WM": 0.0964, "phase_dC_WM_deg": 114.5, "delta_dB": 0.00},
            "hem_clot_yang16_cd_abs": {"abs_dC_WM": 0.0641, "phase_dC_WM_deg": 125.8, "delta_dB": -3.54},
            "hem_clot_yang16_4ab_abs": {"abs_dC_WM": 0.0705, "phase_dC_WM_deg": 119.4, "delta_dB": -2.72},
            "gbm_cur_disp_p25_er15": {"abs_dC_WM": 0.0206, "phase_dC_WM_deg": -29.9, "delta_dB": 0.00},
            "gbm_rasool_wm_matched_er15": {"abs_dC_WM": 0.0085, "phase_dC_WM_deg": -99.9, "delta_dB": -7.69},
            "gbm_rasool_solid_flat_er15": {"abs_dC_WM": 0.0519, "phase_dC_WM_deg": -173.4, "delta_dB": 8.03},
            "gbm_rasool_perinec_flat_er145": {"abs_dC_WM": 0.0585, "phase_dC_WM_deg": -174.1, "delta_dB": 9.07},
            "edema_cur_140hz_anchor": {"abs_dC_WM": 0.0462, "phase_dC_WM_deg": -177.3, "delta_dB": 0.00},
            "edema_plasma_proxy_071": {"abs_dC_WM": 0.0377, "phase_dC_WM_deg": -163.9, "delta_dB": -1.77},
            "ischemic_cytotoxic_yang16_cd": {"abs_dC_GM": 0.0081, "phase_dC_GM_deg": 136.5, "delta_dB": None},
        },
    }
    return cases, meta


def format_cases_table(cases: List[PathologyCase], meta: Dict) -> str:
    lines = []
    lines.append("=== STAGE 3B-EXPLORE-PATHSENS3D: RESOLVED 15 PATHOLOGY CASES ===")
    lines.append(f"Sources: {DIEL_JSON.relative_to(REPO_DIR)} & {LIT_JSON.relative_to(REPO_DIR)}")
    lines.append(f"f1={meta['f1_hz']:.0f} Hz, f2={meta['f2_hz']:.0f} Hz, eps0={meta['eps0']:.10e} F/m")
    lines.append(f"Derived ratios: WM s2/s1={meta['wm_sig_ratio_100k_10k']:.6f} (+{(meta['wm_sig_ratio_100k_10k']-1)*100:.2f}%), "
                 f"Yang17 clot/WM@50k={meta['clot_over_wm_50k_yang2017']:.6f}, "
                 f"Rasool solid/GM@200k={meta['er_mult_218']:.6f}x, perinec/GM@200k={meta['er_mult_145']:.6f}x")
    lines.append("")
    hdr = f"{'case_id':32s} {'group':18s} {'s1':>8s} {'er1':>9s} {'s2':>8s} {'er2':>9s} {'s2/s1':>7s}  tag"
    lines.append(hdr)
    lines.append("-" * len(hdr) + "-" * 36)
    for c in cases:
        lines.append(
            f"{c.case_id:32s} {c.group:18s} {c.sigma_f1:8.5f} {c.eps_r_f1:9.2f} "
            f"{c.sigma_f2:8.5f} {c.eps_r_f2:9.2f} {c.sigma_f2/c.sigma_f1:7.4f}  {c.source_tag}"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cases, meta = load_all_15_cases()
    txt = format_cases_table(cases, meta)
    out_log = REPO_DIR / "eit_audit" / "stage3b_explore_pathsens3d" / "logs" / "step0_cases.txt"
    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_log.write_text(txt)
    print(txt)
    print(f"Wrote {out_log}")
