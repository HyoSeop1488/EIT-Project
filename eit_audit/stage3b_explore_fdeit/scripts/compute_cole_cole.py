"""Evaluate exact 4-pole Cole-Cole dielectric spectra from Gabriel (1996c) & C. Gabriel (1996) Appendix C.

Sources (fetched directly into lit_cache/):
1. S. Gabriel, R. W. Lau, C. Gabriel (1996c), Phys. Med. Biol. 41, 2271-2293, Eq. (4) p. 2272 & Table 1 p. 2291.
   (Scanned PDF verified visually via read_file.)
2. C. Gabriel (1996), Compilation of the Dielectric Properties of Body Tissues at RF and Microwave Frequencies,
   Appendix C (mirrored at niremf.ifac.cnr.it/docs/DIELECTRIC/AppendixC.html).
3. L. Yang et al. (2016), Sensors 16, 1942 & L. Yang et al. (2017), Sensors 17, 791 (Table 1 p. 13).
4. L. Yang et al. (2017), PLoS ONE 12, e0170563 (human head electrode-skin contact impedance).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

EPS0 = 8.8541878128e-12  # F/m (CODATA 2018)

EXP_DIR = Path("eit_audit/stage3b_explore_fdeit")
RES_DIR = EXP_DIR / "results"
LOG_DIR = EXP_DIR / "logs"

# Exact 4-pole Cole-Cole parameters from C. Gabriel (1996) Appendix C (IFAC mirror),
# cross-checked against S. Gabriel et al. (1996c) PMB 41, Table 1 (p. 2291).
# Units: tau1 in ps (1e-12 s), tau2 in ns (1e-9 s), tau3 in us (1e-6 s), tau4 in ms (1e-3 s), sigma_i in S/m.
COLE_COLE_IFAC: Dict[str, Dict[str, Any]] = {
    "blood": {
        "ef": 4.0, "sigma_i": 0.70,
        "de": [56.0, 5200.0, 0.0, 0.0],
        "tau_s": [8.377e-12, 132.63e-9, 159.16e-6, 15.915e-3],
        "alpha": [0.10, 0.10, 0.20, 0.00],
        "source": "Gabriel et al. (1996c) PMB 41 Table 1 p. 2291 & IFAC Appendix C [row 582]",
        "note": "PMB Table 1 rounds tau1=8.38 ps; de3=de4=0 so tau3/tau4 unused.",
    },
    "bone_cancellous": {
        "ef": 2.5, "sigma_i": 0.07,
        "de": [18.0, 300.0, 2.0e4, 2.0e7],
        "tau_s": [13.263e-12, 79.577e-9, 159.16e-6, 15.915e-3],
        "alpha": [0.22, 0.25, 0.20, 0.00],
        "source": "Gabriel et al. (1996c) PMB 41 Table 1 p. 2291 & IFAC Appendix C [row 585]",
        "note": "Diploe/spongy skull bone proxy; PMB Table 1 rounds tau1=13.26, tau2=79.58, tau3=159.15.",
    },
    "bone_cortical": {
        "ef": 2.5, "sigma_i": 0.02,
        "de": [10.0, 180.0, 5.0e3, 1.0e5],
        "tau_s": [13.263e-12, 79.577e-9, 159.16e-6, 15.915e-3],
        "alpha": [0.20, 0.20, 0.20, 0.00],
        "source": "Gabriel et al. (1996c) PMB 41 Table 1 p. 2291 & IFAC Appendix C [row 586]",
        "note": "Matches compact skull table entry; PMB Table 1 sigma=0.0200 S/m vs project PDF nominal 0.010 S/m (within [0.0043, 0.018] low-freq range!).",
    },
    "brain_grey_matter": {
        "ef": 4.0, "sigma_i": 0.02,
        "de": [45.0, 400.0, 2.0e5, 4.5e7],
        "tau_s": [7.958e-12, 15.915e-9, 106.10e-6, 5.305e-3],
        "alpha": [0.10, 0.15, 0.22, 0.00],
        "source": "Gabriel et al. (1996c) PMB 41 Table 1 p. 2291 & IFAC Appendix C [row 588]",
        "note": "PMB Table 1 rounds tau1=7.96 ps, tau2=15.92 ns.",
    },
    "brain_white_matter": {
        "ef": 4.0, "sigma_i": 0.02,
        "de": [32.0, 100.0, 4.0e4, 3.5e7],
        "tau_s": [7.958e-12, 7.958e-9, 53.052e-6, 7.958e-3],
        "alpha": [0.10, 0.10, 0.30, 0.02],
        "source": "Gabriel et al. (1996c) PMB 41 Table 1 p. 2291 & IFAC Appendix C [row 589]",
        "note": "PMB Table 1 rounds tau1=7.96 ps, tau2=7.96 ns, tau3=53.05 us.",
    },
    "csf": {
        "ef": 4.0, "sigma_i": 2.00,
        "de": [65.0, 40.0, 0.0, 0.0],
        "tau_s": [7.958e-12, 1.592e-9, 159.16e-6, 15.915e-3],
        "alpha": [0.10, 0.00, 0.00, 0.00],
        "source": "C. Gabriel (1996) DTIC Appendix C via IFAC mirror [row 593]",
        "note": "NOT in PMB 41 Table 1 (17 tissues). IFAC Table 1 also lists Duck (1990) 1.81 S/m vs Gabriel 2.00 S/m.",
    },
    "fat_infiltrated": {
        "ef": 2.5, "sigma_i": 0.035,
        "de": [9.0, 35.0, 3.3e4, 1.0e7],
        "tau_s": [7.96e-12, 15.92e-9, 159.15e-6, 15.915e-3],
        "alpha": [0.20, 0.10, 0.05, 0.01],
        "source": "Gabriel et al. (1996c) PMB 41 Table 1 p. 2291",
        "note": "Infiltrated fat (average); distinct from non-infiltrated fat in PMB Table 1.",
    },
    "fat_not_infiltrated": {
        "ef": 2.5, "sigma_i": 0.010,
        "de": [3.0, 15.0, 3.3e4, 1.0e7],
        "tau_s": [7.958e-12, 15.915e-9, 159.16e-6, 7.958e-3],
        "alpha": [0.20, 0.10, 0.05, 0.01],
        "source": "Gabriel et al. (1996c) PMB 41 Table 1 p. 2291 & IFAC Appendix C [row 600]",
        "note": "Non-infiltrated adipose tissue (IFAC default 'Fat').",
    },
    "muscle": {
        "ef": 4.0, "sigma_i": 0.20,
        "de": [50.0, 7000.0, 1.2e6, 2.5e7],
        "tau_s": [7.234e-12, 353.68e-9, 318.31e-6, 2.274e-3],
        "alpha": [0.10, 0.10, 0.10, 0.00],
        "source": "Gabriel et al. (1996c) PMB 41 Table 1 p. 2291 & IFAC Appendix C [row 612]",
        "note": "PMB Table 1 rounds tau1=7.23 ps. Widely used as 1-layer scalp conductivity proxy (~0.34-0.36 S/m at 10-100 kHz).",
    },
    "skin_dry": {
        "ef": 4.0, "sigma_i": 0.0002,
        "de": [32.0, 1100.0, 0.0, 0.0],
        "tau_s": [7.234e-12, 32.481e-9, 159.16e-6, 15.915e-3],
        "alpha": [0.00, 0.20, 0.20, 0.20],
        "source": "Gabriel et al. (1996c) PMB 41 Table 1 p. 2291 & IFAC Appendix C [row 620]",
        "note": "Dry epidermis/stratum corneum dominates; ultra-low sigma.",
    },
    "skin_wet": {
        "ef": 4.0, "sigma_i": 0.0004,
        "de": [39.0, 280.0, 3.0e4, 3.0e4],
        "tau_s": [7.958e-12, 79.577e-9, 1.592e-6, 1.592e-3],
        "alpha": [0.10, 0.00, 0.16, 0.20],
        "source": "Gabriel et al. (1996c) PMB 41 Table 1 p. 2291 & IFAC Appendix C [row 621]",
        "note": "PMB Table 1 rounds tau3=1.59 us; IFAC lists 1.592 us (=1/(2*pi*100kHz)).",
    },
}


def cole_cole_eval(params: Dict[str, Any], freq_hz: np.ndarray | float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Gabriel Eq. (4) complex relative permittivity, conductivity sigma [S/m], and eps_r [-].

    eps*(w) = ef + sum_n de_n / (1 + (j*w*tau_n)^(1 - alpha_n)) + sigma_i / (j*w*eps0)
    Admittivity gamma(w) = j*w*eps0*eps*(w) = sigma(w) + j*w*eps0*eps_r(w)
    """
    f = np.asarray(freq_hz, dtype=np.float64)
    w = 2.0 * np.pi * f
    eps_star = np.full_like(f, params["ef"], dtype=np.complex128)
    for de_n, tau_n, a_n in zip(params["de"], params["tau_s"], params["alpha"]):
        if de_n != 0.0:
            eps_star = eps_star + de_n / (1.0 + (1j * w * tau_n) ** (1.0 - a_n))
    eps_star = eps_star + params["sigma_i"] / (1j * w * EPS0)
    eps_r = np.real(eps_star)
    sigma = -w * EPS0 * np.imag(eps_star)
    return eps_star, sigma, eps_r


def eval_point(key: str, f_hz: float) -> Dict[str, float]:
    p = COLE_COLE_IFAC[key]
    _, s, er = cole_cole_eval(p, f_hz)
    w = 2.0 * np.pi * f_hz
    we = w * EPS0 * float(er)
    ph = float(np.degrees(np.arctan2(we, float(s))))
    return {
        "sigma": float(s),
        "eps_r": float(er),
        "omega_eps": we,
        "phase_deg": ph,
    }


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(msg: str) -> None:
        print(msg)
        lines.append(msg)

    log("=== GABRIEL (1996c) + IFAC APPENDIX C 4-POLE COLE-COLE EVALUATION ===")
    log(f"{'Tissue':22s} | {'sig@10k':>9s} {'er@10k':>10s} {'ph10':>6s} | {'sig@50k':>9s} | {'sig@100k':>9s} {'er@100k':>10s} {'ph100':>6s} | {'ds/s%':>7s} {'er100/10':>8s}")
    log("-" * 118)
    eval_table: Dict[str, Dict[str, Dict[str, float]]] = {}
    for k in COLE_COLE_IFAC:
        v10 = eval_point(k, 1e4)
        v50 = eval_point(k, 5e4)
        v100 = eval_point(k, 1e5)
        eval_table[k] = {"10kHz": v10, "50kHz": v50, "100kHz": v100}
        ds_pct = 100.0 * (v100["sigma"] - v10["sigma"]) / v10["sigma"]
        er_ratio = v100["eps_r"] / v10["eps_r"]
        log(
            f"{k:22s} | {v10['sigma']:9.5f} {v10['eps_r']:10.1f} {v10['phase_deg']:6.2f} | "
            f"{v50['sigma']:9.5f} | {v100['sigma']:9.5f} {v100['eps_r']:10.1f} {v100['phase_deg']:6.2f} | "
            f"{ds_pct:+6.1f}% {er_ratio:8.3f}"
        )

    # Also build proposed_dielectric_params_verified.json matching configs/dielectric_params.json schema
    proposed: Dict[str, Any] = {
        "schema_version": "1.1-proposal",
        "status": "PROPOSAL_ONLY_CONFIGS_UNTOUCHED",
        "purpose": (
            "Primary-literature-verified 10 kHz / 100 kHz Cole-Cole dielectric properties (Gabriel 1996c PMB 41 Table 1 "
            "& C. Gabriel 1996 DTIC Appendix C via IFAC mirror), plus explicitly flagged pathology brackets "
            "(Yang et al. 2016/2017 & project PDF single-range anchors). Leave configs/dielectric_params.json untouched until user approval."
        ),
        "f1_hz": 10000,
        "f2_hz": 100000,
        "physical_constants": {
            "eps0_F_m": EPS0,
            "admittivity_convention": "gamma(w) = sigma(w) + j * w * eps0 * eps_r(w) = j * w * eps0 * eps*(w)",
        },
        "contact_impedance_reference_human_head": {
            "source_citation": "Yang L, Dai M, Xu C, Zhang G, Li W, Fu F, Shi X, Dong X (2017), PLoS ONE 12(1): e0170563",
            "doi": "10.1371/journal.pone.0170563",
            "electrode_area_cm2_nominal": 1.0,
            "z_10kHz_ohm_est": "420 - 430j (median ~500 ohm referenced in text)",
            "z_100kHz_ohm_est": "96 - 26j (~100 ohm >100 kHz referenced in text)",
            "areal_z_10kHz_ohm_m2_est": [0.042, -0.043],
            "areal_z_100kHz_ohm_m2_est": [0.0096, -0.0026],
            "note": "Exact tuple order in PLoS ONE text lists 6 representative points spanning 10 Hz - 1 MHz (1 decade per point). 1 cm^2 = 1e-4 m^2 conversion yields 2D areal z_l [Ohm*m^2].",
            "verification_status": "VERIFIED_PRIMARY_LITERATURE_DECADES_INFERRED_FROM_TEXT",
        },
        "cole_cole_raw_params": COLE_COLE_IFAC,
        "tissues": {
            "scalp": {
                "sigma_f1": round(eval_table["muscle"]["10kHz"]["sigma"], 6),
                "eps_r_f1": round(eval_table["muscle"]["10kHz"]["eps_r"], 2),
                "sigma_f2": round(eval_table["muscle"]["100kHz"]["sigma"], 6),
                "eps_r_f2": round(eval_table["muscle"]["100kHz"]["eps_r"], 2),
                "proxy_note": (
                    f"Composite scalp = skin + subcutaneous fat + muscle/galea. Gabriel 1996c 'muscle' gives "
                    f"{eval_table['muscle']['10kHz']['sigma']:.4f} -> {eval_table['muscle']['100kHz']['sigma']:.4f} S/m "
                    f"(closest to standard 0.33 S/m head-model scalp proxy). Sensitivity bounds also available via "
                    f"skin_wet ({eval_table['skin_wet']['10kHz']['sigma']:.4f} -> {eval_table['skin_wet']['100kHz']['sigma']:.4f} S/m) and "
                    f"fat_infiltrated ({eval_table['fat_infiltrated']['10kHz']['sigma']:.4f} -> {eval_table['fat_infiltrated']['100kHz']['sigma']:.4f} S/m)."
                ),
                "alternative_layers": {
                    "skin_wet": eval_table["skin_wet"],
                    "skin_dry": eval_table["skin_dry"],
                    "fat_infiltrated": eval_table["fat_infiltrated"],
                },
                "source_citation": "Gabriel S, Lau RW, Gabriel C (1996c), Phys. Med. Biol. 41, 2271-2293, Table 1 (p. 2291) — Muscle proxy",
                "page_or_table": "PMB 41, p. 2291, Table 1; IFAC Appendix C row 612",
                "doi_or_db": "10.1088/0031-9155/41/11/003",
                "cole_cole_key": "muscle",
                "verification_status": "VERIFIED_PRIMARY_LITERATURE_PROXY_COMPOSITE_TISSUE",
            },
            "compact_skull": {
                "sigma_f1": round(eval_table["bone_cortical"]["10kHz"]["sigma"], 6),
                "eps_r_f1": round(eval_table["bone_cortical"]["10kHz"]["eps_r"], 2),
                "sigma_f2": round(eval_table["bone_cortical"]["100kHz"]["sigma"], 6),
                "eps_r_f2": round(eval_table["bone_cortical"]["100kHz"]["eps_r"], 2),
                "sensitivity_cancellous": {
                    "sigma_f1": round(eval_table["bone_cancellous"]["10kHz"]["sigma"], 6),
                    "eps_r_f1": round(eval_table["bone_cancellous"]["10kHz"]["eps_r"], 2),
                    "sigma_f2": round(eval_table["bone_cancellous"]["100kHz"]["sigma"], 6),
                    "eps_r_f2": round(eval_table["bone_cancellous"]["100kHz"]["eps_r"], 2),
                },
                "note": (
                    "Gabriel cortical bone (0.0204 -> 0.0208 S/m) slightly exceeds project PDF compact skull nominal 0.010 S/m "
                    "(range [0.0043, 0.018] S/m). Both cortical and cancellous (0.083 -> 0.084 S/m) are nearly non-dispersive between 10 and 100 kHz."
                ),
                "source_citation": "Gabriel S, Lau RW, Gabriel C (1996c), Phys. Med. Biol. 41, 2271-2293, Table 1 (p. 2291) — Bone (cortical)",
                "page_or_table": "PMB 41, p. 2291, Table 1; IFAC Appendix C row 586",
                "doi_or_db": "10.1088/0031-9155/41/11/003",
                "cole_cole_key": "bone_cortical",
                "verification_status": "VERIFIED_PRIMARY_LITERATURE",
            },
            "csf": {
                "sigma_f1": round(eval_table["csf"]["10kHz"]["sigma"], 6),
                "eps_r_f1": round(eval_table["csf"]["10kHz"]["eps_r"], 2),
                "sigma_f2": round(eval_table["csf"]["100kHz"]["sigma"], 6),
                "eps_r_f2": round(eval_table["csf"]["100kHz"]["eps_r"], 2),
                "note": (
                    "Purely ionic electrolyte, flat 2.000 S/m and eps_r=109.0 across 10-100 kHz in C. Gabriel (1996) Appendix C "
                    "(project PDF cites [1.79, 1.81] S/m from Duck 1990 / Baumann 1997; Yang 2017 Table 1 uses 1.8 S/m). "
                    "Both 1.79 and 2.00 S/m are frequency-flat."
                ),
                "source_citation": "Gabriel C (1996), DTIC Report ADA309764 Appendix C (via IFAC-CNR mirror)",
                "page_or_table": "IFAC Appendix C row 593 (Table 1 p. 431 also cites Duck 1990: 1.81 S/m)",
                "doi_or_db": "https://niremf.ifac.cnr.it/docs/DIELECTRIC/AppendixC.html",
                "cole_cole_key": "csf",
                "verification_status": "VERIFIED_PRIMARY_LITERATURE",
            },
            "white_matter": {
                "sigma_f1": round(eval_table["brain_white_matter"]["10kHz"]["sigma"], 6),
                "eps_r_f1": round(eval_table["brain_white_matter"]["10kHz"]["eps_r"], 2),
                "sigma_f2": round(eval_table["brain_white_matter"]["100kHz"]["sigma"], 6),
                "eps_r_f2": round(eval_table["brain_white_matter"]["100kHz"]["eps_r"], 2),
                "source_citation": "Gabriel S, Lau RW, Gabriel C (1996c), Phys. Med. Biol. 41, 2271-2293, Table 1 (p. 2291)",
                "page_or_table": "PMB 41, p. 2291, Table 1; IFAC Appendix C row 589",
                "doi_or_db": "10.1088/0031-9155/41/11/003",
                "cole_cole_key": "brain_white_matter",
                "note": "Lower than project PDF single-range nominal 0.107 S/m ([0.07, 0.15] S/m) and Yang 2017 Table 1 rabbit WM 0.1183 S/m @ 50 kHz; Gabriel WM captures strong beta-dispersion (eps_r 6956 -> 2108, +18.3% sigma).",
                "verification_status": "VERIFIED_PRIMARY_LITERATURE",
            },
            "gray_matter": {
                "sigma_f1": round(eval_table["brain_grey_matter"]["10kHz"]["sigma"], 6),
                "eps_r_f1": round(eval_table["brain_grey_matter"]["10kHz"]["eps_r"], 2),
                "sigma_f2": round(eval_table["brain_grey_matter"]["100kHz"]["sigma"], 6),
                "eps_r_f2": round(eval_table["brain_grey_matter"]["100kHz"]["eps_r"], 2),
                "source_citation": "Gabriel S, Lau RW, Gabriel C (1996c), Phys. Med. Biol. 41, 2271-2293, Table 1 (p. 2291)",
                "page_or_table": "PMB 41, p. 2291, Table 1; IFAC Appendix C row 588",
                "doi_or_db": "10.1088/0031-9155/41/11/003",
                "cole_cole_key": "brain_grey_matter",
                "note": "Gabriel GM shows strong dispersion: sigma 0.1149 -> 0.1336 S/m (+16.3%), eps_r 22240 -> 3222 (-85.5%). Yang 2017 Table 1 reports rabbit GM 0.17281 S/m @ 50 kHz.",
                "verification_status": "VERIFIED_PRIMARY_LITERATURE",
            },
            "vasogenic_edema": {
                "sigma_f1": 0.118,
                "eps_r_f1": round(eval_table["brain_white_matter"]["10kHz"]["eps_r"], 2),
                "sigma_f2": 0.123,
                "eps_r_f2": round(eval_table["brain_white_matter"]["100kHz"]["eps_r"], 2),
                "bracket_low_high_f1": [0.118, 0.160],
                "bracket_low_high_f2": [0.120, 0.180],
                "eps_r_bracket_note": "Set equal to Gabriel WM eps_r (computed programmatically from Table 1) — ionic extracellular fluid adds mainly real sigma with modest dispersion (~+4.2% sigma 10->100 kHz). Also test Yang 2016/2017 ischemic/cytotoxic edema direction separately.",
                "source_citation": "Project PDF single-range 0.118 S/m (vasogenic edema); dual-freq dispersion & eps_r NOT directly tabulated in fetched primary PDFs.",
                "page_or_table": "configs/dielectric_params.json (Stage 2A); Yang et al. (2016) Sensors 16:1942 notes ischemic tissue ~+20% vs WM in Fig 5a (ex vivo rabbit).",
                "doi_or_db": "NEEDS_MANUAL_CITATION_CHECK",
                "verification_status": "PARAMETRIC_PATHOLOGY_BRACKET",
            },
            "glioblastoma": {
                "sigma_f1": 0.300,
                "eps_r_f1": round(eval_table["brain_grey_matter"]["10kHz"]["eps_r"] * 1.5, 2),
                "sigma_f2": 0.375,
                "eps_r_f2": round(eval_table["brain_grey_matter"]["100kHz"]["eps_r"] * 1.5, 2),
                "bracket_low_sigma_f1_f2": [0.250, 0.300],
                "bracket_high_sigma_f1_f2": [0.400, 0.500],
                "bracket_low_eps_f1_f2": [
                    round(eval_table["brain_grey_matter"]["10kHz"]["eps_r"], 2),
                    round(eval_table["brain_grey_matter"]["100kHz"]["eps_r"], 2),
                ],
                "bracket_high_eps_f1_f2": [
                    round(eval_table["brain_grey_matter"]["10kHz"]["eps_r"] * 2.0, 2),
                    round(eval_table["brain_grey_matter"]["100kHz"]["eps_r"] * 2.5, 2),
                ],
                "note": (
                    "Exact human glioblastoma 4-pole Cole-Cole fit NOT in fetched open PDFs; project PDF lists single-range [0.250, 0.500] S/m. "
                    "Bracket models elevated cellularity/necrosis with +25% beta-dispersion sigma jump (0.300 -> 0.375 S/m) and elevated eps_r (~1.5x GM). "
                    "Also include a flat-dispersion tumor sensitivity check (0.375 -> 0.375 S/m) so conclusions do NOT depend on assumed dispersion!"
                ),
                "source_citation": "Project PDF single-range [0.250, 0.500] S/m; dual-freq dispersion & eps_r require manual primary-paper verification (e.g., Proescholdt et al. / Latikka et al. 2001).",
                "page_or_table": "configs/dielectric_params.json (Stage 2A)",
                "doi_or_db": "NEEDS_MANUAL_CITATION_CHECK",
                "verification_status": "PARAMETRIC_PATHOLOGY_BRACKET",
            },
            "hemorrhage": {
                "fresh_blood_gabriel": {
                    "sigma_f1": round(eval_table["blood"]["10kHz"]["sigma"], 6),
                    "eps_r_f1": round(eval_table["blood"]["10kHz"]["eps_r"], 2),
                    "sigma_f2": round(eval_table["blood"]["100kHz"]["sigma"], 6),
                    "eps_r_f2": round(eval_table["blood"]["100kHz"]["eps_r"], 2),
                    "source": "Gabriel (1996c) Table 1 Blood — hyperacute liquid blood (nearly flat +0.4% sigma, flat eps_r ~5260 -> 5120)",
                },
                "clotted_blood_yang2016": {
                    "sigma_f1": 0.07942,
                    "eps_r_f1": 5000.0,
                    "sigma_f2": 0.07942,
                    "eps_r_f2": 5000.0,
                    "source": "Yang et al. (2017) Sensors 17:791 Table 1 (p. 13, citing Yang 2016 Sensors 16:1942): clotted blood 0.07942 S/m @ 50 kHz; Fig 4a shows flat conductivity below 100 kHz. eps_r is PARAMETRIC_PLACEHOLDER (~blood magnitude).",
                },
                "sigma_f1": round(eval_table["blood"]["10kHz"]["sigma"], 6),
                "eps_r_f1": round(eval_table["blood"]["10kHz"]["eps_r"], 2),
                "sigma_f2": round(eval_table["blood"]["100kHz"]["sigma"], 6),
                "eps_r_f2": round(eval_table["blood"]["100kHz"]["eps_r"], 2),
                "source_citation": "Fresh liquid blood: Gabriel et al. (1996c) PMB 41 Table 1 p. 2291. Clotted blood: Yang et al. (2017) Sensors 17(4):791 Table 1 p. 13 (citing Yang et al. 2016 Sensors 16:1942).",
                "page_or_table": "Gabriel Table 1 p. 2291; Yang 2017 Table 1 p. 13 & Yang 2016 Fig 4a p. 8",
                "doi_or_db": "10.1088/0031-9155/41/11/003; 10.3390/s17040791",
                "verification_status": "VERIFIED_PRIMARY_LITERATURE_FRESH_AND_CLOTTED_BRACKET",
            },
            "muscle": {
                "sigma_f1": round(eval_table["muscle"]["10kHz"]["sigma"], 6),
                "eps_r_f1": round(eval_table["muscle"]["10kHz"]["eps_r"], 2),
                "sigma_f2": round(eval_table["muscle"]["100kHz"]["sigma"], 6),
                "eps_r_f2": round(eval_table["muscle"]["100kHz"]["eps_r"], 2),
                "source_citation": "Gabriel S, Lau RW, Gabriel C (1996c), Phys. Med. Biol. 41, 2271-2293, Table 1 (p. 2291)",
                "page_or_table": "PMB 41, p. 2291, Table 1; IFAC Appendix C row 612",
                "doi_or_db": "10.1088/0031-9155/41/11/003",
                "cole_cole_key": "muscle",
                "verification_status": "VERIFIED_PRIMARY_LITERATURE",
            },
            "fat": {
                "sigma_f1": round(eval_table["fat_infiltrated"]["10kHz"]["sigma"], 6),
                "eps_r_f1": round(eval_table["fat_infiltrated"]["10kHz"]["eps_r"], 2),
                "sigma_f2": round(eval_table["fat_infiltrated"]["100kHz"]["sigma"], 6),
                "eps_r_f2": round(eval_table["fat_infiltrated"]["100kHz"]["eps_r"], 2),
                "alternative_not_infiltrated": eval_table["fat_not_infiltrated"],
                "source_citation": "Gabriel S, Lau RW, Gabriel C (1996c), Phys. Med. Biol. 41, 2271-2293, Table 1 (p. 2291) — Fat (infiltrated)",
                "page_or_table": "PMB 41, p. 2291, Table 1; IFAC Appendix C row 600 (not infiltrated)",
                "doi_or_db": "10.1088/0031-9155/41/11/003",
                "cole_cole_key": "fat_infiltrated",
                "verification_status": "VERIFIED_PRIMARY_LITERATURE",
            },
            "cortical_bone": {
                "sigma_f1": round(eval_table["bone_cortical"]["10kHz"]["sigma"], 6),
                "eps_r_f1": round(eval_table["bone_cortical"]["10kHz"]["eps_r"], 2),
                "sigma_f2": round(eval_table["bone_cortical"]["100kHz"]["sigma"], 6),
                "eps_r_f2": round(eval_table["bone_cortical"]["100kHz"]["eps_r"], 2),
                "source_citation": "Gabriel S, Lau RW, Gabriel C (1996c), Phys. Med. Biol. 41, 2271-2293, Table 1 (p. 2291)",
                "page_or_table": "PMB 41, p. 2291, Table 1; IFAC Appendix C row 586",
                "doi_or_db": "10.1088/0031-9155/41/11/003",
                "cole_cole_key": "bone_cortical",
                "verification_status": "VERIFIED_PRIMARY_LITERATURE",
            },
            "blood": {
                "sigma_f1": round(eval_table["blood"]["10kHz"]["sigma"], 6),
                "eps_r_f1": round(eval_table["blood"]["10kHz"]["eps_r"], 2),
                "sigma_f2": round(eval_table["blood"]["100kHz"]["sigma"], 6),
                "eps_r_f2": round(eval_table["blood"]["100kHz"]["eps_r"], 2),
                "source_citation": "Gabriel S, Lau RW, Gabriel C (1996c), Phys. Med. Biol. 41, 2271-2293, Table 1 (p. 2291)",
                "page_or_table": "PMB 41, p. 2291, Table 1; IFAC Appendix C row 582",
                "doi_or_db": "10.1088/0031-9155/41/11/003",
                "cole_cole_key": "blood",
                "verification_status": "VERIFIED_PRIMARY_LITERATURE",
            },
        },
        "evaluated_10_50_100kHz_table": eval_table,
    }

    out_json = RES_DIR / "proposed_dielectric_params_verified.json"
    out_json.write_text(json.dumps(proposed, indent=2) + "\n")
    (LOG_DIR / "step0_cole_cole.txt").write_text("\n".join(lines) + "\n")
    print(f"\nSaved {out_json}")

    # Cross-check: also verify IFAC Table 1 vs Gabriel PMB 41 Table 1 at 100 Hz (sanity check)
    log("\nSanity check: low-freq sigma (100 Hz) vs IFAC Table 1 / Duck 1990:")
    for k, ref in [("blood", 0.70), ("bone_cortical", 0.02), ("csf", 2.00), ("muscle", 0.35), ("brain_grey_matter", 0.10), ("brain_white_matter", 0.06)]:
        s100hz = eval_point(k, 100.0)["sigma"]
        log(f"  {k:20s}: Cole-Cole @100Hz = {s100hz:.5f} S/m  (IFAC Table 1 ref ~ {ref:.2f})")
    (LOG_DIR / "step0_cole_cole.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
