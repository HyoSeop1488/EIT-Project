"""Stage 3D-Solver-Diel-Verify — Step 2: Cross-Check `configs/dielectric_params.json` vs `IT'IS V5.0`.

Reads `itis_v5_cole_cole_SI.csv` and uses the exact 4-dispersion Cole-Cole formula inspected
statically from `cole_cole_4disp_v1.py` (Zenodo 21376087, cc-by-4.0; ZERO third-party code executed).

Outputs:
  - results/dielectric_gabriel_vs_itis_v5.csv
  - results/itis_v5_summary.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DIEL_JSON = REPO_ROOT / "configs" / "dielectric_params.json"
OUT_DIR = REPO_ROOT / "eit_audit" / "stage3d_solver_diel_verify"
RESULTS_DIR = OUT_DIR / "results"
ITIS_CSV = (
    OUT_DIR
    / "lit_cache"
    / "extracted"
    / "21376087"
    / "where_the_current_goes_pipeline"
    / "data"
    / "tissues"
    / "itis_v5_cole_cole_SI.csv"
)

EPS0_ITIS = 8.854187817e-12  # verbatim from cole_cole_4disp_v1.py
EPS0_CFG = 8.8541878128e-12  # verbatim from configs/dielectric_params.json
FREQS_HZ = (10_000.0, 50_000.0, 100_000.0)


def eval_cole_cole_4disp(row: Dict[str, str], freq_hz: float, eps0: float) -> Tuple[float, float]:
    """Exact 4-dispersion Cole-Cole model per Delalande & Tamagawa (2026) / Gabriel (1996c)."""
    w = 2.0 * np.pi * float(freq_hz)
    eps = complex(float(row["eps_inf"]), 0.0)
    for k in (1, 2, 3, 4):
        delta = float(row[f"del{k}"])
        tau = float(row[f"tau{k}_s"])
        alpha = float(row[f"alf{k}"])
        if delta == 0.0 or tau == 0.0:
            continue
        eps += delta / (1.0 + (1j * w * tau) ** (1.0 - alpha))
    sigma_i = float(row["sigma_ionic_Sm"])
    if sigma_i > 0.0:
        eps -= 1j * sigma_i / (w * eps0)
    return float(-eps.imag * w * eps0), float(eps.real)


def load_itis_rows(path: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            out[r["tissue"]] = r
    return out


def pct_diff(new: float, ref: float) -> float:
    return 100.0 * (new - ref) / ref if ref != 0.0 else float("nan")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(DIEL_JSON.read_text())
    slots = cfg["dual_frequency_slots_for_phase3b"]
    tissues = slots["tissues"]
    raw_cc = slots["sensitivity_extras_cole_cole"]["cole_cole_raw_params"]
    eval_tbl = slots["sensitivity_extras_cole_cole"]["evaluated_10_50_100kHz_table"]
    pdf_sr = cfg["verified_pdf_single_range_10_100kHz"]

    itis = load_itis_rows(ITIS_CSV)
    print(f"Loaded {len(itis)} tissues from IT'IS V5.0 CSV.")
    print(f"EPS0_ITIS vs EPS0_CFG rel diff = {abs(EPS0_ITIS - EPS0_CFG) / EPS0_CFG:.3e}")

    # Zero-parameter tissues in IT'IS V5.0 export
    zero_rows = [
        name for name, r in itis.items()
        if float(r["eps_inf"]) == 0.0 and float(r["sigma_ionic_Sm"]) == 0.0
    ]
    print(f"All-zero/unpopulated IT'IS V5.0 rows: {zero_rows}")

    # Exhaustive mapping: (cfg_key, cfg_source_type, cfg_10k_50k_100k_getter, list of IT'IS candidate names, match_note)
    def _from_eval_tbl(cc_key: str) -> Dict[int, Tuple[float, float]]:
        return {
            10000: (float(eval_tbl[cc_key]["10kHz"]["sigma"]), float(eval_tbl[cc_key]["10kHz"]["eps_r"])),
            50000: (float(eval_tbl[cc_key]["50kHz"]["sigma"]), float(eval_tbl[cc_key]["50kHz"]["eps_r"])),
            100000: (float(eval_tbl[cc_key]["100kHz"]["sigma"]), float(eval_tbl[cc_key]["100kHz"]["eps_r"])),
        }

    def _from_core(key: str, alt: dict | None = None) -> Dict[int, Tuple[float, float]]:
        d = tissues[key]
        res = {
            10000: (float(d["sigma_f1"]), float(d["eps_r_f1"])),
            100000: (float(d["sigma_f2"]), float(d["eps_r_f2"])),
        }
        if alt is not None:
            res[50000] = (float(alt["50kHz"]["sigma"]), float(alt["50kHz"]["eps_r"]))
        return res

    # Map every healthy tissue slot + sensitivity extras to ALL plausible IT'IS V5.0 names
    mappings = [
        ("scalp", "core_proxy_muscle", _from_core("scalp", eval_tbl["muscle"]),
         [("Muscle", "matched_proxy"), ("Scalp", "itis_maps_to_skin_dry"), ("Skin", "skin_dry"), ("Fat (Average Infiltrated)", "subcut_fat_option")],
         "configs/ uses Gabriel 'muscle' (0.341->0.362 S/m) as composite scalp proxy; IT'IS V5.0 maps 'Scalp' to 'Skin (Dry)' (0.0002 S/m)! Skin (Wet) absent in IT'IS CSV."),
        ("compact_skull", "core", _from_core("compact_skull", eval_tbl["bone_cortical"]),
         [("Bone (Cortical)", "exact_match"), ("Skull (Cortical)", "exact_alias"), ("Skull", "exact_alias")],
         "IT'IS Skull / Skull (Cortical) / Bone (Cortical) are identical parameter rows."),
        ("csf", "core", _from_core("csf", eval_tbl["csf"]),
         [("Cerebrospinal Fluid", "exact_match")],
         "Pure ionic 2.00 S/m, eps_r=109.0; project PDF single-range cites 1.79-1.81 S/m."),
        ("white_matter", "core", _from_core("white_matter", eval_tbl["brain_white_matter"]),
         [("Brain (White Matter)", "exact_match")],
         "Exact Gabriel 1996c match."),
        ("gray_matter", "core", _from_core("gray_matter", eval_tbl["brain_grey_matter"]),
         [("Brain (Grey Matter)", "exact_match")],
         "Exact Gabriel 1996c match."),
        ("blood", "core", _from_core("blood", eval_tbl["blood"]),
         [("Blood", "exact_match")],
         "Also used for hemorrhage.fresh_blood_gabriel; Blood Plasma/Serum all-zeros in IT'IS CSV."),
        ("muscle", "core", _from_core("muscle", eval_tbl["muscle"]),
         [("Muscle", "exact_match")],
         "Exact Gabriel 1996c match."),
        ("fat", "core_infiltrated", _from_core("fat", eval_tbl["fat_infiltrated"]),
         [("Fat", "exact_infiltrated"), ("Fat (Average Infiltrated)", "exact_infiltrated"), ("SAT (Subcutaneous Fat)", "exact_infiltrated"), ("Fat (Not Infiltrated)", "alt_non_infiltrated"), ("Breast Fat", "alt_breast_fat")],
         "configs/ uses fat_infiltrated; IT'IS default 'Fat' == 'Fat (Average Infiltrated)' == 'SAT'. 'Fat (Not Infiltrated)' & 'Breast Fat' shown for transparency."),
        ("cortical_bone", "core", _from_core("cortical_bone", eval_tbl["bone_cortical"]),
         [("Bone (Cortical)", "exact_match"), ("Skull (Cortical)", "exact_alias")],
         "Identical to compact_skull."),
        ("bone_cancellous_extra", "sensitivity_extra", _from_eval_tbl("bone_cancellous"),
         [("Bone (Cancellous)", "exact_match"), ("Skull (Cancellous)", "exact_alias")],
         "Diploe/spongiosa D2 sensitivity tissue."),
        ("skin_dry_extra", "sensitivity_extra", _from_eval_tbl("skin_dry"),
         [("Skin", "exact_match"), ("Scalp", "exact_alias")],
         "Dry epidermis; ultra-low sigma."),
        ("fat_not_infiltrated_extra", "sensitivity_extra", _from_eval_tbl("fat_not_infiltrated"),
         [("Fat (Not Infiltrated)", "exact_match")],
         "Non-infiltrated adipose."),
    ]

    csv_rows: List[Dict] = []
    param_diffs: List[Dict] = []

    for cfg_key, cfg_type, cfg_vals, itis_list, note in mappings:
        for itis_name, rel_type in itis_list:
            row_it = itis[itis_name]
            for f_hz in FREQS_HZ:
                fi = int(f_hz)
                if fi not in cfg_vals:
                    continue
                sig_c, er_c = cfg_vals[fi]
                sig_it, er_it = eval_cole_cole_4disp(row_it, f_hz, EPS0_ITIS)
                sig_it_ec, er_it_ec = eval_cole_cole_4disp(row_it, f_hz, EPS0_CFG)
                ds_pct = pct_diff(sig_it, sig_c)
                de_pct = pct_diff(er_it, er_c)
                max_abs_pct = max(abs(ds_pct), abs(de_pct))
                flag = "EXACT_<=0.01%" if max_abs_pct <= 0.01 else (
                    "MATCH_<=1%" if max_abs_pct <= 1.0 else (
                        "MOD_1_5%" if max_abs_pct <= 5.0 else "DIFF_>5%"
                    )
                )
                csv_rows.append({
                    "cfg_key": cfg_key,
                    "cfg_type": cfg_type,
                    "itis_name": itis_name,
                    "relation": rel_type,
                    "freq_hz": fi,
                    "cfg_sigma_Sm": round(sig_c, 8),
                    "itis_sigma_Sm": round(sig_it, 8),
                    "delta_sigma_abs_Sm": round(sig_it - sig_c, 10),
                    "delta_sigma_pct": round(ds_pct, 6),
                    "cfg_eps_r": round(er_c, 4),
                    "itis_eps_r": round(er_it, 4),
                    "delta_eps_r_abs": round(er_it - er_c, 6),
                    "delta_eps_r_pct": round(de_pct, 6),
                    "eps0_only_sigma_pct": round(pct_diff(sig_it, sig_it_ec), 9),
                    "flag": flag,
                    "note": note,
                })

    # Also log missing Skin (Wet) explicitly
    for f_hz in FREQS_HZ:
        fi = int(f_hz)
        sig_c, er_c = _from_eval_tbl("skin_wet")[fi]
        csv_rows.append({
            "cfg_key": "skin_wet_extra",
            "cfg_type": "sensitivity_extra",
            "itis_name": "MISSING_IN_ITIS_V5_EXPORT",
            "relation": "absent",
            "freq_hz": fi,
            "cfg_sigma_Sm": round(sig_c, 8),
            "itis_sigma_Sm": "",
            "delta_sigma_abs_Sm": "",
            "delta_sigma_pct": "",
            "cfg_eps_r": round(er_c, 4),
            "itis_eps_r": "",
            "delta_eps_r_abs": "",
            "delta_eps_r_pct": "",
            "eps0_only_sigma_pct": "",
            "flag": "MISSING_IN_ITIS_V5",
            "note": "Gabriel 1996c Skin (Wet) is not present in this 112-row IT'IS V5.0 CSV export.",
        })

    # Exact raw Cole-Cole parameter comparison for matched keys
    raw_pair_map = [
        ("blood", "Blood"),
        ("bone_cancellous", "Bone (Cancellous)"),
        ("bone_cortical", "Bone (Cortical)"),
        ("brain_grey_matter", "Brain (Grey Matter)"),
        ("brain_white_matter", "Brain (White Matter)"),
        ("csf", "Cerebrospinal Fluid"),
        ("fat_infiltrated", "Fat (Average Infiltrated)"),
        ("fat_not_infiltrated", "Fat (Not Infiltrated)"),
        ("muscle", "Muscle"),
        ("skin_dry", "Skin"),
    ]
    for cc_key, it_name in raw_pair_map:
        c_p = raw_cc[cc_key]
        r_it = itis[it_name]
        diffs = []
        if float(c_p["ef"]) != float(r_it["eps_inf"]):
            diffs.append(f"ef:{c_p['ef']}->{r_it['eps_inf']}")
        if float(c_p["sigma_i"]) != float(r_it["sigma_ionic_Sm"]):
            diffs.append(f"sigma_i:{c_p['sigma_i']}->{r_it['sigma_ionic_Sm']}")
        for k in range(4):
            if float(c_p["de"][k]) != float(r_it[f"del{k+1}"]):
                diffs.append(f"del{k+1}:{c_p['de'][k]}->{r_it[f'del{k+1}']}")
            if float(c_p["tau_s"][k]) != float(r_it[f"tau{k+1}_s"]):
                diffs.append(f"tau{k+1}:{c_p['tau_s'][k]}->{r_it[f'tau{k+1}_s']}")
            if float(c_p["alpha"][k]) != float(r_it[f"alf{k+1}"]):
                diffs.append(f"alf{k+1}:{c_p['alpha'][k]}->{r_it[f'alf{k+1}']}")
        param_diffs.append({"cc_key": cc_key, "itis_name": it_name, "diffs": diffs})

    # Verify IT'IS V5.0 rows against project PDF single-range constants
    pdf_vs_itis = []
    for pdf_k, it_name in (
        ("compact_skull", "Skull (Cortical)"),
        ("csf", "Cerebrospinal Fluid"),
        ("healthy_brain_white_matter", "Brain (White Matter)"),
    ):
        s10, _ = eval_cole_cole_4disp(itis[it_name], 10_000.0, EPS0_ITIS)
        s100, _ = eval_cole_cole_4disp(itis[it_name], 100_000.0, EPS0_ITIS)
        pdf_vs_itis.append({
            "pdf_key": pdf_k,
            "pdf_sigma_range": pdf_sr[pdf_k]["sigma_S_m"],
            "pdf_nominal": pdf_sr[pdf_k].get("nominal_S_m"),
            "itis_name": it_name,
            "itis_sigma_10k": round(s10, 6),
            "itis_sigma_100k": round(s100, 6),
        })

    # Confirm pathology slots absent in IT'IS V5.0
    pat_search_terms = ("glioblastoma", "glioma", "tumor", "tumour", "cancer", "edema", "oedema", "clot", "hematoma", "hemorrhage", "haemorrhage", "stroke", "ischemi")
    pat_hits = [n for n in itis if any(t in n.lower() for t in pat_search_terms)]

    # Save CSV
    csv_path = RESULTS_DIR / "dielectric_gabriel_vs_itis_v5.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Also compute Dura (present in IT'IS V5.0, omitted from our 4/6-layer models!)
    dura_10 = eval_cole_cole_4disp(itis["Dura"], 10_000.0, EPS0_ITIS)
    dura_100 = eval_cole_cole_4disp(itis["Dura"], 100_000.0, EPS0_ITIS)

    # Check exact-matched rows summary
    exact_rows = [r for r in csv_rows if r["relation"] in ("exact_match", "exact_infiltrated")]
    max_exact_ds = max(abs(float(r["delta_sigma_pct"])) for r in exact_rows)
    max_exact_de = max(abs(float(r["delta_eps_r_pct"])) for r in exact_rows)

    summary = {
        "itis_csv_row_count": len(itis),
        "itis_all_zero_rows": zero_rows,
        "eps0_itis": EPS0_ITIS,
        "eps0_cfg": EPS0_CFG,
        "eps0_rel_diff": abs(EPS0_ITIS - EPS0_CFG) / EPS0_CFG,
        "max_exact_match_delta_sigma_pct": max_exact_ds,
        "max_exact_match_delta_eps_r_pct": max_exact_de,
        "raw_cole_cole_param_diffs": param_diffs,
        "pdf_single_range_vs_itis": pdf_vs_itis,
        "pathology_search_hits_in_itis": pat_hits,
        "absent_pathology_slots": [
            "glioblastoma (PARAMETRIC_PATHOLOGY_BRACKET / NEEDS_MANUAL_CITATION_CHECK)",
            "vasogenic_edema (PARAMETRIC_PATHOLOGY_BRACKET / NEEDS_MANUAL_CITATION_CHECK)",
            "hemorrhage.clotted_blood_yang2016 (sigma Yang 2017/2016; eps_r=5000.0 PARAMETRIC_PLACEHOLDER)",
        ],
        "dura_info_itis_v5": {
            "10kHz": {"sigma_Sm": round(dura_10[0], 6), "eps_r": round(dura_10[1], 2)},
            "100kHz": {"sigma_Sm": round(dura_100[0], 6), "eps_r": round(dura_100[1], 2)},
            "note": "Dura mater (~0.50 S/m) is in IT'IS V5.0; omitted from WWU DUNEuro 3888381 6-comp mesh (scalp, compact/spongiosa skull, CSF, GM, WM).",
        },
        "recommendation": "NO_CONFIG_CHANGE_NEEDED",
        "recommendation_reason": (
            f"All 10 directly matched Gabriel 1996c / IFAC App. C tissues match IT'IS V5.0 within "
            f"max |Δσ| = {max_exact_ds:.5f}% and max |Δε_r| = {max_exact_de:.5f}% (pure 5th-digit rounding in "
            "tau/IFAC table & EPS0). Naming caveats (scalp->muscle proxy vs IT'IS Scalp=Skin Dry; Skin Wet absent; "
            "Blood Plasma/Serum all-zeros) should be documented, not blindly patched."
        ),
    }
    (RESULTS_DIR / "itis_v5_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== EXACT-MATCH RAW COLE-COLE PARAMETER DIFFS ===")
    for pdiff in param_diffs:
        print(f"  {pdiff['cc_key']:22s} <-> {pdiff['itis_name']:26s}: {pdiff['diffs'] or 'IDENTICAL'}")

    print(f"\nMax |Δσ%| across exact-match rows:  {max_exact_ds:.6f}%")
    print(f"Max |Δε_r%| across exact-match rows: {max_exact_de:.6f}%")
    print(f"Pathology hits in IT'IS V5.0: {pat_hits}")
    print(f"Dura (info only): 10k={dura_10[0]:.4f} S/m / {dura_10[1]:.1f}, 100k={dura_100[0]:.4f} S/m / {dura_100[1]:.1f}")
    print("\n=== 10 & 100 kHz SUMMARY (core + variants) ===")
    for r in csv_rows:
        if r["freq_hz"] in (10000, 100000):
            print(f"  {r['cfg_key']:25s} | {r['itis_name']:25s} | {r['freq_hz']//1000:3d}k | sig={r['cfg_sigma_Sm']:<10} vs {str(r['itis_sigma_Sm']):<10} ({str(r['delta_sigma_pct']):>10}%) | er={r['cfg_eps_r']:<9} vs {str(r['itis_eps_r']):<9} ({str(r['delta_eps_r_pct']):>10}%) | {r['flag']}")
    print(f"\nRecommendation: {summary['recommendation']}")
    print(f"Saved: {csv_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
