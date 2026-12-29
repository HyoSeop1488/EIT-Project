#!/usr/bin/env python3
"""Step 3 — Exp C: Real complex 1/500 kHz fdEIT single-electrode e0 fault stress test
and verification of the NOSER `s_col` frozen/floor fix vs un-floored blind-spot blow-up.

Uses promoted src.cem_2d, src.protocols, src.robust_pperp (dynamic build_masked_channel_indices
-> 156/208 surviving channels, cm_remove), and src.tinygn read-only.
SCOPE: SYNTHETIC_E0_FAULT_INJECTED_INTO_REAL_FRAME, SURROGATE_TANK_MESH_APPROX, NON_CLINICAL_PHANTOM.
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

REPO_DIR = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_DIR))

from src.cem_2d import CEMForward, build_disk_mesh, extract_voltages
from src.protocols import build_protocol_pairs
from src.robust_pperp import build_masked_channel_indices, cm_remove
from src.tinygn import build_weighted_tikh_svd, gcv_and_lcurve, projector_from_svd

SEED = 42
OUT_DIR = REPO_DIR / "eit_audit/stage3d_real_nolte_fdeit_val"
CACHE_NPZ = OUT_DIR / "lit_cache/14833292/nolte_potato_compact.npz"
RES_DIR = OUT_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def ang_to_bin(ang_rad: np.ndarray, n_bins: int) -> np.ndarray:
    deg = np.mod(np.degrees(ang_rad), 360.0)
    return (np.floor(deg / (360.0 / n_bins)).astype(int)) % n_bins


def greit_loc(ds: np.ndarray, xy_m: np.ndarray, ref_xy_m: np.ndarray, R_m: float, sign: float = 1.0) -> Dict[str, float]:
    s = ds * sign
    mx = float(np.max(s))
    if mx <= 1e-18 or not np.isfinite(mx):
        return dict(pe_mm=np.nan, pe_r=np.nan, mae_deg=np.nan, sec8_ok=0.0, quad4_ok=0.0, peak_node_idx=-1)
    mask = s >= 0.5 * mx
    w = s[mask] ** 2
    cen = (w[:, None] * xy_m[mask]).sum(axis=0) / w.sum()
    pe_m = float(np.linalg.norm(cen - ref_xy_m))
    ap = float(np.arctan2(cen[1], cen[0]))
    at = float(np.arctan2(ref_xy_m[1], ref_xy_m[0]))
    mae = float(np.degrees(abs(np.angle(np.exp(1j * (ap - at))))))
    s8_p, s8_t = int(ang_to_bin(np.array([ap]), 8)[0]), int(ang_to_bin(np.array([at]), 8)[0])
    q4_p, q4_t = int(ang_to_bin(np.array([ap]), 4)[0]), int(ang_to_bin(np.array([at]), 4)[0])
    return dict(
        pe_mm=pe_m * 1000.0,
        pe_r=pe_m / R_m,
        mae_deg=mae,
        sec8_ok=float(s8_p == s8_t),
        quad4_ok=float(q4_p == q4_t),
        peak_node_idx=int(np.argmax(s)),
    )


def build_projector_with_col_scale(J: np.ndarray, col_sc: np.ndarray, lam_rel: float) -> Tuple[np.ndarray, float]:
    Jw = J * col_sc[None, :]
    U, sv, Vt = np.linalg.svd(Jw, full_matrices=False)
    tr_mean = float(np.sum(sv ** 2) / J.shape[0])
    lam = float(lam_rel) * tr_mean
    filt = sv / (sv ** 2 + lam)
    R = (col_sc[:, None] * (Vt.T * filt[None, :])) @ U.T
    return R, tr_mean


def huber_irls_gn(J: np.ndarray, dv: np.ndarray, lam_rel: float, p: float = 0.0, k_huber: float = 1.345, n_iter: int = 15) -> np.ndarray:
    M = J.shape[0]
    s_col = np.linalg.norm(J, axis=0)
    col_sc = np.where(s_col > 0.0, s_col, 1.0) ** (-float(p))
    Jw = J * col_sc[None, :]
    tr_mean = float(np.sum(Jw * Jw) / M)
    lam = float(lam_rel) * tr_mean
    JJt = Jw @ Jw.T
    ds_w = Jw.T @ np.linalg.solve(JJt + lam * np.eye(M), dv)
    w = np.ones(M, dtype=np.float64)
    nf = 1e-6 * float(np.linalg.norm(dv)) / np.sqrt(max(M, 1))
    for _ in range(n_iter):
        r = dv - Jw @ ds_w
        mad = float(np.median(np.abs(r)))
        sc = max(1.4826 * mad, nf, 1e-18)
        dl = k_huber * sc
        ar = np.abs(r)
        wn = np.where(ar <= dl, 1.0, dl / np.maximum(ar, 1e-30))
        sw = np.sqrt(wn)
        Aw = (sw[:, None] * JJt) * sw[None, :]
        Aw.flat[:: M + 1] += lam
        yw = np.linalg.solve(Aw, sw * dv)
        ds_w = Jw.T @ (sw * yw)
        if float(np.max(np.abs(wn - w))) < 1e-4:
            break
        w = wn
    return col_sc * ds_w


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    data = np.load(CACHE_NPZ)
    V1 = data["V1"].astype(np.complex128)
    V500 = data["V500"].astype(np.complex128)
    cx = data["cx"].astype(np.float64)
    cy = data["cy"].astype(np.float64)
    inv_pos = data["inv_pos"]
    n_rows, M = V1.shape
    n_u = int(len(np.unique(inv_pos)))
    n_runs = n_rows // n_u

    # Same verified tank geometry & orientation as Step 0 / Step 2
    xc, yc = 31.5, 31.5
    rx, ry = cx - xc, cy - yc
    r_px_max = float(np.max(np.hypot(rx, ry)))
    r_tgt_px = float(np.sqrt(29.0 / np.pi))
    R_tank_m = 0.0975
    px_to_m = R_tank_m / (r_px_max + r_tgt_px)
    x_cem_m = -rx * px_to_m
    y_cem_m = -ry * px_to_m

    mesh = build_disk_mesh(radius=R_tank_m, n_rings=10, n_per_period=8, edges_per_el=2, n_el=16)
    fwd = CEMForward(mesh, h_z=0.15)
    sig_bg = np.full(mesh.n_tri, 5.37, dtype=np.float64)
    phi_b, U_b, _ = fwd.solve_basis(sig_bg, 1e-4)
    pairs_std = build_protocol_pairs("adj_d1", n_el=16, rel_order=False)
    v_pred_std = extract_voltages(U_b, pairs_std) * 1e-3
    J_cem = fwd.compute_jacobian(phi_b, pairs_std) * 1e-3
    xy_tri_m = mesh.tri_centroid

    # Build Session B (runs 6..10) static H_i factors and Run 6 frames
    V1_r = V1.reshape(n_runs, n_u, M)
    V5_r = V500.reshape(n_runs, n_u, M)
    r1_B = np.mean(V1_r[6:], axis=(0, 1))
    r5_B = np.mean(V5_r[6:], axis=(0, 1))
    H1_hat = r1_B / v_pred_std
    H5_hat = r5_B / v_pred_std

    V1_r6_cal = V1_r[6] / H1_hat[None, :]
    dV1_r6_cal = V1_r6_cal - np.mean(V1_r6_cal, axis=0, keepdims=True)
    V5_r6_cal = V5_r[6] / H5_hat[None, :]
    dV_fd_cal = V5_r6_cal - V1_r6_cal
    dV_fd_cal_c = dV_fd_cal - np.mean(dV_fd_cal, axis=0, keepdims=True)

    # Same stratified 36 positions from Run 6 (exact same seed & order as Step 2!)
    x_norm6 = x_cem_m[6 * n_u : 7 * n_u] / R_tank_m
    y_norm6 = y_cem_m[6 * n_u : 7 * n_u] / R_tank_m
    r_n6 = np.hypot(x_norm6, y_norm6)
    ang6 = np.mod(np.degrees(np.arctan2(y_norm6, x_norm6)), 360.0)
    sel_local = []
    for rlo, rhi in [(0.0, 0.35), (0.35, 0.68), (0.68, 0.92)]:
        for q in range(4):
            cand = np.where((r_n6 >= rlo) & (r_n6 < rhi) & (ang6 >= q * 90.0) & (ang6 < (q + 1) * 90.0))[0]
            sel_local.extend(rng.choice(cand, size=min(3, len(cand)), replace=False).tolist())
    sel_local = np.array(sorted(sel_local), dtype=int)
    n_sel = len(sel_local)
    xy_sel_m = np.column_stack([x_cem_m[6 * n_u + sel_local], y_cem_m[6 * n_u + sel_local]])

    # Also locate elements closest to e0 (at theta=0 -> (R_tank_m, 0))
    d_e0 = np.hypot(xy_tri_m[:, 0] - R_tank_m, xy_tri_m[:, 1])
    near_e0_idx = np.argsort(d_e0)[:10]

    # Dynamic e0 mask via promoted src.robust_pperp.build_masked_channel_indices!
    mask_e0 = build_masked_channel_indices("adj_d1", [0], n_el=16, rel_order=False)
    bad_mask = ~mask_e0
    n_surv = int(mask_e0.sum())
    n_bad = int(bad_mask.sum())
    print(f"Dynamic e0 mask (src.robust_pperp.build_masked_channel_indices): surviving={n_surv}/{M}, bad={n_bad}")
    assert n_surv == 156 and n_bad == 52

    J_m = J_cem[mask_e0, :]
    s_full = np.linalg.norm(J_cem, axis=0)
    s_mask = np.linalg.norm(J_m, axis=0)
    s_ratio = s_mask / np.maximum(s_full, 1e-30)
    worst_idx = int(np.argmin(s_ratio))
    print(f"Blind-spot s_col drop under e0 mask: min ratio={s_ratio[worst_idx]:.4e} ({1.0/s_ratio[worst_idx]:.1f}x drop!) "
          f"at tri #{worst_idx} xy_mm={(xy_tri_m[worst_idx]*1000).round(1)} | "
          f"s_full={s_full[worst_idx]:.3e} -> s_mask={s_mask[worst_idx]:.3e}")
    print(f"  near-e0 median s_ratio={float(np.median(s_ratio[near_e0_idx])):.4e}, "
          f"global p05/p50 s_ratio={np.percentile(s_ratio,5):.4f}/{np.percentile(s_ratio,50):.4f}")

    # Test BOTH modalities: complex fdEIT (fd_500_1k_Hcal_Re, pos_ds) and td_1khz_Hcal_Re (neg_ds)
    # Fault severities: 5x RMS and 20x RMS (complex random-sign perturbation on the 52 channels touching e0)
    rows_csv: List[Dict] = []
    lam_grid = np.logspace(-4, 2, 25)
    # Fixed seed for fault draws
    rng_f = np.random.default_rng(SEED + 100)

    # Precompute Jacobian column scalings
    sc_tikh_full = np.ones(J_cem.shape[1], dtype=np.float64)
    sc_tikh_mask = np.ones(J_m.shape[1], dtype=np.float64)
    sc_noser_full = np.where(s_full > 0, s_full, 1.0) ** (-0.50)
    sc_noser_mask_unfloored = np.where(s_mask > 0, s_mask, 1.0) ** (-0.50)
    sc_noser_mask_frozen = sc_noser_full.copy()  # FIX 1: freeze s_col from unmasked baseline Jacobian!
    s_floor_val = 0.25 * float(np.median(s_mask))
    sc_noser_mask_floored25 = np.maximum(s_mask, s_floor_val) ** (-0.50)  # FIX 2: floor at 25% of median s_mask!

    for mod_name, DV_cplx, sgn in [
        ("fd_500_1k_Hcal", dV_fd_cal_c[sel_local], +1.0),
        ("td_1khz_Hcal", dV1_r6_cal[sel_local], -1.0),
    ]:
        DV_clean = np.real(DV_cplx)
        Ut, svt, Vtt, sct, trt = build_weighted_tikh_svd(J_cem, p=0.0)
        _, lam_l = gcv_and_lcurve(Ut, svt, trt, DV_clean, lam_grid)
        # Also test damped lam_rel = 1.0 (where blind-spot spikes vs clean smooth solutions matter too!)
        lam_list = [("Lcurve", float(lam_l))]
        if mod_name == "fd_500_1k_Hcal":
            lam_list.append(("damped_1.0", 1.0))

        for ltag, lam_u in lam_list:
            R_tikh_full, _ = build_projector_with_col_scale(J_cem, sc_tikh_full, lam_u)
            R_tikh_mask, _ = build_projector_with_col_scale(J_m, sc_tikh_mask, lam_u)
            R_noser_full, _ = build_projector_with_col_scale(J_cem, sc_noser_full, lam_u)
            R_noser_unfl, _ = build_projector_with_col_scale(J_m, sc_noser_mask_unfloored, lam_u)
            R_noser_froz, _ = build_projector_with_col_scale(J_m, sc_noser_mask_frozen, lam_u)
            R_noser_fl25, _ = build_projector_with_col_scale(J_m, sc_noser_mask_floored25, lam_u)

            # Check maximum gain ratio right at worst blind-spot node vs unmasked NOSER!
            col_amp_unfl = float(np.linalg.norm(R_noser_unfl[worst_idx]) / max(np.linalg.norm(R_noser_full[worst_idx]), 1e-30))
            col_amp_froz = float(np.linalg.norm(R_noser_froz[worst_idx]) / max(np.linalg.norm(R_noser_full[worst_idx]), 1e-30))
            col_amp_fl25 = float(np.linalg.norm(R_noser_fl25[worst_idx]) / max(np.linalg.norm(R_noser_full[worst_idx]), 1e-30))
            print(f"\n[{mod_name} | {ltag} lam_rel={lam_u:.4f}] blind-spot node row ||R[w]|| ratio vs full NOSER: "
                  f"unfloored={col_amp_unfl:.2f}x | frozen={col_amp_froz:.2f}x | floor25={col_amp_fl25:.2f}x")

            # Also check clean masked data (0x fault!) to expose pure geometry/blind-spot blow-up!
            for sev_tag, sev_mult in [("clean_0x", 0.0), ("fault_5x", 5.0), ("fault_20x", 20.0)]:
                if sev_mult == 0.0:
                    DV_in = DV_clean.copy()
                else:
                    DV_in_c = DV_cplx.copy()
                    for i in range(n_sel):
                        rms_c = float(np.sqrt(np.mean(np.abs(DV_cplx[i]) ** 2)))
                        sg_f = rng_f.choice([-1.0, 1.0], size=n_bad)
                        ph_f = np.exp(1j * rng_f.uniform(-np.pi, np.pi, size=n_bad))
                        DV_in_c[i, bad_mask] += sg_f * (sev_mult * rms_c) * ph_f
                    DV_in = np.real(DV_in_c)

                strategies: List[Tuple[str, np.ndarray]] = [
                    ("unmasked_Tikh_p000", (R_tikh_full @ DV_in.T).T),
                    ("unmasked_NOSER_p050", (R_noser_full @ DV_in.T).T),
                    ("masked_e0_Tikh_p000", (R_tikh_mask @ DV_in[:, mask_e0].T).T),
                    ("masked_e0_NOSER_unfloored", (R_noser_unfl @ DV_in[:, mask_e0].T).T),
                    ("masked_e0_NOSER_frozen_scol", (R_noser_froz @ DV_in[:, mask_e0].T).T),
                    ("masked_e0_NOSER_floor25med", (R_noser_fl25 @ DV_in[:, mask_e0].T).T),
                ]
                if sev_mult > 0.0 and ltag == "Lcurve":
                    # Add Huber_IRLS_GN raw residual vs post-CM-rem smearing trap (p=0.0)
                    J_cm = cm_remove(J_cem.T).T
                    ds_hr = np.vstack([huber_irls_gn(J_cem, DV_in[i], lam_rel=lam_u, p=0.0) for i in range(n_sel)])
                    DV_cm = cm_remove(DV_in)
                    ds_hp = np.vstack([huber_irls_gn(J_cm, DV_cm[i], lam_rel=lam_u, p=0.0) for i in range(n_sel)])
                    strategies.append(("Huber_IRLS_raw_p000", ds_hr))
                    strategies.append(("Huber_IRLS_post_CM_trap", ds_hp))

                for st_name, DS_all in strategies:
                    mets = [greit_loc(DS_all[i], xy_tri_m, xy_sel_m[i], R_tank_m, sign=sgn) for i in range(n_sel)]
                    # Check fraction of frames whose peak lands inside near-e0 blind-spot triangles!
                    near_e0_set = set(near_e0_idx.tolist())
                    e0_hijack = float(np.mean([m["peak_node_idx"] in near_e0_set for m in mets]))
                    # Ratio of peak |ds| at blind spot vs median |ds| on clean unmasked NOSER
                    row = {
                        "modality": mod_name,
                        "lam_tag": ltag,
                        "lam_rel": lam_u,
                        "fault_severity": sev_tag,
                        "strategy": st_name,
                        "n_sel": n_sel,
                        "n_surv": n_surv if "masked" in st_name else M,
                        "med_pe_r": float(np.nanmedian([m["pe_r"] for m in mets])),
                        "med_pe_mm": float(np.nanmedian([m["pe_mm"] for m in mets])),
                        "med_mae_deg": float(np.nanmedian([m["mae_deg"] for m in mets])),
                        "sec8_acc": float(np.mean([m["sec8_ok"] for m in mets])),
                        "quad4_acc": float(np.mean([m["quad4_ok"] for m in mets])),
                        "e0_blindspot_hijack_frac": e0_hijack,
                        "blindspot_row_amp_vs_full": (
                            col_amp_unfl if st_name == "masked_e0_NOSER_unfloored" else
                            col_amp_froz if st_name == "masked_e0_NOSER_frozen_scol" else
                            col_amp_fl25 if st_name == "masked_e0_NOSER_floor25med" else np.nan
                        ),
                        "fault_scope": "SYNTHETIC_E0_FAULT_INJECTED_INTO_REAL_FRAME",
                    }
                    rows_csv.append(row)
                    if sev_tag in ("clean_0x", "fault_5x", "fault_20x") and (ltag == "Lcurve" or "NOSER" in st_name):
                        print(f"  [{sev_tag:9s} | {st_name:27s}] PE/R={row['med_pe_r']:.3f} ({row['med_pe_mm']:5.1f}mm) "
                              f"S8={row['sec8_acc']:.3f} Q4={row['quad4_acc']:.3f} hijack={e0_hijack:.2f}")

    # Save CSV & compact JSON summary
    csv_path = RES_DIR / "expC_complex_e0_faults.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        for r in rows_csv:
            w.writerow(r)

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_sel": n_sel,
        "n_surv": n_surv,
        "n_bad": n_bad,
        "blind_spot_worst_tri": worst_idx,
        "blind_spot_s_full": float(s_full[worst_idx]),
        "blind_spot_s_mask": float(s_mask[worst_idx]),
        "blind_spot_s_drop_factor": float(1.0 / s_ratio[worst_idx]),
        "blind_spot_near_e0_med_ratio": float(np.median(s_ratio[near_e0_idx])),
        "floor25_value": float(s_floor_val),
        "s_col_floor_pct_clamped": float(100.0 * np.mean(s_mask < s_floor_val)),
        "fault_scope": "SYNTHETIC_E0_FAULT_INJECTED_INTO_REAL_FRAME",
    }
    (RES_DIR / "expC_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {csv_path.name} and expC_summary.json in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
