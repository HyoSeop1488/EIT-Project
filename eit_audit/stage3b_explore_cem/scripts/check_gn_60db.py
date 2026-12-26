"""Quick diagnostic: check GN_Tikhonov_abs above lam_rel=0.5 and at 60 dB on 4-layer head."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

SCRIPT_DIR = Path(__file__).resolve().parent
RES_DIR = SCRIPT_DIR.parent / "results"
sys.path.insert(0, str(SCRIPT_DIR))

from cem_fem import (
    CEMForward,
    add_inclusion,
    build_cem_protocols,
    build_head_mesh,
    extract_voltages,
    head_conductivity,
)
from run_cem_experiments import (
    SEED,
    _build_gn_tikhonov_projector,
    _eval_loc,
    _gn_centroid_xy_norm,
    _sample_brain_anomalies,
    add_awgn,
)


def main() -> None:
    z0 = 0.01
    protos = build_cem_protocols(16)
    head_c = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=False)
    head_f = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=True)
    fwd_c = CEMForward(head_c)
    fwd_f = CEMForward(head_f)
    s_bg_c = head_conductivity(head_c, "4layer")
    s_bg_f = head_conductivity(head_f, "4layer")
    roi_mask_c = head_c.tri_region == 0
    roi_xy_c = np.stack([
        head_c.tri_centroid[roi_mask_c, 0] / head_c.a,
        head_c.tri_centroid[roi_mask_c, 1] / head_c.b,
    ], axis=1)

    rng_tr = np.random.default_rng(SEED)
    rng_te = np.random.default_rng(SEED + 1000)
    n_train, n_test = 600, 300
    tr_cx, tr_cy, tr_ri, tr_si = _sample_brain_anomalies(rng_tr, head_c, n_train)
    te_cx, te_cy, te_ri, te_si = _sample_brain_anomalies(rng_te, head_f, n_test)
    tr_xy = np.stack([tr_cx / head_c.a, tr_cy / head_c.b], axis=1)
    te_xy = np.stack([te_cx / head_f.a, te_cy / head_f.b], axis=1)

    loc_protos = ["skip5_d6", "hybrid_full"]
    _, U_ref_c, _ = fwd_c.solve_basis(s_bg_c, z0)
    _, U_ref_f, _ = fwd_f.solve_basis(s_bg_f, z0)
    V_ref_c = {pn: extract_voltages(U_ref_c, protos[pn]) for pn in loc_protos}
    V_ref_f = {pn: extract_voltages(U_ref_f, protos[pn]) for pn in loc_protos}

    dV_tr = {pn: np.empty((n_train, len(protos[pn]))) for pn in loc_protos}
    dV_te = {pn: np.empty((n_test, len(protos[pn]))) for pn in loc_protos}
    for k in range(n_train):
        sk = add_inclusion(s_bg_c, head_c, tr_cx[k], tr_cy[k], tr_ri[k], tr_si[k], region_mask=0)
        _, Uk, _ = fwd_c.solve_basis(sk, z0)
        for pn in loc_protos:
            dV_tr[pn][k] = extract_voltages(Uk, protos[pn]) - V_ref_c[pn]
    for k in range(n_test):
        sk = add_inclusion(s_bg_f, head_f, te_cx[k], te_cy[k], te_ri[k], te_si[k], region_mask=0)
        _, Uk, _ = fwd_f.solve_basis(sk, z0)
        for pn in loc_protos:
            dV_te[pn][k] = extract_voltages(Uk, protos[pn]) - V_ref_f[pn]

    n_fit = 450
    rows = []
    lam_grid = [0.05, 0.2, 0.5, 2.0, 10.0, 50.0, 200.0]
    for pn in loc_protos:
        vr_c = float(np.linalg.norm(V_ref_c[pn]))
        vr_f = float(np.linalg.norm(V_ref_f[pn]))
        X_tr = dV_tr[pn] / vr_c
        X_te = dV_te[pn] / vr_f
        R_grid = {lr: _build_gn_tikhonov_projector(fwd_c, s_bg_c, z0, protos[pn], roi_mask_c, lr) for lr in lam_grid}
        for snr_db in [50.0, 60.0]:
            rng_n = np.random.default_rng(SEED + int(snr_db) * 100 + hash(("4layer", pn)) % 97)
            Xn_tr = add_awgn(X_tr, np.ones(n_train), snr_db, rng_n)
            Xn_te = add_awgn(X_te, np.ones(n_test), snr_db, rng_n)

            # Ridge
            best_a, best_e = 1e-4, 1e9
            for a in [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]:
                m = Ridge(alpha=a).fit(Xn_tr[:n_fit], tr_xy[:n_fit])
                ev = float(np.mean(np.linalg.norm(m.predict(Xn_tr[n_fit:]) - tr_xy[n_fit:], axis=1)))
                if ev < best_e:
                    best_e, best_a = ev, a
            pred_r = Ridge(alpha=best_a).fit(Xn_tr, tr_xy).predict(Xn_te)
            rows.append({"protocol": pn, "snr_db": snr_db, "method": "Ridge_xy", "hp": f"alpha={best_a:.0e}", **_eval_loc(pred_r, te_xy)})

            # Extended-lambda GN
            best_cfg, best_ge = (1.0, 0.5), 1e9
            for lr, Rm in R_grid.items():
                for th in [0.4, 0.6, 0.75]:
                    pv = _gn_centroid_xy_norm(Rm, Xn_tr[n_fit:] * vr_c, roi_xy_c, thresh_frac=th, power=2.0)
                    ev = float(np.mean(np.linalg.norm(pv - tr_xy[n_fit:], axis=1)))
                    if ev < best_ge:
                        best_ge, best_cfg = ev, (lr, th)
            lr_b, th_b = best_cfg
            pred_g = _gn_centroid_xy_norm(R_grid[lr_b], Xn_te * vr_f, roi_xy_c, thresh_frac=th_b, power=2.0)
            rows.append({"protocol": pn, "snr_db": snr_db, "method": "GN_Tikh_ext_lam", "hp": f"lam={lr_b:.2g},th={th_b:.2f}", **_eval_loc(pred_g, te_xy)})

            # Tumor-only vs edema-only breakdown at 60 dB / 50 dB
            m_tum = te_si > 0.20
            mt = _eval_loc(pred_g[m_tum], te_xy[m_tum])
            rows.append({"protocol": pn, "snr_db": snr_db, "method": "GN_Tikh_tumor_only", "hp": f"lam={lr_b:.2g},th={th_b:.2f}", **mt})

    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "exp2c_gn_lam_and_60db_check.csv", index=False)
    print(df[["protocol", "snr_db", "method", "hp", "pe_r_mean", "pe_r_median", "ang_err_med_deg", "s8_acc", "r_bias_slope"]].to_string(index=False))


if __name__ == "__main__":
    main()
