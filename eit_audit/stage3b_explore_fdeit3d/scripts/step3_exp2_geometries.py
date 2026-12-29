#!/usr/bin/env python3
"""Step 3 — Exp 2: 1-Ring (G1) vs 2-Ring Staggered 8+8 (G2a, G2b) at FIXED 16 Electrodes.

Setting D1 + Yang 2017 z_l(omega), 4.0 mm 3D FVM-CEM (complex128).
Compares:
  G1:  1-ring at z = 56.0 mm (16 el, 22.5° spacing)
  G2a: 2-ring staggered 8+8, dz = 24 mm (z = 44.0 & 68.0 mm, alternating idx 0..15)
  G2b: 2-ring staggered 8+8, dz = 40 mm (z = 36.0 & 76.0 mm, alternating idx 0..15)
Also evaluates custom cross-ring protocol `cross_diag_d7` (157.5° + cross-ring!) via PyEITProtocol,
and computes exact adjoint 16-probe brain sensitivity SVD conditioning (zero extra solves!).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyeit.eit.protocol as protocol_mod

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parent
RES_DIR = OUT_DIR / "results"
CACHE_DIR = Path("/content/EIT-Project/eit_audit/stage1c_ext/downloads/3888381")

sys.path.insert(0, str(SCRIPT_DIR))
from fvm3d_complex import (  # noqa: E402
    PRIOR_STEP2_JSON,
    PROT_NAMES,
    Z_BELT_MM,
    admittivity,
    assemble_fvm_cem_complex,
    build_fvm_grid,
    build_protocols,
    build_smooth_electrodes,
    compute_fd_metrics,
    extract_all_protocols,
    load_dielectric_config,
    make_bg_gamma_active,
    make_sphere_mask_brain,
    solve_ssor_cocg_fast,
)
from src.protocols import extract_protocol_voltages_from_basis  # noqa: E402

OMEGA = 1.55
RTOL = 1e-10


def make_geometry_coords(name):
    """Return (thetas_rad, zs_mm, desc) for L=16 alternating-ring electrode layouts."""
    if name == "G1":
        th = np.arange(16) * (2.0 * np.pi / 16.0)
        zs = np.full(16, Z_BELT_MM)
        return th, zs, "1-ring z=56mm"
    elif name == "G2a":
        th = np.arange(16) * (2.0 * np.pi / 16.0)
        zs = np.array([44.0 if i % 2 == 0 else 68.0 for i in range(16)])
        return th, zs, "2-ring staggered 8+8 z=44/68mm (dz=24mm)"
    elif name == "G2b":
        th = np.arange(16) * (2.0 * np.pi / 16.0)
        zs = np.array([36.0 if i % 2 == 0 else 76.0 for i in range(16)])
        return th, zs, "2-ring staggered 8+8 z=36/76mm (dz=40mm)"
    raise ValueError(name)


def build_ring_protocols():
    protos = build_protocols(PROT_NAMES)
    # Cross-ring diagonal d=7 (157.5° lateral + opposite ring on staggered G2!)
    protos["cross_diag_d7"] = (protocol_mod.create(n_el=16, dist_exc=7, step_meas=1, parser_meas="std"),)
    return protos


def compute_adjoint_probe_conditioning(grid, X_f2, gam_f2, protos, probe_centers_xyz, r_probe_mm=10.0):
    """Exact linearized FVM adjoint sensitivity S[m, p] over compact 3D brain probe grid.

    For each interior face (i0, i1) belonging to probe p (harmonic mean g_ij):
      dU_{m, a} / dg_ij = - (u_i0 - u_i1)_m * (u_i0 - u_i1)_a
    Uses reciprocity (exact 1st order, zero extra 3D solves!).
    """
    n_probes = len(probe_centers_xyz)
    i0, i1 = grid.pair_i0, grid.pair_i1
    # Face midpoints & both voxels inside brain
    both_brain = (grid.act_labels[i0] >= 5) & (grid.act_labels[i1] >= 5)
    b_idx = np.where(both_brain)[0]
    bi0 = i0[b_idx]
    bi1 = i1[b_idx]
    mid_xyz = 0.5 * (grid.act_xyz[bi0] + grid.act_xyz[bi1])

    # Precompute voltage drop across every brain face for all 16 basis currents: (n_bf, 16)
    dU_face = X_f2[bi0, :] - X_f2[bi1, :]
    g0 = gam_f2[bi0]
    g1 = gam_f2[bi1]
    g_face = (2.0 * g0 * g1 / (g0 + g1)) * grid.h_m

    # Relative sensitivity matrix per protocol: cols = probe p (10% relative admittivity perturbation)
    S_dict = {pn: [] for pn in protos}
    valid_probes = []
    for p_name, cxyz in probe_centers_xyz:
        d2 = np.sum((mid_xyz - np.asarray(cxyz)[None, :]) ** 2, axis=1)
        f_mk = d2 <= r_probe_mm ** 2
        if int(f_mk.sum()) < 5:
            continue
        valid_probes.append(p_name)
        df = dU_face[f_mk, :]            # (k, 16)
        dg = 0.10 * g_face[f_mk]         # 10% uniform scaling of faces in probe
        # Exact 16x16 matrix delta U_mat = - df^T @ diag(dg) @ df
        dU_mat = -(df.T * dg[None, :]) @ df
        E = dU_mat.T
        for pn, plist in protos.items():
            if len(plist) == 1:
                dv = extract_protocol_voltages_from_basis(E, plist[0])
            else:
                dv = np.concatenate([extract_protocol_voltages_from_basis(E, p) for p in plist])
            S_dict[pn].append(dv)

    cond = {}
    for pn in protos:
        S = np.column_stack(S_dict[pn])  # (M, n_probes)
        # Normalize columns by probe norm? NO — keep physical magnitudes so axial blind spots show up!
        sv = np.linalg.svd(S, compute_uv=False)
        p_e = sv ** 2
        tot = float(p_e.sum())
        p_n = p_e / max(tot, 1e-30)
        p_nz = p_n[p_n > 1e-30]
        eff_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
        cond[pn] = {
            "n_probes": len(valid_probes),
            "s1": float(sv[0]),
            "s_10": float(sv[9]) if len(sv) >= 10 else float("nan"),
            "s1_over_s10": float(sv[0] / max(sv[9], 1e-30)) if len(sv) >= 10 else float("nan"),
            "s1_over_s_min": float(sv[0] / max(sv[-1], 1e-30)),
            "top4_energy_frac": float(p_e[:4].sum() / max(tot, 1e-30)),
            "top8_energy_frac": float(p_e[:8].sum() / max(tot, 1e-30)),
            "top12_energy_frac": float(p_e[:12].sum() / max(tot, 1e-30)),
            "frob_norm": float(np.sqrt(tot)),
            "eff_rank_entropy": eff_rank,
        }
    return cond, valid_probes


def main():
    t0 = time.perf_counter()
    diel = load_dielectric_config()
    s2 = json.loads(PRIOR_STEP2_JSON.read_text())
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)
    locs2 = s2["inclusion_placements"]
    f1, f2, eps0 = diel["f1_hz"], diel["f2_hz"], diel["eps0"]

    d4 = np.load(CACHE_DIR / "_cache_vox4mm.npz")
    grid = build_fvm_grid(d4["vol"], d4["xs"], d4["ys"], d4["zs"], int(d4["iz_belt"]), center_xy)
    protos = build_ring_protocols()
    pnames = list(protos.keys())

    gam1 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 0, f1, eps0)
    gam2 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 1, f2, eps0)

    # Compact 16-probe 3D brain grid spanning center/outer & lower/mid/upper
    c_ctr = locs2["20mm"]["center"]["center_mm"]
    c_frt = locs2["20mm"]["front"]["center_mm"]
    c_bck = locs2["20mm"]["back"]["center_mm"]
    c_lft = locs2["20mm"]["left_Y+"]["center_mm"]
    c_rgt = locs2["20mm"]["right_Y-"]["center_mm"]
    probe_grid = [
        ("ctr_z40", c_ctr + [40.0]), ("ctr_z56", c_ctr + [56.0]), ("ctr_z72", c_ctr + [72.0]), ("ctr_z84", c_ctr + [84.0]),
        ("frt_z44", c_frt + [44.0]), ("frt_z56", c_frt + [56.0]), ("frt_z72", c_frt + [72.0]),
        ("bck_z44", c_bck + [44.0]), ("bck_z56", c_bck + [56.0]), ("bck_z72", c_bck + [72.0]),
        ("lft_z44", c_lft + [44.0]), ("lft_z56", c_lft + [56.0]), ("lft_z72", c_lft + [72.0]),
        ("rgt_z44", c_rgt + [44.0]), ("rgt_z56", c_rgt + [56.0]), ("rgt_z72", c_rgt + [72.0]),
    ]

    # Target test cases
    cases = [
        (20, "center",       c_ctr + [56.0]),
        (20, "front",        c_frt + [56.0]),
        (20, "left_Y+",      c_lft + [56.0]),
        (20, "center_z+24",  c_ctr + [80.0]),
        (30, "center",       c_ctr + [56.0]),
        (30, "front",        c_frt + [56.0]),
    ]
    paths = ["glioblastoma_disp", "hemorrhage_clotted"]

    g1_cache = np.load(CACHE_DIR / "_cache_g1_baselines.npz")
    df1 = pd.read_csv(RES_DIR / "exp1_3d_fdeit_matrix.csv")
    df1_g1 = df1[(df1["setting"] == "D1") & (df1["z_mode"] == "yang_z")]
    rows = []
    cond_all = {}
    geom_info = {}
    g2_save = {}

    for gname in ("G1", "G2a", "G2b"):
        tg = time.perf_counter()
        th, zs, desc = make_geometry_coords(gname)
        patches, ginfo = build_smooth_electrodes(grid, th, zs, sigma_t_mm=5.0, sigma_z_mm=5.0, a_elec_m2=diel["a_elec_m2"])
        geom_info[gname] = {"desc": desc, "zs_mm": zs.tolist(), **ginfo}
        print(f"\n=== EXP 2: {gname} ({desc}) | max_face_frac={ginfo['max_total_face_frac']} ===", flush=True)

        if gname == "G1":
            U1_b = g1_cache["U_d1_1"]
            X1_b = g1_cache["X_d1_1"]
            U2_b = g1_cache["U_d1_2"]
            X2_b = g1_cache["X_d1_2"]
        else:
            A1_b = assemble_fvm_cem_complex(grid, gam1, patches, diel["z_yang_10k"])
            if len(g2_save) == 0:
                try:
                    solve_ssor_cocg_fast(A1_b, grid.n_act, 16, omega=OMEGA, maxiter=2)
                except Exception:
                    pass
            U1_b, X1_b, st1 = solve_ssor_cocg_fast(A1_b, grid.n_act, 16, omega=OMEGA, x0_mat=g1_cache["X_d1_1"], rtol=RTOL)
            A2_b = assemble_fvm_cem_complex(grid, gam2, patches, diel["z_yang_100k"])
            U2_b, X2_b, st2 = solve_ssor_cocg_fast(A2_b, grid.n_act, 16, omega=OMEGA, x0_mat=X1_b, rtol=RTOL)
            print(f"  Baselines: f1={st1['solve_time_s']:.2f}s(it={st1['max_iters']}), f2={st2['solve_time_s']:.2f}s(it={st2['max_iters']})", flush=True)
            g2_save[f"{gname}_U1"] = U1_b
            g2_save[f"{gname}_X1"] = X1_b
            g2_save[f"{gname}_U2"] = U2_b
            g2_save[f"{gname}_X2"] = X2_b

        v1_b = extract_all_protocols(U1_b, protos)
        v2_b = extract_all_protocols(U2_b, protos)

        # Adjoint 16-probe conditioning
        cond_g, valid_p = compute_adjoint_probe_conditioning(grid, X2_b, gam2, protos, probe_grid)
        cond_all[gname] = cond_g
        for pr in ("adj_d1", "skip5_d6", "opp_unique_d8", "hybrid_full", "cross_diag_d7"):
            c = cond_g[pr]
            print(f"  COND {pr:14s}: s1/s10={c['s1_over_s10']:.2f}, top8={c['top8_energy_frac']:.3f}, eff_rank={c['eff_rank_entropy']:.2f}, frob={c['frob_norm']:.3e}", flush=True)

        # Lesion forward solves (reuse Exp 1 rows for G1 on matching standard protocols!)
        for diam_mm, loc_name, cxyz in cases:
            mask = make_sphere_mask_brain(grid, cxyz, float(diam_mm))
            n_vox = int(mask.sum())
            vol_3d = n_vox * (grid.spacing_mm ** 3)
            vol_nom = (4.0 / 3.0) * np.pi * (0.5 * diam_mm) ** 3
            for pname in paths:
                reused = False
                if gname == "G1" and loc_name != "center_z+24":
                    sub1 = df1_g1[(df1_g1["diam_mm"] == diam_mm) & (df1_g1["location"] == loc_name) & (df1_g1["pathology"] == pname)]
                    if len(sub1) == len(PROT_NAMES):
                        for _, r1 in sub1.iterrows():
                            rows.append({
                                "geometry": gname, "desc": desc, "diam_mm": diam_mm, "location": loc_name,
                                "pathology": pname, "protocol": r1["protocol"],
                                "n_vox": int(r1["n_vox"]), "vol_3d_mm3": float(r1["vol_3d_mm3"]), "vol_nom_mm3": float(r1["vol_nom_mm3"]),
                                "td_10k_pct": float(r1["td_10k_pct"]), "td_100k_pct": float(r1["td_100k_pct"]),
                                "fdW_sub_pct": float(r1["fdW_sub_pct"]), "fdC_sub_pct": float(r1["fdC_sub_pct"]),
                                "amp_ratio": float(r1["amp_ratio"]), "phase_deg": float(r1["phase_deg"]),
                                "snr_0db_dB": float(r1["snr_0db_dB"]), "snr_10db_dB": float(r1["snr_10db_dB"]),
                            })
                        reused = True
                if reused:
                    continue
                (s1, e1), (s2v, e2v) = diel["pathologies"][pname]
                g1 = gam1.copy(); g1[mask] = admittivity(s1, e1, f1, eps0)
                g2 = gam2.copy(); g2[mask] = admittivity(s2v, e2v, f2, eps0)
                A1 = assemble_fvm_cem_complex(grid, g1, patches, diel["z_yang_10k"])
                U1, _, _ = solve_ssor_cocg_fast(A1, grid.n_act, 16, omega=OMEGA, x0_mat=X1_b, rtol=RTOL)
                A2 = assemble_fvm_cem_complex(grid, g2, patches, diel["z_yang_100k"])
                U2, _, _ = solve_ssor_cocg_fast(A2, grid.n_act, 16, omega=OMEGA, x0_mat=X2_b, rtol=RTOL)
                v1l = extract_all_protocols(U1, protos)
                v2l = extract_all_protocols(U2, protos)
                for pr in pnames:
                    m = compute_fd_metrics(v1_b[pr], v2_b[pr], v1l[pr], v2l[pr])
                    rows.append({
                        "geometry": gname,
                        "desc": desc,
                        "diam_mm": diam_mm,
                        "location": loc_name,
                        "pathology": pname,
                        "protocol": pr,
                        "n_vox": n_vox,
                        "vol_3d_mm3": round(vol_3d, 1),
                        "vol_nom_mm3": round(vol_nom, 1),
                        "td_10k_pct": m["td_10k_pct"],
                        "td_100k_pct": m["td_100k_pct"],
                        "fdW_sub_pct": m["fdW_sub_pct"],
                        "fdC_sub_pct": m["fdC_sub_pct"],
                        "amp_ratio": m["amp_ratio"],
                        "phase_deg": m["phase_deg"],
                        "snr_0db_dB": m["snr_0db_dB"],
                        "snr_10db_dB": m["snr_10db_dB"],
                    })
            sub = [r for r in rows if r["geometry"] == gname and r["diam_mm"] == diam_mm and r["location"] == loc_name and r["protocol"] == "skip5_d6"]
            print(f"  [{diam_mm}mm {loc_name:11s}] " + " | ".join(f"{r['pathology'][:7]}:{r['fdC_sub_pct']:.4f}%({r['snr_0db_dB']:.1f}dB)" for r in sub), flush=True)
        print(f"  {gname} done in {time.perf_counter()-tg:.1f}s", flush=True)

    np.savez(CACHE_DIR / "_cache_g2_baselines.npz", **g2_save)
    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "exp2_electrode_geometries.csv", index=False)

    # Compute summary asymmetry / off-plane retention ratios
    ratios = {}
    for gname in ("G1", "G2a", "G2b"):
        ratios[gname] = {}
        for pr in ("skip5_d6", "hybrid_full", "opp_unique_d8", "cross_diag_d7"):
            sub = df[(df["geometry"] == gname) & (df["diam_mm"] == 20) & (df["pathology"] == "glioblastoma_disp") & (df["protocol"] == pr)]
            if len(sub) < 4:
                continue
            dmap = dict(zip(sub["location"], sub["fdC_sub_pct"]))
            ctr = dmap["center"]
            ratios[gname][pr] = {
                "center_fdC_pct": ctr,
                "front_fdC_pct": dmap["front"],
                "left_fdC_pct": dmap["left_Y+"],
                "z24_fdC_pct": dmap["center_z+24"],
                "front_over_center": dmap["front"] / ctr,
                "z24_over_center": dmap["center_z+24"] / ctr,
            }

    (RES_DIR / "exp2_conditioning.json").write_text(json.dumps({
        "geom_info": geom_info,
        "conditioning": cond_all,
        "ratios_20mm_gbm_disp": ratios,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }, indent=2))
    print("\n=== EXP 2 SUMMARY (20mm GBM_disp, skip5_d6) ===", flush=True)
    for gname in ("G1", "G2a", "G2b"):
        r = ratios[gname]["skip5_d6"]
        c = cond_all[gname]["skip5_d6"]
        print(f"  {gname}: ctr={r['center_fdC_pct']:.4f}%, frt={r['front_fdC_pct']:.4f}% (frt/ctr={r['front_over_center']:.2f}x), "
              f"z+24={r['z24_fdC_pct']:.4f}% (z+24/ctr={r['z24_over_center']:.2f}x), s1/s10={c['s1_over_s10']:.2f}", flush=True)
    print(f"EXP 2 DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
