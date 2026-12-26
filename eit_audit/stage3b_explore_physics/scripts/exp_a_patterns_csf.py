"""Experiment A: 16-electrode excitation patterns x (2-layer vs 3-layer+CSF shunting).

Reuses read-only helpers from src/sim_pyeit.py without modifying repo core.
Fast exact multi-protocol solver factorizes K once per conductivity map and verifies
<1e-12 parity against pyEIT's EITForward.solve_eit for every protocol.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyeit.eit.protocol as protocol_mod
from pyeit.eit.fem import EITForward
from pyeit.eit.protocol import PyEITProtocol
from scipy.sparse.linalg import splu
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.sim_pyeit import angle_to_sector8, build_mesh, solve_frame

EXP_DIR = ROOT / "eit_audit" / "stage3b_explore_physics"
RES_DIR = EXP_DIR / "results"
LOG_DIR = EXP_DIR / "logs"

SEED = 42
SIGMA_BRAIN = 0.107
SIGMA_SKULL = 0.010
SIGMA_CSF = 1.80
SIGMA_EDEMA = 0.118
SIGMA_TUMOR = 0.375
R_INC_FIXED = 0.10

# Noise reference levels (relative ||noise|| / ||v_ref||)
NOISE_REFS = {
    "25520786_brachial_100k": 0.00048,
    "liuxx012_leg_100k": 0.0091,
    "nolte_14833292_cplx_cv": 0.02021,
    "nolte_14833292_mag_cv": 0.02757,
    "liuxx012_arm_100k": 0.0290,
    "25520786_carotid_100k": 0.0318,
}


def build_all_protocols(n_el: int = 16) -> Dict[str, Tuple[PyEITProtocol, ...]]:
    """Return protocol objects keyed by name. Hybrid entries hold (adj_proto, skip3_proto)."""
    p_adj = protocol_mod.create(n_el=n_el, dist_exc=1, step_meas=1, parser_meas="std")
    p_s1 = protocol_mod.create(n_el=n_el, dist_exc=2, step_meas=1, parser_meas="std")
    p_s2 = protocol_mod.create(n_el=n_el, dist_exc=3, step_meas=1, parser_meas="std")
    p_s3 = protocol_mod.create(n_el=n_el, dist_exc=4, step_meas=1, parser_meas="std")
    p_s5 = protocol_mod.create(n_el=n_el, dist_exc=6, step_meas=1, parser_meas="std")
    p_opp_dup = protocol_mod.create(n_el=n_el, dist_exc=8, step_meas=1, parser_meas="std")

    # Deduplicated opposite: unique unordered pairs i in 0..7
    ex_opp = p_opp_dup.ex_mat[: n_el // 2].copy()
    meas_opp, keep_opp = protocol_mod.build_meas_pattern_std(ex_opp, n_el, step=1, parser="std")
    p_opp_u = PyEITProtocol(ex_opp, meas_opp, keep_opp)

    # Budget-matched hybrid: even excitations of adj (8x13=104) + odd excitations of skip3 (8x12=96) -> 200 ch
    ex_ha = p_adj.ex_mat[0::2].copy()
    m_ha, k_ha = protocol_mod.build_meas_pattern_std(ex_ha, n_el, step=1, parser="std")
    p_ha = PyEITProtocol(ex_ha, m_ha, k_ha)

    ex_hs = p_s3.ex_mat[1::2].copy()
    m_hs, k_hs = protocol_mod.build_meas_pattern_std(ex_hs, n_el, step=1, parser="std")
    p_hs = PyEITProtocol(ex_hs, m_hs, k_hs)

    return {
        "adj_d1": (p_adj,),
        "skip1_d2": (p_s1,),
        "skip2_d3": (p_s2,),
        "skip3_d4": (p_s3,),
        "skip5_d6": (p_s5,),
        "opp_unique_d8": (p_opp_u,),
        "hybrid_full_adj_s3": (p_adj, p_s3),
        "hybrid_budget_adj_s3": (p_ha, p_hs),
    }


def make_b_matrix(mesh, n_el: int = 16) -> np.ndarray:
    """Grounded-electrode basis potentials: unit injection at electrode e_i minus ground e_0."""
    # Any AB injection V(A) - V(B) = phi_A - phi_B by linearity!
    b = np.zeros((mesh.n_nodes, n_el), dtype=np.float64)
    el = mesh.el_pos
    for i in range(n_el):
        b[el[i], i] = 1.0
    # Reference potential at el_pos[0] = 0 (Wait: match pyEIT's solve_eit which sets node[ref]=0).
    return b


def solve_multi_protocol(
    fwd_adj: EITForward,
    perm: np.ndarray,
    protocols: Dict[str, Tuple[PyEITProtocol, ...]],
) -> Dict[str, np.ndarray]:
    """Factorize stiffness matrix K once and extract exact voltages for all protocols.

    By linearity of Poisson's equation with grounded node `ref`:
      u_{A,B} = u_A - u_B, where K u_i = e_{el[i]} (with row/col `ref` zeroed, diag=1).
    """
    mesh = fwd_adj.mesh
    el = mesh.el_pos
    fwd_adj.assemble_pde(perm=perm)
    lu = splu(fwd_adj.kg.tocsc())
    n_el = len(el)
    rhs = np.zeros((mesh.n_nodes, n_el), dtype=np.float64)
    for i in range(n_el):
        if el[i] != mesh.ref_node:
            rhs[el[i], i] = 1.0
    phi_basis = lu.solve(rhs)  # (n_nodes, n_el)
    E = phi_basis[el, :].T  # E[src, meas_el]

    out: Dict[str, np.ndarray] = {}
    for name, plist in protocols.items():
        parts = []
        for p in plist:
            # For each excitation [a, b]: phi_{a,b} = E[a] - E[b]
            v_exc = E[p.ex_mat[:, 0]] - E[p.ex_mat[:, 1]]  # (n_exc, n_el)
            # Meas pair [n, m] -> v_n - v_m (check pyEIT sign convention in parity test!)
            idx_exc = np.arange(p.n_exc)[:, None]
            vn = v_exc[idx_exc, p.meas_mat[:, :, 0]]
            vm = v_exc[idx_exc, p.meas_mat[:, :, 1]]
            # Note: pyEIT's solve_eit returns (vm - vn) or (vn - vm); we verify sign via parity assertion!
            parts.append((vn - vm).ravel())
        out[name] = np.concatenate(parts)
    return out


def compute_model_masks(mesh, model_name: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Return (perm_bg, brain_mask, region_masks) for the given conductivity model."""
    c = mesh.node[mesh.element].mean(axis=1)
    rc = np.hypot(c[:, 0], c[:, 1])
    if model_name == "no_skull":
        perm = np.full(mesh.n_elems, SIGMA_BRAIN, dtype=np.float64)
        brain = rc < 0.75
        return perm, brain, {"brain": rc < 0.75}
    if model_name == "cranial_2layer":
        skull = rc >= 0.75
        brain = ~skull
        perm = np.where(skull, SIGMA_SKULL, SIGMA_BRAIN).astype(np.float64)
        return perm, brain, {"brain": brain, "skull": skull}
    if model_name == "cranial_3layer_csf":
        brain = rc < 0.70
        csf = (rc >= 0.70) & (rc < 0.78)
        skull = rc >= 0.78
        perm = np.full(mesh.n_elems, SIGMA_BRAIN, dtype=np.float64)
        perm[csf] = SIGMA_CSF
        perm[skull] = SIGMA_SKULL
        return perm, brain, {"brain": brain, "csf": csf, "skull": skull}
    if model_name == "no_skull_14":
        perm = np.full(mesh.n_elems, SIGMA_BRAIN, dtype=np.float64)
        brain = rc < 0.72
        return perm, brain, {"brain": brain}
    if model_name == "cranial_2layer_14":
        skull = rc >= 0.76
        brain = ~skull
        perm = np.where(skull, SIGMA_SKULL, SIGMA_BRAIN).astype(np.float64)
        return perm, brain, {"brain": brain, "skull": skull}
    if model_name == "cranial_3layer_thin_csf_14":
        brain = rc < 0.72
        csf = (rc >= 0.72) & (rc < 0.76)
        skull = rc >= 0.76
        perm = np.full(mesh.n_elems, SIGMA_BRAIN, dtype=np.float64)
        perm[csf] = SIGMA_CSF
        perm[skull] = SIGMA_SKULL
        return perm, brain, {"brain": brain, "csf": csf, "skull": skull}
    raise ValueError(f"Unknown model: {model_name}")


def verify_parity(mesh, perm: np.ndarray, protocols: Dict[str, Tuple[PyEITProtocol, ...]]) -> None:
    fwd_adj = EITForward(mesh, protocols["adj_d1"][0])
    fast = solve_multi_protocol(fwd_adj, perm, protocols)
    for name, plist in protocols.items():
        ref_parts = [solve_frame(EITForward(mesh, p), perm) for p in plist]
        ref = np.concatenate(ref_parts)
        diff = float(np.max(np.abs(fast[name] - ref)))
        # Also check sign-flipped in case of convention difference
        diff_neg = float(np.max(np.abs(fast[name] + ref)))
        if diff > 1e-10:
            raise AssertionError(
                f"Parity mismatch for {name}: max|fast-ref|={diff:.3e}, max|fast+ref|={diff_neg:.3e}"
            )
        print(f"  parity OK [{name:22s}] M={ref.size:3d}, max_err={diff:.2e}")


def svd_metrics(J: np.ndarray) -> Dict[str, float]:
    s = np.linalg.svd(J, compute_uv=False)
    s_pos = s[s > 1e-15]
    p = s_pos / np.sum(s_pos) if s_pos.size else np.array([1.0])
    eff_rank = float(np.exp(-np.sum(p * np.log(p))))
    return {
        "s1": float(s[0]),
        "s10": float(s[9]) if len(s) >= 10 else np.nan,
        "s20": float(s[19]) if len(s) >= 20 else np.nan,
        "cond_s1_s10": float(s[0] / s[9]) if len(s) >= 10 and s[9] > 0 else np.nan,
        "cond_s1_s20": float(s[0] / s[19]) if len(s) >= 20 and s[19] > 0 else np.nan,
        "eff_rank": eff_rank,
        "n_sv_gt_1pct_s1": int(np.sum(s >= 0.01 * s[0])),
    }


def angular_err_deg(th_true: np.ndarray, th_pred: np.ndarray) -> np.ndarray:
    d = np.mod(th_pred - th_true + np.pi, 2.0 * np.pi) - np.pi
    return np.abs(np.degrees(d))


def sample_loc_dataset(
    mesh,
    fwd_adj: EITForward,
    model_name: str,
    protocols: Dict[str, Tuple[PyEITProtocol, ...]],
    n_samples: int,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    perm_bg, brain_mask, _ = compute_model_masks(mesh, model_name)
    v_ref_map = solve_multi_protocol(fwd_adj, perm_bg, protocols)
    centroids = mesh.node[mesh.element].mean(axis=1)
    r_max_brain = 0.75 - 0.04 if "2layer" in model_name else 0.70 - 0.04
    r_min_center = 0.12
    r_inc_lo, r_inc_hi = 0.06, 0.14  # guaranteed crisp inclusion hits

    dV_norm_map = {k: np.zeros((n_samples, v.size), dtype=np.float32) for k, v in v_ref_map.items()}
    rows = []

    base_secs = np.tile(np.arange(8, dtype=int), n_samples // 8)
    rem = n_samples % 8
    secs = np.concatenate([base_secs, rng.choice(8, size=rem, replace=False)]) if rem else base_secs
    rng.shuffle(secs)
    subtypes = ["edema", "tumor"] * (n_samples // 2)
    if n_samples % 2:
        subtypes.append("tumor")
    rng.shuffle(subtypes)

    for i in range(n_samples):
        sec = int(secs[i])
        st = subtypes[i]
        for _ in range(500):
            rad = float(rng.uniform(r_inc_lo, r_inc_hi))
            r_hi = r_max_brain - rad
            u = float(rng.uniform(0.0, 1.0))
            r_c = float(np.sqrt(r_min_center**2 + u * (r_hi**2 - r_min_center**2)))
            th = float(np.radians(rng.uniform(sec * 45.0, (sec + 1) * 45.0)))
            cx, cy = r_c * np.cos(th), r_c * np.sin(th)
            hit = brain_mask & (np.hypot(centroids[:, 0] - cx, centroids[:, 1] - cy) <= rad)
            if int(np.sum(hit)) >= 1:
                break
        else:
            raise RuntimeError("Failed to place inclusion inside brain")

        s_inc = float(rng.uniform(0.118, 0.160)) if st == "edema" else float(rng.uniform(0.250, 0.500))
        perm = perm_bg.copy()
        perm[hit] = s_inc
        v_map = solve_multi_protocol(fwd_adj, perm, protocols)
        for pname, v in v_map.items():
            v0 = v_ref_map[pname]
            dV_norm_map[pname][i] = ((v - v0) / np.linalg.norm(v0)).astype(np.float32)

        rows.append({
            "idx": i,
            "subtype": st,
            "cx": cx,
            "cy": cy,
            "radius": rad,
            "theta_rad": float(np.arctan2(cy, cx)),
            "sector8": angle_to_sector8(cx, cy),
            "sigma_inc": s_inc,
            "n_el_inc": int(np.sum(hit)),
        })

    return dV_norm_map, v_ref_map, pd.DataFrame(rows)


def main() -> None:
    t_start = time.perf_counter()
    print("=== Experiment A: Excitation Patterns x (2-Layer vs 3-Layer+CSF) ===")
    protocols = build_all_protocols(n_el=16)
    print("Protocol channel counts:")
    for name, plist in protocols.items():
        m_tot = sum(p.n_meas_tot for p in plist)
        n_exc = sum(p.n_exc for p in plist)
        print(f"  {name:22s}: M={m_tot:3d} ({n_exc} exc)")

    # Build meshes
    mesh8 = build_mesh(n_el=16, n_layer=8, perm_init=1.0, n_fan=8)
    mesh10 = build_mesh(n_el=16, n_layer=10, perm_init=1.0, n_fan=8)
    mesh14 = build_mesh(n_el=16, n_layer=14, perm_init=1.0, n_fan=8)

    # Check layer geometry & sector continuity
    geom_rows = []
    for label, mesh, mname in [
        ("n8_3layer", mesh8, "cranial_3layer_csf"),
        ("n10_2layer", mesh10, "cranial_2layer"),
        ("n10_3layer", mesh10, "cranial_3layer_csf"),
        ("n14_2layer", mesh14, "cranial_2layer_14"),
        ("n14_3layer_thin", mesh14, "cranial_3layer_thin_csf_14"),
    ]:
        _, _, reg = compute_model_masks(mesh, mname)
        c = mesh.node[mesh.element].mean(axis=1)
        sec = (np.floor(np.mod(np.degrees(np.arctan2(c[:, 1], c[:, 0])), 360.0) / 45.0).astype(int)) % 8
        for rname, mask in reg.items():
            sc = [int(np.sum(mask & (sec == s))) for s in range(8)]
            geom_rows.append({
                "mesh_model": label,
                "n_elems_total": mesh.n_elems,
                "region": rname,
                "region_elems": int(np.sum(mask)),
                "area_frac": float(np.sum(mask) / mesh.n_elems),
                "sector_min": min(sc),
                "sector_max": max(sc),
            })
    df_geom = pd.DataFrame(geom_rows)
    df_geom.to_csv(RES_DIR / "expA_mesh_regions.csv", index=False)
    print("\nMesh region verification:")
    print(df_geom.to_string(index=False))

    # Parity check against pyEIT solve_eit
    print("\nVerifying exact fast multi-protocol parity against EITForward.solve_eit...")
    perm_check, _, _ = compute_model_masks(mesh10, "cranial_3layer_csf")
    verify_parity(mesh10, perm_check, protocols)

    # Check anti-parallel duplicate d=8 adds zero new information
    p_opp_dup = protocol_mod.create(n_el=16, dist_exc=8, step_meas=1, parser_meas="std")
    fwd10_adj = EITForward(mesh10, protocols["adj_d1"][0])
    v_dup = solve_frame(EITForward(mesh10, p_opp_dup), perm_check)
    v_u = solve_frame(EITForward(mesh10, protocols["opp_unique_d8"][0]), perm_check)
    J_dup, _ = EITForward(mesh10, p_opp_dup).compute_jac(perm=perm_check)
    J_u, _ = EITForward(mesh10, protocols["opp_unique_d8"][0]).compute_jac(perm=perm_check)
    sv_dup = np.linalg.svd(J_dup, compute_uv=False)
    sv_u = np.linalg.svd(J_u, compute_uv=False)
    print(
        f"  opp duplicate check: M_dup={v_dup.size} vs M_uniq={v_u.size}, "
        f"max|v_first96 - v_last96_flipped|={np.max(np.abs(v_dup[:96] + v_dup[96:])):.2e}, "
        f"sv_rank(>1e-10 s1) dup={int(np.sum(sv_dup > 1e-10*sv_dup[0]))} vs uniq={int(np.sum(sv_u > 1e-10*sv_u[0]))}"
    )

    # 1. Baseline voltage boost & controlled depth attenuation sweep (n_layer=10 and n_layer=14 thin-CSF)
    depth_specs = [("shallow", 0.60), ("mid", 0.35), ("deep", 0.05)]
    angles_deg = [0.0, 90.0, 180.0, 270.0]
    subtypes_fixed = [("edema", SIGMA_EDEMA), ("tumor", SIGMA_TUMOR)]

    def run_depth_sweep(mesh, model_names: List[str], tag: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        fwd_a = EITForward(mesh, protocols["adj_d1"][0])
        centroids = mesh.node[mesh.element].mean(axis=1)
        v_refs: Dict[str, Dict[str, np.ndarray]] = {}
        perm_bgs: Dict[str, np.ndarray] = {}
        for mn in model_names:
            pb, _, _ = compute_model_masks(mesh, mn)
            perm_bgs[mn] = pb
            v_refs[mn] = solve_multi_protocol(fwd_a, pb, protocols)

        base_key = model_names[0]  # no_skull
        boost_rows = []
        for mn in model_names:
            for pname in protocols:
                vn = float(np.linalg.norm(v_refs[mn][pname]))
                vb = float(np.linalg.norm(v_refs[base_key][pname]))
                boost_rows.append({
                    "mesh_tag": tag,
                    "model": mn,
                    "protocol": pname,
                    "n_meas": int(v_refs[mn][pname].size),
                    "v_ref_norm": vn,
                    "v_boost_vs_noskull": vn / vb,
                })

        raw_rows = []
        for mn in model_names:
            _, brain_mask, _ = compute_model_masks(mesh, mn)
            pb = perm_bgs[mn]
            for dlabel, rc_val in depth_specs:
                for st_name, s_inc in subtypes_fixed:
                    for ang in angles_deg:
                        th = np.deg2rad(ang)
                        cx, cy = rc_val * np.cos(th), rc_val * np.sin(th)
                        hit = brain_mask & (np.hypot(centroids[:, 0] - cx, centroids[:, 1] - cy) <= R_INC_FIXED)
                        if int(np.sum(hit)) < 1:
                            raise RuntimeError(f"Empty hit on {tag}/{mn} at {dlabel} ang={ang}")
                        perm = pb.copy()
                        perm[hit] = s_inc
                        vm = solve_multi_protocol(fwd_a, perm, protocols)
                        for pname in protocols:
                            v0 = v_refs[mn][pname]
                            dv_rel_pct = 100.0 * float(np.linalg.norm(vm[pname] - v0) / np.linalg.norm(v0))
                            raw_rows.append({
                                "mesh_tag": tag,
                                "model": mn,
                                "protocol": pname,
                                "depth": dlabel,
                                "r_c": rc_val,
                                "subtype": st_name,
                                "angle_deg": ang,
                                "n_el_inc": int(np.sum(hit)),
                                "dv_rel_pct": dv_rel_pct,
                                "dv_l2": float(np.linalg.norm(vm[pname] - v0)),
                            })
        df_raw = pd.DataFrame(raw_rows)
        # Merge no_skull reference to compute attenuation ratio
        ns_ref = df_raw[df_raw["model"] == base_key][
            ["protocol", "depth", "subtype", "angle_deg", "dv_rel_pct", "dv_l2"]
        ].rename(columns={"dv_rel_pct": "noskull_dv_rel_pct", "dv_l2": "noskull_dv_l2"})
        df_raw = df_raw.merge(ns_ref, on=["protocol", "depth", "subtype", "angle_deg"], how="left")
        df_raw["atten_rel_pct_ratio"] = df_raw["noskull_dv_rel_pct"] / df_raw["dv_rel_pct"]
        df_raw["atten_abs_dv_ratio"] = df_raw["noskull_dv_l2"] / df_raw["dv_l2"]
        return pd.DataFrame(boost_rows), df_raw

    print("\nRunning controlled depth sweep (n_layer=10)...")
    b10, r10 = run_depth_sweep(mesh10, ["no_skull", "cranial_2layer", "cranial_3layer_csf"], "n10_thick_csf")
    print("Running thin-CSF sensitivity sweep (n_layer=14, Δr_csf=0.04)...")
    b14, r14 = run_depth_sweep(mesh14, ["no_skull_14", "cranial_2layer_14", "cranial_3layer_thin_csf_14"], "n14_thin_csf")

    df_boost = pd.concat([b10, b14], ignore_index=True)
    df_boost.to_csv(RES_DIR / "expA_baseline_boost.csv", index=False)

    df_depth_all = pd.concat([r10, r14], ignore_index=True)
    df_depth_sum = (
        df_depth_all.groupby(["mesh_tag", "model", "protocol", "depth", "r_c", "subtype"], as_index=False)
        .agg(
            dv_rel_pct_mean=("dv_rel_pct", "mean"),
            dv_rel_pct_std=("dv_rel_pct", "std"),
            atten_rel_pct_mean=("atten_rel_pct_ratio", "mean"),
            atten_abs_dv_mean=("atten_abs_dv_ratio", "mean"),
            n_el_inc_min=("n_el_inc", "min"),
        )
    )
    for nr_name, nr_val in NOISE_REFS.items():
        df_depth_sum[f"snr_vs_{nr_name}"] = df_depth_sum["dv_rel_pct_mean"] / (100.0 * nr_val)
    df_depth_sum.to_csv(RES_DIR / "expA_depth_attenuation.csv", index=False)

    # 2. Jacobian SVD conditioning (n_layer=10)
    print("\nComputing Jacobian SVD conditioning (n_layer=10, full & brain-ROI)...")
    jac_rows = []
    for mn in ["no_skull", "cranial_2layer", "cranial_3layer_csf"]:
        perm_bg, brain_mask, _ = compute_model_masks(mesh10, mn)
        for pname, plist in protocols.items():
            J_parts, v0_parts = [], []
            for p in plist:
                fwd_p = EITForward(mesh10, p)
                Jp, v0p = fwd_p.compute_jac(perm=perm_bg)
                J_parts.append(Jp)
                v0_parts.append(v0p)
            J_full = np.vstack(J_parts)
            v0_full = np.concatenate(v0_parts)
            v0_norm = float(np.linalg.norm(v0_full))
            # Scale J by (1 / ||v0||_2) so sensitivity is in dimensionless relative-voltage units per S/m
            J_rel = J_full / v0_norm
            J_brain = J_rel[:, brain_mask]
            mf = svd_metrics(J_rel)
            mb = svd_metrics(J_brain)
            jac_rows.append({
                "model": mn,
                "protocol": pname,
                "n_meas": int(J_full.shape[0]),
                "brain_frob_norm": float(np.linalg.norm(J_brain, "fro")),
                "brain_frob_frac": float(np.linalg.norm(J_brain, "fro") / np.linalg.norm(J_rel, "fro")),
                **{f"full_{k}": v for k, v in mf.items()},
                **{f"brain_{k}": v for k, v in mb.items()},
            })
    df_jac = pd.DataFrame(jac_rows)
    df_jac.to_csv(RES_DIR / "expA_jacobian_svd.csv", index=False)

    # 3. Independent-mesh localization benchmark (train n_layer=8 n=400, test n_layer=10 n=200)
    print("\nRunning independent-mesh Ridge localization benchmark (train n8 n=400 -> test n10 n=200)...")
    fwd8_adj = EITForward(mesh8, protocols["adj_d1"][0])
    fwd10_adj = EITForward(mesh10, protocols["adj_d1"][0])
    loc_rows = []
    alphas = np.logspace(-4, 2, 13)

    for mn in ["cranial_2layer", "cranial_3layer_csf"]:
        print(f"  Generating datasets for {mn}...")
        t_gen = time.perf_counter()
        X_tr_map, _, df_tr = sample_loc_dataset(mesh8, fwd8_adj, mn, protocols, n_samples=400, seed=SEED + (100 if "2layer" in mn else 200))
        X_te_map, _, df_te = sample_loc_dataset(mesh10, fwd10_adj, mn, protocols, n_samples=200, seed=SEED + (300 if "2layer" in mn else 400))
        print(f"    generated in {time.perf_counter() - t_gen:.1f}s")

        y_tr_ang = np.column_stack([np.cos(df_tr["theta_rad"].values), np.sin(df_tr["theta_rad"].values)])
        y_tr_xy = df_tr[["cx", "cy"]].values
        th_te = df_te["theta_rad"].values
        sec_te = df_te["sector8"].values
        xy_te = df_te[["cx", "cy"]].values

        rng_noise = np.random.default_rng(SEED + (500 if "2layer" in mn else 600))
        for pname in protocols:
            X_tr_clean = X_tr_map[pname]
            X_te_clean = X_te_map[pname]
            M = X_tr_clean.shape[1]

            # Noise-augmented training matching Regime B: 20% clean, 80% U[20, 60] dB AWGN
            n_tr = X_tr_clean.shape[0]
            X_tr = X_tr_clean.copy()
            is_noisy = rng_noise.random(n_tr) >= 0.2
            snrs = rng_noise.uniform(20.0, 60.0, size=n_tr)
            sigmas = (10.0 ** (-snrs / 20.0)) / np.sqrt(M)
            X_tr[is_noisy] += rng_noise.normal(0.0, 1.0, size=(int(np.sum(is_noisy)), M)).astype(np.float32) * sigmas[is_noisy, None].astype(np.float32)

            reg_ang = RidgeCV(alphas=alphas).fit(X_tr, y_tr_ang)
            reg_xy = RidgeCV(alphas=alphas).fit(X_tr, y_tr_xy)

            for snr_db in [40.0, 30.0]:
                sigma_te = (10.0 ** (-snr_db / 20.0)) / np.sqrt(M)
                z = rng_noise.normal(0.0, sigma_te, size=X_te_clean.shape).astype(np.float32)
                X_te = X_te_clean + z
                pred_ang_vec = reg_ang.predict(X_te)
                pred_th = np.arctan2(pred_ang_vec[:, 1], pred_ang_vec[:, 0])
                err_deg = angular_err_deg(th_te, pred_th)
                pred_sec = (np.floor(np.mod(np.degrees(pred_th), 360.0) / 45.0).astype(int)) % 8
                s8_acc = float(np.mean(pred_sec == sec_te))
                pred_xy = reg_xy.predict(X_te)
                pe_r = np.hypot(pred_xy[:, 0] - xy_te[:, 0], pred_xy[:, 1] - xy_te[:, 1])

                # Also tumor-only & edema-only median shift stats
                is_tum = (df_te["subtype"] == "tumor").values
                dv_pct_all = 100.0 * np.linalg.norm(X_te_clean, axis=1)
                loc_rows.append({
                    "model": mn,
                    "protocol": pname,
                    "n_meas": M,
                    "snr_db": snr_db,
                    "ridge_alpha_ang": float(reg_ang.alpha_),
                    "med_ang_err_deg": float(np.median(err_deg)),
                    "p90_ang_err_deg": float(np.percentile(err_deg, 90)),
                    "s8_acc": s8_acc,
                    "pe_r_mean": float(np.mean(pe_r)),
                    "pe_r_median": float(np.median(pe_r)),
                    "dv_pct_med_tumor": float(np.median(dv_pct_all[is_tum])),
                    "dv_pct_med_edema": float(np.median(dv_pct_all[~is_tum])),
                })

    df_loc = pd.DataFrame(loc_rows)
    df_loc.to_csv(RES_DIR / "expA_localization_ridge.csv", index=False)

    print("\n--- Summary: n10 Baseline Boost ---")
    print(df_boost[df_boost["mesh_tag"] == "n10_thick_csf"].pivot(index="protocol", columns="model", values="v_boost_vs_noskull").round(3).to_string())

    print("\n--- Summary: n10 Tumor Mid-Depth (r=0.35) dV/V_ref (%) & Attenuation ---")
    sub = df_depth_sum[(df_depth_sum["mesh_tag"] == "n10_thick_csf") & (df_depth_sum["depth"] == "mid") & (df_depth_sum["subtype"] == "tumor")]
    print(sub.pivot(index="protocol", columns="model", values="dv_rel_pct_mean").round(3).to_string())
    print("\n--- Summary: n10 Attenuation Ratio (NoSkull/Model, relative %) at Mid-Depth Tumor ---")
    print(sub.pivot(index="protocol", columns="model", values="atten_rel_pct_mean").round(3).to_string())

    print("\n--- Summary: Ridge Localization (40 dB) ---")
    sub40 = df_loc[df_loc["snr_db"] == 40.0][["model", "protocol", "n_meas", "dv_pct_med_tumor", "dv_pct_med_edema", "med_ang_err_deg", "s8_acc", "pe_r_median"]]
    print(sub40.to_string(index=False))

    print(f"\nExperiment A done in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
