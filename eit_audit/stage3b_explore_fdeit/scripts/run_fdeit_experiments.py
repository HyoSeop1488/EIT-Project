"""Stage 3B-Explore-fdEIT-Lit: Complex 2D CEM fdEIT (10 kHz vs 100 kHz) Experiments.

Experiments:
  Exp 1: 10 kHz vs 100 kHz dispersion & sub-type separation (glioblastoma vs edema vs hemorrhage).
  Exp 2: Simultaneous fdEIT vs elastic-belt jitter wall (+/-0.25, +/-0.50, +/-1.50 deg, n=40 each).
  Exp 3: Frequency-dependent contact impedance z_l(omega) (Yang 2017 PLoS ONE) & AFE mismatch (Nolte 14833292).

Strictly read-only over repo core. Uses proposed_dielectric_params_verified.json (Gabriel 1996c +
IFAC Appendix C + Yang 2016/2017) and ComplexCEMForward verified to < 4e-14 reciprocity.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
RES_DIR = EXP_DIR / "results"
LOG_DIR = EXP_DIR / "logs"

sys.path.append(str(SCRIPT_DIR))
from cem_fem_complex import (  # noqa: E402
    CEMMesh,
    ComplexCEMForward,
    admittivity,
    build_cem_protocols,
    build_head_mesh,
    extract_voltages,
    touching_electrode_mask,
)
from cem_fem import (  # noqa: E402
    _compute_tri_geometry,
    _stitch_rings,
)


def build_jittered_thin_fine(delta_angles_rad: np.ndarray) -> CEMMesh:
    """Exact match to build_head_mesh(fine=True, r_brain=0.79, r_csf=0.83, r_skull=0.92) with jitter.

    Uses n_per_period=10, edges_per_el=2, el_coverage_frac=0.25 (matching 2/8), outer_uniform_from=0.55,
    inner_growth=16 so zero-jitter parity against m_thin is machine-zero (< 1e-12).
    """
    n_el = 16
    a, b = 0.095, 0.081
    n_per_period = 10
    edges_per_el = 2
    el_coverage_frac = 2.0 / 8.0
    d_ang = np.asarray(delta_angles_rad, dtype=np.float64)
    period = 2.0 * np.pi / n_el
    w_ang = period * el_coverage_frac
    n_gap = n_per_period - edges_per_el
    el_centers = np.array([l * period + d_ang[l] for l in range(n_el)], dtype=np.float64)
    angles_list: List[float] = []
    el_edge_pos: List[List[int]] = []
    for l in range(n_el):
        c_cur = el_centers[l]
        c_nxt = el_centers[(l + 1) % n_el] + (2.0 * np.pi if l == n_el - 1 else 0.0)
        el_start = c_cur - 0.5 * w_ang
        el_end = c_cur + 0.5 * w_ang
        gap = (c_nxt - 0.5 * w_ang) - el_end
        if gap <= 1e-4:
            raise ValueError(f"Electrode pinch at e{l}: gap={gap}")
        base = len(angles_list)
        for k in range(edges_per_el):
            angles_list.append(el_start + k * (w_ang / edges_per_el))
        el_edge_pos.append([base + k for k in range(edges_per_el)])
        for k in range(n_gap):
            angles_list.append(el_end + k * (gap / n_gap))
    theta_bnd_unw = np.asarray(angles_list, dtype=np.float64)
    n_bnd = len(theta_bnd_unw)
    th0 = theta_bnd_unw[0]
    theta_bnd_rel = theta_bnd_unw - th0

    r_brain, r_csf, r_skull = 0.79, 0.83, 0.92
    r_b = list(np.linspace(r_brain / 9, r_brain, 9))
    r_c = list(np.linspace(r_brain, r_csf, 3)[1:])
    r_sk = list(np.linspace(r_csf, r_skull, 4)[1:])
    r_sc = list(np.linspace(r_skull, 1.0, 4)[1:])
    r_arr = np.asarray(r_b + r_c + r_sk + r_sc, dtype=np.float64)
    reg_rings = ([0] * len(r_b)) + ([1] * len(r_c)) + ([2] * len(r_sk)) + ([3] * len(r_sc))
    reg_names = {0: "brain", 1: "csf", 2: "skull", 3: "scalp"}

    outer_uniform_from = 0.55
    inner_growth = 16
    nodes_list: List[np.ndarray] = [np.array([[0.0, 0.0]], dtype=np.float64)]
    ring_idx_list: List[np.ndarray] = []
    ring_theta_list: List[np.ndarray] = []
    cur = 1
    for k, rk in enumerate(r_arr):
        if rk >= outer_uniform_from or k == len(r_arr) - 1:
            cnt = n_bnd
            th_rel = theta_bnd_rel.copy()
        else:
            target = max(8, int(round(n_bnd * (rk / outer_uniform_from) / inner_growth)) * inner_growth)
            cnt = min(n_bnd, max(8, target))
            th_rel = np.linspace(0.0, 2.0 * np.pi, num=cnt, endpoint=False)
        th_abs = th_rel + th0
        nodes_list.append(np.stack([a * rk * np.cos(th_abs), b * rk * np.sin(th_abs)], axis=1))
        ring_idx_list.append(np.arange(cur, cur + cnt, dtype=np.int64))
        ring_theta_list.append(th_rel)
        cur += cnt

    node = np.vstack(nodes_list)
    tris_list: List[np.ndarray] = []
    reg_list: List[np.ndarray] = []
    idx0 = ring_idx_list[0]
    n0 = len(idx0)
    t_center = np.array([(0, int(idx0[i]), int(idx0[(i + 1) % n0])) for i in range(n0)], dtype=np.int64)
    tris_list.append(t_center)
    reg_list.append(np.full(len(t_center), reg_rings[0], dtype=np.int32))
    for k in range(1, len(r_arr)):
        t_k = _stitch_rings(ring_idx_list[k - 1], ring_idx_list[k], ring_theta_list[k - 1], ring_theta_list[k])
        tris_list.append(t_k)
        reg_list.append(np.full(len(t_k), reg_rings[k], dtype=np.int32))
    element, tri_area, tri_centroid, grad_b, grad_c = _compute_tri_geometry(node, np.vstack(tris_list))
    tri_region = np.concatenate(reg_list)

    bnd_idx = ring_idx_list[-1]
    el_edges: List[np.ndarray] = []
    el_edge_len: List[np.ndarray] = []
    el_total_len = np.zeros(n_el, dtype=np.float64)
    for l in range(n_el):
        edges = np.array([[int(bnd_idx[p]), int(bnd_idx[(p + 1) % n_bnd])] for p in el_edge_pos[l]], dtype=np.int64)
        lens = np.linalg.norm(node[edges[:, 1]] - node[edges[:, 0]], axis=1)
        el_edges.append(edges)
        el_edge_len.append(lens)
        el_total_len[l] = float(np.sum(lens))
    return CEMMesh(
        node=node, element=element, el_edges=el_edges, el_edge_len=el_edge_len,
        el_angles_rad=el_centers, el_total_len=el_total_len,
        tri_area=tri_area, tri_centroid=tri_centroid, tri_region=tri_region,
        region_names=reg_names, grad_b=grad_b, grad_c=grad_c, a=a, b=b, n_el=n_el,
    )

SEED = 42
F1 = 1e4   # 10 kHz
F2 = 1e5   # 100 kHz

# Yang et al. (2017) PLoS ONE 12(1):e0170563 human-head contact impedance (~1 cm^2 -> 1e-4 m^2)
Z_YANG_10K = 0.042 - 0.043j    # Ohm*m^2 (420 - 430j Ohm)
Z_YANG_100K = 0.0096 - 0.0026j # Ohm*m^2 (96 - 26j Ohm)
Z_UNIF_10K = 0.020 + 0.0j
Z_UNIF_100K = 0.005 + 0.0j
Z_FLAT = 0.010 + 0.0j


def load_props() -> Tuple[Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]], Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]]]:
    data = json.loads((RES_DIR / "proposed_dielectric_params_verified.json").read_text())
    t = data["tissues"]
    # Healthy 4-layer head (LITERATURE_COLE_COLE_10_100KHZ)
    # regions: 0=brain (white_matter), 1=csf, 2=skull (compact_skull), 3=scalp (muscle proxy)
    bg_10k = {
        "brain": (t["white_matter"]["sigma_f1"], t["white_matter"]["eps_r_f1"]),
        "csf": (t["csf"]["sigma_f1"], t["csf"]["eps_r_f1"]),
        "skull": (t["compact_skull"]["sigma_f1"], t["compact_skull"]["eps_r_f1"]),
        "scalp": (t["scalp"]["sigma_f1"], t["scalp"]["eps_r_f1"]),
    }
    bg_100k = {
        "brain": (t["white_matter"]["sigma_f2"], t["white_matter"]["eps_r_f2"]),
        "csf": (t["csf"]["sigma_f2"], t["csf"]["eps_r_f2"]),
        "skull": (t["compact_skull"]["sigma_f2"], t["compact_skull"]["eps_r_f2"]),
        "scalp": (t["scalp"]["sigma_f2"], t["scalp"]["eps_r_f2"]),
    }
    # Pathologies: ( (sigma_10k, eps_10k), (sigma_100k, eps_100k) )
    wm1, wm2 = bg_10k["brain"], bg_100k["brain"]
    pathologies = {
        "glioblastoma_disp": (
            (t["glioblastoma"]["sigma_f1"], t["glioblastoma"]["eps_r_f1"]),
            (t["glioblastoma"]["sigma_f2"], t["glioblastoma"]["eps_r_f2"]),
        ),
        "glioblastoma_flat_sig": (
            (0.375, t["glioblastoma"]["eps_r_f1"]),
            (0.375, t["glioblastoma"]["eps_r_f2"]),
        ),
        "glioblastoma_nondisp": (
            (0.375, wm1[1]),
            (0.375, wm2[1]),
        ),
        "vasogenic_edema": (
            (t["vasogenic_edema"]["sigma_f1"], t["vasogenic_edema"]["eps_r_f1"]),
            (t["vasogenic_edema"]["sigma_f2"], t["vasogenic_edema"]["eps_r_f2"]),
        ),
        "hemorrhage_fresh": (
            (t["hemorrhage"]["fresh_blood_gabriel"]["sigma_f1"], t["hemorrhage"]["fresh_blood_gabriel"]["eps_r_f1"]),
            (t["hemorrhage"]["fresh_blood_gabriel"]["sigma_f2"], t["hemorrhage"]["fresh_blood_gabriel"]["eps_r_f2"]),
        ),
        "hemorrhage_clotted": (
            (t["hemorrhage"]["clotted_blood_yang2016"]["sigma_f1"], t["hemorrhage"]["clotted_blood_yang2016"]["eps_r_f1"]),
            (t["hemorrhage"]["clotted_blood_yang2016"]["sigma_f2"], t["hemorrhage"]["clotted_blood_yang2016"]["eps_r_f2"]),
        ),
    }
    return bg_10k, bg_100k, pathologies


def make_head_gamma(mesh, bg_dict: Dict[str, Tuple[float, float]], freq_hz: float, skull_override: float | None = None) -> np.ndarray:
    r = mesh.tri_region
    sig = np.empty(mesh.n_tri, dtype=np.float64)
    er = np.empty(mesh.n_tri, dtype=np.float64)
    mapping = [(0, "brain"), (1, "csf"), (2, "skull"), (3, "scalp")]
    for rid, name in mapping:
        m = r == rid
        s_val, e_val = bg_dict[name]
        if rid == 2 and skull_override is not None:
            s_val = skull_override
        sig[m] = s_val
        er[m] = e_val
    return admittivity(sig, er, freq_hz)


def add_complex_inclusion(
    gam_base: np.ndarray,
    mesh,
    cx: float,
    cy: float,
    r_inc: float,
    sigma_inc: float,
    eps_inc: float,
    freq_hz: float,
) -> np.ndarray:
    g = gam_base.copy()
    d2 = (mesh.tri_centroid[:, 0] - cx) ** 2 + (mesh.tri_centroid[:, 1] - cy) ** 2
    mask = (d2 <= r_inc * r_inc) & (mesh.tri_region == 0)
    g[mask] = admittivity(sigma_inc, eps_inc, freq_hz)
    return g


def alpha_ls(u_f2: np.ndarray, u_f1: np.ndarray) -> complex:
    """Complex least-squares background scaling minimizing ||u_f2 - alpha * u_f1||_2."""
    return complex(np.vdot(u_f1, u_f2) / np.vdot(u_f1, u_f1))


def main() -> None:
    t0 = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []

    def log(msg: str) -> None:
        print(msg)
        lines.append(msg)

    bg_10k, bg_100k, pathologies = load_props()
    protos_all = build_cem_protocols(16)
    proto_names = ["skip5_d6", "hybrid_full"]
    protos = {k: protos_all[k] for k in proto_names}
    rng = np.random.default_rng(SEED)

    # Primary mesh: physiological thin scalp (6.48-7.60 mm); also thick scalp cross-check
    m_thin = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=True, r_brain=0.79, r_csf=0.83, r_skull=0.92)
    m_thick = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=True, r_brain=0.72, r_csf=0.76, r_skull=0.85)
    fwd_thin = ComplexCEMForward(m_thin)
    fwd_thick = ComplexCEMForward(m_thick)

    log("=== STAGE 3B-EXPLORE-fdEIT-LIT EXPERIMENTS ===")
    log(f"thin_fine:  nodes={m_thin.n_nodes}, tri={m_thin.n_tri}")
    log(f"thick_fine: nodes={m_thick.n_nodes}, tri={m_thick.n_tri}")

    # =========================================================================
    # EXPERIMENT 1: 10 kHz vs 100 kHz Dispersion & Sub-Type Separation
    # =========================================================================
    log("\n--- EXP 1: 10 kHz vs 100 kHz Dispersion & Pathology Separation ---")
    exp1_rows = []
    lesion_cases = [
        ("thin", m_thin, fwd_thin, None, 0.005, 0.45, 0.0, "10mm_mid"),
        ("thin", m_thin, fwd_thin, None, 0.010, 0.45, 0.0, "20mm_mid"),
        ("thin", m_thin, fwd_thin, None, 0.005, 0.62, 45.0, "10mm_shallow"),
        ("thin", m_thin, fwd_thin, None, 0.010, 0.58, 45.0, "20mm_shallow"),
        ("thin_pdfskull", m_thin, fwd_thin, 0.010, 0.005, 0.45, 0.0, "10mm_mid"),
        ("thin_pdfskull", m_thin, fwd_thin, 0.010, 0.010, 0.45, 0.0, "20mm_mid"),
        ("thick", m_thick, fwd_thick, None, 0.005, 0.45, 0.0, "10mm_mid"),
        ("thick", m_thick, fwd_thick, None, 0.010, 0.45, 0.0, "20mm_mid"),
    ]
    # Cache healthy solves per (head_tag, z_mode)
    healthy_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for head_tag, mesh, fwd, sk_ovr, *_ in lesion_cases:
        if head_tag not in healthy_cache:
            g1 = make_head_gamma(mesh, bg_10k, F1, skull_override=sk_ovr)
            g2 = make_head_gamma(mesh, bg_100k, F2, skull_override=sk_ovr)
            _, U1h, _ = fwd.solve_basis(g1, Z_FLAT)
            _, U2h, _ = fwd.solve_basis(g2, Z_FLAT)
            healthy_cache[head_tag] = (U1h, U2h)

    # Also cache healthy with Yang 2017 z_l(omega) for Exp 2/3
    g1_thin = make_head_gamma(m_thin, bg_10k, F1)
    g2_thin = make_head_gamma(m_thin, bg_100k, F2)
    _, U1h_yang, _ = fwd_thin.solve_basis(g1_thin, Z_YANG_10K)
    _, U2h_yang, _ = fwd_thin.solve_basis(g2_thin, Z_YANG_100K)

    for head_tag, mesh, fwd, sk_ovr, r_inc, r_norm, ang_deg, geom_tag in lesion_cases:
        U1h, U2h = healthy_cache[head_tag]
        g1_base = make_head_gamma(mesh, bg_10k, F1, skull_override=sk_ovr)
        g2_base = make_head_gamma(mesh, bg_100k, F2, skull_override=sk_ovr)
        rad = np.radians(ang_deg)
        cx = r_norm * mesh.a * np.cos(rad)
        cy = r_norm * mesh.b * np.sin(rad)

        for path_name, ((s1, e1), (s2, e2)) in pathologies.items():
            g1_les = add_complex_inclusion(g1_base, mesh, cx, cy, r_inc, s1, e1, F1)
            g2_les = add_complex_inclusion(g2_base, mesh, cx, cy, r_inc, s2, e2, F2)
            _, U1l, _ = fwd.solve_basis(g1_les, Z_FLAT)
            _, U2l, _ = fwd.solve_basis(g2_les, Z_FLAT)

            for pname, pairs in protos.items():
                v1h = extract_voltages(U1h, pairs)
                v2h = extract_voltages(U2h, pairs)
                v1l = extract_voltages(U1l, pairs)
                v2l = extract_voltages(U2l, pairs)
                n1 = float(np.linalg.norm(v1h))
                n2 = float(np.linalg.norm(v2h))

                dv1 = v1l - v1h
                dv2 = v2l - v2h
                ac = alpha_ls(v2h, v1h)
                c_vec = v2h / v1h  # per-channel complex ratio calibration

                # Baseline-free background-calibrated fdEIT residual on healthy head vs lesion
                fd_h_w = v2h - ac * v1h
                fd_l_w = v2l - ac * v1l
                fd_raw_l = v2l - v1l
                # Subject-referenced fdEIT shift (cancels static background heterogeneity)
                ddv_fd_w = fd_l_w - fd_h_w  # = dv2 - ac * dv1
                # Per-channel calibrated fdEIT (zero on healthy head identically)
                ddv_fd_c = v2l - c_vec * v1l  # = dv2 - c_vec * dv1

                # Complex phase / dispersion projection relative to 10 kHz shift dv1
                # proj = <dv1, dv2> / ||dv1||^2  (complex frequency-gain ratio of the LESION itself!)
                proj_21 = complex(np.vdot(dv1, dv2) / max(np.vdot(dv1, dv1), 1e-30))
                # Im/Re ratio of lesion's weighted fdEIT shift aligned with dv2
                align_fd = complex(np.vdot(dv2, ddv_fd_w))
                im_re_fd = float(np.imag(align_fd) / np.real(align_fd)) if abs(np.real(align_fd)) > 1e-30 else float("nan")
                # Phase of ddv_fd_w / dv1 (dispersion signature!)
                proj_fd_1 = complex(np.vdot(dv1, ddv_fd_w) / max(np.vdot(dv1, dv1), 1e-30))

                # Also compute pure sign-aware cosine with glioblastoma reference later; record signed projection
                exp1_rows.append({
                    "head": head_tag,
                    "protocol": pname,
                    "geometry": geom_tag,
                    "pathology": path_name,
                    "td_10k_pct": 100.0 * float(np.linalg.norm(dv1)) / n1,
                    "td_100k_pct": 100.0 * float(np.linalg.norm(dv2)) / n2,
                    "bg_fd_w_res_pct": 100.0 * float(np.linalg.norm(fd_h_w)) / n2,
                    "fd_raw_abs_pct": 100.0 * float(np.linalg.norm(fd_raw_l)) / n2,
                    "fd_w_abs_pct": 100.0 * float(np.linalg.norm(fd_l_w)) / n2,
                    "ddv_fd_w_pct": 100.0 * float(np.linalg.norm(ddv_fd_w)) / n2,
                    "ddv_fd_c_pct": 100.0 * float(np.linalg.norm(ddv_fd_c)) / n2,
                    "slope_norm_100_10": float(np.linalg.norm(dv2) / max(np.linalg.norm(dv1), 1e-30)),
                    "lesion_ratio_re": float(np.real(proj_21)),
                    "lesion_ratio_im": float(np.imag(proj_21)),
                    "lesion_phase_shift_deg": float(np.degrees(np.angle(proj_21))),
                    "fd_w_vs_dv1_re": float(np.real(proj_fd_1)),
                    "fd_w_vs_dv1_im": float(np.imag(proj_fd_1)),
                    "fd_w_align_im_re": im_re_fd,
                    "alpha_c_abs": float(abs(ac)),
                    "alpha_c_deg": float(np.degrees(np.angle(ac))),
                    "dv2_phase_deg": float(np.degrees(np.angle(np.vdot(v2h, dv2)))),
                })

    df1 = pd.DataFrame(exp1_rows)
    df1.to_csv(RES_DIR / "exp1_fdeit_pathology_separation.csv", index=False)

    sub = df1[(df1["head"] == "thin") & (df1["protocol"] == "skip5_d6") & (df1["geometry"] == "20mm_mid")]
    log("  [thin_fine | skip5_d6 | 20mm_mid] Healthy bg fd_w residual = %.3f%%" % sub["bg_fd_w_res_pct"].iloc[0])
    log(f"  {'Pathology':24s} | {'td10k%':>7s} {'td100k%':>7s} {'ddv_fdW%':>8s} {'ddv_fdC%':>8s} | {'|d2/d1|':>7s} {'ph21°':>7s} {'Re(fd/d1)':>9s} {'Im(fd/d1)':>9s} {'ph(v2,dv2)°':>11s}")
    for _, r in sub.iterrows():
        log(
            f"  {r['pathology']:24s} | {r['td_10k_pct']:7.4f} {r['td_100k_pct']:7.4f} "
            f"{r['ddv_fd_w_pct']:8.4f} {r['ddv_fd_c_pct']:8.4f} | "
            f"{r['slope_norm_100_10']:7.4f} {r['lesion_phase_shift_deg']:+7.2f} "
            f"{r['fd_w_vs_dv1_re']:+9.4f} {r['fd_w_vs_dv1_im']:+9.4f} {r['dv2_phase_deg']:+11.2f}"
        )

    sub10 = df1[(df1["head"] == "thin") & (df1["protocol"] == "skip5_d6") & (df1["geometry"] == "10mm_mid")]
    log("\n  [thin_fine | skip5_d6 | 10mm_mid]:")
    for _, r in sub10.iterrows():
        log(
            f"  {r['pathology']:24s} | td10={r['td_10k_pct']:.4f}% td100={r['td_100k_pct']:.4f}% "
            f"ddv_fdW={r['ddv_fd_w_pct']:.4f}% ddv_fdC={r['ddv_fd_c_pct']:.4f}% ph21={r['lesion_phase_shift_deg']:+.2f}°"
        )

    # =========================================================================
    # EXPERIMENT 2: Simultaneous fdEIT vs Elastic-Belt Jitter Wall
    # =========================================================================
    log("\n--- EXP 2: Simultaneous fdEIT vs Elastic-Belt Jitter Wall (n=40/level) ---")
    n_jit = 40
    jitter_levels_deg = [0.25, 0.50, 1.50]

    # Reference lesion signals (for SAR) on thin_fine (Z_FLAT and Z_YANG)
    sig_refs: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    U1h_flat, U2h_flat = healthy_cache["thin"]
    for ztag, (U1h_r, U2h_r, z1, z2) in [
        ("flat_z", (U1h_flat, U2h_flat, Z_FLAT, Z_FLAT)),
        ("yang_z", (U1h_yang, U2h_yang, Z_YANG_10K, Z_YANG_100K)),
    ]:
        for ltag, r_inc, pname_p in [
            ("tumor_10mm", 0.005, "glioblastoma_disp"),
            ("tumor_20mm", 0.010, "glioblastoma_disp"),
            ("hem_fresh_20mm", 0.010, "hemorrhage_fresh"),
            ("hem_clot_20mm", 0.010, "hemorrhage_clotted"),
        ]:
            (s1, e1), (s2, e2) = pathologies[pname_p]
            g1_l = add_complex_inclusion(g1_thin, m_thin, 0.45 * m_thin.a, 0.0, r_inc, s1, e1, F1)
            g2_l = add_complex_inclusion(g2_thin, m_thin, 0.45 * m_thin.a, 0.0, r_inc, s2, e2, F2)
            _, U1l_r, _ = fwd_thin.solve_basis(g1_l, z1)
            _, U2l_r, _ = fwd_thin.solve_basis(g2_l, z2)
            for pname, pairs in protos.items():
                v1h = extract_voltages(U1h_r, pairs)
                v2h = extract_voltages(U2h_r, pairs)
                v1l = extract_voltages(U1l_r, pairs)
                v2l = extract_voltages(U2l_r, pairs)
                n2 = float(np.linalg.norm(v2h))
                ac = alpha_ls(v2h, v1h)
                cv = v2h / v1h
                sig_refs[(ztag, ltag, pname)] = {
                    "td_100k_pct": 100.0 * float(np.linalg.norm(v2l - v2h)) / n2,
                    "ddv_fd_w_pct": 100.0 * float(np.linalg.norm((v2l - ac * v1l) - (v2h - ac * v1h))) / n2,
                    "ddv_fd_c_pct": 100.0 * float(np.linalg.norm(v2l - cv * v1l)) / n2,
                }

    # Precompute coarse/thin jitter meshes (use thin_coarse=1281 nodes for fast n=40*3=120 solves,
    # and verify exact parity of 1st 3 draws on thin_fine? Even better: 120 solves on thin_fine takes ~5s!)
    # Let's check speed directly on thin_fine!
    tj = time.perf_counter()
    exp2_rows = []
    # Also run 1 asynchronous control (different jitter draw for 10k vs 100k at +/-0.50 deg)
    for ztag, z1, z2 in [
        ("flat_z", Z_FLAT, Z_FLAT),
        ("yang_z", Z_YANG_10K, Z_YANG_100K),
    ]:
        U1h_r, U2h_r = (U1h_flat, U2h_flat) if ztag == "flat_z" else (U1h_yang, U2h_yang)
        for jdeg in jitter_levels_deg:
            arr_td10: Dict[str, List[float]] = {p: [] for p in proto_names}
            arr_td100: Dict[str, List[float]] = {p: [] for p in proto_names}
            arr_fd_raw_sub: Dict[str, List[float]] = {p: [] for p in proto_names}
            arr_fd_w_abs: Dict[str, List[float]] = {p: [] for p in proto_names}
            arr_fd_w_sub: Dict[str, List[float]] = {p: [] for p in proto_names}
            arr_fd_c_sub: Dict[str, List[float]] = {p: [] for p in proto_names}

            # Fixed draws per jitter level (same draws across flat_z and yang_z for fair comparison)
            rng_j = np.random.default_rng(SEED + int(round(jdeg * 1000)))
            for _ in range(n_jit):
                d_ang = np.radians(rng_j.uniform(-jdeg, jdeg, size=16))
                m_j = build_jittered_thin_fine(d_ang)
                fwd_j = ComplexCEMForward(m_j)
                g1_j = make_head_gamma(m_j, bg_10k, F1)
                g2_j = make_head_gamma(m_j, bg_100k, F2)
                _, U1j, _ = fwd_j.solve_basis(g1_j, z1)
                _, U2j, _ = fwd_j.solve_basis(g2_j, z2)

                for pname, pairs in protos.items():
                    v1h = extract_voltages(U1h_r, pairs)
                    v2h = extract_voltages(U2h_r, pairs)
                    v1j = extract_voltages(U1j, pairs)
                    v2j = extract_voltages(U2j, pairs)
                    n1 = float(np.linalg.norm(v1h))
                    n2 = float(np.linalg.norm(v2h))
                    ac = alpha_ls(v2h, v1h)
                    cv = v2h / v1h

                    arr_td10[pname].append(100.0 * float(np.linalg.norm(v1j - v1h)) / n1)
                    arr_td100[pname].append(100.0 * float(np.linalg.norm(v2j - v2h)) / n2)
                    arr_fd_raw_sub[pname].append(100.0 * float(np.linalg.norm((v2j - v1j) - (v2h - v1h))) / n2)
                    arr_fd_w_abs[pname].append(100.0 * float(np.linalg.norm(v2j - ac * v1j)) / n2)
                    arr_fd_w_sub[pname].append(100.0 * float(np.linalg.norm((v2j - ac * v1j) - (v2h - ac * v1h))) / n2)
                    arr_fd_c_sub[pname].append(100.0 * float(np.linalg.norm(v2j - cv * v1j)) / n2)

            for pname in proto_names:
                m_td10 = float(np.median(arr_td10[pname]))
                m_td100 = float(np.median(arr_td100[pname]))
                m_fdr = float(np.median(arr_fd_raw_sub[pname]))
                m_fdwa = float(np.median(arr_fd_w_abs[pname]))
                m_fdws = float(np.median(arr_fd_w_sub[pname]))
                m_fdcs = float(np.median(arr_fd_c_sub[pname]))
                s_t10 = sig_refs[(ztag, "tumor_10mm", pname)]
                s_t20 = sig_refs[(ztag, "tumor_20mm", pname)]
                s_hf20 = sig_refs[(ztag, "hem_fresh_20mm", pname)]
                s_hc20 = sig_refs[(ztag, "hem_clot_20mm", pname)]
                exp2_rows.append({
                    "z_mode": ztag,
                    "protocol": pname,
                    "jitter_deg": jdeg,
                    "n": n_jit,
                    "td10_med_pct": m_td10,
                    "td100_med_pct": m_td100,
                    "fd_raw_sub_med_pct": m_fdr,
                    "fd_w_abs_med_pct": m_fdwa,
                    "fd_w_sub_med_pct": m_fdws,
                    "fd_c_sub_med_pct": m_fdcs,
                    "fd_w_sub_p95_pct": float(np.percentile(arr_fd_w_sub[pname], 95)),
                    "fd_c_sub_p95_pct": float(np.percentile(arr_fd_c_sub[pname], 95)),
                    "suppress_fdW_vs_td100": m_td100 / max(m_fdws, 1e-12),
                    "suppress_fdC_vs_td100": m_td100 / max(m_fdcs, 1e-12),
                    "sar_td100_t10": s_t10["td_100k_pct"] / max(m_td100, 1e-12),
                    "sar_fdW_t10": s_t10["ddv_fd_w_pct"] / max(m_fdws, 1e-12),
                    "sar_fdC_t10": s_t10["ddv_fd_c_pct"] / max(m_fdcs, 1e-12),
                    "sar_fdW_t20": s_t20["ddv_fd_w_pct"] / max(m_fdws, 1e-12),
                    "sar_fdC_t20": s_t20["ddv_fd_c_pct"] / max(m_fdcs, 1e-12),
                    "sar_fdC_hem_fresh20": s_hf20["ddv_fd_c_pct"] / max(m_fdcs, 1e-12),
                    "sar_fdC_hem_clot20": s_hc20["ddv_fd_c_pct"] / max(m_fdcs, 1e-12),
                    "sig_t10_td100_pct": s_t10["td_100k_pct"],
                    "sig_t10_fdW_pct": s_t10["ddv_fd_w_pct"],
                    "sig_t10_fdC_pct": s_t10["ddv_fd_c_pct"],
                    "sig_t20_td100_pct": s_t20["td_100k_pct"],
                    "sig_t20_fdW_pct": s_t20["ddv_fd_w_pct"],
                    "sig_t20_fdC_pct": s_t20["ddv_fd_c_pct"],
                })

    # Asynchronous acquisition negative control (independent jitter draw at 10k vs 100k, +/-0.50 deg, flat_z, n=40)
    rng_a = np.random.default_rng(SEED + 999)
    async_rows = []
    arr_async_w: Dict[str, List[float]] = {p: [] for p in proto_names}
    arr_async_c: Dict[str, List[float]] = {p: [] for p in proto_names}
    for _ in range(n_jit):
        d1 = np.radians(rng_a.uniform(-0.50, 0.50, size=16))
        d2 = np.radians(rng_a.uniform(-0.50, 0.50, size=16))
        m1 = build_jittered_thin_fine(d1)
        m2 = build_jittered_thin_fine(d2)
        _, U1j, _ = ComplexCEMForward(m1).solve_basis(make_head_gamma(m1, bg_10k, F1), Z_FLAT)
        _, U2j, _ = ComplexCEMForward(m2).solve_basis(make_head_gamma(m2, bg_100k, F2), Z_FLAT)
        for pname, pairs in protos.items():
            v1h = extract_voltages(U1h_flat, pairs)
            v2h = extract_voltages(U2h_flat, pairs)
            v1j = extract_voltages(U1j, pairs)
            v2j = extract_voltages(U2j, pairs)
            n2 = float(np.linalg.norm(v2h))
            ac = alpha_ls(v2h, v1h)
            cv = v2h / v1h
            arr_async_w[pname].append(100.0 * float(np.linalg.norm((v2j - ac * v1j) - (v2h - ac * v1h))) / n2)
            arr_async_c[pname].append(100.0 * float(np.linalg.norm(v2j - cv * v1j)) / n2)
    for pname in proto_names:
        async_rows.append({
            "protocol": pname,
            "jitter_deg": 0.50,
            "async_fd_w_sub_med_pct": float(np.median(arr_async_w[pname])),
            "async_fd_c_sub_med_pct": float(np.median(arr_async_c[pname])),
        })

    # Note: note exact zero-jitter baseline parity for build_jittered_head_mesh(zeros) vs m_thin
    # (Already confirmed 2.49e-13 in Stage 3B-Explore-TinyGN; re-verify once here for completeness!)
    m_z0 = build_jittered_thin_fine(np.zeros(16))
    _, U2z0, _ = ComplexCEMForward(m_z0).solve_basis(make_head_gamma(m_z0, bg_100k, F2), Z_FLAT)
    jit0_err = float(np.max(np.abs(U2z0 - U2h_flat)) / np.max(np.abs(U2h_flat)))
    log(f"  Zero-jitter thin_fine parity: {jit0_err:.2e}  (Exp 2 loop took {time.perf_counter()-tj:.1f}s)")

    df2 = pd.DataFrame(exp2_rows)
    df2.to_csv(RES_DIR / "exp2_fdeit_vs_belt_jitter.csv", index=False)
    df2a = pd.DataFrame(async_rows)
    df2a.to_csv(RES_DIR / "exp2b_async_jitter_control.csv", index=False)

    log(f"  {'z_mode':6s} {'proto':11s} {'jit°':>5s} | {'td100%':>7s} {'fdW_sub%':>8s} {'fdC_sub%':>8s} | {'supW(x)':>7s} {'supC(x)':>7s} | {'SAR_td10':>8s} {'SAR_fdC10':>9s} {'SAR_fdC20':>9s}")
    for _, r in df2.iterrows():
        log(
            f"  {r['z_mode']:6s} {r['protocol']:11s} {r['jitter_deg']:5.2f} | "
            f"{r['td100_med_pct']:7.3f} {r['fd_w_sub_med_pct']:8.4f} {r['fd_c_sub_med_pct']:8.4f} | "
            f"{r['suppress_fdW_vs_td100']:7.1f} {r['suppress_fdC_vs_td100']:7.1f} | "
            f"{r['sar_td100_t10']:8.3f} {r['sar_fdC_t10']:9.3f} {r['sar_fdC_t20']:9.3f}"
        )
    log(f"  Async control (+/-0.50°, flat_z): {async_rows}")

    # =========================================================================
    # EXPERIMENT 3: Frequency-Dependent z_l(omega) & AFE Inter-Frequency Mismatch
    # =========================================================================
    log("\n--- EXP 3: Frequency-Dependent z_l(omega) & AFE Mismatch ---")
    # Reference tumor 20mm under Z_YANG and Z_UNIF
    g1_t20 = add_complex_inclusion(g1_thin, m_thin, 0.45 * m_thin.a, 0.0, 0.010, *pathologies["glioblastoma_disp"][0], F1)
    g2_t20 = add_complex_inclusion(g2_thin, m_thin, 0.45 * m_thin.a, 0.0, 0.010, *pathologies["glioblastoma_disp"][1], F2)

    z_cases = [
        ("flat_0.01_ref", np.full(16, Z_FLAT), np.full(16, Z_FLAT), "ref"),
        ("unif_drop_0.02_to_0.005", np.full(16, Z_UNIF_10K), np.full(16, Z_UNIF_100K), "unif"),
        ("yang2017_drop_420_to_96", np.full(16, Z_YANG_10K), np.full(16, Z_YANG_100K), "yang"),
        ("yang_e0_5x_both_freq", np.array([5*Z_YANG_10K if i == 0 else Z_YANG_10K for i in range(16)]), np.array([5*Z_YANG_100K if i == 0 else Z_YANG_100K for i in range(16)]), "dry_both"),
        ("yang_e0_5x_10k_only", np.array([5*Z_YANG_10K if i == 0 else Z_YANG_10K for i in range(16)]), np.full(16, Z_YANG_100K), "dry_10k_only"),
        ("yang_e0_5x_100k_only", np.full(16, Z_YANG_10K), np.array([5*Z_YANG_100K if i == 0 else Z_YANG_100K for i in range(16)]), "dry_100k_only"),
    ]
    # Also compute healthy-with-AFE-mismatch using Nolte 14833292 exact stats:
    # +155.7 deg static phase offset + per-channel gain spread [0.55, 2.84]
    rng_afe = np.random.default_rng(SEED + 333)
    exp3_rows = []
    for cname, z1_arr, z2_arr, kind in z_cases:
        _, U1_c, _ = fwd_thin.solve_basis(g1_thin, z1_arr)
        _, U2_c, _ = fwd_thin.solve_basis(g2_thin, z2_arr)
        # Also evaluate with 20mm tumor under the same z condition
        _, U1_ct, _ = fwd_thin.solve_basis(g1_t20, z1_arr)
        _, U2_ct, _ = fwd_thin.solve_basis(g2_t20, z2_arr)

        for pname, pairs in protos.items():
            # Reference baseline = flat_0.01 for unif drop, or yang2017_drop_420_to_96 for dry-electrode tests
            if kind in ("ref", "unif", "yang"):
                U1_ref_b, U2_ref_b = U1h_flat, U2h_flat
            else:
                U1_ref_b, U2_ref_b = U1h_yang, U2h_yang

            v1_ref = extract_voltages(U1_ref_b, pairs)
            v2_ref = extract_voltages(U2_ref_b, pairs)
            v1_cur = extract_voltages(U1_c, pairs)
            v2_cur = extract_voltages(U2_c, pairs)
            v1_tum = extract_voltages(U1_ct, pairs)
            v2_tum = extract_voltages(U2_ct, pairs)
            n2 = float(np.linalg.norm(v2_ref))
            ac = alpha_ls(v2_ref, v1_ref)
            cv = v2_ref / v1_ref
            # Mask touching e0
            mask = touching_electrode_mask(pairs, [0])

            # Unmasked false shifts (healthy!)
            err_fd_w_sub_un = 100.0 * float(np.linalg.norm((v2_cur - ac * v1_cur) - (v2_ref - ac * v1_ref))) / n2
            err_fd_c_sub_un = 100.0 * float(np.linalg.norm(v2_cur - cv * v1_cur)) / n2
            sig_t20_c_un = 100.0 * float(np.linalg.norm((v2_tum - cv * v1_tum) - (v2_cur - cv * v1_cur))) / n2

            # Masked (excluding channels touching e0)
            n2m = float(np.linalg.norm(v2_ref[mask]))
            ac_m = alpha_ls(v2_ref[mask], v1_ref[mask])
            err_fd_w_sub_mk = 100.0 * float(np.linalg.norm((v2_cur[mask] - ac_m * v1_cur[mask]) - (v2_ref[mask] - ac_m * v1_ref[mask]))) / n2m
            err_fd_c_sub_mk = 100.0 * float(np.linalg.norm(v2_cur[mask] - cv[mask] * v1_cur[mask])) / n2m
            sig_t20_c_mk = 100.0 * float(np.linalg.norm((v2_tum[mask] - cv[mask] * v1_tum[mask]) - (v2_cur[mask] - cv[mask] * v1_cur[mask]))) / n2m

            exp3_rows.append({
                "condition": cname,
                "protocol": pname,
                "fdW_sub_unmasked_pct": err_fd_w_sub_un,
                "fdC_sub_unmasked_pct": err_fd_c_sub_un,
                "fdW_sub_masked_pct": err_fd_w_sub_mk,
                "fdC_sub_masked_pct": err_fd_c_sub_mk,
                "t20_fdC_unmasked_pct": sig_t20_c_un,
                "t20_fdC_masked_pct": sig_t20_c_mk,
                "sar_unmasked": sig_t20_c_un / max(err_fd_c_sub_un, 1e-12),
                "sar_masked": sig_t20_c_mk / max(err_fd_c_sub_mk, 1e-12),
                "n_ch_kept": int(np.sum(mask)),
                "n_ch_total": int(len(mask)),
            })

    # AFE inter-frequency mismatch test (Nolte 14833292: +155.7 deg phase + 0.55-2.84x per-channel gain)
    # Apply to Yang 2017 baseline (healthy vs healthy+tumor_20mm)
    afe_rows = []
    for pname, pairs in protos.items():
        v1h = extract_voltages(U1h_yang, pairs)
        v2h = extract_voltages(U2h_yang, pairs)
        _, U1t_y, _ = fwd_thin.solve_basis(g1_t20, Z_YANG_10K)
        _, U2t_y, _ = fwd_thin.solve_basis(g2_t20, Z_YANG_100K)
        v1t = extract_voltages(U1t_y, pairs)
        v2t = extract_voltages(U2t_y, pairs)

        # Random per-channel gain log-uniform in [0.55, 2.84] + static +155.7 deg phase offset on f2
        g_ch = np.exp(rng_afe.uniform(np.log(0.55), np.log(2.84), size=len(pairs)))
        ph = np.exp(1j * np.radians(155.7))
        H_afe = g_ch * ph

        v2h_afe = H_afe * v2h
        v2t_afe = H_afe * v2t
        n2_afe = float(np.linalg.norm(v2h_afe))

        # 1. Uncalibrated alpha_c from ideal physics (no AFE awareness)
        ac_ideal = alpha_ls(v2h, v1h)
        res_uncal = 100.0 * float(np.linalg.norm(v2h_afe - ac_ideal * v1h)) / n2_afe
        # 2. Global scalar alpha_c fitted on AFE-corrupted healthy head (cancels +155.7 deg, NOT per-ch gain!)
        ac_afe = alpha_ls(v2h_afe, v1h)
        res_scalar = 100.0 * float(np.linalg.norm(v2h_afe - ac_afe * v1h)) / n2_afe
        # 3. Per-channel complex calibration c_i = v2h_afe / v1h (cancels BOTH +155.7 deg AND gain spread!)
        cv_afe = v2h_afe / v1h
        res_perch = 100.0 * float(np.linalg.norm(v2h_afe - cv_afe * v1h)) / n2_afe
        sig_perch_t20 = 100.0 * float(np.linalg.norm(v2t_afe - cv_afe * v1t)) / n2_afe
        # Note: verify per-channel AFE calibration preserves tumor shift ratio (compare to ideal per-ch)
        cv_ideal = v2h / v1h
        sig_ideal_t20 = 100.0 * float(np.linalg.norm(v2t - cv_ideal * v1t)) / float(np.linalg.norm(v2h))

        # Also: combine AFE mismatch + 0.50 deg belt jitter (single draw vs per-ch calibration)
        m_j05 = build_jittered_thin_fine(np.radians(np.random.default_rng(SEED + 500).uniform(-0.50, 0.50, size=16)))
        fwd_j05 = ComplexCEMForward(m_j05)
        _, U1j05, _ = fwd_j05.solve_basis(make_head_gamma(m_j05, bg_10k, F1), Z_YANG_10K)
        _, U2j05, _ = fwd_j05.solve_basis(make_head_gamma(m_j05, bg_100k, F2), Z_YANG_100K)
        v1j05 = extract_voltages(U1j05, pairs)
        v2j05_afe = H_afe * extract_voltages(U2j05, pairs)
        res_afe_jit05_scalar = 100.0 * float(np.linalg.norm(v2j05_afe - ac_afe * v1j05)) / n2_afe
        res_afe_jit05_perch = 100.0 * float(np.linalg.norm(v2j05_afe - cv_afe * v1j05)) / n2_afe

        afe_rows.append({
            "protocol": pname,
            "uncal_ideal_alpha_pct": res_uncal,
            "scalar_alpha_afe_pct": res_scalar,
            "per_ch_cal_afe_pct": res_perch,
            "t20_sig_per_ch_afe_pct": sig_perch_t20,
            "t20_sig_per_ch_ideal_pct": sig_ideal_t20,
            "afe_plus_jit05_scalar_pct": res_afe_jit05_scalar,
            "afe_plus_jit05_perch_pct": res_afe_jit05_perch,
        })

    df3 = pd.DataFrame(exp3_rows)
    df3.to_csv(RES_DIR / "exp3a_freq_dependent_contact.csv", index=False)
    df3_afe = pd.DataFrame(afe_rows)
    df3_afe.to_csv(RES_DIR / "exp3b_afe_mismatch_calibration.csv", index=False)

    log("  [Contact impedance z_l(omega), thin_fine]:")
    for _, r in df3.iterrows():
        log(
            f"  {r['condition']:24s} {r['protocol']:11s} | "
            f"unmask fdW={r['fdW_sub_unmasked_pct']:.4f}% fdC={r['fdC_sub_unmasked_pct']:.4f}% | "
            f"masked({r['n_ch_kept']}/{r['n_ch_total']}) fdW={r['fdW_sub_masked_pct']:.4f}% fdC={r['fdC_sub_masked_pct']:.4f}%"
        )
    log("\n  [AFE Mismatch (+155.7° phase + 0.55-2.84x gain spread), Yang 2017 z_l]:")
    for _, r in df3_afe.iterrows():
        log(
            f"  {r['protocol']:11s} | uncal={r['uncal_ideal_alpha_pct']:.2f}% | scalar_a={r['scalar_alpha_afe_pct']:.2f}% | "
            f"per_ch={r['per_ch_cal_afe_pct']:.2e}% | t20_sig(afe)={r['t20_sig_per_ch_afe_pct']:.4f}% (ideal {r['t20_sig_per_ch_ideal_pct']:.4f}%) | "
            f"AFE+jit0.5°: scalar={r['afe_plus_jit05_scalar_pct']:.2f}% perch={r['afe_plus_jit05_perch_pct']:.4f}%"
        )

    wall = time.perf_counter() - t0
    summary = {
        "wall_time_s": round(wall, 2),
        "seed": SEED,
        "f1_hz": F1,
        "f2_hz": F2,
        "n_jitter_draws": n_jit,
        "jitter_levels_deg": jitter_levels_deg,
        "zero_jitter_thin_fine_parity": jit0_err,
        "caveats": [
            "2D unit-depth slice (h_z = 1 m); 3D vertical current shunting NOT modeled here.",
            "Healthy head tissues: LITERATURE_COLE_COLE_10_100KHZ (Gabriel 1996c Table 1 & C. Gabriel 1996 Appendix C).",
            "Glioblastoma & vasogenic edema dual-frequency dispersion: PARAMETRIC_PATHOLOGY_BRACKET (NEEDS_MANUAL_CITATION_CHECK).",
            "Hemorrhage: Gabriel fresh blood (verified) vs Yang 2016/2017 clotted blood sigma=0.07942 S/m (verified) with parametric eps_r.",
            "Contact impedance: Yang et al. (2017) PLoS ONE 12(1):e0170563 human-head decade estimates converted via 1 cm^2 = 1e-4 m^2.",
        ],
        "exp2_skip5_flat_z": df2[(df2["z_mode"] == "flat_z") & (df2["protocol"] == "skip5_d6")].to_dict(orient="records"),
        "exp2_skip5_yang_z": df2[(df2["z_mode"] == "yang_z") & (df2["protocol"] == "skip5_d6")].to_dict(orient="records"),
        "exp2b_async_control": async_rows,
        "exp3b_afe_mismatch": afe_rows,
    }
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(f"\nDONE in {wall:.2f} s. Saved CSVs and summary.json to {RES_DIR}")
    (LOG_DIR / "run_experiments.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
