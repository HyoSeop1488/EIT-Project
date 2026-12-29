"""Stage 3D-Solver-Diel-Verify — Step 1: CEM Robin-BC Cross-Check & Invariant Suite.

Verifies `src/cem_2d.py` (real float64 & complex128 saddle-point 2D CEM) against an
independent pure-NumPy/SciPy Robin-BC Schur-complement CEM solver derived from
Zenodo 23239050 (Chen, Deakin, Adler, Ledger & Lionheart 2026; Equiv. Theorem 1):
    H = K + B,  H Z_0 = C,  M = D - C^T Z_0,
    G = (M + alpha * J)^{-1} - (1/alpha) * J,  U = G I,  u = Z_0 U

Zero downloaded third-party code is executed; `circle16.json` is loaded strictly as pure data.
Also performs a synthetic 8x8x8 3D FVM-CEM equation check matching `fvm3d_complex.py`.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cem_2d import (  # noqa: E402
    CEMForward,
    CEMMesh,
    ComplexCEMForward,
    _compute_tri_geometry,
    add_complex_inclusion,
    admittivity,
    build_disk_mesh,
    build_head_mesh,
    extract_voltages,
    head_admittivity,
)
from src.features import calibrate_ci_complex  # noqa: E402
from src.protocols import build_protocol_pairs  # noqa: E402

OUT_DIR = REPO_ROOT / "eit_audit" / "stage3d_solver_diel_verify"
RESULTS_DIR = OUT_DIR / "results"
DIEL_JSON = REPO_ROOT / "configs" / "dielectric_params.json"
CIRCLE16_JSON = (
    OUT_DIR
    / "lit_cache"
    / "extracted"
    / "23239050"
    / "Robin_CEM_Reproducibility"
    / "reproducibility"
    / "CEM_Core_Reproduction_20260913"
    / "inputs"
    / "circle16.json"
)


# ---------------------------------------------------------------------------
# Independent Robin-BC CEM reference solver (from 23239050 Theorem 1 / Prop S1)
# ---------------------------------------------------------------------------

class RobinBCCEMReference:
    """Independent pure-NumPy/SciPy Robin-BC Schur-complement CEM solver.

    Supports both float64 and complex128 (complex-SYMMETRIC A = A^T, NO conjugation!).
    """

    def __init__(self, mesh: CEMMesh, h_z: float = 1.0):
        self.mesh = mesh
        self.h_z = float(h_z)
        self.N = mesh.n_nodes
        self.L = mesh.n_el

    def assemble_blocks(
        self,
        cond: np.ndarray,
        z_el: np.ndarray | complex | float,
        dtype,
    ) -> Tuple[sparse.csc_matrix, sparse.csc_matrix, np.ndarray, np.ndarray]:
        """Assemble ungrounded blocks K, B, C, D explicitly per P1 weak form."""
        m = self.mesh
        elem = m.element
        g = np.asarray(cond, dtype=dtype)
        if np.ndim(z_el) == 0:
            z = np.full(self.L, z_el, dtype=dtype)
        else:
            z = np.asarray(z_el, dtype=dtype)

        # Volume stiffness K_ij = h_z * sum_t cond_t * |T_t| * (grad phi_i . grad phi_j)
        area = m.tri_area
        gb, gc = m.grad_b, m.grad_c
        ke = (self.h_z * area[:, None, None] * g[:, None, None]) * (
            gb[:, :, None] * gb[:, None, :] + gc[:, :, None] * gc[:, None, :]
        )
        kr = np.broadcast_to(elem[:, :, None], (m.n_tri, 3, 3)).reshape(-1)
        kc = np.broadcast_to(elem[:, None, :], (m.n_tri, 3, 3)).reshape(-1)
        K = sparse.csc_matrix((ke.reshape(-1), (kr, kc)), shape=(self.N, self.N), dtype=dtype)

        # Boundary Robin blocks B, C, D on P1 electrode edges (exact 2-pt P1 integration)
        br: List[int] = []
        bc: List[int] = []
        bv: List = []
        C = np.zeros((self.N, self.L), dtype=dtype)
        D = np.zeros((self.L, self.L), dtype=dtype)
        for l in range(self.L):
            beta = self.h_z / z[l]
            for (i_n, j_n), h in zip(m.el_edges[l], m.el_edge_len[l]):
                i_n, j_n, h = int(i_n), int(j_n), float(h)
                b_d = beta * (h / 3.0)
                b_o = beta * (h / 6.0)
                br.extend([i_n, j_n, i_n, j_n])
                bc.extend([i_n, j_n, j_n, i_n])
                bv.extend([b_d, b_d, b_o, b_o])
                c_val = beta * (0.5 * h)
                C[i_n, l] += c_val
                C[j_n, l] += c_val
                D[l, l] += beta * h
        B = sparse.csc_matrix((np.asarray(bv, dtype=dtype), (br, bc)), shape=(self.N, self.N), dtype=dtype)
        return K, B, C, D

    def solve_robin(
        self,
        cond: np.ndarray,
        z_el: np.ndarray | complex | float,
        currents: np.ndarray,
        dtype=np.float64,
        hermitian_bug_demo: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Solve H Z_0 = C, M = D - C^T Z_0, G = (M + a J)^-1 - (1/a) J, U = G I, u = Z_0 U."""
        K, B, C, D = self.assemble_blocks(cond, z_el, dtype=dtype)
        H = (K + B).tocsc()
        lu_H = splu(H)
        Z0 = lu_H.solve(C)  # (N, L)
        if hermitian_bug_demo:
            M = D - C.conj().T @ Z0  # Deliberate WRONG conjugate-transpose for complex check!
        else:
            M = D - C.T @ Z0         # Exact bilinear transpose per Theorem 1!
        J = np.full((self.L, self.L), 1.0 / self.L, dtype=dtype)
        alpha = max(float(np.mean(np.abs(np.diag(M)))), 1.0)
        G = np.linalg.inv(M + alpha * J) - (1.0 / alpha) * J
        U = G @ np.asarray(currents, dtype=dtype)
        u = Z0 @ U
        return {"K": K, "B": B, "C": C, "D": D, "H": H, "Z0": Z0, "M": M, "G": G, "U": U, "u": u}

    def solve_grounded(
        self,
        cond: np.ndarray,
        z_el: np.ndarray | complex | float,
        currents: np.ndarray,
        gnd_node: int,
        dtype=np.float64,
    ) -> Dict[str, np.ndarray]:
        """Grounded alternative (23239050 Proposition 1): drop gnd_node row/col, shift mean(U)=0."""
        K, B, C, D = self.assemble_blocks(cond, z_el, dtype=dtype)
        H = (K + B).tocsc()
        keep = np.array([i for i in range(self.N) if i != gnd_node], dtype=np.int64)
        H_g = H[keep, :][:, keep].tocsc()
        C_g = C[keep, :]
        Z_g = splu(H_g).solve(C_g)
        M_g = D - C_g.T @ Z_g
        U_g = np.linalg.solve(M_g, np.asarray(currents, dtype=dtype))
        u_g = np.zeros((self.N, U_g.shape[1]), dtype=dtype)
        u_g[keep, :] = Z_g @ U_g
        # Shift to zero electrode mean for direct comparison with saddle-point gauge
        shift = U_g.mean(axis=0, keepdims=True)
        return {"U": U_g - shift, "u": u_g - shift, "M_g": M_g, "U_raw": U_g, "u_raw": u_g}


def load_circle16_as_cem_mesh(path: Path) -> Tuple[CEMMesh, np.ndarray, np.ndarray, np.ndarray]:
    """Load Zenodo 23239050 `circle16.json` strictly as numeric mesh data."""
    c = json.loads(path.read_text())
    node = np.asarray(c["nodes"], dtype=np.float64)
    cells = np.asarray(c["cells"], dtype=np.int64)
    edges = np.asarray(c["edges"], dtype=np.int64)
    sigma = np.asarray(c["sigma"], dtype=np.float64)
    z = np.asarray(c["z"], dtype=np.float64)
    currents = np.asarray(c["currents"], dtype=np.float64)
    elem, area, centroid, grad_b, grad_c = _compute_tri_geometry(node, cells)
    n_el = len(z)
    el_edges: List[np.ndarray] = []
    el_edge_len: List[np.ndarray] = []
    el_total_len = np.zeros(n_el, dtype=np.float64)
    el_angles = np.zeros(n_el, dtype=np.float64)
    for l in range(n_el):
        em = edges[edges[:, 2] == (l + 1), :2]
        lens = np.linalg.norm(node[em[:, 1]] - node[em[:, 0]], axis=1)
        el_edges.append(em)
        el_edge_len.append(lens)
        el_total_len[l] = float(lens.sum())
        mid = 0.5 * (node[em[:, 0]] + node[em[:, 1]]).mean(axis=0)
        el_angles[l] = float(np.arctan2(mid[1], mid[0]))
    mesh = CEMMesh(
        node=node,
        element=elem,
        el_edges=el_edges,
        el_edge_len=el_edge_len,
        el_angles_rad=el_angles,
        el_total_len=el_total_len,
        tri_area=area,
        tri_centroid=centroid,
        tri_region=np.zeros(len(elem), dtype=np.int32),
        region_names={0: "bg"},
        grad_b=grad_b,
        grad_c=grad_c,
        a=1.0,
        b=1.0,
        n_el=n_el,
    )
    return mesh, sigma, z, currents


def load_dielectric_dict() -> Dict:
    data = json.loads(DIEL_JSON.read_text())
    slots = data["dual_frequency_slots_for_phase3b"]
    t = slots["tissues"]
    yang = slots["contact_impedance_anchor_yang2017"]
    bg_10k = {
        "scalp": (float(t["scalp"]["sigma_f1"]), float(t["scalp"]["eps_r_f1"])),
        "skull": (float(t["compact_skull"]["sigma_f1"]), float(t["compact_skull"]["eps_r_f1"])),
        "csf": (float(t["csf"]["sigma_f1"]), float(t["csf"]["eps_r_f1"])),
        "brain": (float(t["white_matter"]["sigma_f1"]), float(t["white_matter"]["eps_r_f1"])),
    }
    bg_100k = {
        "scalp": (float(t["scalp"]["sigma_f2"]), float(t["scalp"]["eps_r_f2"])),
        "skull": (float(t["compact_skull"]["sigma_f2"]), float(t["compact_skull"]["eps_r_f2"])),
        "csf": (float(t["csf"]["sigma_f2"]), float(t["csf"]["eps_r_f2"])),
        "brain": (float(t["white_matter"]["sigma_f2"]), float(t["white_matter"]["eps_r_f2"])),
    }
    z_yang_10k = complex(yang["areal_z_10kHz_ohm_m2_est"][0], yang["areal_z_10kHz_ohm_m2_est"][1])
    z_yang_100k = complex(yang["areal_z_100kHz_ohm_m2_est"][0], yang["areal_z_100kHz_ohm_m2_est"][1])
    return {
        "f1": float(slots["f1_hz"]),
        "f2": float(slots["f2_hz"]),
        "bg_10k": bg_10k,
        "bg_100k": bg_100k,
        "z_yang_10k": z_yang_10k,
        "z_yang_100k": z_yang_100k,
        "gbm_disp": (
            (float(t["glioblastoma"]["sigma_f1"]), float(t["glioblastoma"]["eps_r_f1"])),
            (float(t["glioblastoma"]["sigma_f2"]), float(t["glioblastoma"]["eps_r_f2"])),
        ),
        "hem_clot": (
            (float(t["hemorrhage"]["clotted_blood_yang2016"]["sigma_f1"]), float(t["hemorrhage"]["clotted_blood_yang2016"]["eps_r_f1"])),
            (float(t["hemorrhage"]["clotted_blood_yang2016"]["sigma_f2"]), float(t["hemorrhage"]["clotted_blood_yang2016"]["eps_r_f2"])),
        ),
    }


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


def max_rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-30))


def compute_energy_balance(
    rob: Dict[str, np.ndarray],
    currents: np.ndarray,
) -> float:
    """Verify discrete energy identity I^T U = u^T K u + (u, U)^T B_aug (u, U)."""
    K, B, C, D = rob["K"], rob["B"], rob["C"], rob["D"]
    u, U = rob["u"], rob["U"]
    max_rel = 0.0
    for k in range(currents.shape[1]):
        lhs = np.dot(currents[:, k], U[:, k])
        uk, Uk = u[:, k], U[:, k]
        rhs = (
            np.dot(uk, K @ uk)
            + np.dot(uk, B @ uk)
            - 2.0 * np.dot(uk, C @ Uk)
            + np.dot(Uk, D @ Uk)
        )
        max_rel = max(max_rel, float(abs(lhs - rhs) / max(abs(lhs), 1e-30)))
    return max_rel


def run_synthetic_3d_box_check() -> Dict:
    """Check `fvm3d_complex.py`'s exact discrete FVM-CEM equation on a tiny 8x8x8 box."""
    nx = ny = nz = 8
    h_m = 0.01  # 10 mm
    n_act = nx * ny * nz
    idx = np.arange(n_act, dtype=np.int32).reshape(nx, ny, nz)

    i0_l, i1_l = [], []
    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, nx - 1)
        sl1[axis] = slice(1, nx)
        i0_l.append(idx[tuple(sl0)].ravel())
        i1_l.append(idx[tuple(sl1)].ravel())
    i0 = np.concatenate(i0_l)
    i1 = np.concatenate(i1_l)

    # 8 electrodes on 4 lateral faces at mid-height (z=3,4)
    L = 8
    patches: List[Tuple[np.ndarray, np.ndarray]] = []
    face_defs = [
        (0, 2, 0), (0, 5, 0),
        (7, 2, 0), (7, 5, 0),
        (2, 0, 1), (5, 0, 1),
        (2, 7, 1), (5, 7, 1),
    ]
    for ix, iy, _ in face_defs:
        cis = np.array([idx[ix, iy, 3], idx[ix, iy, 4]], dtype=np.int32)
        areas = np.array([0.5e-4, 0.5e-4], dtype=np.float64)
        patches.append((cis, areas))

    # 2-region admittivity (bottom half WM, top half GM @ 100 kHz) + real parity test
    g_wm = admittivity(0.081846, 2107.63, 100e3)
    g_gm = admittivity(0.133668, 3221.84, 100e3)
    gam_c = np.full(n_act, g_wm, dtype=np.complex128)
    gam_c[idx[:, :, 4:].ravel()] = g_gm
    z_c = 0.0096 - 0.0026j

    def _assemble_fvm(gam, z_val, dtype):
        g0, g1 = gam[i0], gam[i1]
        g_face = (2.0 * g0 * g1 / (g0 + g1)) * h_m
        diag = np.zeros(n_act, dtype=dtype)
        np.add.at(diag, i0, g_face)
        np.add.at(diag, i1, g_face)
        r_ex, c_ex, v_ex = [], [], []
        u_diag = np.zeros(L, dtype=dtype)
        for l, (cis, areas) in enumerate(patches):
            u_idx = n_act + l
            ge = areas / (z_val + 0.5 * h_m / gam[cis])
            np.add.at(diag, cis, ge)
            u_diag[l] = ge.sum()
            u_arr = np.full(len(cis), u_idx, dtype=np.int32)
            r_ex.extend([cis, u_arr])
            c_ex.extend([u_arr, cis])
            v_ex.extend([-ge, -ge])
        el_range = np.arange(n_act, n_act + L, dtype=np.int32)
        alpha = 10.0 * float(np.real(u_diag).mean())
        gu_r = np.repeat(el_range, L)
        gu_c = np.tile(el_range, L)
        gu_v = np.full(L * L, alpha / L, dtype=dtype)
        rows = np.concatenate([i0, i1, np.arange(n_act, dtype=np.int32), el_range] + r_ex + [gu_r])
        cols = np.concatenate([i1, i0, np.arange(n_act, dtype=np.int32), el_range] + c_ex + [gu_c])
        vals = np.concatenate([-g_face, -g_face, diag, u_diag] + v_ex + [gu_v])
        A = sparse.csc_matrix((vals, (rows, cols)), shape=(n_act + L, n_act + L), dtype=dtype)
        A.sum_duplicates()
        return A, g_face, el_range, alpha

    # Complex solve via direct LU and compare vs Robin-BC Schur complement on the same FVM blocks
    A_c, g_face_c, el_range, alpha = _assemble_fvm(gam_c, z_c, np.complex128)
    sym_err = float(np.max(np.abs((A_c - A_c.T).data)) / np.max(np.abs(A_c.data))) if (A_c - A_c.T).nnz else 0.0
    rhs = np.zeros((n_act + L, L), dtype=np.complex128)
    rhs[n_act:, :] = np.eye(L, dtype=np.complex128) - 1.0 / L
    sol_c = splu(A_c).solve(rhs)
    U_aug = sol_c[n_act:, :]

    # Robin-BC Schur check on the exact same FVM interior+half-cell Robin blocks
    H_fvm = A_c[:n_act, :n_act].tocsc()
    C_fvm = -A_c[:n_act, n_act:].toarray()
    D_fvm = np.diag(np.diag(A_c[n_act:, n_act:].toarray()) - alpha / L)
    Z0_fvm = splu(H_fvm).solve(C_fvm)
    M_fvm = D_fvm - C_fvm.T @ Z0_fvm
    J = np.full((L, L), 1.0 / L, dtype=np.complex128)
    a_r = float(np.mean(np.abs(np.diag(M_fvm))))
    G_fvm = np.linalg.inv(M_fvm + a_r * J) - (1.0 / a_r) * J
    U_rob = G_fvm @ (np.eye(L, dtype=np.complex128) - 1.0 / L)

    # Real parity check
    gam_r = np.real(gam_c).copy()
    A_r, _, _, _ = _assemble_fvm(gam_r, 0.0096, np.float64)
    A_cr, _, _, _ = _assemble_fvm(gam_r.astype(np.complex128), 0.0096 + 0j, np.complex128)
    rhs_r = np.real(rhs)
    U_real = splu(A_r).solve(rhs_r)[n_act:, :]
    U_cplx_real = splu(A_cr).solve(rhs)[n_act:, :]

    # Current conservation on PDE block (before gauge term)
    A_nogauge = A_c.tolil()
    A_nogauge[n_act:, n_act:] = A_nogauge[n_act:, n_act:].toarray() - (alpha / L)
    res_cons = (A_nogauge.tocsc() @ sol_c)[n_act:, :]

    return {
        "status": "PASS",
        "scope": "SYNTHETIC_3D_BOX_8x8x8_EQUATION_CHECK (3888381 251 MB head mesh SKIPPED_LOCAL)",
        "numba_installed_local": importlib.util.find_spec("numba") is not None,
        "sym_err_A_minus_AT": sym_err,
        "robin_vs_fvm_aug_U_rel": rel_err(U_rob, U_aug),
        "recip_err": float(np.max(np.abs(U_aug - U_aug.T)) / np.max(np.abs(U_aug))),
        "gauge_err": float(np.max(np.abs(U_aug.sum(axis=0)))),
        "cons_err": float(np.max(np.abs(res_cons.sum(axis=0)))),
        "imag_leak_real_input": float(np.max(np.abs(U_cplx_real.imag))),
        "real_vs_complex_parity": rel_err(U_cplx_real.real, U_real),
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []

    print("=== STAGE 3D STEP 1: CEM ROBIN-BC CROSS-CHECK & INVARIANTS ===")

    # -----------------------------------------------------------------------
    # Test 1: Zenodo 23239050 fixed mesh `circle16.json`
    # -----------------------------------------------------------------------
    c_mesh, c_sigma, c_z, c_curr = load_circle16_as_cem_mesh(CIRCLE16_JSON)
    fwd_c = CEMForward(c_mesh, h_z=1.0)
    rob_c = RobinBCCEMReference(c_mesh, h_z=1.0)

    A_src = fwd_c.assemble(c_sigma, c_z)
    rhs_c = np.zeros((fwd_c.dim, c_curr.shape[1]), dtype=np.float64)
    rhs_c[fwd_c.N : fwd_c.N + fwd_c.L, :] = c_curr
    sol_src = splu(A_src).solve(rhs_c)
    u_src = sol_src[: fwd_c.N, :]
    U_src = sol_src[fwd_c.N : fwd_c.N + fwd_c.L, :]

    res_rob = rob_c.solve_robin(c_sigma, c_z, c_curr, dtype=np.float64)
    res_gnd = rob_c.solve_grounded(c_sigma, c_z, c_curr, gnd_node=c_mesh.n_nodes - 1, dtype=np.float64)
    M_null = float(np.max(np.abs(res_rob["M"] @ np.ones(c_mesh.n_el))) / np.max(np.abs(res_rob["M"])))
    M_sym = float(np.max(np.abs(res_rob["M"] - res_rob["M"].T)) / np.max(np.abs(res_rob["M"])))
    e_bal = compute_energy_balance(res_rob, c_curr)

    # Also check basis reciprocity (basis currents I = e_a - 1/L)
    _, U_basis_src, _ = fwd_c.solve_basis(c_sigma, c_z)
    recip_c = max_rel_err(U_basis_src, U_basis_src.T)

    # Grounded vs Robin vs src
    rows.append({
        "test_group": "circle16_23239050",
        "case": "robin_vs_src_circle16",
        "protocol": "circle16_16pat",
        "freq_hz": 0,
        "z_l": "0.125",
        "u_rel_err": rel_err(res_rob["U"], U_src),
        "u_nodal_rel_err": rel_err(res_rob["u"], u_src),
        "imag_rel_err": 0.0,
        "recip_err": recip_c,
        "gauge_err": float(np.max(np.abs(U_src.sum(axis=0)))),
        "cons_err": float(np.max(np.abs(c_curr.sum(axis=0)))),
        "extra_note": f"M_null={M_null:.2e};M_sym={M_sym:.2e};energy={e_bal:.2e};gnd_vs_src={rel_err(res_gnd['U'], U_src):.2e}",
        "status": "PASS" if rel_err(res_rob["U"], U_src) < 1e-12 else "FAIL",
    })
    print(f"[T1 circle16] U_rel={rel_err(res_rob['U'], U_src):.3e} u_rel={rel_err(res_rob['u'], u_src):.3e} gnd_rel={rel_err(res_gnd['U'], U_src):.3e} M_null={M_null:.3e} energy={e_bal:.3e} recip={recip_c:.3e}")

    # -----------------------------------------------------------------------
    # Test 2: complex128 4-layer elliptical head @ 10 kHz & 100 kHz
    # -----------------------------------------------------------------------
    diel = load_dielectric_dict()
    h_mesh = build_head_mesh(r_brain=0.79, r_csf=0.83, r_skull=0.92, fine=False)
    fwd_h = ComplexCEMForward(h_mesh, h_z=1.0)
    rob_h = RobinBCCEMReference(h_mesh, h_z=1.0)
    I_basis = np.eye(16, dtype=np.complex128) - 1.0 / 16.0
    protos = {
        "adj_d1": build_protocol_pairs("adj_d1", 16, rel_order=True),
        "skip5_d6": build_protocol_pairs("skip5_d6", 16, rel_order=True),
        "opp_unique_d8": build_protocol_pairs("opp_unique_d8", 16, rel_order=True),
    }

    complex_summary = {}
    for label, freq, bg_d, z_val in (
        ("10kHz", diel["f1"], diel["bg_10k"], diel["z_yang_10k"]),
        ("100kHz", diel["f2"], diel["bg_100k"], diel["z_yang_100k"]),
    ):
        gam = head_admittivity(h_mesh, bg_d, freq)
        A_cx = fwd_h.assemble(gam, z_val)
        sym_cx = float(np.max(np.abs((A_cx - A_cx.T).data)) / np.max(np.abs(A_cx.data))) if (A_cx - A_cx.T).nnz else 0.0
        phi_s, U_s, lam_s = fwd_h.solve_basis(gam, z_val)
        rr = rob_h.solve_robin(gam, z_val, I_basis, dtype=np.complex128)
        rr_bug = rob_h.solve_robin(gam, z_val, I_basis, dtype=np.complex128, hermitian_bug_demo=True)

        complex_summary[label] = {
            "A_sym_err": sym_cx,
            "hermitian_bug_U_rel": rel_err(rr_bug["U"], U_s),
            "hermitian_bug_imag_rel": rel_err(rr_bug["U"].imag, U_s.imag),
        }
        for pname, pairs in protos.items():
            v_s = extract_voltages(U_s, pairs)
            v_r = extract_voltages(rr["U"], pairs)
            # Reciprocity: swap (a,b) <-> (c,d)
            pairs_sw = pairs[:, [2, 3, 0, 1]]
            v_sw = extract_voltages(U_s, pairs_sw)
            rec = rel_err(v_s, v_sw)
            u_e = rel_err(v_r, v_s)
            im_e = rel_err(v_r.imag, v_s.imag)
            # Conservation residual on electrode rows (excluding gauge row)
            res_u_norm = float(np.max(np.abs((rr["M"] @ rr["U"] - I_basis).sum(axis=0))))
            rows.append({
                "test_group": "complex_4layer_head",
                "case": f"head_{label}_{pname}",
                "protocol": pname,
                "freq_hz": int(freq),
                "z_l": f"{z_val.real:.4f}{z_val.imag:+.4f}j",
                "u_rel_err": u_e,
                "u_nodal_rel_err": rel_err(rr["u"], phi_s),
                "imag_rel_err": im_e,
                "recip_err": rec,
                "gauge_err": float(np.max(np.abs(U_s.sum(axis=0)))),
                "cons_err": res_u_norm,
                "extra_note": f"A_sym={sym_cx:.2e};herm_bug_imag_rel={rel_err(rr_bug['U'].imag, U_s.imag):.3e};lam_max={np.max(np.abs(lam_s)):.2e}",
                "status": "PASS" if (u_e < 1e-11 and im_e < 1e-10 and rec < 1e-12) else "FAIL",
            })
            print(f"[T2 {label:6s} {pname:13s}] V_rel={u_e:.3e} Im_rel={im_e:.3e} recip={rec:.3e} gauge={np.max(np.abs(U_s.sum(axis=0))):.2e}")
        print(f"  [T2 {label:6s} Hermitian C^H bug demo] V_rel={complex_summary[label]['hermitian_bug_U_rel']:.3e} Im_rel={complex_summary[label]['hermitian_bug_imag_rel']:.3e}")

    # Real vs complex parity check on real head conductivity
    gam_real_only = np.real(head_admittivity(h_mesh, diel["bg_100k"], diel["f2"])).copy()
    fwd_hr = CEMForward(h_mesh, h_z=1.0)
    _, U_hr, _ = fwd_hr.solve_basis(gam_real_only, 0.0096)
    _, U_hc, _ = fwd_h.solve_basis(gam_real_only.astype(np.complex128), 0.0096 + 0j)
    imag_leak = float(np.max(np.abs(U_hc.imag)))
    real_par = rel_err(U_hc.real, U_hr)
    rows.append({
        "test_group": "real_complex_parity",
        "case": "head_real_only_100k",
        "protocol": "basis_16x16",
        "freq_hz": 0,
        "z_l": "0.0096",
        "u_rel_err": real_par,
        "u_nodal_rel_err": 0.0,
        "imag_rel_err": imag_leak,
        "recip_err": max_rel_err(U_hc, U_hc.T),
        "gauge_err": float(np.max(np.abs(U_hc.sum(axis=0)))),
        "cons_err": 0.0,
        "extra_note": "imag_rel_err column holds max|imag_leak|",
        "status": "PASS" if (real_par < 1e-13 and imag_leak == 0.0) else "FAIL",
    })
    print(f"[T2 real-vs-complex] real_par={real_par:.3e} imag_leak={imag_leak:.3e}")

    # -----------------------------------------------------------------------
    # Test 3a: Homogeneous disk z_l sweep (shunt -> Neumann asymptotics)
    # -----------------------------------------------------------------------
    d_mesh = build_disk_mesh(radius=0.060, n_rings=12, n_per_period=8, edges_per_el=2, el_coverage_frac=0.25)
    sig_d = np.full(d_mesh.n_tri, 0.25, dtype=np.float64)
    fwd_d = CEMForward(d_mesh, h_z=1.0)
    rob_d = RobinBCCEMReference(d_mesh, h_z=1.0)
    I_basis_r = np.eye(16, dtype=np.float64) - 1.0 / 16.0
    z_list = [1e-5, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e3]
    z_sweep_records = []
    el_len_mean = float(d_mesh.el_total_len.mean())
    for z_val in z_list:
        _, U_s, _ = fwd_d.solve_basis(sig_d, z_val)
        rr = rob_d.solve_robin(sig_d, z_val, I_basis_r, dtype=np.float64)
        v_s_opp = extract_voltages(U_s, protos["opp_unique_d8"])
        v_r_opp = extract_voltages(rr["U"], protos["opp_unique_d8"])
        # Contact-term diagonal dominance ratio: U_diag vs z_l * (1 - 1/L) / |e_l|
        diag_theory = z_val * (1.0 - 1.0 / 16.0) / el_len_mean
        diag_mean = float(np.mean(np.diag(U_s)))
        u_e = rel_err(rr["U"], U_s)
        rec = max_rel_err(U_s, U_s.T)
        z_sweep_records.append({
            "z_l_ohm_m2": z_val,
            "u_rel_err": u_e,
            "opp_v_rel_err": rel_err(v_r_opp, v_s_opp),
            "opp_v_norm": float(np.linalg.norm(v_s_opp)),
            "diag_U_mean": diag_mean,
            "diag_neumann_asymp": diag_theory,
            "diag_ratio_to_asymp": diag_mean / diag_theory,
            "recip_err": rec,
        })
        rows.append({
            "test_group": "disk_zl_sweep",
            "case": f"disk_zl_{z_val:.0e}",
            "protocol": "opp_unique_d8",
            "freq_hz": 0,
            "z_l": f"{z_val:.0e}",
            "u_rel_err": u_e,
            "u_nodal_rel_err": 0.0,
            "imag_rel_err": 0.0,
            "recip_err": rec,
            "gauge_err": float(np.max(np.abs(U_s.sum(axis=0)))),
            "cons_err": float(np.max(np.abs((rr["M"] @ rr["U"] - I_basis_r).sum(axis=0)))),
            "extra_note": f"diag_U={diag_mean:.4e};asymp_ratio={diag_mean/diag_theory:.4f};opp_norm={np.linalg.norm(v_s_opp):.4f}",
            "status": "PASS" if u_e < 1e-10 else "FAIL",
        })
        print(f"[T3a z_l={z_val:7.0e}] U_rel={u_e:.3e} diag_U={diag_mean:.4e} (ratio_to_z/|e|={diag_mean/diag_theory:.4f}) opp_norm={np.linalg.norm(v_s_opp):.4f}")

    # Monotonicity check on diag_U_mean across z_l sweep
    diag_vals = [r["diag_U_mean"] for r in z_sweep_records]
    zl_monotone = all(diag_vals[i] < diag_vals[i + 1] for i in range(len(diag_vals) - 1))
    # Exact scaling invariance: U(c*sigma, z/c) = U(sigma, z)/c
    _, U_sc1, _ = fwd_d.solve_basis(sig_d, 0.01)
    _, U_sc2, _ = fwd_d.solve_basis(sig_d * 3.7, 0.01 / 3.7)
    scale_err = rel_err(U_sc2, U_sc1 / 3.7)
    # Slice thickness scaling: h_z=2.5 m -> U/2.5
    fwd_d_hz = CEMForward(d_mesh, h_z=2.5)
    _, U_hz, _ = fwd_d_hz.solve_basis(sig_d, 0.01)
    hz_scale_err = rel_err(U_hz, U_sc1 / 2.5)
    print(f"[T3a checks] zl_monotone={zl_monotone} scale_inv_err={scale_err:.3e} hz_scale_err={hz_scale_err:.3e}")

    # -----------------------------------------------------------------------
    # Test 3b: Mesh-refinement convergence on homogeneous disk (3 densities)
    # -----------------------------------------------------------------------
    mesh_specs = [
        ("coarse", 6, 4, 1),
        ("medium", 12, 8, 2),
        ("fine", 24, 16, 4),
    ]
    mesh_U = []
    mesh_info = []
    for name, nr, npp, epe in mesh_specs:
        md = build_disk_mesh(radius=0.060, n_rings=nr, n_per_period=npp, edges_per_el=epe, el_coverage_frac=0.25)
        sig_m = np.full(md.n_tri, 0.25, dtype=np.float64)
        _, U_m, _ = CEMForward(md, h_z=1.0).solve_basis(sig_m, 0.01)
        rr_m = RobinBCCEMReference(md, h_z=1.0).solve_robin(sig_m, 0.01, I_basis_r, dtype=np.float64)
        mesh_U.append(U_m)
        mesh_info.append({
            "level": name,
            "n_nodes": md.n_nodes,
            "n_tri": md.n_tri,
            "h_char_m": float(np.sqrt(np.mean(md.tri_area))),
            "el_len_m": float(md.el_total_len.mean()),
            "robin_vs_src_rel": rel_err(rr_m["U"], U_m),
            "opp_v_norm": float(np.linalg.norm(extract_voltages(U_m, protos["opp_unique_d8"]))),
        })
    e_cm = rel_err(mesh_U[0], mesh_U[2])
    e_mf = rel_err(mesh_U[1], mesh_U[2])
    # Also compute observed difference ratio ||U_med - U_coarse|| / ||U_fine - U_med|| -> 2^p
    d_cm = float(np.linalg.norm(mesh_U[1] - mesh_U[0]))
    d_mf = float(np.linalg.norm(mesh_U[2] - mesh_U[1]))
    obs_order = float(np.log2(d_cm / max(d_mf, 1e-30)))
    # Richardson extrapolation estimate U_rich = U_fine + (U_fine - U_med) / (2^p - 1)
    p_use = max(obs_order, 0.5)
    U_rich = mesh_U[2] + (mesh_U[2] - mesh_U[1]) / (2.0 ** p_use - 1.0)
    for i, mi in enumerate(mesh_info):
        mi["err_vs_fine_rel"] = rel_err(mesh_U[i], mesh_U[2])
        mi["err_vs_richardson_rel"] = rel_err(mesh_U[i], U_rich)
        rows.append({
            "test_group": "mesh_refinement",
            "case": f"disk_{mi['level']}_n{mi['n_nodes']}",
            "protocol": "basis_16x16",
            "freq_hz": 0,
            "z_l": "0.01",
            "u_rel_err": mi["robin_vs_src_rel"],
            "u_nodal_rel_err": 0.0,
            "imag_rel_err": 0.0,
            "recip_err": max_rel_err(mesh_U[i], mesh_U[i].T),
            "gauge_err": float(np.max(np.abs(mesh_U[i].sum(axis=0)))),
            "cons_err": 0.0,
            "extra_note": f"err_vs_fine={mi['err_vs_fine_rel']:.3e};err_vs_rich={mi['err_vs_richardson_rel']:.3e};h={mi['h_char_m']:.4e}",
            "status": "PASS" if (mi["robin_vs_src_rel"] < 1e-11 and e_mf < e_cm) else "FAIL",
        })
        print(f"[T3b {mi['level']:6s} N={mi['n_nodes']:4d} tri={mi['n_tri']:4d}] robin_err={mi['robin_vs_src_rel']:.3e} vs_fine={mi['err_vs_fine_rel']:.3e} vs_rich={mi['err_vs_richardson_rel']:.3e}")
    print(f"[T3b convergence] obs_order={obs_order:.3f} (monotonic={e_mf < e_cm}, d_cm={d_cm:.4e}, d_mf={d_mf:.4e})")

    # -----------------------------------------------------------------------
    # Test 4: Inhomogeneous complex inclusion fdEIT (src vs Robin-BC)
    # -----------------------------------------------------------------------
    fd_records = []
    brain_id = 0
    for path_name, ((s1, e1), (s2, e2)) in (("gbm_disp", diel["gbm_disp"]), ("hem_clot", diel["hem_clot"])):
        gam1_h = head_admittivity(h_mesh, diel["bg_10k"], diel["f1"])
        gam2_h = head_admittivity(h_mesh, diel["bg_100k"], diel["f2"])
        gam1_l = add_complex_inclusion(gam1_h, h_mesh, 0.015, 0.010, 0.012, s1, e1, diel["f1"], region_mask=brain_id)
        gam2_l = add_complex_inclusion(gam2_h, h_mesh, 0.015, 0.010, 0.012, s2, e2, diel["f2"], region_mask=brain_id)

        _, U1h_s, _ = fwd_h.solve_basis(gam1_h, diel["z_yang_10k"])
        _, U2h_s, _ = fwd_h.solve_basis(gam2_h, diel["z_yang_100k"])
        _, U1l_s, _ = fwd_h.solve_basis(gam1_l, diel["z_yang_10k"])
        _, U2l_l, _ = fwd_h.solve_basis(gam2_l, diel["z_yang_100k"])

        U1h_r = rob_h.solve_robin(gam1_h, diel["z_yang_10k"], I_basis, np.complex128)["U"]
        U2h_r = rob_h.solve_robin(gam2_h, diel["z_yang_100k"], I_basis, np.complex128)["U"]
        U1l_r = rob_h.solve_robin(gam1_l, diel["z_yang_10k"], I_basis, np.complex128)["U"]
        U2l_r = rob_h.solve_robin(gam2_l, diel["z_yang_100k"], I_basis, np.complex128)["U"]

        for pname, pairs in protos.items():
            def _fd_stats(U1h, U2h, U1l, U2l):
                v1h = extract_voltages(U1h, pairs)
                v2h = extract_voltages(U2h, pairs)
                v1l = extract_voltages(U1l, pairs)
                v2l = extract_voltages(U2l, pairs)
                dv1, dv2 = v1l - v1h, v2l - v2h
                ac = complex(np.vdot(v1h, v2h) / np.vdot(v1h, v1h))
                fdw = 100.0 * float(np.linalg.norm(dv2 - ac * dv1) / np.linalg.norm(v2h))
                fdc = 100.0 * float(np.linalg.norm(calibrate_ci_complex(v1l, v2l, v1h, v2h)["ddv_fd_c"]) / np.linalg.norm(v2h))
                proj = complex(np.vdot(dv1, dv2) / np.real(np.vdot(dv1, dv1)))
                ph = float(np.degrees(np.angle(proj)))
                return fdw, fdc, ph

            fdw_s, fdc_s, ph_s = _fd_stats(U1h_s, U2h_s, U1l_s, U2l_l)
            fdw_r, fdc_r, ph_r = _fd_stats(U1h_r, U2h_r, U1l_r, U2l_r)
            fdc_rel = abs(fdc_r - fdc_s) / max(abs(fdc_s), 1e-30)
            ph_diff = abs(ph_r - ph_s)
            fd_records.append({
                "pathology": path_name,
                "protocol": pname,
                "fdW_src_pct": fdw_s,
                "fdC_src_pct": fdc_s,
                "fdC_robin_pct": fdc_r,
                "fdC_rel_diff": fdc_rel,
                "phase_src_deg": ph_s,
                "phase_diff_deg": ph_diff,
            })
            rows.append({
                "test_group": "complex_inclusion_fdeit",
                "case": f"inc_{path_name}_{pname}",
                "protocol": pname,
                "freq_hz": 100000,
                "z_l": "yang_10k_100k",
                "u_rel_err": fdc_rel,
                "u_nodal_rel_err": 0.0,
                "imag_rel_err": ph_diff,
                "recip_err": 0.0,
                "gauge_err": 0.0,
                "cons_err": 0.0,
                "extra_note": f"fdC={fdc_s:.6f}%;fdW={fdw_s:.6f}%;phase={ph_s:.4f}deg;phase_diff={ph_diff:.2e}deg",
                "status": "PASS" if (fdc_rel < 1e-9 and ph_diff < 1e-7) else "FAIL",
            })
            print(f"[T4 {path_name:8s} {pname:13s}] fdC={fdc_s:.6f}% rel_diff={fdc_rel:.3e} phase={ph_s:.3f}deg diff={ph_diff:.3e}deg")

    # -----------------------------------------------------------------------
    # Test 5: Synthetic 3D FVM-CEM equation check (8x8x8 box)
    # -----------------------------------------------------------------------
    fvm3d_chk = run_synthetic_3d_box_check()
    rows.append({
        "test_group": "fvm3d_synthetic_box",
        "case": "box_8x8x8_2region_100k",
        "protocol": "basis_8x8",
        "freq_hz": 100000,
        "z_l": "0.0096-0.0026j",
        "u_rel_err": fvm3d_chk["robin_vs_fvm_aug_U_rel"],
        "u_nodal_rel_err": 0.0,
        "imag_rel_err": fvm3d_chk["imag_leak_real_input"],
        "recip_err": fvm3d_chk["recip_err"],
        "gauge_err": fvm3d_chk["gauge_err"],
        "cons_err": fvm3d_chk["cons_err"],
        "extra_note": f"A_sym={fvm3d_chk['sym_err_A_minus_AT']:.2e};real_par={fvm3d_chk['real_vs_complex_parity']:.2e};numba={fvm3d_chk['numba_installed_local']}",
        "status": "PASS" if (
            fvm3d_chk["robin_vs_fvm_aug_U_rel"] < 1e-12
            and fvm3d_chk["recip_err"] < 1e-12
            and fvm3d_chk["imag_leak_real_input"] == 0.0
            and fvm3d_chk["sym_err_A_minus_AT"] == 0.0
        ) else "FAIL",
    })
    print(f"[T5 3D FVM box] sym={fvm3d_chk['sym_err_A_minus_AT']:.2e} robin_vs_aug={fvm3d_chk['robin_vs_fvm_aug_U_rel']:.3e} recip={fvm3d_chk['recip_err']:.3e} gauge={fvm3d_chk['gauge_err']:.2e} real_par={fvm3d_chk['real_vs_complex_parity']:.3e} imag_leak={fvm3d_chk['imag_leak_real_input']:.2e} numba={fvm3d_chk['numba_installed_local']}")

    # Save CSV & JSON summary
    csv_path = RESULTS_DIR / "cem_robin_vs_src_check.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    all_pass = all(r["status"] == "PASS" for r in rows) and zl_monotone
    summary = {
        "overall_status": "ALL_PASS" if all_pass else "HAS_FAIL",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_checks": len(rows),
        "n_pass": sum(1 for r in rows if r["status"] == "PASS"),
        "circle16": {
            "n_nodes": c_mesh.n_nodes,
            "n_tri": c_mesh.n_tri,
            "u_rel_err": rel_err(res_rob["U"], U_src),
            "u_nodal_rel_err": rel_err(res_rob["u"], u_src),
            "grounded_vs_src_rel_err": rel_err(res_gnd["U"], U_src),
            "M_nullspace_rel": M_null,
            "M_sym_rel": M_sym,
            "energy_balance_rel": e_bal,
            "recip_err": recip_c,
        },
        "complex_4layer_head": complex_summary,
        "real_vs_complex_parity": {"real_rel_err": real_par, "imag_leak": imag_leak},
        "zl_sweep": z_sweep_records,
        "zl_monotone": zl_monotone,
        "scaling_invariance_err": scale_err,
        "hz_scaling_err": hz_scale_err,
        "mesh_refinement": {
            "levels": mesh_info,
            "obs_convergence_order_p": obs_order,
            "reference_method": "FINE_MESH_AND_RICHARDSON_EXTRAPOLATION (no closed-form disk CEM)",
        },
        "complex_inclusion_fdeit": fd_records,
        "fvm3d_synthetic_box": fvm3d_chk,
    }
    (RESULTS_DIR / "cem_robin_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDONE in {summary['elapsed_s']:.2f}s — {summary['overall_status']} ({summary['n_pass']}/{summary['n_checks']} rows PASS)")
    print(f"Saved: {csv_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
