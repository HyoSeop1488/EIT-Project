"""Exact complex128 2D Complete Electrode Model (CEM) FEM Solver.

Time-harmonic convention: exp(+j * omega * t), matching Gabriel (1996c) Eq. (4):
    eps*(omega) = eps_r - j * sigma / (omega * eps0)
    gamma(omega) = j * omega * eps0 * eps*(omega) = sigma(omega) + j * omega * eps0 * eps_r(omega)
    z_l(omega)   = r_l + j * x_l(omega)   (capacitive skin-electrode interface has x_l < 0)

Reuses CEMMesh and protocol builders read-only from stage3b_explore_cem/scripts/cem_fem.py.
Symmetric complex saddle-point matrix K (K == K.T, NOT Hermitian) preserves exact
complex electromagnetic reciprocity: U(inj=(a,b), meas=(c,d)) == U(inj=(c,d), meas=(a,b)).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
AUDIT_DIR = EXP_DIR.parent
CEM_SCRIPTS = AUDIT_DIR / "stage3b_explore_cem" / "scripts"
TINYGN_SCRIPTS = AUDIT_DIR / "stage3b_explore_tinygn" / "scripts"

if str(CEM_SCRIPTS) not in sys.path:
    sys.path.append(str(CEM_SCRIPTS))
if str(TINYGN_SCRIPTS) not in sys.path:
    sys.path.append(str(TINYGN_SCRIPTS))

from cem_fem import (  # noqa: E402
    CEMForward,
    CEMMesh,
    build_cem_protocols,
    build_head_mesh,
    extract_voltages,
    head_conductivity,
    touching_electrode_mask,
)
from step0_probe import build_jittered_head_mesh  # noqa: E402

EPS0 = 8.8541878128e-12


def admittivity(sigma: np.ndarray | float, eps_r: np.ndarray | float, freq_hz: float):
    """Return complex admittivity gamma = sigma + j * omega * eps0 * eps_r [S/m]."""
    w = 2.0 * np.pi * float(freq_hz)
    return np.asarray(sigma, dtype=np.float64) + 1j * w * EPS0 * np.asarray(eps_r, dtype=np.float64)


class ComplexCEMForward:
    """Precomputed-sparsity exact complex128 2D CEM solver."""

    def __init__(self, mesh: CEMMesh):
        self.mesh = mesh
        self.N = mesh.n_nodes
        self.L = mesh.n_el
        self.dim = self.N + self.L + 1

        elem = mesh.element
        area = mesh.tri_area
        gb = mesh.grad_b
        gc = mesh.grad_c
        ke_unit = area[:, None, None] * (
            gb[:, :, None] * gb[:, None, :] + gc[:, :, None] * gc[:, None, :]
        )
        self._tri_rows = np.broadcast_to(elem[:, :, None], (mesh.n_tri, 3, 3)).reshape(-1)
        self._tri_cols = np.broadcast_to(elem[:, None, :], (mesh.n_tri, 3, 3)).reshape(-1)
        self._ke_unit_flat = ke_unit.reshape(mesh.n_tri, 9)

        # Precompute boundary electrode sparsity entries (scaled later by 1/z_l)
        br: List[int] = []
        bc: List[int] = []
        bv_unit: List[float] = []
        b_el_idx: List[int] = []
        for l in range(self.L):
            u_l = self.N + l
            edges = self.mesh.el_edges[l]
            lens = self.mesh.el_edge_len[l]
            for (i_n, j_n), h in zip(edges, lens):
                i_n = int(i_n)
                j_n = int(j_n)
                h = float(h)
                c_diag = h / 3.0
                c_off = h / 6.0
                br.extend([i_n, j_n, i_n, j_n])
                bc.extend([i_n, j_n, j_n, i_n])
                bv_unit.extend([c_diag, c_diag, c_off, c_off])
                b_el_idx.extend([l, l, l, l])
                c_ne = -0.5 * h
                br.extend([i_n, j_n, u_l, u_l])
                bc.extend([u_l, u_l, i_n, j_n])
                bv_unit.extend([c_ne, c_ne, c_ne, c_ne])
                b_el_idx.extend([l, l, l, l])
            br.append(u_l)
            bc.append(u_l)
            bv_unit.append(float(self.mesh.el_total_len[l]))
            b_el_idx.append(l)

        self._bnd_r = np.asarray(br, dtype=np.int64)
        self._bnd_c = np.asarray(bc, dtype=np.int64)
        self._bnd_v_unit = np.asarray(bv_unit, dtype=np.float64)
        self._bnd_el = np.asarray(b_el_idx, dtype=np.int64)

        g_idx = self.dim - 1
        u_idx = np.arange(self.N, self.N + self.L, dtype=np.int64)
        self._gauge_r = np.concatenate([u_idx, np.full(self.L, g_idx, dtype=np.int64)])
        self._gauge_c = np.concatenate([np.full(self.L, g_idx, dtype=np.int64), u_idx])
        self._gauge_v = np.ones(2 * self.L, dtype=np.complex128)

        self._all_r = np.concatenate([self._tri_rows, self._bnd_r, self._gauge_r])
        self._all_c = np.concatenate([self._tri_cols, self._bnd_c, self._gauge_c])

        rhs = np.zeros((self.dim, self.L), dtype=np.complex128)
        rhs[self.N:self.N + self.L, :] = np.eye(self.L, dtype=np.complex128) - 1.0 / self.L
        self._rhs_basis = rhs

    def assemble(self, gamma: np.ndarray, z_el: np.ndarray | complex | float) -> sparse.csc_matrix:
        g = np.asarray(gamma, dtype=np.complex128)
        if g.shape != (self.mesh.n_tri,):
            raise ValueError(f"gamma shape {g.shape} != ({self.mesh.n_tri},)")
        if np.any(np.real(g) <= 0.0):
            raise ValueError("Re(gamma) must be strictly positive")

        if np.isscalar(z_el):
            z = np.full(self.L, complex(z_el), dtype=np.complex128)
        else:
            z = np.asarray(z_el, dtype=np.complex128)
            if z.shape != (self.L,):
                raise ValueError(f"z_el shape {z.shape} != ({self.L},)")
        if np.any(np.real(z) <= 0.0):
            raise ValueError("Re(z_el) must be strictly positive")

        int_vals = (self._ke_unit_flat * g[:, None]).reshape(-1)
        inv_z = 1.0 / z
        bnd_vals = self._bnd_v_unit * inv_z[self._bnd_el]
        vals = np.concatenate([int_vals, bnd_vals, self._gauge_v])
        return sparse.csc_matrix((vals, (self._all_r, self._all_c)), shape=(self.dim, self.dim))

    def solve_basis(self, gamma: np.ndarray, z_el: np.ndarray | complex | float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        K = self.assemble(gamma, z_el)
        lu = splu(K)
        sol = lu.solve(self._rhs_basis)
        return sol[:self.N, :], sol[self.N:self.N + self.L, :], sol[self.dim - 1, :]

    def solve_bipolar(
        self,
        gamma: np.ndarray,
        z_el: np.ndarray | complex | float,
        a: int,
        b: int,
        current: complex = 1.0 + 0.0j,
    ) -> Tuple[np.ndarray, np.ndarray, complex]:
        K = self.assemble(gamma, z_el)
        rhs = np.zeros(self.dim, dtype=np.complex128)
        rhs[self.N + a] = current
        rhs[self.N + b] = -current
        sol = splu(K).solve(rhs)
        return sol[:self.N], sol[self.N:self.N + self.L], complex(sol[self.dim - 1])


def verify_complex_cem() -> Dict[str, Dict[str, float]]:
    """Verify real parity, complex reciprocity, gauge zero-sum, and bipolar parity."""
    protos = build_cem_protocols(16)
    pairs_hyb = protos["hybrid_full"]
    results: Dict[str, Dict[str, float]] = {}

    # Non-uniform complex capacitive contact impedances (physical Yang 2017 scale)
    rng = np.random.default_rng(42)
    z_het_complex = np.linspace(0.008, 0.080, 16) - 1j * np.linspace(0.002, 0.060, 16)
    z_het_real = np.linspace(0.008, 0.080, 16)

    configs = [
        ("thick_coarse", False, 0.72, 0.76, 0.85),
        ("thick_fine", True, 0.72, 0.76, 0.85),
        ("thin_coarse", False, 0.79, 0.83, 0.92),
        ("thin_fine", True, 0.79, 0.83, 0.92),
    ]
    for name, fine, rb, rc, rs in configs:
        m = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=fine, r_brain=rb, r_csf=rc, r_skull=rs)
        fwd_r = CEMForward(m)
        fwd_c = ComplexCEMForward(m)

        # 1. Real-limit parity (eps_r = 0, Im(z_l) = 0)
        sig_bg = head_conductivity(m, "4layer")
        _, U_real, _ = fwd_r.solve_basis(sig_bg, z_het_real)
        _, U_cplx_r, _ = fwd_c.solve_basis(sig_bg + 0j, z_het_real + 0j)
        real_err = float(np.max(np.abs(U_real - U_cplx_r)) / np.max(np.abs(U_real)))
        imag_leak = float(np.max(np.abs(np.imag(U_cplx_r))) / np.max(np.abs(U_real)))

        # 2. Complex heterogeneous 4-layer head @ 100 kHz with random perturbation
        sig_map = {0: 0.08185, 1: 2.00000, 2: 0.02079, 3: 0.36185}
        er_map = {0: 2107.6, 1: 109.0, 2: 227.6, 3: 8089.1}
        sig = np.array([sig_map[int(r)] for r in m.tri_region], dtype=np.float64)
        er = np.array([er_map[int(r)] for r in m.tri_region], dtype=np.float64)
        # Add an asymmetric high-eps inclusion inside brain
        d2 = (m.tri_centroid[:, 0] - 0.025) ** 2 + (m.tri_centroid[:, 1] + 0.015) ** 2
        inc = (d2 <= 0.018 ** 2) & (m.tri_region == 0)
        sig[inc] = 0.375
        er[inc] = 5000.0
        gam = admittivity(sig, er, 1e5)

        _, U_c, _ = fwd_c.solve_basis(gam, z_het_complex)
        v_c = extract_voltages(U_c, pairs_hyb)

        # Zero-sum complex gauge check (for every bipolar injection)
        gauge_max = 0.0
        for a, b in [(0, 1), (3, 9), (7, 15)]:
            u_ab = U_c[:, a] - U_c[:, b]
            gauge_max = max(gauge_max, float(np.abs(np.sum(u_ab))))

        # Exact complex electromagnetic reciprocity on 30 random non-overlapping 4-tuples
        rec_max = 0.0
        for _ in range(30):
            abcd = rng.choice(16, size=4, replace=False)
            a, b, c, d = (int(x) for x in abcd)
            v_fwd = (U_c[c, a] - U_c[c, b]) - (U_c[d, a] - U_c[d, b])
            v_rev = (U_c[a, c] - U_c[a, d]) - (U_c[b, c] - U_c[b, d])
            rec_max = max(rec_max, float(np.abs(v_fwd - v_rev) / max(np.abs(v_fwd), 1e-15)))

        # Direct bipolar solve parity vs basis superposition
        _, u_dir, _ = fwd_c.solve_bipolar(gam, z_het_complex, 2, 8)
        u_sup = U_c[:, 2] - U_c[:, 8]
        bip_err = float(np.max(np.abs(u_dir - u_sup)) / np.max(np.abs(u_sup)))

        results[name] = {
            "n_nodes": m.n_nodes,
            "n_tri": m.n_tri,
            "real_parity_rel_err": real_err,
            "imag_leak_rel": imag_leak,
            "gauge_sum_max": gauge_max,
            "complex_reciprocity_rel_err": rec_max,
            "bipolar_parity_rel_err": bip_err,
            "v_imag_to_real_ratio": float(np.linalg.norm(np.imag(v_c)) / np.linalg.norm(np.real(v_c))),
        }
    return results


if __name__ == "__main__":
    import json
    log_path = EXP_DIR / "logs" / "step1_complex_cem_verify.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    res = verify_complex_cem()
    lines = ["=== STEP 1: COMPLEX128 2D CEM SOLVER VERIFICATION ==="]
    all_ok = True
    for name, d in res.items():
        ok = (
            d["real_parity_rel_err"] < 1e-13
            and d["gauge_sum_max"] < 1e-12
            and d["complex_reciprocity_rel_err"] < 1e-12
            and d["bipolar_parity_rel_err"] < 1e-12
        )
        all_ok &= ok
        lines.append(
            f"  {name:14s} (nodes={d['n_nodes']:4d}, tri={d['n_tri']:4d}): "
            f"real_err={d['real_parity_rel_err']:.2e}, imag_leak={d['imag_leak_rel']:.2e}, "
            f"gauge={d['gauge_sum_max']:.2e}, recip={d['complex_reciprocity_rel_err']:.2e}, "
            f"bip={d['bipolar_parity_rel_err']:.2e}, |Im|/|Re|={d['v_imag_to_real_ratio']:.4f} "
            f"[{'PASS' if ok else 'FAIL'}]"
        )
    lines.append(f"OVERALL: {'ALL_PASS' if all_ok else 'FAIL'}")
    out = "\n".join(lines)
    print(out)
    log_path.write_text(out + "\n")
    (EXP_DIR / "results" / "step1_cem_verify.json").write_text(json.dumps(res, indent=2) + "\n")
    if not all_ok:
        raise SystemExit(1)
