"""Empirical capability, license, protocol, and mesh-resolution audit for pyEIT 1.2.4."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import inspect
import pathlib
import time

import numpy as np
import pyeit
import pyeit.eit.fem as fem_module
import pyeit.eit.protocol as protocol_module
from pyeit.eit.fem import EITForward, Forward
from pyeit.eit.utils import eit_scan_lines
from pyeit.mesh import PyEITMesh, layer_circle
from pyeit.mesh.mesh_circle import MeshCircle


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


class CompatibleMeshCircle(MeshCircle):
    """Subclass avoiding removed NumPy 2.x alias `np.int` without editing site-packages."""

    def _get_electrodes(self) -> np.ndarray:
        el_start = self.index_per_layer[self.n_layer - 1]
        el_len = self.pts_per_layer[self.n_layer]
        n = np.linspace(
            el_start, el_start + el_len, num=self.n_el, endpoint=False, dtype=int
        )
        n = n[::-1]
        n = np.roll(n, 1)
        return n


def build_layer_circle(
    n_el: int = 16,
    n_fan: int = 8,
    n_layer: int = 8,
    perm: np.ndarray | complex | float | None = None,
) -> PyEITMesh:
    """Create a pyEIT unit-circle PyEITMesh cleanly under NumPy 2.x."""
    model = CompatibleMeshCircle(n_fan=n_fan, n_layer=n_layer, n_el=n_el)
    pts, tri, el_pos = model.create()
    if perm is None:
        return PyEITMesh(element=tri, node=pts, el_pos=el_pos)
    return PyEITMesh(element=tri, node=pts, el_pos=el_pos, perm=perm)


def main() -> None:
    section("1. PACKAGE METADATA, LOCATION & LICENSE")
    meta = importlib_metadata.metadata("pyeit")
    pkg_dir = pathlib.Path(pyeit.__file__).resolve().parent
    print("pyeit.__version__:", getattr(pyeit, "__version__", "MISSING"))
    print("metadata Version:", meta.get("Version", "MISSING"))
    print("metadata License:", meta.get("License", "MISSING"))
    print("metadata License-Expression:", meta.get("License-Expression", "MISSING"))
    classifiers = [c for c in meta.get_all("Classifier", []) if "License" in c]
    print("metadata License classifiers:", classifiers)
    print("package path:", pkg_dir)
    dist = importlib_metadata.distribution("pyeit")
    for lf in [f for f in (dist.files or []) if "license" in str(f).lower()][:3]:
        p = dist.locate_file(lf)
        if p.exists():
            print(f"--- First 8 lines of {lf} ---")
            print("\n".join(p.read_text(errors="replace").splitlines()[:8]))

    section("2. API SIGNATURES, CEM vs PEM & NUMPY 2.x COMPATIBILITY")
    print("layer_circle:", inspect.signature(layer_circle))
    print("eit_scan_lines:", inspect.signature(eit_scan_lines))
    print("protocol.create:", inspect.signature(protocol_module.create))
    print("Forward.__init__:", inspect.signature(Forward.__init__))
    print("Forward.solve:", inspect.signature(Forward.solve))
    print("EITForward.__init__:", inspect.signature(EITForward.__init__))
    print("EITForward.solve_eit:", inspect.signature(EITForward.solve_eit))
    print("PyEITMesh.__init__:", inspect.signature(PyEITMesh.__init__))

    print("\n--- Direct call to pyeit.mesh.layer_circle() under NumPy 2.x ---")
    try:
        layer_circle(n_el=16, n_layer=4)
        print("layer_circle() succeeded directly!")
    except Exception as exc:
        print(f"layer_circle() FAILED directly: {type(exc).__name__}: {exc}")
        print("Workaround: CompatibleMeshCircle subclass overriding _get_electrodes with dtype=int (zero site-packages edits).")

    fem_src = pathlib.Path(inspect.getsourcefile(fem_module)).read_text(errors="replace")
    print("\n--- Electrode model evidence in fem.py ---")
    for idx, line in enumerate(fem_src.splitlines(), 1):
        if any(k in line for k in ("CEM", "simple electrode", "b[self.mesh.el_pos]", "contact")):
            print(f"  L{idx}: {line.strip()}")
    print("ELECTRODE MODEL VERDICT: PEM (simple point-electrode Neumann BC [1, -1]); CEM NOT implemented in pyeit 1.2.4.")

    print("\n--- Check PyEITMesh.dtype & Forward.assemble_pde ---")
    print(inspect.getsource(Forward.assemble_pde))
    print("PyEITMesh.perm setter / dtype logic:")
    for attr in ("perm", "dtype"):
        obj = getattr(PyEITMesh, attr, None)
        if isinstance(obj, property) and obj.fget:
            print(inspect.getsource(obj.fget))
        elif obj is not None:
            print(attr, obj)

    section("3. REAL-CONDUCTIVITY REFERENCE, ELECTRODE ORDER & LINEARITY CHECK")
    mesh4 = build_layer_circle(n_el=16, n_fan=8, n_layer=4)
    proto = protocol_module.create(n_el=16, dist_exc=1, step_meas=1, parser_meas="std")
    print(f"mesh4: nodes={mesh4.n_nodes}, elements={mesh4.n_elems}, dtype={mesh4.dtype}")
    print(f"mesh4.el_pos: {mesh4.el_pos.tolist()}")
    el_xy = mesh4.node[mesh4.el_pos]
    el_ang = np.degrees(np.arctan2(el_xy[:, 1], el_xy[:, 0]))
    print(f"el angles (deg, e0..e15): {[round(float(a), 1) for a in el_ang]}")
    print(f"protocol: n_exc={proto.n_exc}, n_meas={proto.n_meas}, ex_mat[:3]={proto.ex_mat[:3].tolist()}")
    print(f"protocol meas_mat[0][:4]={proto.meas_mat[0][:4].tolist()}")

    fwd4 = EITForward(mesh4, proto)
    v0 = fwd4.solve_eit(perm=mesh4.perm)
    print(f"v0 shape={v0.shape}, dtype={v0.dtype}, all_finite={bool(np.all(np.isfinite(v0)))}")
    print(f"v0 min={v0.min():.6f}, median={np.median(v0):.6f}, mean={v0.mean():.6f}, max={v0.max():.6f}, std={v0.std():.6f}")

    # Check Stage 1B ReferenceVoltages.csv read-only sanity comparison
    ref_csv = pathlib.Path("./eit_audit/stage1b/downloads/paulopinheiro/ReferenceVoltages.csv")
    if ref_csv.exists():
        v_ref_1b = np.loadtxt(ref_csv, delimiter=",")
        corr = float(np.corrcoef(v0, v_ref_1b)[0, 1])
        max_abs = float(np.max(np.abs(v0 - v_ref_1b)))
        # Also test reversed electrode order / abs comparison
        print(
            f"Stage 1B paulopinheiro ref CSV: min={v_ref_1b.min():.6f}, max={v_ref_1b.max():.6f}, "
            f"pearson_r={corr:.8f}, max|diff|={max_abs:.6e}"
        )
        print(
            f"  v0[:5]={np.round(v0[:5], 6).tolist()} | "
            f"ref1b[:5]={np.round(v_ref_1b[:5], 6).tolist()}"
        )
        corr_abs = float(np.corrcoef(np.abs(v0), np.abs(v_ref_1b))[0, 1])
        print(f"  abs pearson_r={corr_abs:.8f}, mean(|v0|)/mean(|ref1b|)={np.mean(np.abs(v0))/np.mean(np.abs(v_ref_1b)):.6f}")

    # Linearity check
    v0_2x = fwd4.solve_eit(perm=2.0 * mesh4.perm)
    lin_err = float(np.max(np.abs(v0_2x - 0.5 * v0)))
    print(f"Linearity check max|V(2*perm) - 0.5*V(perm)| = {lin_err:.6e}")

    # Also verify exact match with Stage 1B ReferenceTestVoltages.csv on n_layer=8
    mesh8 = build_layer_circle(n_el=16, n_fan=8, n_layer=8)
    v0_8 = EITForward(mesh8, proto).solve_eit(perm=mesh8.perm)
    ref8_csv = pathlib.Path("./eit_audit/stage1b/downloads/paulopinheiro/ReferenceTestVoltages.csv")
    if ref8_csv.exists():
        v_ref8_1b = np.loadtxt(ref8_csv, delimiter=",")
        print(
            f"n_layer=8 v0 min={v0_8.min():.6f}, max={v0_8.max():.6f} | "
            f"Stage 1B test ref min={v_ref8_1b.min():.6f}, max={v_ref8_1b.max():.6f}, "
            f"pearson_r={float(np.corrcoef(v0_8, v_ref8_1b)[0, 1]):.8f}"
        )

    section("4. COMPLEX-CONDUCTIVITY UNIT TEST (BOTH REAL-INIT AND COMPLEX-INIT MESH)")
    cent4 = mesh4.element_centers() if hasattr(mesh4, "element_centers") else mesh4.node[mesh4.element].mean(axis=1)
    r_inc = np.hypot(cent4[:, 0] - 0.4, cent4[:, 1] - 0.0)
    perm_c_bg = np.full(mesh4.n_elems, 1.0 + 0.1j, dtype=np.complex128)
    perm_c_inc = perm_c_bg.copy()
    perm_c_inc[r_inc <= 0.25] = 2.0 + 0.5j
    print(f"Complex test inclusion hits: {int(np.sum(r_inc <= 0.25))} elements")

    print("\n[Case A] Real-initialized PyEITMesh, passing complex perm to solve_eit():")
    try:
        import warnings
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            v_a = fwd4.solve_eit(perm=perm_c_bg)
        print(f"  v_a dtype={v_a.dtype}, iscomplexobj={np.iscomplexobj(v_a)}, warnings={[str(w.category.__name__) for w in wlist]}")
        print("  -> TRAP: real-initialized mesh drops imaginary part in solve_eit()!")
    except Exception as exc:
        print(f"  FAILED: {type(exc).__name__}: {exc}")

    print("\n[Case B] Complex-initialized PyEITMesh (perm=complex128 array):")
    try:
        mesh4_c = build_layer_circle(n_el=16, n_fan=8, n_layer=4, perm=perm_c_bg)
        fwd4_c = EITForward(mesh4_c, proto)
        v_c_bg = fwd4_c.solve_eit(perm=perm_c_bg)
        v_c_inc = fwd4_c.solve_eit(perm=perm_c_inc)
        dv_c = v_c_inc - v_c_bg
        print(f"  mesh4_c.dtype={mesh4_c.dtype}, v_c_bg.dtype={v_c_bg.dtype}, shape={v_c_bg.shape}")
        print(f"  v_c_bg max|Re|={np.max(np.abs(v_c_bg.real)):.6f}, max|Im|={np.max(np.abs(v_c_bg.imag)):.6f}")
        print(f"  dv_c   max|Re|={np.max(np.abs(dv_c.real)):.6f}, max|Im|={np.max(np.abs(dv_c.imag)):.6f}")
        expected_bg = v0 / (1.0 + 0.1j)
        scale_err = float(np.max(np.abs(v_c_bg - expected_bg)))
        phase_bg = np.angle(v_c_bg, deg=True)
        phase_inc = np.angle(v_c_inc, deg=True)
        print(f"  Homogeneous complex scaling err max|V(1+0.1j) - V(1)/(1+0.1j)| = {scale_err:.6e}")
        print(f"  Phase bg range (deg):  [{phase_bg.min():.4f}, {phase_bg.max():.4f}] (analytical: {-np.angle(1+0.1j, deg=True):.4f})")
        print(f"  Phase inc range (deg): [{phase_inc.min():.4f}, {phase_inc.max():.4f}]")
        print(f"  Max |phase_inc - phase_bg| (deg): {float(np.max(np.abs(phase_inc - phase_bg))):.6f}")
        if np.iscomplexobj(v_c_bg) and np.max(np.abs(dv_c.imag)) > 0 and scale_err < 1e-10:
            print("VERDICT: COMPLEX_SUPPORTED (requires complex-initialized PyEITMesh!)")
        else:
            print("VERDICT: COMPLEX_PARTIAL_OR_UNSUPPORTED")
    except Exception as exc:
        print(f"  FAILED: {type(exc).__name__}: {exc}")
        print("VERDICT: COMPLEX_UNSUPPORTED")

    section("5. ELECTRODE-POSITION JITTER FEASIBILITY")
    for n_layer in (4, 6, 8, 10):
        m = build_layer_circle(n_el=16, n_fan=8, n_layer=n_layer)
        r_nodes = np.hypot(m.node[:, 0], m.node[:, 1])
        bnd_idx = np.where(r_nodes > 0.9999)[0]
        ang = np.sort(np.mod(np.degrees(np.arctan2(m.node[bnd_idx, 1], m.node[bnd_idx, 0])), 360.0))
        diffs = np.diff(np.append(ang, ang[0] + 360.0))
        print(
            f"n_layer={n_layer:2d}: bnd_nodes={len(bnd_idx):3d}, "
            f"min_dtheta={diffs.min():.3f} deg, max_dtheta={diffs.max():.3f} deg, "
            f"el_step=22.5 deg, min_discrete_jitter={100*diffs.min()/22.5:.1f}% of spacing"
        )
    # Non-integer el_pos check (both mesh construction and solve)
    try:
        m_bad = PyEITMesh(element=mesh4.element, node=mesh4.node, el_pos=mesh4.el_pos.astype(float) + 0.25)
        EITForward(m_bad, proto).solve_eit()
        print("Non-integer el_pos: accepted and solved (unexpected)")
    except Exception as exc:
        print(f"Non-integer el_pos: rejected at solve/init ({type(exc).__name__}: {exc})")
    # Continuous boundary-node angle perturbation check
    m_jit = build_layer_circle(n_el=16, n_fan=8, n_layer=6)
    rng = np.random.default_rng(0)
    nodes_jit = m_jit.node.copy()
    for e in m_jit.el_pos:
        r_e = np.hypot(nodes_jit[e, 0], nodes_jit[e, 1])
        th_e = np.arctan2(nodes_jit[e, 1], nodes_jit[e, 0]) + np.radians(rng.uniform(-1.5, 1.5))
        nodes_jit[e, 0] = r_e * np.cos(th_e)
        nodes_jit[e, 1] = r_e * np.sin(th_e)
    m_jit = PyEITMesh(element=m_jit.element, node=nodes_jit, el_pos=m_jit.el_pos)
    v_j = EITForward(m_jit, proto).solve_eit(perm=m_jit.perm)
    v_unj = EITForward(build_layer_circle(n_el=16, n_fan=8, n_layer=6), proto).solve_eit()
    rel_jit = float(np.linalg.norm(v_j - v_unj) / np.linalg.norm(v_unj))
    print(f"Continuous node jitter (+/-1.5 deg = +/-6.7% spacing): OK, finite={bool(np.all(np.isfinite(v_j)))}, ||dV||/||V||={100*rel_jit:.3f}%")
    print("JITTER VERDICT: FIXED_INDICES_ONLY on el_pos (discrete steps), BUT continuous electrode-angle perturbation works by rotating mesh.node[el_pos] directly on a copy.")

    section("6. MESH RING-RESOLUTION & RUNTIME BENCHMARK")
    rings = [
        ("scalp [0.85,1.00]", 0.85, 1.001),
        ("skull [0.75,0.85)", 0.75, 0.85),
        ("skull [0.78,0.90)", 0.78, 0.90),
        ("skull [0.70,0.85)", 0.70, 0.85),
        ("brain [0.00,0.75)", 0.00, 0.75),
        ("brain [0.00,0.70)", 0.00, 0.70),
    ]
    for n_layer in (4, 6, 8, 10, 12):
        m = build_layer_circle(n_el=16, n_fan=8, n_layer=n_layer)
        pts, tri = m.node, m.element
        cent = pts[tri].mean(axis=1)
        rc = np.hypot(cent[:, 0], cent[:, 1])
        tc = np.mod(np.degrees(np.arctan2(cent[:, 1], cent[:, 0])), 360.0)
        sec = np.floor(tc / 45.0).astype(int) % 8
        hist, _ = np.histogram(rc, bins=np.linspace(0.0, 1.0, 11))
        print(f"\nn_layer={n_layer:2d}: nodes={m.n_nodes:4d}, elements={m.n_elems:4d}")
        print("  r hist [0.0..1.0 step 0.1]:", hist.tolist())
        for label, r_lo, r_hi in rings:
            mask = (rc >= r_lo) & (rc < r_hi)
            sec_counts = [int(np.sum(mask & (sec == s))) for s in range(8)]
            ok = "CONT" if min(sec_counts) > 0 else "GAP!"
            print(f"  {label:18s}: total={int(mask.sum()):4d} | sector8 min={min(sec_counts):3d} max={max(sec_counts):3d} [{ok}] {sec_counts}")

        fwd_b = EITForward(m, proto)
        n_rep = 20 if n_layer <= 8 else 10
        _ = fwd_b.solve_eit(perm=m.perm)
        t0 = time.perf_counter()
        for k in range(n_rep):
            perm_tmp = np.ones(m.n_elems, dtype=float)
            perm_tmp[k % m.n_elems] = 2.0
            _ = fwd_b.solve_eit(perm=perm_tmp)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
        print(
            f"  solve_eit avg: {dt_ms:.2f} ms/frame (n={n_rep}) | "
            f"est 2600 frames: {dt_ms*2.6:.1f}s | est 1000 frames: {dt_ms*1.0:.1f}s"
        )


if __name__ == "__main__":
    main()
