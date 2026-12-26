"""Step 0: Probe pyEIT 1.2.4 protocol, mesh deformation, Jacobian, and forward solve timing."""
from __future__ import annotations

import inspect
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pyeit
import pyeit.eit.protocol as protocol_mod
from pyeit.eit.fem import EITForward
from pyeit.eit import jac as jac_mod
from pyeit.mesh import PyEITMesh

from src.sim_pyeit import build_mesh, build_protocol, solve_frame


def signed_tri_areas(node: np.ndarray, elem: np.ndarray) -> np.ndarray:
    p0 = node[elem[:, 0]]
    p1 = node[elem[:, 1]]
    p2 = node[elem[:, 2]]
    return 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"pyeit version: {getattr(pyeit, '__version__', 'UNKNOWN')}")
    print(f"numpy version: {np.__version__}")
    print("\n--- protocol.create signature ---")
    print(inspect.signature(protocol_mod.create))
    print("\n--- protocol.create source ---")
    print(inspect.getsource(protocol_mod.create))

    print("\n--- Protocols on n_el=16, step_meas=1, parser_meas='std' ---")
    for d in [1, 2, 3, 4, 6, 8]:
        proto = protocol_mod.create(n_el=16, dist_exc=d, step_meas=1, parser_meas="std")
        ex = np.asarray(proto.ex_mat)
        meas = np.asarray(proto.meas_mat)
        # Check unique unordered pairs of excitation electrodes
        unordered = {tuple(sorted((int(a), int(b)))) for a, b in ex}
        ordered = {(int(a), int(b)) for a, b in ex}
        # Channels per excitation
        n_per_ex = meas.shape[0] // ex.shape[0] if ex.shape[0] else 0
        # Check how many meas rows reference an excitation electrode
        exc_hits = 0
        for i in range(ex.shape[0]):
            e0, e1 = ex[i]
            block = meas[i * n_per_ex : (i + 1) * n_per_ex]
            if np.any(block == e0) or np.any(block == e1):
                exc_hits += 1
        print(
            f"dist_exc={d}: ex_mat={ex.shape} (ordered_uniq={len(ordered)}, unordered_uniq={len(unordered)}), "
            f"meas_mat={meas.shape}, n_meas_total={meas.shape[0]}, per_ex={n_per_ex}, "
            f"keep_mask={proto.keep_ba.shape}, keep_sum={int(np.sum(proto.keep_ba))}, "
            f"exc_hits_in_meas={exc_hits}, ex[:3]={ex[:3].tolist()}, ex[8:11]={ex[8:11].tolist()}"
        )
        # Verify whether row i and row i+8 are exact anti-parallel duplicates when d=8
        if d == 8:
            same_antip = all(ex[i, 0] == ex[i + 8, 1] and ex[i, 1] == ex[i + 8, 0] for i in range(8))
            print(f"  d=8 anti-parallel pair check (i vs i+8): {same_antip}")

    print("\n--- EITForward methods ---")
    print([m for m in dir(EITForward) if not m.startswith("__")])
    print("solve_eig/compute_jac:", inspect.signature(EITForward.compute_jac))

    print("\n--- Mesh & timing benchmark ---")
    for n_layer in [8, 10, 12, 14]:
        t0 = time.perf_counter()
        mesh = build_mesh(n_el=16, n_layer=n_layer, perm_init=1.0, n_fan=8)
        t_mesh = (time.perf_counter() - t0) * 1000.0
        proto = build_protocol(n_el=16, dist_exc=1, step_meas=1, parser_meas="std")
        fwd = EITForward(mesh, proto)
        areas = signed_tri_areas(mesh.node, mesh.element)
        # Check boundary angular resolution
        el_angles = np.degrees(np.arctan2(mesh.node[mesh.el_pos, 1], mesh.node[mesh.el_pos, 0]))
        el_angles_mod = np.mod(el_angles, 360.0)
        # Radial centroids
        c = mesh.node[mesh.element].mean(axis=1)
        rc = np.hypot(c[:, 0], c[:, 1])
        sec = (np.floor(np.mod(np.degrees(np.arctan2(c[:, 1], c[:, 0])), 360.0) / 45.0).astype(int)) % 8
        # Check CSF bands
        bands = {}
        for label, rlo, rhi in [("[0.70,0.78)", 0.70, 0.78), ("[0.71,0.75)", 0.71, 0.75), ("[0.72,0.76)", 0.72, 0.76), ("[0.78,1.00]", 0.78, 1.01)]:
            m = (rc >= rlo) & (rc < rhi)
            sec_counts = [int(np.sum(m & (sec == s))) for s in range(8)]
            bands[label] = (int(np.sum(m)), min(sec_counts), max(sec_counts))

        # Benchmark 20 solves (skip 1 warmup)
        _ = solve_frame(fwd, np.full(mesh.n_elems, 0.107))
        t1 = time.perf_counter()
        n_rep = 10 if n_layer <= 12 else 5
        for _ in range(n_rep):
            _ = solve_frame(fwd, np.full(mesh.n_elems, 0.107))
        t_solve = (time.perf_counter() - t1) * 1000.0 / n_rep

        # Benchmark compute_jac
        t2 = time.perf_counter()
        J, v0 = fwd.compute_jac()
        t_jac = (time.perf_counter() - t2) * 1000.0

        print(
            f"n_layer={n_layer:2d}: nodes={mesh.n_nodes:4d}, elems={mesh.n_elems:4d}, "
            f"min_area={areas.min():.6e}, max_neg={int(np.sum(areas <= 0))}, "
            f"mesh={t_mesh:.1f}ms, solve={t_solve:.2f}ms/fr, jac={t_jac:.1f}ms, J.shape={J.shape}"
        )
        for bl, (cnt, smin, smax) in bands.items():
            print(f"    band {bl}: total={cnt:4d}, sector_min={smin:3d}, sector_max={smax:3d}")
        if n_layer == 10:
            print(f"    el_pos angles (deg): {[round(float(a), 2) for a in el_angles_mod]}")
            # Verify electrode radius and boundary node count
            rn = np.hypot(mesh.node[:, 0], mesh.node[:, 1])
            bnd_mask = rn > 0.999
            print(f"    boundary nodes (r>0.999): {int(np.sum(bnd_mask))}, spacing={360.0/int(np.sum(bnd_mask)):.3f} deg")
            # Check inner ring radii distribution
            print(f"    unique node radii (rounded 3dp, count={len(np.unique(np.round(rn,3)))}): {np.unique(np.round(rn,3))[:15].tolist()}")
            # Check triangle quality when rotating boundary electrodes with smooth angular warp
            th_el_orig = np.unwrap(np.arctan2(mesh.node[mesh.el_pos, 1], mesh.node[mesh.el_pos, 0]))
            print(f"    el_pos raw diff deg: {[round(float(x), 2) for x in np.diff(np.mod(el_angles, 360.0))]}")
            print(f"    el_pos[0..3]={mesh.el_pos[:4].tolist()}, r={np.hypot(mesh.node[mesh.el_pos,0], mesh.node[mesh.el_pos,1])[:4].tolist()}")

    print("\n--- Elliptical & angular warp sanity check (n_layer=10) ---")
    mesh = build_mesh(n_el=16, n_layer=10, perm_init=1.0, n_fan=8)
    areas_base = signed_tri_areas(mesh.node, mesh.element)
    for ratio in [1.05, 1.15, 1.25]:
        s = np.sqrt(ratio)
        node_e = mesh.node.copy()
        node_e[:, 0] *= s
        node_e[:, 1] /= s
        ae = signed_tri_areas(node_e, mesh.element)
        print(f"  ellipse a/b={ratio:.2f}: s={s:.4f}, area_ratio_mean={ae.mean()/areas_base.mean():.6f}, min_area={ae.min():.6e}, neg={int(np.sum(ae<=0))}")

    # Test smooth angular shift of all boundary nodes (interp from electrode angle shifts)
    from src.sim_pyeit import apply_electrode_rotation
    for ddeg in [1.5, 2.25, 3.0, 5.0]:
        # Only electrode nodes shifted (sim_pyeit style)
        rng = np.random.default_rng(42)
        jit = rng.uniform(-ddeg, ddeg, size=16)
        node_j = apply_electrode_rotation(mesh.node, mesh.el_pos, jit)
        aj = signed_tri_areas(node_j, mesh.element)
        # Smoothly warped interior+boundary (r-weighted angular shift interpolated periodically)
        el_th = np.mod(np.arctan2(mesh.node[mesh.el_pos, 1], mesh.node[mesh.el_pos, 0]), 2 * np.pi)
        order = np.argsort(el_th)
        el_th_s = el_th[order]
        jit_s = np.deg2rad(jit[order])
        rn = np.hypot(mesh.node[:, 0], mesh.node[:, 1])
        tn = np.mod(np.arctan2(mesh.node[:, 1], mesh.node[:, 0]), 2 * np.pi)
        th_ext = np.concatenate([el_th_s[-1:] - 2 * np.pi, el_th_s, el_th_s[:1] + 2 * np.pi])
        j_ext = np.concatenate([jit_s[-1:], jit_s, jit_s[:1]])
        dth_node = np.interp(tn, th_ext, j_ext) * (rn ** 2)
        c, s_ = np.cos(dth_node), np.sin(dth_node)
        node_w = mesh.node.copy()
        node_w[:, 0] = c * mesh.node[:, 0] - s_ * mesh.node[:, 1]
        node_w[:, 1] = s_ * mesh.node[:, 0] + c * mesh.node[:, 1]
        aw = signed_tri_areas(node_w, mesh.element)
        print(f"  jitter ±{ddeg:.2f} deg: el_only neg={int(np.sum(aj<=0))} (min={aj.min():.2e}); smooth_warp neg={int(np.sum(aw<=0))} (min={aw.min():.2e})")


if __name__ == "__main__":
    main()
