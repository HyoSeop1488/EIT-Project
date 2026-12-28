"""Step 0: Preflight checks for Opsi C — equivariance, FD grads, footprint & timing probe."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from opsiC_common import (
    HeadSpec,
    SharedEquivCircCNN,
    build_parametric_head_mesh,
    head_bg_admittivities,
    load_dielectric_config,
    verify_shared_circcnn,
)
from src.cem_2d import ComplexCEMForward, extract_voltages
from src.protocols import build_protocol_pairs


def main():
    (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    checks = verify_shared_circcnn(eps=1e-6)
    lines = ["=== Opsi C Step 0 Preflight & Timing Probe ==="]
    lines.append(f"Equivariance:")
    for k in ("eq_bin_1el", "eq_2cls_1el", "eq_s8_2el", "eq_xy_1el", "eq_opp8_antipar"):
        lines.append(f"  {k:18s}: {checks[k]:.3e}")
        assert checks[k] < 1e-10, f"Equivariance fail: {k}={checks[k]}"
    lines.append(f"Central FD grad check (max across all params): {checks['max_fd_grad_rel']:.3e}")
    assert checks["max_fd_grad_rel"] < 1e-5, f"Grad check fail: {checks['max_fd_grad_rel']}"
    for k, v in checks["per_param_fd_grad_rel"].items():
        lines.append(f"  grad[{k:3s}]: {v:.3e}")

    for h in (8, 12):
        net = SharedEquivCircCNN(C_in=24, H1=h, H2=h, Hh=8, k=3, include_xy=True, seed=42)
        fp = net.footprint()
        lines.append(f"CircCNN_shared(H={h},Hh=8): 3head={fp['est_int8_bytes_3head']} B / {fp['macs_3head_worst']} MACs | "
                     f"4head={fp['est_int8_bytes_4head']} B / {fp['macs_4head_worst']} MACs [{fp['byte_scope']}]")
        assert fp["est_int8_bytes_4head"] <= 24576
        assert fp["macs_4head_worst"] <= 35000

    # Timing probe: 1 coarse solve, 1 fine solve, 1 CircCNN_shared epoch on 1800 samples
    diel = load_dielectric_config()
    h0 = HeadSpec("H0", "probe", 0.095, 0.081, 0.03, -0.02, 0.025, 0.015, 0.15, 0.09, 0.04, 0.12, -0.08, 0.0, fine=False)
    h0f = HeadSpec("H0f", "probe", 0.095, 0.081, 0.03, -0.02, 0.025, 0.015, 0.15, 0.09, 0.04, 0.12, -0.08, 0.0, fine=True)
    for sp, lbl in [(h0, "coarse"), (h0f, "fine")]:
        t0 = time.perf_counter()
        m = build_parametric_head_mesh(sp)
        fwd = ComplexCEMForward(m)
        g1, g2 = head_bg_admittivities(m, sp, diel)
        fwd.solve_basis(g1, diel["z1"])
        fwd.solve_basis(g2, diel["z2"])
        dt = time.perf_counter() - t0
        lines.append(f"2D CEM {lbl:6s} mesh ({m.n_nodes} nodes, {m.n_tri} tris) build+2 solves: {dt:.3f} s")

    rng = np.random.default_rng(42)
    X = rng.normal(size=(1800, 16, 24))
    yb = rng.integers(0, 2, size=1800)
    yc = np.where(yb == 1, rng.integers(0, 2, size=1800), -1)
    ys = np.where(yb == 1, rng.integers(0, 8, size=1800), -1)
    yxy = rng.uniform(-0.5, 0.5, size=(1800, 2))
    net8 = SharedEquivCircCNN(C_in=24, H1=8, H2=8, Hh=8, include_xy=True, seed=42)
    t0 = time.perf_counter()
    for start in range(0, 1800, 64):
        net8.loss_and_grads(X[start:start+64], yb[start:start+64], yc[start:start+64], ys[start:start+64], yxy[start:start+64])
    lines.append(f"CircCNN_shared(H=8) 1 epoch (1800 samples, bs=64): {time.perf_counter()-t0:.3f} s")

    txt = "\n".join(lines) + "\n"
    (OUT_DIR / "logs" / "step0_plan.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
