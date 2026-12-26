"""Phase 3A Step 5 — Verification Smoke Tests & Unit Checks.

Verifies:
  1. src.sim_pyeit: CompatibleMeshCircle (208 meas, n_layer=4), complex128 preserves .imag,
     complex perm on real-initialized mesh raises TypeError cleanly.
  2. src.features: F0/F1/F2/F3 finite outputs, exact dims (3/208/32/240), zero-norm safety.
  3. src.models + src.train_eval --smoke: exact numerical parity vs Stage 2B canonical table (< 1e-4).
  4. src.real_val: header/footer/Block-0 skip logic on a tiny synthetic mock (skips 592 MB CSV).
  5. Path & secret hygiene across src/, configs/, notebooks/colab_runner.ipynb.
  6. Notebook JSON validity & ast.parse syntax check for code cells.
  7. Confirm configs/dielectric_params.json dual-freq slots are all null / UNVERIFIED_NEEDS_LITERATURE.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from src.features import EXTRACTORS, build_fd_complex_features
from src.models import compute_footprint, forward_int8, load_int8_bundle
from src.real_val import (
    BLOCK_SAMPLES,
    N_ELEC,
    extract_block_features,
    fit_circle_ls,
    make_contiguous_seq_splits,
    make_strided_block_splits,
    parse_labels_csv,
)
from src.sim_pyeit import apply_electrode_rotation, build_mesh, build_protocol, solve_frame
from pyeit.eit.fem import EITForward

LOG_PATH = REPO_ROOT / "eit_audit/stage3a/logs/verify_phase3a.txt"
RESULTS_PATH = REPO_ROOT / "eit_audit/stage3a/results/phase3a_verification.json"


def main() -> None:
    lines: list[str] = []
    checks: dict[str, dict] = {}

    def log(msg: str) -> None:
        print(msg)
        lines.append(msg)

    # 1. src.sim_pyeit
    log("=== 1. UNIT TEST: src.sim_pyeit ===")
    proto = build_protocol(n_el=16, dist_exc=1, step_meas=1, parser_meas="std")
    mesh_r = build_mesh(n_el=16, n_layer=4, perm_init=1.0)
    fwd_r = EITForward(mesh_r, proto)
    v0 = solve_frame(fwd_r, np.ones(mesh_r.n_elems))
    assert v0.shape == (208,) and np.all(np.isfinite(v0))

    # Complex on real-initialized mesh must raise TypeError
    raised_on_complex_mismatch = False
    try:
        solve_frame(fwd_r, np.full(mesh_r.n_elems, 1.0 + 0.1j))
    except TypeError:
        raised_on_complex_mismatch = True
    assert raised_on_complex_mismatch, "Expected TypeError for complex perm on real mesh!"

    # Complex on complex-initialized mesh preserves .imag
    mesh_c = build_mesh(n_el=16, n_layer=4, perm_init=1.0 + 0.1j)
    fwd_c = EITForward(mesh_c, proto)
    p_c = np.full(mesh_c.n_elems, 1.0 + 0.1j, dtype=np.complex128)
    p_c[0:3] = 2.0 + 0.5j
    vc = solve_frame(fwd_c, p_c)
    assert np.iscomplexobj(vc) and float(np.max(np.abs(vc.imag))) > 0.0

    # Rotation helper check
    node_rot = apply_electrode_rotation(mesh_r.node, mesh_r.el_pos, 1.5)
    assert node_rot.shape == mesh_r.node.shape and not np.allclose(node_rot[mesh_r.el_pos], mesh_r.node[mesh_r.el_pos])

    checks["sim_pyeit"] = {
        "status": "PASS",
        "v0_shape": list(v0.shape),
        "complex_imag_max": float(np.max(np.abs(vc.imag))),
        "real_mesh_complex_guard": raised_on_complex_mismatch,
    }
    log(f"  PASS: v0={v0.shape}, complex max|Im|={checks['sim_pyeit']['complex_imag_max']:.6f}, guard={raised_on_complex_mismatch}")

    # 2. src.features
    log("\n=== 2. UNIT TEST: src.features ===")
    z0 = np.zeros((2, 208), dtype=np.float64)
    rng = np.random.default_rng(42)
    xr = rng.normal(0.0, 0.01, size=(5, 208))
    expected_dims = {"F0_norm": 3, "F1_dv_norm": 208, "F2_hankel_svd": 32, "F3_hybrid": 240}
    for fname, exp_d in expected_dims.items():
        f_zero = EXTRACTORS[fname](z0)
        f_rand = EXTRACTORS[fname](xr)
        assert f_zero.shape == (2, exp_d) and np.all(np.isfinite(f_zero))
        assert f_rand.shape == (5, exp_d) and np.all(np.isfinite(f_rand))
    fd_x = build_fd_complex_features(np.full((3, 208), 1.0 + 0.05j), np.full((3, 208), 1.05 + 0.15j))
    assert fd_x.shape == (3, 416) and np.all(np.isfinite(fd_x)) and float(np.max(np.abs(fd_x[:, 208:]))) > 0.0
    checks["features"] = {"status": "PASS", "dims": expected_dims, "fd_complex_dim": 416}
    log(f"  PASS: dims={expected_dims}, fd_complex_dim=416, zero-norm finite=True")

    # 3. src.models + src.train_eval --smoke parity check
    log("\n=== 3. PARITY TEST: src.train_eval --smoke vs Stage 2B Canonical ===")
    smoke_out = REPO_ROOT / "eit_audit/stage3a/smoke_out"
    cmd = [
        sys.executable, "-m", "src.train_eval",
        "--config", "configs/baseline_mvp.json",
        "--data-dir", "./eit_audit/stage2a/data",
        "--out-dir", str(smoke_out),
        "--mode", "both", "--device", "auto", "--smoke",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    log(proc.stdout.strip())

    smoke_json = json.loads((smoke_out / "smoke_summary.json").read_text(encoding="utf-8"))
    canon_df = pd.read_csv(REPO_ROOT / "eit_audit/stage3a/results/stage2b_reconciliation.csv")
    parity_rows = []
    max_diff = 0.0
    for r in smoke_json["results"]:
        ref = canon_df[(canon_df["mode"] == r["mode"]) & (canon_df["task"] == r["task"])].iloc[0]
        d40 = abs(float(r["int8_40dB"]) - float(ref["int8_40dB"]))
        d30 = abs(float(r["int8_30dB"]) - float(ref["int8_30dB"]))
        max_diff = max(max_diff, d40, d30)
        parity_rows.append({
            "mode": r["mode"], "task": r["task"], "metric": r["metric"],
            "smoke_40dB": round(r["int8_40dB"], 5), "canon_40dB": round(float(ref["int8_40dB"]), 5), "diff_40dB": d40,
            "smoke_30dB": round(r["int8_30dB"], 5), "canon_30dB": round(float(ref["int8_30dB"]), 5), "diff_30dB": d30,
        })
    assert max_diff < 1e-4, f"Parity diff exceeded 1e-4: {max_diff}"
    checks["train_eval_parity"] = {"status": "PASS", "max_abs_diff": max_diff, "rows": parity_rows}
    log(f"  PASS: max |diff| vs Stage 2B canonical = {max_diff:.2e} (< 1e-4)")

    # 4. src.real_val mock unit test (skips full 592 MB CSV for speed)
    log("\n=== 4. UNIT TEST: src.real_val (mock snippet; full 592 MB CSV skipped for speed) ===")
    with tempfile.TemporaryDirectory() as td:
        lbl_p = Path(td) / "labels.csv"
        lbl_p.write_text("500,300\n550,350\n600,400\nUnknown Circles:,0\n", encoding="utf-8")
        xy, skipped = parse_labels_csv(lbl_p)
        assert xy.shape == (3, 2) and skipped == 1

    mock_blk = np.full((N_ELEC, BLOCK_SAMPLES), 2000.0, dtype=np.float64)
    mock_blk[:, ::2] += 10.0
    freqs = np.fft.rfftfreq(BLOCK_SAMPLES, d=1.0 / 128.0)
    bmask = (freqs >= 9.75) & (freqs <= 10.25)
    rms, dft, sat = extract_block_features(mock_blk, bmask)
    assert rms.shape == (16,) and dft.shape == (16,) and sat.shape == (16,) and float(sat.sum()) == 0.0

    th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    cx, cy, r_m, r_s = fit_circle_ls(np.column_stack([100 + 50 * np.cos(th), 200 + 50 * np.sin(th)]))
    assert abs(cx - 100) < 1e-6 and abs(cy - 200) < 1e-6 and abs(r_m - 50) < 1e-6
    sp_st = make_strided_block_splits(100, n_splits=5, block_width=10)
    sp_co = make_contiguous_seq_splits(100, n_splits=5)
    assert len(sp_st) == 5 and len(sp_co) == 5
    checks["real_val"] = {"status": "PASS", "note": "Mock unit test only; full 592 MB CSV streaming skipped for speed"}
    log("  PASS: labels footer skip, block feature extraction, LS circle fit, CV splitters verified.")

    # 5. Path & secret hygiene scan
    log("\n=== 5. STATIC PATH & SECRET HYGIENE CHECK ===")
    scan_targets = list((REPO_ROOT / "src").glob("*.py")) + list((REPO_ROOT / "configs").glob("*.json")) + [REPO_ROOT / "notebooks/colab_runner.ipynb"]
    forbidden = ["/home/hyo_seop1488", "credentials.json", "kaggle.json", "KAGGLE_API_TOKEN", "KAGGLE_KEY"]
    # Note: colab_runner.ipynb markdown explicitly warns *not* to upload credentials.json
    hits = []
    for p in scan_targets:
        txt = p.read_text(encoding="utf-8")
        for pat in forbidden:
            if pat in txt:
                if p.name == "colab_runner.ipynb" and pat == "credentials.json" and "Never upload" in txt:
                    continue
                hits.append(f"{p.relative_to(REPO_ROOT)}: {pat}")
    assert not hits, f"Hygiene check failed: {hits}"
    checks["hygiene"] = {"status": "PASS", "files_scanned": len(scan_targets), "forbidden_hits": hits}
    log(f"  PASS: {len(scan_targets)} files scanned, 0 hardcoded /home/hyo_seop1488 paths, 0 secret leaks.")

    # 6. Notebook JSON & AST syntax check
    log("\n=== 6. NOTEBOOK VALIDATION: notebooks/colab_runner.ipynb ===")
    nb_path = REPO_ROOT / "notebooks/colab_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for i, c in enumerate(code_cells):
        cleaned = "\n".join(
            line for line in "".join(c["source"]).splitlines() if not line.lstrip().startswith(("!", "%"))
        )
        ast.parse(cleaned)
    checks["notebook"] = {"status": "PASS", "nbformat": nb["nbformat"], "code_cells_parsed": len(code_cells)}
    log(f"  PASS: valid nbformat=4 JSON, {len(code_cells)} code cells parsed cleanly via ast.parse.")

    # 7. Dielectric config honesty check
    log("\n=== 7. DIELECTRIC CONFIG HONESTY CHECK ===")
    dc = json.loads((REPO_ROOT / "configs/dielectric_params.json").read_text(encoding="utf-8"))
    tissues = dc["dual_frequency_slots_for_phase3b"]["tissues"]
    for tname, entry in tissues.items():
        assert entry["status"] == "UNVERIFIED_NEEDS_LITERATURE", f"Unexpected status for {tname}"
        for fld in ("sigma_f1", "eps_r_f1", "sigma_f2", "eps_r_f2", "source_citation", "doi_or_db"):
            assert entry[fld] is None, f"Non-null unverified field {tname}.{fld}"
    checks["dielectric_config"] = {"status": "PASS", "n_unverified_tissues": len(tissues)}
    log(f"  PASS: all {len(tissues)} dual-frequency tissue slots strictly null / UNVERIFIED_NEEDS_LITERATURE.")

    # Save JSON + log
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nALL CHECKS PASSED. Saved {RESULTS_PATH} and {LOG_PATH}")


if __name__ == "__main__":
    main()
