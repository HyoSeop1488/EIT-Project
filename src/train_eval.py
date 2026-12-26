"""Unified CPU/GPU-ready CLI runner for EIT baseline evaluation (Colab & local compatible).

Example:
  python3 -m src.train_eval --config configs/baseline_mvp.json \
      --data-dir ./eit_audit/stage2a/data \
      --out-dir ./eit_audit/stage3a/smoke_out \
      --mode both --device auto --smoke
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from src.models import compute_footprint, forward_int8, load_int8_bundle


def detect_device(requested: str = "auto") -> str:
    """Probe CUDA availability ONLY if PyTorch is installed; otherwise gracefully fall back to CPU."""
    req = requested.lower()
    if req == "cpu":
        return "cpu"
    try:
        import torch  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
    except ImportError:
        cuda_ok = False
    if req == "cuda":
        return "cuda" if cuda_ok else "cpu"
    return "cuda" if cuda_ok else "cpu"


def add_awgn(x: np.ndarray, rel_std: float, rng: np.random.Generator) -> np.ndarray:
    """Exact Stage 2A/2B AWGN on dimensionless x = dV / ||v_ref||_2."""
    if rel_std <= 0.0:
        return x.copy()
    return x + rng.normal(0.0, rel_std / np.sqrt(x.shape[1]), size=x.shape)


def _load_test_mesh(data_dir: Path, manifest: pd.DataFrame, mode: str):
    d = np.load(data_dir / f"{mode}_test_mesh.npz")
    m = (
        manifest[(manifest["mode"] == mode) & (manifest["split"] == "test_mesh")]
        .sort_values("sample_idx")
        .reset_index(drop=True)
    )
    x = d["dV"].astype(np.float64) / np.linalg.norm(
        d["V_ref_subj"].astype(np.float64), axis=1, keepdims=True
    )
    y = d["label"].astype(np.int64)
    sec = m["sector8"].to_numpy(dtype=np.int64)
    return x, y, sec


def run_smoke_eval(
    cfg: Dict[str, Any],
    data_dir: Path,
    models_dir: Path,
    modes: List[str],
) -> Dict[str, Any]:
    """Evaluate saved Stage 2B symmetric `int8` MLP bundles on canonical RNG seeds."""
    manifest = pd.read_csv(data_dir / "manifest.csv")
    bundle_map = cfg["canonical_int8_bundles"]["bundles"]
    seeds = cfg["noise"]["canonical_eval_seeds"]
    results: List[Dict[str, Any]] = []

    for mode in modes:
        x_te, y_te, sec_te = _load_test_mesh(data_dir, manifest, mode)
        anom = y_te == 1
        eval_sets = {
            "40dB": add_awgn(x_te, 10.0 ** (-40.0 / 20.0), np.random.default_rng(int(seeds[f"{mode}_40dB"]))),
            "30dB": add_awgn(x_te, 10.0 ** (-30.0 / 20.0), np.random.default_rng(int(seeds[f"{mode}_30dB"]))),
        }

        for task in ("binary", "sector8"):
            bname = bundle_map[f"{mode}_{task}"]
            bpath = models_dir / bname
            layers = load_int8_bundle(bpath)
            fp = compute_footprint([l[0].shape for l in layers])
            rec: Dict[str, Any] = {
                "mode": mode,
                "task": task,
                "bundle": str(bpath.as_posix()),
                "flash_int8_bytes": fp["flash_int8_bytes"],
                "macs": fp["macs"],
            }
            for nname, X_ev in eval_sets.items():
                if task == "binary":
                    logits = forward_int8(X_ev, layers).ravel()
                    assert np.all(np.isfinite(logits)), f"Non-finite binary output on {bname} {nname}"
                    rec[f"int8_{nname}"] = float(roc_auc_score(y_te, logits))
                    rec["metric"] = "AUROC"
                else:
                    logits = forward_int8(X_ev[anom], layers)
                    assert np.all(np.isfinite(logits)), f"Non-finite sector8 output on {bname} {nname}"
                    rec[f"int8_{nname}"] = float(accuracy_score(sec_te[anom], np.argmax(logits, axis=1)))
                    rec["metric"] = "Acc"
            results.append(rec)
    return {"mode": "smoke_int8_bundle_eval", "results": results}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="EIT Baseline Train/Eval Runner")
    ap.add_argument("--config", type=str, default="configs/baseline_mvp.json")
    ap.add_argument("--data-dir", type=str, default="./eit_audit/stage2a/data")
    ap.add_argument("--models-dir", type=str, default=None, help="Override canonical int8 bundles directory")
    ap.add_argument("--out-dir", type=str, default="./eit_audit/stage3a/smoke_out")
    ap.add_argument("--mode", type=str, choices=["extremity", "cranial", "both"], default="both")
    ap.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--smoke", action="store_true", help="Fast parity check on saved int8 bundles")
    return ap.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    device = detect_device(args.device)
    modes = ["extremity", "cranial"] if args.mode == "both" else [args.mode]
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir) if args.models_dir else Path(cfg["canonical_int8_bundles"]["models_dir"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        payload = run_smoke_eval(cfg, data_dir, models_dir, modes)
    else:
        raise NotImplementedError(
            "Full training loop is scheduled for Phase 3B/3C (Colab T4). Use --smoke for canonical parity check."
        )

    payload["device_used"] = device
    payload["config_path"] = args.config
    payload["data_dir"] = str(data_dir)
    payload["elapsed_s"] = round(time.perf_counter() - t0, 3)

    summary_path = out_dir / "smoke_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Summary saved to: {summary_path}")
    print(f"Device: {device} | Elapsed: {payload['elapsed_s']:.3f}s")
    for r in payload["results"]:
        print(
            f"  {r['mode']:9s} {r['task']:7s} | {r['metric']:5s} "
            f"40dB={r['int8_40dB']:.5f} | 30dB={r['int8_30dB']:.5f} | "
            f"int8={r['flash_int8_bytes']} B | MACs={r['macs']}"
        )


if __name__ == "__main__":
    main()
