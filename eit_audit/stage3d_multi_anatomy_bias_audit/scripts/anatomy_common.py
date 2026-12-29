"""Shared parametric 4-layer asymmetric 2D CEM mesh builder, equivariance & pure-NumPy TinyML helpers.

PHYSICAL SCOPE: 2D_4LAYER_CEM_HZ_1M (NOT 3D).
Reuses `src.cem_2d`, `src.protocols`, `src.tinygn`, `src.robust_pperp`, and `src.features` read-only.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cem_2d import (
    CEMMesh,
    ComplexCEMForward,
    _compute_tri_geometry,
    _electrode_angle_grid,
    _stitch_rings,
    admittivity,
)
from src.protocols import build_protocol_pairs
from src.tinygn import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    _quant_sym_int8_last,
    _quant_sym_int8_tensor,
)

DIEL_PATH = ROOT / "configs" / "dielectric_params.json"
EPS0 = 8.8541878128e-12


@dataclass(frozen=True)
class HeadSpec:
    shape_id: str
    split: str
    a: float
    b: float
    c2: float
    s2: float
    c3: float
    s3: float
    t_scalp_rel: float
    t_skull_rel: float
    t_csf_rel: float
    sk2: float
    ss2: float
    rot_deg: float
    wm_scale: float = 1.0
    skull_scale: float = 1.0
    scalp_scale: float = 1.0
    csf_scale: float = 1.0
    z_scale: float = 1.0
    fine: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def load_dielectric_config() -> dict:
    """Load verified 10/100 kHz slots and contact-impedance anchor from configs/dielectric_params.json."""
    d = json.loads(DIEL_PATH.read_text(encoding="utf-8"))
    slot = d["dual_frequency_slots_for_phase3b"]
    t = slot["tissues"]
    cz = slot["contact_impedance_anchor_yang2017"]
    return {
        "f1": float(slot["f1_hz"]),
        "f2": float(slot["f2_hz"]),
        "z1": complex(cz["areal_z_10kHz_ohm_m2_est"][0], cz["areal_z_10kHz_ohm_m2_est"][1]),
        "z2": complex(cz["areal_z_100kHz_ohm_m2_est"][0], cz["areal_z_100kHz_ohm_m2_est"][1]),
        "bg1": {
            "scalp": (float(t["scalp"]["sigma_f1"]), float(t["scalp"]["eps_r_f1"])),
            "skull": (float(t["compact_skull"]["sigma_f1"]), float(t["compact_skull"]["eps_r_f1"])),
            "csf": (float(t["csf"]["sigma_f1"]), float(t["csf"]["eps_r_f1"])),
            "brain": (float(t["white_matter"]["sigma_f1"]), float(t["white_matter"]["eps_r_f1"])),
        },
        "bg2": {
            "scalp": (float(t["scalp"]["sigma_f2"]), float(t["scalp"]["eps_r_f2"])),
            "skull": (float(t["compact_skull"]["sigma_f2"]), float(t["compact_skull"]["eps_r_f2"])),
            "csf": (float(t["csf"]["sigma_f2"]), float(t["csf"]["eps_r_f2"])),
            "brain": (float(t["white_matter"]["sigma_f2"]), float(t["white_matter"]["eps_r_f2"])),
        },
        "lesions": {
            "hem_clot": (
                (float(t["hemorrhage"]["clotted_blood_yang2016"]["sigma_f1"]), float(t["hemorrhage"]["clotted_blood_yang2016"]["eps_r_f1"])),
                (float(t["hemorrhage"]["clotted_blood_yang2016"]["sigma_f2"]), float(t["hemorrhage"]["clotted_blood_yang2016"]["eps_r_f2"])),
            ),
            "gbm": (
                (float(t["glioblastoma"]["sigma_f1"]), float(t["glioblastoma"]["eps_r_f1"])),
                (float(t["glioblastoma"]["sigma_f2"]), float(t["glioblastoma"]["eps_r_f2"])),
            ),
            "edema": (
                (float(t["vasogenic_edema"]["sigma_f1"]), float(t["vasogenic_edema"]["eps_r_f1"])),
                (float(t["vasogenic_edema"]["sigma_f2"]), float(t["vasogenic_edema"]["eps_r_f2"])),
            ),
        },
    }


def outer_radius(theta: np.ndarray | float, spec: HeadSpec) -> np.ndarray:
    """Outer head contour R_out(theta) in [m] with rotated ellipse + low-order harmonics."""
    u = np.asarray(theta, dtype=np.float64) - np.deg2rad(spec.rot_deg)
    # Rotated ellipse polar radius
    r_ell = (spec.a * spec.b) / np.sqrt((spec.b * np.cos(u)) ** 2 + (spec.a * np.sin(u)) ** 2)
    harm = 1.0 + spec.c2 * np.cos(2.0 * u) + spec.s2 * np.sin(2.0 * u) + spec.c3 * np.cos(3.0 * u) + spec.s3 * np.sin(3.0 * u)
    return r_ell * harm


def layer_radii_norm(theta: np.ndarray | float, spec: HeadSpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized (r_brain, r_csf, r_skull) in (0, 1) as functions of absolute angle theta."""
    u = np.asarray(theta, dtype=np.float64) - np.deg2rad(spec.rot_deg)
    r_skull = np.full_like(u, 1.0 - spec.t_scalp_rel, dtype=np.float64)
    t_sk = spec.t_skull_rel * (1.0 + spec.sk2 * np.cos(2.0 * u) + spec.ss2 * np.sin(2.0 * u))
    t_sk = np.clip(t_sk, 0.025, 0.25)
    r_csf = r_skull - t_sk
    r_brain = r_csf - spec.t_csf_rel
    r_brain = np.maximum(r_brain, 0.45)
    return r_brain, r_csf, r_skull


def brain_radius_m(theta: np.ndarray | float, spec: HeadSpec) -> np.ndarray:
    """Physical brain boundary radius R_brain(theta) [m]."""
    rb, _, _ = layer_radii_norm(theta, spec)
    return rb * outer_radius(theta, spec)


def build_parametric_head_mesh(
    spec: HeadSpec,
    delta_angles_rad: np.ndarray | None = None,
    n_el: int = 16,
    n_per_period: int = 8,
    edges_per_el: int = 2,
) -> CEMMesh:
    """Build boundary-exact asymmetric 4-layer 2D CEM mesh from HeadSpec.

    Optionally applies per-electrode tangential jitter `delta_angles_rad` (shape (16,)).
    Tag convention matches `src.cem_2d`: `0=brain, 1=csf, 2=skull, 3=scalp`.
    """
    period = 2.0 * np.pi / n_el
    eff_npp = n_per_period + 2 if spec.fine else n_per_period
    el_coverage_frac = edges_per_el / n_per_period
    w_ang = period * el_coverage_frac
    n_gap = eff_npp - edges_per_el

    if delta_angles_rad is None:
        d_ang = np.zeros(n_el, dtype=np.float64)
    else:
        d_ang = np.asarray(delta_angles_rad, dtype=np.float64)
        if d_ang.shape != (n_el,):
            raise ValueError(f"delta_angles_rad must be ({n_el},), got {d_ang.shape}")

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
            raise ValueError(f"Electrode overlap/pinch between e{l} and e{(l+1)%n_el}")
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

    if not spec.fine:
        n_b, n_c, n_sk, n_sc = 7, 1, 2, 2
        outer_uniform_from = 0.55
    else:
        n_b, n_c, n_sk, n_sc = 9, 2, 3, 3
        outer_uniform_from = 0.52

    # Ring fractions within each anatomical layer
    ring_defs: List[Tuple[str, float]] = []
    for k in range(1, n_b + 1):
        ring_defs.append(("brain", k / n_b))
    for k in range(1, n_c + 1):
        ring_defs.append(("csf", k / n_c))
    for k in range(1, n_sk + 1):
        ring_defs.append(("skull", k / n_sk))
    for k in range(1, n_sc + 1):
        ring_defs.append(("scalp", k / n_sc))

    reg_map = {"brain": 0, "csf": 1, "skull": 2, "scalp": 3}
    nodes_list: List[np.ndarray] = [np.array([[0.0, 0.0]], dtype=np.float64)]
    ring_idx_list: List[np.ndarray] = []
    ring_theta_list: List[np.ndarray] = []
    ring_reg_list: List[int] = []
    cur = 1

    # Estimate mean r_brain for ring density scaling
    th_dense = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    rb_mean = float(np.mean(layer_radii_norm(th_dense, spec)[0]))

    for layer_name, frac in ring_defs:
        approx_rk = rb_mean * frac if layer_name == "brain" else 1.0
        if layer_name != "brain" or approx_rk >= outer_uniform_from:
            cnt = n_bnd
            th_rel = theta_bnd_rel.copy()
        else:
            target = max(8, int(round(n_bnd * (approx_rk / outer_uniform_from) / 16.0)) * 16)
            cnt = min(n_bnd, max(8, target))
            th_rel = np.linspace(0.0, 2.0 * np.pi, num=cnt, endpoint=False)
        th_abs = th_rel + th0
        r_b, r_c, r_sk = layer_radii_norm(th_abs, spec)
        if layer_name == "brain":
            rk = frac * r_b
        elif layer_name == "csf":
            rk = r_b + frac * (r_c - r_b)
        elif layer_name == "skull":
            rk = r_c + frac * (r_sk - r_c)
        else:
            rk = r_sk + frac * (1.0 - r_sk)
        r_phys = rk * outer_radius(th_abs, spec)
        nodes_list.append(np.stack([r_phys * np.cos(th_abs), r_phys * np.sin(th_abs)], axis=1))
        ring_idx_list.append(np.arange(cur, cur + cnt, dtype=np.int64))
        ring_theta_list.append(th_rel)
        ring_reg_list.append(reg_map[layer_name])
        cur += cnt

    node = np.vstack(nodes_list)
    tris_list: List[np.ndarray] = []
    reg_list: List[np.ndarray] = []
    idx0 = ring_idx_list[0]
    n0 = len(idx0)
    t_center = np.array([(0, int(idx0[i]), int(idx0[(i + 1) % n0])) for i in range(n0)], dtype=np.int64)
    tris_list.append(t_center)
    reg_list.append(np.full(len(t_center), ring_reg_list[0], dtype=np.int32))
    for k in range(1, len(ring_defs)):
        t_k = _stitch_rings(ring_idx_list[k - 1], ring_idx_list[k], ring_theta_list[k - 1], ring_theta_list[k])
        tris_list.append(t_k)
        reg_list.append(np.full(len(t_k), ring_reg_list[k], dtype=np.int32))

    element, tri_area, tri_centroid, grad_b, grad_c = _compute_tri_geometry(node, np.vstack(tris_list))
    tri_region = np.concatenate(reg_list)

    bnd_idx = ring_idx_list[-1]
    el_edges: List[np.ndarray] = []
    el_edge_len: List[np.ndarray] = []
    el_total_len = np.zeros(n_el, dtype=np.float64)
    for l in range(n_el):
        edges = np.array(
            [[int(bnd_idx[p]), int(bnd_idx[(p + 1) % n_bnd])] for p in el_edge_pos[l]],
            dtype=np.int64,
        )
        lens = np.linalg.norm(node[edges[:, 1]] - node[edges[:, 0]], axis=1)
        el_edges.append(edges)
        el_edge_len.append(lens)
        el_total_len[l] = float(np.sum(lens))

    return CEMMesh(
        node=node,
        element=element,
        el_edges=el_edges,
        el_edge_len=el_edge_len,
        el_angles_rad=el_centers,
        el_total_len=el_total_len,
        tri_area=tri_area,
        tri_centroid=tri_centroid,
        tri_region=tri_region,
        region_names={0: "brain", 1: "csf", 2: "skull", 3: "scalp"},
        grad_b=grad_b,
        grad_c=grad_c,
        a=float(spec.a),
        b=float(spec.b),
        n_el=int(n_el),
    )


def head_bg_admittivities(mesh: CEMMesh, spec: HeadSpec, diel: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(gamma_f1, gamma_f2)` with mild per-head conductivity scaling."""
    scales = {
        "brain": spec.wm_scale,
        "csf": spec.csf_scale,
        "skull": spec.skull_scale,
        "scalp": spec.scalp_scale,
    }
    sig1 = np.empty(mesh.n_tri, dtype=np.float64)
    er1 = np.empty(mesh.n_tri, dtype=np.float64)
    sig2 = np.empty(mesh.n_tri, dtype=np.float64)
    er2 = np.empty(mesh.n_tri, dtype=np.float64)
    for rid, name in mesh.region_names.items():
        m = mesh.tri_region == int(rid)
        sc = float(scales[name])
        sig1[m] = diel["bg1"][name][0] * sc
        er1[m] = diel["bg1"][name][1]
        sig2[m] = diel["bg2"][name][0] * sc
        er2[m] = diel["bg2"][name][1]
    return admittivity(sig1, er1, diel["f1"]), admittivity(sig2, er2, diel["f2"])


def expand_opp8_to_ring16(X_opp8: np.ndarray) -> np.ndarray:
    """Exact antiparallel expansion `(..., 8, 12)` -> `(..., 16, 12)` for `opp_unique_d8` rel-order.

    Satisfies exact cyclic-shift equivariance: shifting electrodes by `+1` corresponds to
    `np.roll(X_ring16, shift=-1, axis=-2)` with max error `0.000e+00`.
    """
    arr = np.asarray(X_opp8)
    antipar = -np.roll(arr, shift=6, axis=-1)
    return np.concatenate([arr, antipar], axis=-2)


def make_ring_tensor(X_real_2m: np.ndarray, proto_name: str) -> np.ndarray:
    """Convert real-stacked `[Re(M); Im(M)]` `(N, 2M)` rel-order array into `(N, 16, 24)` ring tensor."""
    N, D = X_real_2m.shape
    M = D // 2
    re = X_real_2m[:, :M]
    im = X_real_2m[:, M:]
    if proto_name == "skip5_d6":
        return np.concatenate([re.reshape(N, 16, 12), im.reshape(N, 16, 12)], axis=2)
    if proto_name == "opp_unique_d8":
        re16 = expand_opp8_to_ring16(re.reshape(N, 8, 12))
        im16 = expand_opp8_to_ring16(im.reshape(N, 8, 12))
        return np.concatenate([re16, im16], axis=2)
    raise ValueError(f"Unsupported proto_name={proto_name!r}")


# ---------------------------------------------------------------------------
# Pure-NumPy TinyML Models (Adam + cosine LR + analytic backprop + int8_sim)
# ---------------------------------------------------------------------------

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(z - np.max(z, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


class TinyMLP:
    """Pure-NumPy dense MLP with Adam, cosine LR, best-val checkpointing & symmetric int8_sim."""

    def __init__(
        self,
        in_dim: int,
        hidden: Sequence[int],
        task: str,
        seed: int = 42,
    ) -> None:
        if task not in ("binary", "2class", "sector8", "xy"):
            raise ValueError(f"Unknown task={task!r}")
        self.in_dim = int(in_dim)
        self.hidden = tuple(int(h) for h in hidden)
        self.task = task
        self.out_dim = 8 if task == "sector8" else (2 if task == "xy" else 1)
        self.mean = np.zeros(self.in_dim, dtype=np.float64)
        self.scale = np.ones(self.in_dim, dtype=np.float64)

        dims = [self.in_dim] + list(self.hidden) + [self.out_dim]
        rng = np.random.default_rng(seed)
        self.params: Dict[str, np.ndarray] = {}
        for i in range(len(dims) - 1):
            gain = 2.0 if i < len(dims) - 2 else 1.0
            self.params[f"W{i}"] = rng.normal(0.0, np.sqrt(gain / dims[i]), size=(dims[i], dims[i + 1]))
            self.params[f"b{i}"] = np.zeros(dims[i + 1], dtype=np.float64)
        self.n_layers = len(dims) - 1

    def footprint(self) -> dict:
        n_w = sum(self.params[f"W{i}"].size for i in range(self.n_layers))
        n_b = sum(self.params[f"b{i}"].size for i in range(self.n_layers))
        return {
            "n_params": int(n_w + n_b),
            "n_weights": int(n_w),
            "n_biases": int(n_b),
            "macs": int(n_w),
            "flash_fp32_bytes": int((n_w + n_b) * 4 + 4),
            "est_int8_bytes": int(n_w + 8 * n_b + 4),
            "byte_scope": ESTIMATED_INT8_BYTES_TAG,
        }

    def forward_cache(self, X: np.ndarray) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
        a = X
        cache: List[Tuple[np.ndarray, np.ndarray]] = []
        for i in range(self.n_layers):
            z = a @ self.params[f"W{i}"] + self.params[f"b{i}"]
            cache.append((a, z))
            a = np.maximum(z, 0.0) if i < self.n_layers - 1 else z
        return a, cache

    def loss_and_grads(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weight_decay: float = 1e-3,
        pos_weight: float = 1.0,
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        B = X.shape[0]
        out, cache = self.forward_cache(X)
        if self.task in ("binary", "2class"):
            logits = out[:, 0]
            yt = y.astype(np.float64)
            p = _sigmoid(logits)
            w = np.where(yt > 0.5, pos_weight, 1.0)
            loss = float(np.mean(w * (np.logaddexp(0.0, logits) - yt * logits)))
            da = (w * (p - yt) / B)[:, None]
        elif self.task == "sector8":
            probs = _softmax(out, axis=1)
            yi = y.astype(int)
            loss = float(-np.mean(np.log(np.clip(probs[np.arange(B), yi], 1e-12, 1.0))))
            da = probs.copy()
            da[np.arange(B), yi] -= 1.0
            da /= B
        else:  # xy MSE
            diff = out - y
            loss = float(0.5 * np.mean(np.sum(diff ** 2, axis=1)))
            da = diff / B

        grads: Dict[str, np.ndarray] = {}
        for i in range(self.n_layers - 1, -1, -1):
            a_prev, z = cache[i]
            dz = da if i == self.n_layers - 1 else da * (z > 0.0)
            grads[f"W{i}"] = a_prev.T @ dz
            grads[f"b{i}"] = dz.sum(axis=0)
            if i > 0:
                da = dz @ self.params[f"W{i}"].T

        if weight_decay > 0.0:
            for i in range(self.n_layers):
                wk = f"W{i}"
                loss += 0.5 * weight_decay * float(np.sum(self.params[wk] ** 2))
                grads[wk] = grads[wk] + weight_decay * self.params[wk]
        return loss, grads

    def _norm(self, X_raw: np.ndarray) -> np.ndarray:
        return (X_raw - self.mean) / self.scale

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        out, _ = self.forward_cache(self._norm(X_raw))
        if self.task in ("binary", "2class"):
            return _sigmoid(out[:, 0])
        if self.task == "sector8":
            return _softmax(out, axis=1)
        return out

    def quantize_int8(self) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Fold input scaler into layer 0 and quantize symmetrically per output channel."""
        ws = [self.params[f"W{i}"].copy() for i in range(self.n_layers)]
        bs = [self.params[f"b{i}"].copy() for i in range(self.n_layers)]
        inv_s = 1.0 / self.scale
        ws[0] = ws[0] * inv_s[:, None]
        bs[0] = bs[0] - (self.mean * inv_s) @ self.params["W0"]
        layers = []
        for W, b in zip(ws, bs):
            Wq, sW = _quant_sym_int8_last(W.astype(np.float32))
            layers.append((Wq, sW, b.astype(np.float32)))
        return layers

    def predict_int8_sim(self, X_raw: np.ndarray, qparams: list) -> np.ndarray:
        Xs = X_raw.astype(np.float32)
        B = Xs.shape[0]
        out = np.empty((B, self.out_dim), dtype=np.float32)
        for n in range(B):
            a = Xs[n]
            for i, (Wq, sW, b) in enumerate(qparams):
                aq, sA = _quant_sym_int8_tensor(a)
                acc = aq.astype(np.int32) @ Wq.astype(np.int32)
                y = acc.astype(np.float32) * (sA * sW) + b
                a = np.maximum(y, 0.0) if i < len(qparams) - 1 else y
            out[n] = a
        od = out.astype(np.float64)
        if self.task in ("binary", "2class"):
            return _sigmoid(od[:, 0])
        if self.task == "sector8":
            return _softmax(od, axis=1)
        return od

    def fit(
        self,
        X_tr_raw: np.ndarray,
        y_tr: np.ndarray,
        X_va_raw: np.ndarray,
        y_va: np.ndarray,
        epochs: int = 80,
        batch_size: int = 64,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        seed: int = 42,
    ) -> List[dict]:
        from sklearn.metrics import roc_auc_score

        rng = np.random.default_rng(seed)
        # Fit global scalar scale (preserves relative norm for binary energy + zero mean leak)
        if self.task == "binary":
            self.mean = np.zeros(self.in_dim, dtype=np.float64)
            s = float(max(np.std(X_tr_raw), 1e-12))
            self.scale = np.full(self.in_dim, s, dtype=np.float64)
        else:
            self.mean = np.mean(X_tr_raw, axis=0)
            sd = np.std(X_tr_raw, axis=0)
            floor = max(float(np.median(sd)) * 0.1, 1e-12)
            self.scale = np.where(sd > floor, sd, floor)

        Xtr = self._norm(X_tr_raw)
        Xva = self._norm(X_va_raw)
        pos_w = 1.0
        if self.task in ("binary", "2class"):
            pos_w = float(max(np.sum(y_tr == 0), 1) / max(np.sum(y_tr == 1), 1))

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0
        best_val_loss = float("inf")
        best_params = {k: val.copy() for k, val in self.params.items()}
        history = []
        N = Xtr.shape[0]
        for ep in range(1, epochs + 1):
            lr_t = lr * (0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs, 1))))
            perm = rng.permutation(N)
            ep_loss = 0.0
            n_b = 0
            for start in range(0, N, batch_size):
                bi = perm[start : start + batch_size]
                loss, grads = self.loss_and_grads(Xtr[bi], y_tr[bi], weight_decay=weight_decay, pos_weight=pos_w)
                ep_loss += loss
                n_b += 1
                step += 1
                bc1 = 1.0 - b1 ** step
                bc2 = 1.0 - b2 ** step
                for k in self.params:
                    m[k] = b1 * m[k] + (1.0 - b1) * grads[k]
                    v[k] = b2 * v[k] + (1.0 - b2) * (grads[k] ** 2)
                    self.params[k] -= lr_t * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + eps)

            vo, _ = self.forward_cache(Xva)
            if self.task in ("binary", "2class"):
                pv = _sigmoid(vo[:, 0])
                vloss = float(np.mean(np.logaddexp(0.0, vo[:, 0]) - y_va.astype(np.float64) * vo[:, 0]))
                vmet = float(roc_auc_score(y_va, pv)) if len(np.unique(y_va)) == 2 else 0.5
            elif self.task == "sector8":
                pv = _softmax(vo, axis=1)
                vloss = float(-np.mean(np.log(np.clip(pv[np.arange(len(y_va)), y_va.astype(int)], 1e-12, 1.0))))
                vmet = float(np.mean(np.argmax(pv, axis=1) == y_va))
            else:
                vloss = float(0.5 * np.mean(np.sum((vo - y_va) ** 2, axis=1)))
                vmet = float(np.median(np.linalg.norm(vo - y_va, axis=1)))
            if vloss < best_val_loss:
                best_val_loss = vloss
                best_params = {k: val.copy() for k, val in self.params.items()}
            history.append({"epoch": ep, "train_loss": ep_loss / max(n_b, 1), "val_loss": vloss, "val_metric": vmet})
        self.params = best_params
        return history


def _circ_conv_fwd(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    k = W.shape[0]
    pad = k // 2
    Xp = np.concatenate([X[:, -pad:, :], X, X[:, :pad, :]], axis=1) if pad > 0 else X
    L = X.shape[1]
    cols = np.concatenate([Xp[:, i : i + L, :] for i in range(k)], axis=2)
    return cols @ W.reshape(k * W.shape[1], W.shape[2]) + b, cols


def _circ_conv_bwd(dOut: np.ndarray, cols: np.ndarray, W: np.ndarray, L: int):
    k, C_in, C_out = W.shape
    pad = k // 2
    B = dOut.shape[0]
    dOut2 = dOut.reshape(B * L, C_out)
    cols2 = cols.reshape(B * L, k * C_in)
    dW = (cols2.T @ dOut2).reshape(k, C_in, C_out)
    db = dOut2.sum(axis=0)
    dcols = (dOut2 @ W.reshape(k * C_in, C_out).T).reshape(B, L, k, C_in)
    dXp = np.zeros((B, L + 2 * pad, C_in), dtype=dOut.dtype)
    for i in range(k):
        dXp[:, i : i + L, :] += dcols[:, :, i, :]
    dX = dXp[:, pad : pad + L, :].copy()
    if pad > 0:
        dX[:, -pad:, :] += dXp[:, :pad, :]
        dX[:, :pad, :] += dXp[:, pad + L :, :]
    return dX, dW, db


class EquivCircCNN:
    """Pure-NumPy circular 1D CNN supporting `binary`, `2class`, `sector8`, and equivariant `xy`.

    Exact 1-electrode (`22.5 deg`) cyclic-shift equivariance for `binary`/`2class`/`xy`,
    and exact 2-electrode (`45 deg`) sector shift equivariance for `sector8` (CCW ring).
    """

    def __init__(
        self,
        C_in: int,
        task: str,
        H1: int = 8,
        H2: int = 8,
        Hh: int = 8,
        k: int = 3,
        seed: int = 42,
    ) -> None:
        if task not in ("binary", "2class", "sector8", "xy"):
            raise ValueError(f"Unknown task={task!r}")
        self.C_in = int(C_in)
        self.task = task
        self.H1 = int(H1)
        self.H2 = int(H2)
        self.Hh = int(Hh)
        self.k = int(k)
        self.input_scale = 1.0
        self.sector_pairs = np.arange(16, dtype=np.int32).reshape(8, 2)
        angles = np.arange(16, dtype=np.float64) * (2.0 * np.pi / 16.0)
        self.unit_vecs = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (16, 2)

        rng = np.random.default_rng(seed)
        h_in = 2 * H2 if task == "sector8" or task in ("binary", "2class") else H2
        h_out = 2 if task == "xy" else 1
        self.params: Dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / (k * C_in)), size=(k, C_in, H1)),
            "b1": np.zeros(H1, dtype=np.float64),
            "W2": rng.normal(0.0, np.sqrt(2.0 / (k * H1)), size=(k, H1, H2)),
            "b2": np.zeros(H2, dtype=np.float64),
            "Wh1": rng.normal(0.0, np.sqrt(2.0 / h_in), size=(h_in, Hh)),
            "bh1": np.zeros(Hh, dtype=np.float64),
            "Wh2": rng.normal(0.0, np.sqrt(1.0 / Hh), size=(Hh, h_out)),
            "bh2": np.zeros(h_out, dtype=np.float64),
        }

    def footprint(self) -> dict:
        L = 16
        n_w = sum(v.size for k, v in self.params.items() if k.startswith("W"))
        n_b = sum(v.size for k, v in self.params.items() if k.startswith("b"))
        m_c = L * (self.params["W1"].size + self.params["W2"].size)
        m_h_unit = self.params["Wh1"].size + self.params["Wh2"].size
        mult = 8 if self.task == "sector8" else (16 if self.task == "xy" else 1)
        return {
            "n_params": int(n_w + n_b),
            "n_weights": int(n_w),
            "n_biases": int(n_b),
            "macs": int(m_c + mult * m_h_unit),
            "flash_fp32_bytes": int((n_w + n_b) * 4 + 4),
            "est_int8_bytes": int(n_w + 8 * n_b + 4),
            "byte_scope": ESTIMATED_INT8_BYTES_TAG,
        }

    def forward_cache(self, X: np.ndarray) -> Tuple[np.ndarray, dict]:
        B = X.shape[0]
        z1, cols1 = _circ_conv_fwd(X, self.params["W1"], self.params["b1"])
        a1 = np.maximum(z1, 0.0)
        z2, cols2 = _circ_conv_fwd(a1, self.params["W2"], self.params["b2"])
        a2 = np.maximum(z2, 0.0)

        if self.task in ("binary", "2class"):
            p_mean = a2.mean(axis=1)
            idx_max = np.argmax(a2, axis=1)
            p_max = np.take_along_axis(a2, idx_max[:, None, :], axis=1)[:, 0, :]
            feat = np.concatenate([p_mean, p_max], axis=1)
            zh = feat @ self.params["Wh1"] + self.params["bh1"]
            ah = np.maximum(zh, 0.0)
            out = (ah @ self.params["Wh2"] + self.params["bh2"])[:, 0]
            cache = {"X": X, "cols1": cols1, "z1": z1, "cols2": cols2, "z2": z2, "idx_max": idx_max, "feat": feat, "zh": zh, "ah": ah}
        elif self.task == "sector8":
            p0 = a2[:, self.sector_pairs[:, 0], :]
            p1 = a2[:, self.sector_pairs[:, 1], :]
            f2 = np.concatenate([p0, p1], axis=2).reshape(B * 8, 2 * self.H2)
            zh = f2 @ self.params["Wh1"] + self.params["bh1"]
            ah = np.maximum(zh, 0.0)
            out = (ah @ self.params["Wh2"] + self.params["bh2"]).reshape(B, 8)
            cache = {"X": X, "cols1": cols1, "z1": z1, "cols2": cols2, "z2": z2, "feat": f2, "zh": zh, "ah": ah}
        else:  # equivariant xy: per-electrode attention weight * radial scale * unit vector
            f16 = a2.reshape(B * 16, self.H2)
            zh = f16 @ self.params["Wh1"] + self.params["bh1"]
            ah = np.maximum(zh, 0.0)
            raw = (ah @ self.params["Wh2"] + self.params["bh2"]).reshape(B, 16, 2)
            att = _softmax(raw[:, :, 0], axis=1)  # (B, 16)
            rad = _sigmoid(raw[:, :, 1])           # (B, 16) in (0, 1)
            wr = att * rad                         # (B, 16)
            out = wr @ self.unit_vecs              # (B, 2)
            cache = {"X": X, "cols1": cols1, "z1": z1, "cols2": cols2, "z2": z2, "feat": f16, "zh": zh, "ah": ah, "att": att, "rad": rad}
        return out, cache

    def loss_and_grads(self, X: np.ndarray, y: np.ndarray, weight_decay: float = 1e-4, pos_weight: float = 1.0):
        B = X.shape[0]
        out, c = self.forward_cache(X)
        if self.task in ("binary", "2class"):
            yt = y.astype(np.float64)
            p = _sigmoid(out)
            w = np.where(yt > 0.5, pos_weight, 1.0)
            loss = float(np.mean(w * (np.logaddexp(0.0, out) - yt * out)))
            dlogits = (w * (p - yt) / B)[:, None]
            dah = dlogits @ self.params["Wh2"].T
            dWh2 = c["ah"].T @ dlogits
            dbh2 = dlogits.sum(axis=0)
            dzh = dah * (c["zh"] > 0.0)
            dWh1 = c["feat"].T @ dzh
            dbh1 = dzh.sum(axis=0)
            dfeat = dzh @ self.params["Wh1"].T
            da2 = np.broadcast_to((dfeat[:, : self.H2] / 16.0)[:, None, :], (B, 16, self.H2)).copy()
            np.add.at(da2, (np.arange(B)[:, None], c["idx_max"], np.arange(self.H2)[None, :]), dfeat[:, self.H2 :])
        elif self.task == "sector8":
            probs = _softmax(out, axis=1)
            yi = y.astype(int)
            loss = float(-np.mean(np.log(np.clip(probs[np.arange(B), yi], 1e-12, 1.0))))
            dlogits = probs.copy()
            dlogits[np.arange(B), yi] -= 1.0
            dlogits = (dlogits / B).reshape(B * 8, 1)
            dah = dlogits @ self.params["Wh2"].T
            dWh2 = c["ah"].T @ dlogits
            dbh2 = dlogits.sum(axis=0)
            dzh = dah * (c["zh"] > 0.0)
            dWh1 = c["feat"].T @ dzh
            dbh1 = dzh.sum(axis=0)
            dfeat = (dzh @ self.params["Wh1"].T).reshape(B, 8, 2 * self.H2)
            da2 = np.zeros((B, 16, self.H2), dtype=np.float64)
            np.add.at(da2, (slice(None), self.sector_pairs[:, 0], slice(None)), dfeat[:, :, : self.H2])
            np.add.at(da2, (slice(None), self.sector_pairs[:, 1], slice(None)), dfeat[:, :, self.H2 :])
        else:  # xy
            diff = out - y
            loss = float(0.5 * np.mean(np.sum(diff ** 2, axis=1)))
            dout = diff / B  # (B, 2)
            dwr = dout @ self.unit_vecs.T  # (B, 16)
            att = c["att"]
            rad = c["rad"]
            datt = dwr * rad
            drad = dwr * att
            dot = np.sum(datt * att, axis=1, keepdims=True)
            d_raw0 = att * (datt - dot)
            d_raw1 = drad * rad * (1.0 - rad)
            draw = np.stack([d_raw0, d_raw1], axis=2).reshape(B * 16, 2)
            dah = draw @ self.params["Wh2"].T
            dWh2 = c["ah"].T @ draw
            dbh2 = draw.sum(axis=0)
            dzh = dah * (c["zh"] > 0.0)
            dWh1 = c["feat"].T @ dzh
            dbh1 = dzh.sum(axis=0)
            da2 = (dzh @ self.params["Wh1"].T).reshape(B, 16, self.H2)

        dz2 = da2 * (c["z2"] > 0.0)
        da1, dW2, db2 = _circ_conv_bwd(dz2, c["cols2"], self.params["W2"], 16)
        dz1 = da1 * (c["z1"] > 0.0)
        _, dW1, db1 = _circ_conv_bwd(dz1, c["cols1"], self.params["W1"], 16)
        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "Wh1": dWh1, "bh1": dbh1, "Wh2": dWh2, "bh2": dbh2}
        if weight_decay > 0.0:
            for k in ("W1", "W2", "Wh1", "Wh2"):
                loss += 0.5 * weight_decay * float(np.sum(self.params[k] ** 2))
                grads[k] = grads[k] + weight_decay * self.params[k]
        return loss, grads

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        out, _ = self.forward_cache(X_raw * self.input_scale)
        if self.task in ("binary", "2class"):
            return _sigmoid(out)
        if self.task == "sector8":
            return _softmax(out, axis=1)
        return out

    def quantize_int8(self) -> dict:
        q = {}
        for wk, bk in [("W1", "b1"), ("W2", "b2"), ("Wh1", "bh1"), ("Wh2", "bh2")]:
            Wq, sW = _quant_sym_int8_last(self.params[wk].astype(np.float32))
            q[wk] = (Wq, sW, self.params[bk].astype(np.float32))
        return q

    def predict_int8_sim(self, X_raw: np.ndarray, qparams: dict) -> np.ndarray:
        Xs = (X_raw * self.input_scale).astype(np.float32)
        B = Xs.shape[0]
        if self.task in ("binary", "2class"):
            out = np.empty((B,), dtype=np.float32)
        elif self.task == "sector8":
            out = np.empty((B, 8), dtype=np.float32)
        else:
            out = np.empty((B, 2), dtype=np.float32)

        def _conv_q(x_f, qe):
            Wq, sW, b = qe
            k, cin, cout = Wq.shape
            pad = k // 2
            xp = np.concatenate([x_f[-pad:], x_f, x_f[:pad]], axis=0) if pad > 0 else x_f
            cols = np.concatenate([xp[i : i + 16] for i in range(k)], axis=1)
            cq, sA = _quant_sym_int8_tensor(cols)
            acc = cq.astype(np.int32) @ Wq.reshape(k * cin, cout).astype(np.int32)
            return np.maximum(acc.astype(np.float32) * (sA * sW) + b, 0.0)

        def _lin_q(x_f, qe, relu):
            Wq, sW, b = qe
            xq, sA = _quant_sym_int8_tensor(x_f)
            acc = xq.astype(np.int32) @ Wq.astype(np.int32)
            y = acc.astype(np.float32) * (sA * sW) + b
            return np.maximum(y, 0.0) if relu else y

        uv = self.unit_vecs.astype(np.float32)
        for n in range(B):
            a1 = _conv_q(Xs[n], qparams["W1"])
            a2 = _conv_q(a1, qparams["W2"])
            if self.task in ("binary", "2class"):
                feat = np.concatenate([a2.mean(axis=0), a2.max(axis=0)])[None, :]
                ah = _lin_q(feat, qparams["Wh1"], True)
                out[n] = _lin_q(ah, qparams["Wh2"], False)[0, 0]
            elif self.task == "sector8":
                feat = np.concatenate([a2[self.sector_pairs[:, 0]], a2[self.sector_pairs[:, 1]]], axis=1)
                ah = _lin_q(feat, qparams["Wh1"], True)
                out[n] = _lin_q(ah, qparams["Wh2"], False)[:, 0]
            else:
                ah = _lin_q(a2, qparams["Wh1"], True)
                raw = _lin_q(ah, qparams["Wh2"], False)
                att = _softmax(raw[:, 0].astype(np.float64))[None, :]
                rad = _sigmoid(raw[:, 1].astype(np.float64))[None, :]
                out[n] = ((att * rad) @ self.unit_vecs).astype(np.float32)[0]

        od = out.astype(np.float64)
        if self.task in ("binary", "2class"):
            return _sigmoid(od)
        if self.task == "sector8":
            return _softmax(od, axis=1)
        return od

    def fit(
        self,
        X_tr_raw: np.ndarray,
        y_tr: np.ndarray,
        X_va_raw: np.ndarray,
        y_va: np.ndarray,
        epochs: int = 80,
        batch_size: int = 64,
        lr: float = 4e-3,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ) -> List[dict]:
        from sklearn.metrics import roc_auc_score

        rng = np.random.default_rng(seed)
        self.input_scale = float(1.0 / max(np.std(X_tr_raw), 1e-12))
        Xtr = X_tr_raw * self.input_scale
        Xva = X_va_raw * self.input_scale
        pos_w = 1.0
        if self.task in ("binary", "2class"):
            pos_w = float(max(np.sum(y_tr == 0), 1) / max(np.sum(y_tr == 1), 1))

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0
        best_val_loss = float("inf")
        best_params = {k: val.copy() for k, val in self.params.items()}
        history = []
        N = Xtr.shape[0]
        for ep in range(1, epochs + 1):
            lr_t = lr * (0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs, 1))))
            perm = rng.permutation(N)
            ep_loss = 0.0
            n_b = 0
            for start in range(0, N, batch_size):
                bi = perm[start : start + batch_size]
                loss, grads = self.loss_and_grads(Xtr[bi], y_tr[bi], weight_decay=weight_decay, pos_weight=pos_w)
                ep_loss += loss
                n_b += 1
                step += 1
                bc1 = 1.0 - b1 ** step
                bc2 = 1.0 - b2 ** step
                for k in self.params:
                    m[k] = b1 * m[k] + (1.0 - b1) * grads[k]
                    v[k] = b2 * v[k] + (1.0 - b2) * (grads[k] ** 2)
                    self.params[k] -= lr_t * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + eps)

            vo, _ = self.forward_cache(Xva)
            if self.task in ("binary", "2class"):
                pv = _sigmoid(vo)
                vloss = float(np.mean(np.logaddexp(0.0, vo) - y_va.astype(np.float64) * vo))
                vmet = float(roc_auc_score(y_va, pv)) if len(np.unique(y_va)) == 2 else 0.5
            elif self.task == "sector8":
                pv = _softmax(vo, axis=1)
                vloss = float(-np.mean(np.log(np.clip(pv[np.arange(len(y_va)), y_va.astype(int)], 1e-12, 1.0))))
                vmet = float(np.mean(np.argmax(pv, axis=1) == y_va))
            else:
                vloss = float(0.5 * np.mean(np.sum((vo - y_va) ** 2, axis=1)))
                vmet = float(np.median(np.linalg.norm(vo - y_va, axis=1)))
            if vloss < best_val_loss:
                best_val_loss = vloss
                best_params = {k: val.copy() for k, val in self.params.items()}
            history.append({"epoch": ep, "train_loss": ep_loss / max(n_b, 1), "val_loss": vloss, "val_metric": vmet})
        self.params = best_params
        return history


def verify_all_custom_gradients(eps: float = 1e-6) -> dict:
    """Central FD gradient check for TinyMLP and EquivCircCNN across all 4 tasks."""
    rng = np.random.default_rng(77)
    res = {}
    for cls_name, cls in [("TinyMLP", TinyMLP), ("EquivCircCNN", EquivCircCNN)]:
        for task in ("binary", "2class", "sector8", "xy"):
            if cls_name == "TinyMLP":
                net = cls(in_dim=12, hidden=(6, 4), task=task, seed=5)
                X = rng.normal(size=(4, 12))
            else:
                net = cls(C_in=6, task=task, H1=4, H2=4, Hh=4, k=3, seed=5)
                X = rng.normal(size=(3, 16, 6))
            for k in net.params:
                if k.startswith("b"):
                    net.params[k] = rng.normal(0.0, 0.2, size=net.params[k].shape)
            if task in ("binary", "2class"):
                y = np.array([0, 1, 1, 0])[: X.shape[0]]
                pw = 1.3
            elif task == "sector8":
                y = np.array([0, 3, 7, 2])[: X.shape[0]]
                pw = 1.0
            else:
                y = rng.uniform(-0.5, 0.5, size=(X.shape[0], 2))
                pw = 1.0
            _, grads = net.loss_and_grads(X, y, weight_decay=1e-3, pos_weight=pw)
            mx = 0.0
            for k in net.params:
                it = np.nditer(net.params[k], flags=["multi_index"], op_flags=["readwrite"])
                while not it.finished:
                    idx = it.multi_index
                    orig = float(net.params[k][idx])
                    net.params[k][idx] = orig + eps
                    lp, _ = net.loss_and_grads(X, y, weight_decay=1e-3, pos_weight=pw)
                    net.params[k][idx] = orig - eps
                    lm, _ = net.loss_and_grads(X, y, weight_decay=1e-3, pos_weight=pw)
                    net.params[k][idx] = orig
                    num = (lp - lm) / (2.0 * eps)
                    ana = float(grads[k][idx])
                    rel = abs(ana - num) / max(abs(ana), abs(num), 1e-4)
                    mx = max(mx, rel)
                    it.iternext()
            res[f"{cls_name}_{task}"] = mx
    return res
