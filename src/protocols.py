"""16-electrode (general n_el) EIT excitation protocols, rel-order indexing & symmetry maps.

Supports Stage 3A default (`adj_d1`, M=208) alongside promoted exploration protocols
(`skip1_d2`, `skip2_d3`, `skip3_d4`, `skip5_d6`, `opp_unique_d8`, `hybrid_budget`, `hybrid_full`).
No single Phase 3C default protocol is locked here: callers choose explicitly.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence, Tuple

import numpy as np
import pyeit.eit.protocol as protocol_mod
from pyeit.eit.protocol import PyEITProtocol

SUPPORTED_PROTOCOLS: Tuple[str, ...] = (
    "adj_d1",
    "skip1_d2",
    "skip2_d3",
    "skip3_d4",
    "skip5_d6",
    "opp_unique_d8",
    "hybrid_budget",
    "hybrid_full",
)

_SINGLE_DIST_EXC: Dict[str, int] = {
    "adj_d1": 1,
    "skip1_d2": 2,
    "skip2_d3": 3,
    "skip3_d4": 4,
    "skip5_d6": 6,
}


def build_excitation_protocol(name: str, n_el: int = 16) -> Tuple[PyEITProtocol, ...]:
    """Return tuple of `PyEITProtocol` objects for the named protocol.

    Channel counts for `n_el=16`:
      - `adj_d1`:        208 (16 x 13) — Stage 3A baseline default
      - `skip1_d2`:      192 (16 x 12)
      - `skip2_d3`:      192 (16 x 12)
      - `skip3_d4`:      192 (16 x 12)
      - `skip5_d6`:      192 (16 x 12)
      - `opp_unique_d8`:  96 (8 x 12; antiparallel duplicates dropped)
      - `hybrid_budget`: 200 (even adj_d1 8x13 + odd skip3_d4 8x12)
      - `hybrid_full`:   400 (adj_d1 16x13 + skip3_d4 16x12)
    """
    if n_el < 4 or n_el % 2 != 0:
        raise ValueError(f"n_el must be an even integer >= 4, got {n_el}")

    if name in _SINGLE_DIST_EXC:
        dist = _SINGLE_DIST_EXC[name]
        if dist >= n_el:
            raise ValueError(f"dist_exc={dist} invalid for n_el={n_el}")
        return (protocol_mod.create(n_el=n_el, dist_exc=dist, step_meas=1, parser_meas="std"),)

    if name == "opp_unique_d8":
        p_opp_dup = protocol_mod.create(n_el=n_el, dist_exc=n_el // 2, step_meas=1, parser_meas="std")
        ex_opp = p_opp_dup.ex_mat[: n_el // 2].copy()
        meas_opp, keep_opp = protocol_mod.build_meas_pattern_std(ex_opp, n_el, step=1, parser="std")
        return (PyEITProtocol(ex_opp, meas_opp, keep_opp),)

    if name == "hybrid_budget":
        p_adj = protocol_mod.create(n_el=n_el, dist_exc=1, step_meas=1, parser_meas="std")
        p_s3 = protocol_mod.create(n_el=n_el, dist_exc=4, step_meas=1, parser_meas="std")
        ex_ha = p_adj.ex_mat[0::2].copy()
        m_ha, k_ha = protocol_mod.build_meas_pattern_std(ex_ha, n_el, step=1, parser="std")
        ex_hs = p_s3.ex_mat[1::2].copy()
        m_hs, k_hs = protocol_mod.build_meas_pattern_std(ex_hs, n_el, step=1, parser="std")
        return (PyEITProtocol(ex_ha, m_ha, k_ha), PyEITProtocol(ex_hs, m_hs, k_hs))

    if name == "hybrid_full":
        p_adj = protocol_mod.create(n_el=n_el, dist_exc=1, step_meas=1, parser_meas="std")
        p_s3 = protocol_mod.create(n_el=n_el, dist_exc=4, step_meas=1, parser_meas="std")
        return (p_adj, p_s3)

    raise ValueError(f"Unknown protocol {name!r}; expected one of {SUPPORTED_PROTOCOLS}")


def build_rel_order_index(ex_mat: np.ndarray, meas_mat: np.ndarray, n_el: int = 16) -> np.ndarray:
    """Compute excitation-relative `(meas_c - ex_a) % n_el` ordering matrix `(n_exc, n_meas)`.

    `pyeit` `parser_meas="std"` sorts pairs globally per row; indexing a flat frame `v` by
    `order_2d` produces `(n_exc, n_meas)` where cyclic belt rotations map to exact `np.roll`.
    """
    ex = np.asarray(ex_mat, dtype=np.int64)
    meas = np.asarray(meas_mat, dtype=np.int64)
    n_exc = ex.shape[0]
    if meas.ndim == 2:
        if meas.shape[1] != 2 or meas.shape[0] % n_exc != 0:
            raise ValueError(f"Incompatible 2D meas_mat shape {meas.shape} for n_exc={n_exc}")
        meas_3d = meas.reshape(n_exc, meas.shape[0] // n_exc, 2)
    elif meas.ndim == 3 and meas.shape[0] == n_exc and meas.shape[2] == 2:
        meas_3d = meas
    else:
        raise ValueError(f"Invalid meas_mat shape {meas.shape} for n_exc={n_exc}")

    n_meas = meas_3d.shape[1]
    order_2d = np.empty((n_exc, n_meas), dtype=np.int32)
    for i in range(n_exc):
        a = int(ex[i, 0])
        rel = np.array([(int(meas_3d[i, j, 0]) - a) % n_el for j in range(n_meas)], dtype=np.int64)
        perm = np.argsort(rel, kind="stable")
        order_2d[i] = (i * n_meas + perm).astype(np.int32)
    return order_2d


def to_rel_order(x: np.ndarray, order_2d: np.ndarray) -> np.ndarray:
    """Reorder flat `std`-ordered frame(s) `(..., M)` into `(..., n_exc, n_meas)` rel-order."""
    arr = np.asarray(x)
    idx = np.asarray(order_2d, dtype=np.int64)
    if arr.shape[-1] != idx.size:
        raise ValueError(f"Last dim {arr.shape[-1]} != order_2d size {idx.size}")
    return arr[..., idx]


def from_rel_order(x_rel: np.ndarray, order_2d: np.ndarray) -> np.ndarray:
    """Inverse of `to_rel_order`: map `(..., n_exc, n_meas)` back to flat `std` order `(..., M)`."""
    arr = np.asarray(x_rel)
    idx = np.asarray(order_2d, dtype=np.int64)
    if arr.shape[-2:] != idx.shape:
        raise ValueError(f"Trailing shape {arr.shape[-2:]} != order_2d shape {idx.shape}")
    flat_idx = idx.reshape(-1)
    out = np.empty(arr.shape[:-2] + (flat_idx.size,), dtype=arr.dtype)
    out[..., flat_idx] = arr.reshape(arr.shape[:-2] + (flat_idx.size,))
    return out


def build_protocol_pairs(name: str, n_el: int = 16, rel_order: bool = True) -> np.ndarray:
    """Return `(M, 4)` int64 array `[ex_a, ex_b, meas_c, meas_d]` for the named protocol."""
    plist = build_excitation_protocol(name, n_el=n_el)
    chunks = []
    for p in plist:
        ex = np.asarray(p.ex_mat, dtype=np.int64)
        meas = np.asarray(p.meas_mat, dtype=np.int64)
        n_exc = ex.shape[0]
        meas_3d = meas.reshape(n_exc, -1, 2) if meas.ndim == 2 else meas
        n_meas = meas_3d.shape[1]
        if rel_order:
            ord_2d = build_rel_order_index(ex, meas_3d, n_el=n_el)
            rows = np.empty((n_exc * n_meas, 4), dtype=np.int64)
            flat_m = meas_3d.reshape(-1, 2)
            flat_ex = np.repeat(ex, n_meas, axis=0)
            flat_idx = ord_2d.reshape(-1)
            rows[:, :2] = flat_ex[flat_idx]
            rows[:, 2:] = flat_m[flat_idx]
        else:
            rows = np.empty((n_exc * n_meas, 4), dtype=np.int64)
            rows[:, :2] = np.repeat(ex, n_meas, axis=0)
            rows[:, 2:] = meas_3d.reshape(-1, 2)
        chunks.append(rows)
    return np.vstack(chunks)


def build_channel_perm_from_pairs(
    pairs: np.ndarray,
    map_el: Callable[[int], int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact `(perm_idx, sign_vec)` for `(M, 4)` pairs under electrode relabeling `map_el`.

    Satisfies `v_transformed[k] = sign_vec[k] * v_orig[perm_idx[k]]`, tracking polarity flips
    on both excitation `(a, b)` and measurement `(c, d)` pairs.
    """
    pr = np.asarray(pairs, dtype=np.int64)
    if pr.ndim != 2 or pr.shape[1] != 4:
        raise ValueError(f"Expected (M, 4) pairs, got {pr.shape}")
    lookup: Dict[Tuple[int, int, int, int], Tuple[int, float]] = {}
    for idx, (a, b, c, d) in enumerate(pr):
        ai, bi, ci, di = int(a), int(b), int(c), int(d)
        lookup[(ai, bi, ci, di)] = (idx, +1.0)
        lookup[(bi, ai, ci, di)] = (idx, -1.0)
        lookup[(ai, bi, di, ci)] = (idx, -1.0)
        lookup[(bi, ai, di, ci)] = (idx, +1.0)

    perm_idx = np.empty(len(pr), dtype=np.int32)
    sign_vec = np.empty(len(pr), dtype=np.float64)
    for k, (a, b, c, d) in enumerate(pr):
        key = (map_el(int(a)), map_el(int(b)), map_el(int(c)), map_el(int(d)))
        if key not in lookup:
            raise KeyError(f"Mapped channel tuple {key} not present in protocol lookup")
        perm_idx[k], sign_vec[k] = lookup[key]
    return perm_idx, sign_vec


def build_channel_perm(
    protocols: PyEITProtocol | Sequence[PyEITProtocol],
    map_el: Callable[[int], int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact `(perm_idx, sign_vec)` across one or more `PyEITProtocol` objects."""
    plist = (protocols,) if isinstance(protocols, PyEITProtocol) else tuple(protocols)
    idxs = []
    signs = []
    offset = 0
    for p in plist:
        ex = np.asarray(p.ex_mat, dtype=np.int64)
        meas = np.asarray(p.meas_mat, dtype=np.int64)
        n_exc = ex.shape[0]
        meas_3d = meas.reshape(n_exc, -1, 2) if meas.ndim == 2 else meas
        n_meas = meas_3d.shape[1]
        pairs = np.empty((n_exc * n_meas, 4), dtype=np.int64)
        pairs[:, :2] = np.repeat(ex, n_meas, axis=0)
        pairs[:, 2:] = meas_3d.reshape(-1, 2)
        pi, sv = build_channel_perm_from_pairs(pairs, map_el)
        idxs.append(pi + offset)
        signs.append(sv)
        offset += len(pairs)
    return np.concatenate(idxs), np.concatenate(signs)


def build_flip180_perm(
    name: str = "skip3_d4",
    n_el: int = 16,
    rel_order: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact `flip+180 deg` reflection `(x, y) -> (-x, y)` permutation `e -> (n_el//2 - e) % n_el`.

    Works identically for both CW (`pyeit` `MeshCircle`) and CCW (`CEMMesh`) uniform rings
    centered on electrode 0 at angle 0 deg. It is an exact involution: applying twice yields identity.
    """
    pairs = build_protocol_pairs(name, n_el=n_el, rel_order=rel_order)
    half = n_el // 2
    return build_channel_perm_from_pairs(pairs, lambda e: (half - e) % n_el)


def build_axis_flip_maps_rel(
    name: str,
    n_el: int = 16,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Build exact x-axis (`y -> -y`) and y-axis (`x -> -x`) flip maps on `(n_el, C_tot)` rel-order tensors.

    Supported for full-excitation protocols (`adj_d1`, `skip1_d2`, `skip2_d3`, `skip3_d4`,
    `skip5_d6`, `hybrid_full`). Returns `((mx_idx, mx_sgn), (my_idx, my_sgn))` such that
    `x_flipped = x.reshape(-1)[idx] * sgn`.
    """
    if name in _SINGLE_DIST_EXC:
        pairs_a = build_protocol_pairs(name, n_el=n_el, rel_order=True)
        plist = [(pairs_a, len(pairs_a) // n_el, 0)]
    elif name == "hybrid_full":
        p_adj = build_protocol_pairs("adj_d1", n_el=n_el, rel_order=True)
        p_s3 = build_protocol_pairs("skip3_d4", n_el=n_el, rel_order=True)
        c_adj = len(p_adj) // n_el
        c_s3 = len(p_s3) // n_el
        plist = [(p_adj, c_adj, 0), (p_s3, c_s3, c_adj)]
    else:
        raise ValueError(f"Axis flip maps require full {n_el}-excitation protocol, got {name!r}")

    c_tot = sum(c_p for _, c_p, _ in plist)

    def _make_map(el_map: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.zeros((n_el, c_tot), dtype=np.int64)
        sgn = np.ones((n_el, c_tot), dtype=np.float64)
        for pairs, c_p, c_off in plist:
            pi, sv = build_channel_perm_from_pairs(pairs, lambda e: el_map[e])
            for k in range(len(pairs)):
                e_i, c_i = divmod(k, c_p)
                se, sc = divmod(int(pi[k]), c_p)
                idx[e_i, c_off + c_i] = se * c_tot + c_off + sc
                sgn[e_i, c_off + c_i] = float(sv[k])
        return idx, sgn

    half = n_el // 2
    mx = _make_map([(-l) % n_el for l in range(n_el)])
    my = _make_map([(half - l) % n_el for l in range(n_el)])
    return mx, my


def reshape_protocol_blocks(X: np.ndarray, proto_name: str, n_el: int = 16) -> np.ndarray:
    """Reshape `(N, M)` rel-order or std-order flat vector into `(N, n_exc, C)` ring tensor."""
    arr = np.atleast_2d(np.asarray(X))
    n_samples, m_tot = arr.shape
    if proto_name in _SINGLE_DIST_EXC:
        c = m_tot // n_el
        if c * n_el != m_tot:
            raise ValueError(f"M={m_tot} not divisible by n_el={n_el} for {proto_name!r}")
        return arr.reshape(n_samples, n_el, c)
    if proto_name == "opp_unique_d8":
        n_exc = n_el // 2
        c = m_tot // n_exc
        if c * n_exc != m_tot:
            raise ValueError(f"M={m_tot} not divisible by n_exc={n_exc} for 'opp_unique_d8'")
        return arr.reshape(n_samples, n_exc, c)
    if proto_name == "hybrid_full":
        c_adj = n_el - 3
        c_s3 = n_el - 4
        m_adj = n_el * c_adj
        m_s3 = n_el * c_s3
        if m_tot != m_adj + m_s3:
            raise ValueError(f"Expected M={m_adj + m_s3} for 'hybrid_full' (n_el={n_el}), got {m_tot}")
        return np.concatenate(
            [arr[:, :m_adj].reshape(n_samples, n_el, c_adj), arr[:, m_adj:].reshape(n_samples, n_el, c_s3)],
            axis=2,
        )
    raise ValueError(f"Block reshape unsupported for protocol {proto_name!r}")


def extract_protocol_voltages_from_basis(E: np.ndarray, proto: PyEITProtocol) -> np.ndarray:
    """Compute bipolar voltages `(v_n - v_m)` from grounded-basis matrix `E[src, meas_el]`."""
    ex = np.asarray(proto.ex_mat, dtype=np.int64)
    meas = np.asarray(proto.meas_mat, dtype=np.int64)
    if meas.ndim == 3:
        n_exc, n_meas, _ = meas.shape
        out = np.empty((n_exc, n_meas), dtype=E.dtype)
        for i in range(n_exc):
            a, b = int(ex[i, 0]), int(ex[i, 1])
            n = meas[i, :, 0]
            m = meas[i, :, 1]
            out[i] = (E[a, n] - E[b, n]) - (E[a, m] - E[b, m])
        return out.reshape(-1)
    n_meas = int(proto.n_meas)
    ex_rep = np.repeat(ex, n_meas, axis=0)
    a, b = ex_rep[:, 0], ex_rep[:, 1]
    n, m = meas[:, 0], meas[:, 1]
    return (E[a, n] - E[b, n]) - (E[a, m] - E[b, m])
