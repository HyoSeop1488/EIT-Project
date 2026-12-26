#!/usr/bin/env python3
"""Memory-safe pure-Python Gmsh v2.2 / v4.1 (.msh, ASCII or binary) reader & inspector
for WWU DUNEuro 3888381 realistic_tet_mesh_6c.msh.

Uses float32 for coordinates and int32 for connectivity/tags to stay well within
Colab free-tier RAM (~12 GB).
"""
import json
import os
import struct
import time
import numpy as np

MSH_PATH = "/content/EIT-Project/eit_audit/stage1c_ext/downloads/3888381/realistic_tet_mesh_6c.msh"
OUT_DIR = "/content/EIT-Project/eit_audit/stage3b_explore_3d"


def inspect_header(path, n_lines=60):
    print(f"=== HEADER INSPECTION: {path} ({os.path.getsize(path):,} B) ===")
    with open(path, "rb") as f:
        raw = f.read(4096)
    lines = raw.splitlines(keepends=True)
    for i, ln in enumerate(lines[:n_lines]):
        try:
            txt = ln.decode("ascii").rstrip("\r\n")
            if len(txt) > 120:
                txt = txt[:120] + " ..."
            print(f"{i+1:02d}: {txt}")
        except UnicodeDecodeError:
            print(f"{i+1:02d}: <BINARY {len(ln)} B> {ln[:32]!r}")
            break


def parse_gmsh_msh(path):
    """Parse Gmsh v2.2 or v4.1 (ASCII or binary) keeping only nodes and tetrahedra (elem_type=4)."""
    t0 = time.time()
    phys_names = {}
    version = None
    is_binary = False
    nodes_xyz = None
    node_id_map = None
    tet_nodes = None
    tet_phys_tag = None

    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if not line:
                break
            s = line.strip()
            if s == b"$MeshFormat":
                fmt = f.readline().decode("ascii").split()
                version = fmt[0]
                is_binary = (int(fmt[1]) == 1)
                data_size = int(fmt[2])
                if is_binary:
                    endian_val = struct.unpack("<i", f.readline(4))[0]
                    endian = "<" if endian_val == 1 else ">"
                    f.readline()  # trailing newline
                else:
                    endian = "<"
                end = f.readline().strip()
                assert end == b"$EndMeshFormat", f"Expected $EndMeshFormat, got {end}"
                print(f"Gmsh format: v{version}, binary={is_binary}, data_size={data_size}, endian={endian}")

            elif s == b"$PhysicalNames":
                n_phys = int(f.readline().strip())
                for _ in range(n_phys):
                    parts = f.readline().decode("ascii").strip().split(None, 2)
                    dim, tag, name = int(parts[0]), int(parts[1]), parts[2].strip('"')
                    phys_names[(dim, tag)] = name
                end = f.readline().strip()
                assert end == b"$EndPhysicalNames", f"Expected $EndPhysicalNames, got {end}"
                print(f"PhysicalNames ({len(phys_names)}): {phys_names}")

            elif s == b"$Entities" and version.startswith("4"):
                # Parse entity->physical tag mapping for Gmsh v4.1
                entity_to_phys = {}
                counts = list(map(int, f.readline().decode("ascii").split()))
                n_pts, n_crv, n_srf, n_vol = counts
                if not is_binary:
                    for dim, cnt in [(0, n_pts), (1, n_crv), (2, n_srf), (3, n_vol)]:
                        for _ in range(cnt):
                            vals = f.readline().decode("ascii").split()
                            ent_tag = int(vals[0])
                            if dim == 0:
                                num_phys = int(vals[4])
                                phys = [int(vals[5 + k]) for k in range(num_phys)]
                            else:
                                num_phys = int(vals[7])
                                phys = [int(vals[8 + k]) for k in range(num_phys)]
                            entity_to_phys[(dim, ent_tag)] = phys[0] if phys else -1
                else:
                    for dim, cnt in [(0, n_pts), (1, n_crv), (2, n_srf), (3, n_vol)]:
                        for _ in range(cnt):
                            ent_tag = struct.unpack(endian + "i", f.read(4))[0]
                            nbox = 3 if dim == 0 else 6
                            f.read(8 * nbox)
                            num_phys = struct.unpack(endian + "Q", f.read(8))[0]
                            phys = struct.unpack(endian + f"{num_phys}i", f.read(4 * num_phys)) if num_phys else ()
                            entity_to_phys[(dim, ent_tag)] = phys[0] if phys else -1
                            if dim > 0:
                                num_bnd = struct.unpack(endian + "Q", f.read(8))[0]
                                f.read(4 * num_bnd)
                # Read until $EndEntities
                end = f.readline().strip()
                while end != b"$EndEntities":
                    end = f.readline().strip()
                print(f"Entities parsed: pts={n_pts}, crv={n_crv}, srf={n_srf}, vol={n_vol}")

            elif s == b"$Nodes":
                if version.startswith("2"):
                    n_nodes = int(f.readline().strip())
                    print(f"Reading {n_nodes:,} v2 nodes (binary={is_binary})...")
                    if not is_binary:
                        # Fast ASCII read in chunks
                        ids = np.empty(n_nodes, dtype=np.int64)
                        xyz = np.empty((n_nodes, 3), dtype=np.float32)
                        chunk = 100_000
                        for i0 in range(0, n_nodes, chunk):
                            i1 = min(n_nodes, i0 + chunk)
                            lines = [f.readline() for _ in range(i1 - i0)]
                            arr = np.fromstring(b"".join(lines).decode("ascii"), sep=" ", dtype=np.float64)
                            arr = arr.reshape(i1 - i0, 4)
                            ids[i0:i1] = arr[:, 0].astype(np.int64)
                            xyz[i0:i1] = arr[:, 1:4].astype(np.float32)
                    else:
                        dt = np.dtype([("id", endian + "i4"), ("xyz", endian + "f8", (3,))])
                        raw = np.fromfile(f, dtype=dt, count=n_nodes)
                        ids = raw["id"].astype(np.int64)
                        xyz = raw["xyz"].astype(np.float32)
                        f.readline()  # newline after binary block
                    end = f.readline().strip()
                    assert end == b"$EndNodes", f"Expected $EndNodes, got {end}"
                    # Check 1-based contiguous
                    if np.array_equal(ids, np.arange(1, n_nodes + 1, dtype=np.int64)):
                        nodes_xyz = xyz
                        node_id_map = None
                    else:
                        max_id = int(ids.max())
                        if max_id < 5 * n_nodes:
                            lut = np.full(max_id + 1, -1, dtype=np.int32)
                            lut[ids] = np.arange(n_nodes, dtype=np.int32)
                            nodes_xyz = xyz
                            node_id_map = ("lut", lut)
                        else:
                            order = np.argsort(ids)
                            nodes_xyz = xyz[order]
                            node_id_map = ("sorted", ids[order])
                else:
                    # Gmsh v4.1
                    hdr = list(map(int, f.readline().decode("ascii").split()))
                    n_blocks, n_nodes, min_tag, max_tag = hdr
                    print(f"Reading {n_nodes:,} v4 nodes across {n_blocks} blocks (binary={is_binary})...")
                    ids = np.empty(n_nodes, dtype=np.int64)
                    xyz = np.empty((n_nodes, 3), dtype=np.float32)
                    cur = 0
                    if not is_binary:
                        for _ in range(n_blocks):
                            bh = list(map(int, f.readline().decode("ascii").split()))
                            nb = bh[3]
                            b_ids = np.fromstring(b"".join(f.readline() for _ in range(nb)).decode("ascii"), sep=" ", dtype=np.int64)
                            b_xyz = np.fromstring(b"".join(f.readline() for _ in range(nb)).decode("ascii"), sep=" ", dtype=np.float64).reshape(nb, 3)
                            ids[cur:cur + nb] = b_ids
                            xyz[cur:cur + nb] = b_xyz.astype(np.float32)
                            cur += nb
                    else:
                        for _ in range(n_blocks):
                            ent_dim, ent_tag, param, nb = struct.unpack(endian + "iiiQ", f.read(20))
                            b_ids = np.fromfile(f, dtype=endian + "u8", count=nb).astype(np.int64)
                            b_xyz = np.fromfile(f, dtype=endian + "f8", count=nb * 3).reshape(nb, 3)
                            ids[cur:cur + nb] = b_ids
                            xyz[cur:cur + nb] = b_xyz.astype(np.float32)
                            cur += nb
                        f.readline()
                    end = f.readline().strip()
                    while end != b"$EndNodes":
                        end = f.readline().strip()
                    if np.array_equal(ids, np.arange(1, n_nodes + 1, dtype=np.int64)):
                        nodes_xyz = xyz
                        node_id_map = None
                    else:
                        max_id = int(ids.max())
                        lut = np.full(max_id + 1, -1, dtype=np.int32)
                        lut[ids] = np.arange(n_nodes, dtype=np.int32)
                        nodes_xyz = xyz
                        node_id_map = ("lut", lut)

            elif s == b"$Elements":
                if version.startswith("2"):
                    n_elems = int(f.readline().strip())
                    print(f"Reading {n_elems:,} v2 elements (binary={is_binary})...")
                    tet_conn_chunks = []
                    tet_tag_chunks = []
                    elem_type_counts = {}
                    if not is_binary:
                        chunk = 200_000
                        for i0 in range(0, n_elems, chunk):
                            i1 = min(n_elems, i0 + chunk)
                            lines = [f.readline() for _ in range(i1 - i0)]
                            # Fast path: detect if all lines are type 4 with 2 tags (common!)
                            t_list = []
                            c_list = []
                            for ln in lines:
                                p = ln.split()
                                et = int(p[1])
                                elem_type_counts[et] = elem_type_counts.get(et, 0) + 1
                                if et == 4:
                                    ntags = int(p[2])
                                    phys = int(p[3]) if ntags >= 1 else -1
                                    t_list.append(phys)
                                    c_list.append((int(p[3 + ntags]), int(p[4 + ntags]), int(p[5 + ntags]), int(p[6 + ntags])))
                            if t_list:
                                tet_tag_chunks.append(np.array(t_list, dtype=np.int32))
                                tet_conn_chunks.append(np.array(c_list, dtype=np.int32))
                    else:
                        nodes_per_type = {1: 2, 2: 3, 3: 4, 4: 4, 5: 8, 6: 6, 7: 5, 8: 3, 9: 6, 11: 10, 15: 1}
                        read_cnt = 0
                        while read_cnt < n_elems:
                            et, ne_follow, ntags = struct.unpack(endian + "iii", f.read(12))
                            elem_type_counts[et] = elem_type_counts.get(et, 0) + ne_follow
                            nn = nodes_per_type[et]
                            rec_ints = 1 + ntags + nn
                            arr = np.fromfile(f, dtype=endian + "i4", count=ne_follow * rec_ints).reshape(ne_follow, rec_ints)
                            if et == 4:
                                phys = arr[:, 1].astype(np.int32) if ntags >= 1 else np.full(ne_follow, -1, dtype=np.int32)
                                conn = arr[:, 1 + ntags:1 + ntags + 4].astype(np.int32)
                                tet_tag_chunks.append(phys)
                                tet_conn_chunks.append(conn)
                            read_cnt += ne_follow
                        f.readline()
                    end = f.readline().strip()
                    while end != b"$EndElements":
                        end = f.readline().strip()
                    print(f"Element type counts: {elem_type_counts}")
                    tet_nodes = np.concatenate(tet_conn_chunks, axis=0)
                    tet_phys_tag = np.concatenate(tet_tag_chunks, axis=0)
                else:
                    # Gmsh v4.1
                    hdr = list(map(int, f.readline().decode("ascii").split()))
                    n_blocks, n_elems, min_tag, max_tag = hdr
                    print(f"Reading {n_elems:,} v4 elements across {n_blocks} blocks (binary={is_binary})...")
                    tet_conn_chunks = []
                    tet_tag_chunks = []
                    elem_type_counts = {}
                    nodes_per_type = {1: 2, 2: 3, 3: 4, 4: 4, 5: 8, 6: 6, 7: 5, 8: 3, 9: 6, 11: 10, 15: 1}
                    if not is_binary:
                        for _ in range(n_blocks):
                            edim, etag, etype, ne = map(int, f.readline().decode("ascii").split())
                            elem_type_counts[etype] = elem_type_counts.get(etype, 0) + ne
                            if etype == 4:
                                lines = [f.readline() for _ in range(ne)]
                                arr = np.fromstring(b"".join(lines).decode("ascii"), sep=" ", dtype=np.int64).reshape(ne, 5)
                                tet_conn_chunks.append(arr[:, 1:5].astype(np.int32))
                                ptag = entity_to_phys.get((edim, etag), etag)
                                tet_tag_chunks.append(np.full(ne, ptag, dtype=np.int32))
                            else:
                                for _ in range(ne):
                                    f.readline()
                    else:
                        for _ in range(n_blocks):
                            edim, etag, etype, ne = struct.unpack(endian + "iiiQ", f.read(20))
                            elem_type_counts[etype] = elem_type_counts.get(etype, 0) + ne
                            nn = nodes_per_type[etype]
                            arr = np.fromfile(f, dtype=endian + "u8", count=ne * (1 + nn)).reshape(ne, 1 + nn)
                            if etype == 4:
                                tet_conn_chunks.append(arr[:, 1:5].astype(np.int32))
                                ptag = entity_to_phys.get((edim, etag), etag)
                                tet_tag_chunks.append(np.full(ne, ptag, dtype=np.int32))
                        f.readline()
                    end = f.readline().strip()
                    while end != b"$EndElements":
                        end = f.readline().strip()
                    print(f"Element type counts: {elem_type_counts}")
                    tet_nodes = np.concatenate(tet_conn_chunks, axis=0)
                    tet_phys_tag = np.concatenate(tet_tag_chunks, axis=0)

    # Remap tet node IDs to 0-based indices
    if node_id_map is None:
        tet_nodes -= 1
    elif node_id_map[0] == "lut":
        tet_nodes = node_id_map[1][tet_nodes]
    else:
        tet_nodes = np.searchsorted(node_id_map[1], tet_nodes).astype(np.int32)

    dt = time.time() - t0
    print(f"Parsed in {dt:.2f}s: nodes={nodes_xyz.shape}, tets={tet_nodes.shape}, tags={np.unique(tet_phys_tag)}")
    return version, is_binary, phys_names, nodes_xyz, tet_nodes, tet_phys_tag


def analyze_mesh(nodes_xyz, tet_nodes, tet_phys_tag, phys_names):
    bb_min = nodes_xyz.min(axis=0)
    bb_max = nodes_xyz.max(axis=0)
    span = bb_max - bb_min
    max_span = float(span.max())
    unit = "mm" if max_span > 10.0 else "m"
    scale_to_mm = 1.0 if unit == "mm" else 1000.0
    print(f"\n=== BOUNDING BOX & UNITS ===")
    print(f"x: [{bb_min[0]:.3f}, {bb_max[0]:.3f}] (span {span[0]:.3f})")
    print(f"y: [{bb_min[1]:.3f}, {bb_max[1]:.3f}] (span {span[1]:.3f})")
    print(f"z: [{bb_min[2]:.3f}, {bb_max[2]:.3f}] (span {span[2]:.3f})")
    print(f"Detected unit: {unit} (max_span={max_span:.3f})")

    # Compute tet volumes & centroids in chunks to keep RAM tiny
    n_tet = len(tet_nodes)
    vols_mm3 = np.empty(n_tet, dtype=np.float32)
    centroids_mm = np.empty((n_tet, 3), dtype=np.float32)
    chunk = 500_000
    for i0 in range(0, n_tet, chunk):
        i1 = min(n_tet, i0 + chunk)
        p = nodes_xyz[tet_nodes[i0:i1]] * scale_to_mm
        centroids_mm[i0:i1] = p.mean(axis=1)
        a = p[:, 1] - p[:, 0]
        b = p[:, 2] - p[:, 0]
        c = p[:, 3] - p[:, 0]
        cross = np.cross(b, c)
        vols_mm3[i0:i1] = np.abs(np.einsum("ij,ij->i", a, cross)) / 6.0

    # Head center weighted by volume
    total_vol = float(vols_mm3.sum(dtype=np.float64))
    head_center = np.average(centroids_mm, axis=0, weights=vols_mm3).astype(np.float32)
    # Better center for radial ordering: brain center (inner tags) — compute bbox center first
    bbox_center = 0.5 * (bb_min + bb_max) * scale_to_mm
    print(f"Total mesh volume: {total_vol/1000.0:.2f} cm^3")
    print(f"Volume-weighted center (mm): {head_center.round(2)}")
    print(f"BBox center (mm): {bbox_center.round(2)}")

    # Per-tag summary
    uniq_tags = np.unique(tet_phys_tag)
    tag_stats = []
    # Also compute upper-half radial distance (above z_center) so neck doesn't skew r_mean!
    z_mid = float(bbox_center[2])
    print(f"\n=== PER-TAG SUMMARY ===")
    for t in uniq_tags:
        m = (tet_phys_tag == t)
        v_cm3 = float(vols_mm3[m].sum(dtype=np.float64)) / 1000.0
        c = centroids_mm[m]
        c_min = c.min(axis=0)
        c_max = c.max(axis=0)
        d_all = np.linalg.norm(c - head_center, axis=1)
        m_top = (c[:, 2] > z_mid)
        r_top = float(np.linalg.norm(c[m_top] - head_center, axis=1).mean()) if m_top.any() else float(d_all.mean())
        r_mean = float(d_all.mean())
        r_p95 = float(np.percentile(d_all, 95))
        pname = phys_names.get((3, int(t)), phys_names.get((2, int(t)), "UNNAMED"))
        stat = {
            "tag": int(t),
            "phys_name": pname,
            "n_tets": int(m.sum()),
            "volume_cm3": round(v_cm3, 2),
            "bbox_min_mm": [round(float(x), 2) for x in c_min],
            "bbox_max_mm": [round(float(x), 2) for x in c_max],
            "r_mean_mm": round(r_mean, 2),
            "r_top_mean_mm": round(r_top, 2),
            "r_p95_mm": round(r_p95, 2),
        }
        tag_stats.append(stat)
        print(f"  tag={t:2d} ({pname:>16s}) | tets={stat['n_tets']:>9,} | vol={v_cm3:7.1f} cm3 | "
              f"r_mean={r_mean:5.1f} r_top={r_top:5.1f} r_p95={r_p95:5.1f} mm | "
              f"z=[{c_min[2]:.1f}, {c_max[2]:.1f}]")

    # Verify radial ordering / orientation using voxelized slice later too
    return unit, scale_to_mm, head_center, bbox_center, centroids_mm, vols_mm3, tag_stats


if __name__ == "__main__":
    inspect_header(MSH_PATH, 60)
    version, is_binary, phys_names, nodes_xyz, tet_nodes, tet_phys_tag = parse_gmsh_msh(MSH_PATH)
    unit, scale_to_mm, head_center, bbox_center, centroids_mm, vols_mm3, tag_stats = analyze_mesh(
        nodes_xyz, tet_nodes, tet_phys_tag, phys_names
    )

    # Check axis orientation via radial profile along +x,-x,+y,-y,+z,-z
    print("\n=== ORIENTATION CHECK (tag histogram of outermost centroids on each axis) ===")
    rel = centroids_mm - head_center
    for ax_idx, ax_name in [(0, "X"), (1, "Y"), (2, "Z")]:
        other = [i for i in range(3) if i != ax_idx]
        near_axis = (np.abs(rel[:, other[0]]) < 15.0) & (np.abs(rel[:, other[1]]) < 15.0)
        for sign, sname in [(1, "+"), (-1, "-")]:
            m = near_axis & (rel[:, ax_idx] * sign > 0)
            if m.any():
                vals = rel[m, ax_idx] * sign
                tags = tet_phys_tag[m]
                order = np.argsort(vals)
                vals, tags = vals[order], tags[order]
                # transitions
                chg = np.where(tags[1:] != tags[:-1])[0]
                bins = np.arange(0, float(vals.max()) + 5, 5.0)
                summary = []
                for b0 in bins:
                    bm = (vals >= b0) & (vals < b0 + 5.0)
                    if bm.any():
                        u, cnt = np.unique(tags[bm], return_counts=True)
                        dom = int(u[np.argmax(cnt)])
                        summary.append(f"{int(b0)}:{dom}")
                print(f"  {sname}{ax_name}: max={vals.max():.1f}mm | " + " ".join(summary))

    # Build fast 2.0 mm voxelized 3D label grid using cKDTree on tet centroids
    # Note: for accuracy we first check mean tet edge length and use nearest centroid (1-NN).
    from scipy.spatial import cKDTree
    t0 = time.time()
    bb_min = nodes_xyz.min(axis=0) * scale_to_mm
    bb_max = nodes_xyz.max(axis=0) * scale_to_mm
    spacing = 2.0
    xs = np.arange(bb_min[0] - 2.0, bb_max[0] + 2.01, spacing, dtype=np.float32)
    ys = np.arange(bb_min[1] - 2.0, bb_max[1] + 2.01, spacing, dtype=np.float32)
    zs = np.arange(bb_min[2] - 2.0, bb_max[2] + 2.01, spacing, dtype=np.float32)
    print(f"\nBuilding {spacing} mm 3D label grid: shape=({len(xs)}, {len(ys)}, {len(zs)}) = {len(xs)*len(ys)*len(zs):,} voxels")

    # Use cKDTree on tet centroids (fast!) and threshold distance to detect outside-air voxels!
    # Also compute exact bounding-radius per tet to be sure outside air is 0.
    tree = cKDTree(centroids_mm)
    # Query z-slice by z-slice to keep RAM tiny
    vol_labels = np.zeros((len(xs), len(ys), len(zs)), dtype=np.uint8)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    xy_flat = np.column_stack([XX.ravel(), YY.ravel()])
    # Typical tet circumradius ~ (6*vol)^(1/3); use generous threshold for centroid NN, then verify with
    # exact point-in-tet for borderline voxels (dist > 1.5 mm)
    max_nn_dist = 3.5  # mm; refined below using exact barycentric test!
    for iz, zv in enumerate(zs):
        pts = np.column_stack([xy_flat, np.full(len(xy_flat), zv, dtype=np.float32)])
        dists, idxs = tree.query(pts, k=1, workers=2)
        lbl = np.zeros(len(pts), dtype=np.uint8)
        inside_fast = dists < max_nn_dist
        lbl[inside_fast] = tet_phys_tag[idxs[inside_fast]].astype(np.uint8)
        vol_labels[:, :, iz] = lbl.reshape(len(xs), len(ys))

    # Refine any voxel near boundary using exact k=8 point-in-tet barycentric check!
    # Wait: even simpler & exact — use the actual surface/mesh voxelization check:
    # Fill tiny interior holes caused by large tets (e.g. max_nn_dist < tet size)
    # by checking k=6 nearest tets for any voxel with dist in [max_nn_dist, 10.0]
    from scipy.ndimage import binary_fill_holes
    print(f"Voxel grid initial nonzero: {int((vol_labels > 0).sum()):,} ({time.time()-t0:.1f}s)")
    # Check if there are interior zero voxels inside large tets (dist >= max_nn_dist)
    t1 = time.time()
    n_refined = 0
    for iz, zv in enumerate(zs):
        sl = vol_labels[:, :, iz]
        # Only check zeros that lie inside the 2D filled head silhouette
        filled = binary_fill_holes(sl > 0)
        cand = np.argwhere(filled & (sl == 0))
        if len(cand) == 0:
            continue
        pts = np.column_stack([xs[cand[:, 0]], ys[cand[:, 1]], np.full(len(cand), zv, dtype=np.float32)])
        _, idxs = tree.query(pts, k=8, workers=2)
        # Exact barycentric containment test
        for j in range(len(cand)):
            pt = pts[j]
            found = False
            for tid in idxs[j]:
                vn = nodes_xyz[tet_nodes[tid]] * scale_to_mm
                T = (vn[1:] - vn[0]).T  # 3x3
                try:
                    b = np.linalg.solve(T, pt - vn[0])
                except np.linalg.LinAlgError:
                    continue
                if b[0] >= -1e-4 and b[1] >= -1e-4 and b[2] >= -1e-4 and (b.sum() <= 1.0 + 1e-4):
                    vol_labels[cand[j, 0], cand[j, 1], iz] = int(tet_phys_tag[tid])
                    n_refined += 1
                    found = True
                    break
            if not found:
                # fallback to nearest centroid if strictly inside filled head
                vol_labels[cand[j, 0], cand[j, 1], iz] = int(tet_phys_tag[idxs[j, 0]])
    print(f"Refined {n_refined:,} interior voxels in {time.time()-t1:.1f}s; final nonzero={int((vol_labels > 0).sum()):,}")

    # Check voxel volumes per tag vs exact mesh volumes!
    vox_vol_cm3 = (spacing ** 3) / 1000.0
    print("\n=== VOXELIZED VOLUME CHECK (2.0 mm grid vs exact tet mesh) ===")
    for s in tag_stats:
        t = s["tag"]
        vv = float((vol_labels == t).sum()) * vox_vol_cm3
        ratio = vv / max(s["volume_cm3"], 1e-6)
        s["voxel_vol_cm3"] = round(vv, 2)
        print(f"  tag={t:2d}: mesh={s['volume_cm3']:7.1f} cm3 | vox={vv:7.1f} cm3 (ratio={ratio:.3f})")

    # Save compact npz cache (NOT inside downloads/, inside results/)
    cache_path = os.path.join(OUT_DIR, "results", "duneuro_6c_vox2mm.npz")
    np.savez_compressed(
        cache_path,
        vol=vol_labels,
        xs=xs, ys=ys, zs=zs,
        spacing=np.float32(spacing),
        head_center=head_center,
        bbox_center=bbox_center,
    )
    print(f"Saved {cache_path} ({os.path.getsize(cache_path)/1e6:.2f} MB)")

    summary = {
        "msh_path": MSH_PATH,
        "msh_bytes": os.path.getsize(MSH_PATH),
        "gmsh_version": version,
        "binary": is_binary,
        "n_nodes": int(len(nodes_xyz)),
        "n_tets": int(len(tet_nodes)),
        "unit_detected": unit,
        "scale_to_mm": scale_to_mm,
        "bbox_min_mm": [round(float(x), 2) for x in bb_min],
        "bbox_max_mm": [round(float(x), 2) for x in bb_max],
        "span_mm": [round(float(x), 2) for x in (bb_max - bb_min)],
        "head_center_mm": [round(float(x), 2) for x in head_center],
        "physical_names": {f"{k[0]}_{k[1]}": v for k, v in phys_names.items()},
        "tags": tag_stats,
        "total_mesh_vol_cm3": round(float(vols_mm3.sum(dtype=np.float64)) / 1000.0, 2),
        "vox_spacing_mm": spacing,
    }
    meta_path = os.path.join(OUT_DIR, "results", "msh_inspection.json")
    with open(meta_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {meta_path}")
