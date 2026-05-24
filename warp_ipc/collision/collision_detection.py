"""
Collision detection for mesh-mesh contact.

Two-level broad phase:
1. Body-level AABB: quickly eliminate distant body pairs (numpy broadcasting)
2. Per-body KD-tree: cross-query between overlapping bodies, vectorized filtering

Candidates are rebuilt each frame using current positions.

Reference: LibUIPC uses BVH-based broad phase for larger scenes.
"""

import numpy as np
from scipy.spatial import cKDTree


def _build_vert_body_map(n_verts, body_vert_ranges):
    """Build per-vertex body index array. -1 = no body."""
    body_map = np.full(n_verts, -1, dtype=np.int32)
    for bi, (start, end) in enumerate(body_vert_ranges):
        body_map[start:end] = bi
    return body_map


def _compute_body_aabbs_fast(positions, body_vert_ranges, surf_verts, inflation):
    """Compute per-body AABBs using numpy vectorization."""
    n_bodies = len(body_vert_ranges)
    max_vert = max(end for _, end in body_vert_ranges)
    body_map = _build_vert_body_map(max_vert, body_vert_ranges)

    # Get body IDs for all surface vertices
    sv_bodies = body_map[surf_verts]
    sv_pos = positions[surf_verts]

    aabb_min = np.full((n_bodies, 3), np.inf, dtype=np.float64)
    aabb_max = np.full((n_bodies, 3), -np.inf, dtype=np.float64)

    # Vectorized scatter min/max
    valid = sv_bodies >= 0
    sv_b = sv_bodies[valid]
    sv_p = sv_pos[valid]

    # Use np.minimum.at / np.maximum.at for scatter reduction
    np.minimum.at(aabb_min, sv_b, sv_p)
    np.maximum.at(aabb_max, sv_b, sv_p)

    aabb_min -= inflation
    aabb_max += inflation

    return aabb_min, aabb_max, body_map


def _find_overlapping_body_pairs_fast(aabb_min, aabb_max):
    """Find all pairs of bodies with overlapping AABBs using numpy broadcasting."""
    # overlap iff all dims: min_i <= max_j AND min_j <= max_i
    overlap = np.all(
        (aabb_min[:, None, :] <= aabb_max[None, :, :]) &
        (aabb_min[None, :, :] <= aabb_max[:, None, :]),
        axis=2,
    )
    # Only upper triangle (i < j) and exclude self
    rows, cols = np.where(np.triu(overlap, k=1))
    return rows, cols  # parallel arrays of body indices


def _group_by_body(labels, n_bodies):
    """Group indices by body label using argsort. Returns list of numpy arrays."""
    order = np.argsort(labels, kind='stable')
    sorted_labels = labels[order]
    # Find boundaries
    changes = np.where(np.diff(sorted_labels) != 0)[0] + 1
    splits = np.split(order, changes)
    result = [np.empty(0, dtype=np.int64)] * n_bodies
    for chunk in splits:
        if len(chunk) > 0:
            bi = labels[chunk[0]]
            if 0 <= bi < n_bodies:
                result[bi] = chunk
    return result


def _build_body_prim_index(surf_verts_np, surf_tris_np, surf_edges_np, body_map, n_bodies):
    """Build per-body primitive indices using argsort groupby."""
    # Surface vertices per body (as numpy arrays, not Python lists)
    sv_bodies = body_map[surf_verts_np]
    sv_groups = _group_by_body(sv_bodies, n_bodies)
    body_verts = [surf_verts_np[g] if len(g) > 0 else np.empty(0, dtype=np.int32)
                  for g in sv_groups]

    # Surface triangles per body
    body_tris = [np.empty(0, dtype=np.int64)] * n_bodies
    if len(surf_tris_np) > 0:
        tri_bodies = body_map[surf_tris_np[:, 0]]
        tri_groups = _group_by_body(tri_bodies, n_bodies)
        body_tris = [g if len(g) > 0 else np.empty(0, dtype=np.int64) for g in tri_groups]

    # Surface edges per body
    body_edges = [np.empty(0, dtype=np.int64)] * n_bodies
    if len(surf_edges_np) > 0:
        edge_bodies = body_map[surf_edges_np[:, 0]]
        edge_groups = _group_by_body(edge_bodies, n_bodies)
        body_edges = [g if len(g) > 0 else np.empty(0, dtype=np.int64) for g in edge_groups]

    return body_verts, body_tris, body_edges


def _flatten_query_ball_tree(nearby):
    """Flatten query_ball_tree result (list of lists) into (source_idx, target_idx) arrays."""
    if not nearby:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    lengths = np.array([len(x) for x in nearby], dtype=np.int64)
    total = lengths.sum()
    if total == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    source = np.repeat(np.arange(len(nearby), dtype=np.int64), lengths)
    target = np.concatenate([np.array(x, dtype=np.int64) for x in nearby if len(x) > 0])
    return source, target


def build_all_candidates(
    surf_verts_np, surf_tris_np, surf_edges_np, body_vert_ranges,
    positions, d_hat=0.01,
):
    """Build all candidate types (PT/EE/PE/PP) using per-body KD-tree cross-query.

    Two-level approach:
    1. Body-level AABB to find overlapping body pairs (fast numpy broadcast)
    2. Per-body KD-trees crossed between overlapping pairs, vectorized filtering
    """
    empty = np.zeros((0, 2), dtype=np.int32)
    if body_vert_ranges is None or len(body_vert_ranges) == 0 or positions is None:
        return (
            _build_pt_candidates_brute(surf_verts_np, surf_tris_np, body_vert_ranges),
            _build_ee_candidates_brute(surf_edges_np, body_vert_ranges),
            _build_pe_candidates_brute(surf_verts_np, surf_edges_np, body_vert_ranges),
            _build_pp_candidates_brute(surf_verts_np, body_vert_ranges),
        )

    n_bodies = len(body_vert_ranges)

    # Level 1: Body-level AABB pruning
    aabb_min, aabb_max, body_map = _compute_body_aabbs_fast(
        positions, body_vert_ranges, surf_verts_np, d_hat)
    rows, cols = _find_overlapping_body_pairs_fast(aabb_min, aabb_max)

    if len(rows) == 0:
        return empty, empty, empty, empty

    # Build per-body primitive index
    body_verts, body_tris, body_edges = _build_body_prim_index(
        surf_verts_np, surf_tris_np, surf_edges_np, body_map, n_bodies)

    # Build per-body KD-trees for active bodies
    active_bodies = set(np.unique(np.concatenate([rows, cols])).tolist())

    # Per-body vertex trees
    body_vtrees = {}  # body_id -> (tree, vpos, global_vert_ids)
    for bi in active_bodies:
        bv = body_verts[bi]
        if len(bv) > 0:
            bv = np.asarray(bv, dtype=np.int32)
            vp = positions[bv]
            body_vtrees[bi] = (cKDTree(vp), vp, bv)

    # Per-body triangle data (centroids + KD-tree)
    body_tri_data = {}  # body_id -> (tree, centroids, tri_pos, half_diag, global_tri_ids)
    for bi in active_bodies:
        bt = body_tris[bi]
        if len(bt) > 0:
            bt = np.asarray(bt, dtype=np.int64)
            tri_v = surf_tris_np[bt]
            tp = positions[tri_v.ravel()].reshape(len(bt), 3, 3)
            tc = tp.mean(axis=1)
            hd = np.max(np.linalg.norm(tp - tc[:, None, :], axis=2), axis=1)
            body_tri_data[bi] = (cKDTree(tc), tc, tp, hd, bt)

    # Per-body edge data (centroids + KD-tree)
    body_edge_data = {}  # body_id -> (tree, centroids, e_min, e_max, global_edge_ids)
    for bi in active_bodies:
        be = body_edges[bi]
        if len(be) > 0:
            be = np.asarray(be, dtype=np.int64)
            ev = surf_edges_np[be]
            ep = positions[ev.ravel()].reshape(len(be), 2, 3)
            ec = ep.mean(axis=1)
            e_min = ep.min(axis=1) - d_hat
            e_max = ep.max(axis=1) + d_hat
            body_edge_data[bi] = (cKDTree(ec), ec, e_min, e_max, be)

    # Cross-query between all overlapping body pairs
    pt_results = []
    ee_set = set()
    pe_results = []
    pp_set = set()

    for bi, bj in zip(rows, cols):
        # --- PT: verts_a vs tris_b (both directions) ---
        for va_body, tb_body in [(bi, bj), (bj, bi)]:
            if va_body not in body_vtrees or tb_body not in body_tri_data:
                continue
            vtree, vpos, bv = body_vtrees[va_body]
            ttree, tc, tp, hd, bt = body_tri_data[tb_body]
            max_r = float(np.max(hd)) + d_hat

            nearby = ttree.query_ball_tree(vtree, max_r)
            ti_arr, vi_arr = _flatten_query_ball_tree(nearby)
            if len(ti_arr) == 0:
                continue

            # Vectorized filtering
            verts_global = bv[vi_arr]
            tris_global = bt[ti_arr]
            tri_verts = surf_tris_np[tris_global]
            not_adj = ((verts_global != tri_verts[:, 0]) &
                       (verts_global != tri_verts[:, 1]) &
                       (verts_global != tri_verts[:, 2]))
            if not np.any(not_adj):
                continue
            ti_f = ti_arr[not_adj]
            vi_f = vi_arr[not_adj]

            # AABB check
            v_p = vpos[vi_f]
            t_min = tp[ti_f].min(axis=1) - d_hat
            t_max = tp[ti_f].max(axis=1) + d_hat
            ok = np.all((v_p >= t_min) & (v_p <= t_max), axis=1)
            if np.any(ok):
                pt_results.append(np.column_stack([
                    bv[vi_f[ok]], bt[ti_f[ok]]]).astype(np.int32))

        # --- EE: edges_a vs edges_b ---
        if bi in body_edge_data and bj in body_edge_data:
            tree_a, _, emin_a, emax_a, be_a = body_edge_data[bi]
            tree_b, _, emin_b, emax_b, be_b = body_edge_data[bj]
            # Radius: max half-diagonal of any edge AABB
            max_hd_a = float(np.max(emax_a - emin_a)) / 2
            max_hd_b = float(np.max(emax_b - emin_b)) / 2
            max_r = max_hd_a + max_hd_b + d_hat

            nearby = tree_a.query_ball_tree(tree_b, max_r)
            ai_arr, bi_arr = _flatten_query_ball_tree(nearby)
            if len(ai_arr) == 0:
                continue

            # No shared vertices (vectorized)
            va = surf_edges_np[be_a[ai_arr]]  # (k, 2)
            vb = surf_edges_np[be_b[bi_arr]]  # (k, 2)
            shared = ((va[:, 0:1] == vb).any(axis=1) |
                      (va[:, 1:2] == vb).any(axis=1))
            mask = ~shared
            if not np.any(mask):
                continue
            ai_f = ai_arr[mask]
            bi_f = bi_arr[mask]

            # AABB overlap
            overlap = (np.all(emin_a[ai_f] <= emax_b[bi_f], axis=1) &
                       np.all(emin_b[bi_f] <= emax_a[ai_f], axis=1))
            if np.any(overlap):
                ea_g = be_a[ai_f[overlap]]
                eb_g = be_b[bi_f[overlap]]
                # Consistent ordering
                swap = ea_g > eb_g
                ea_g[swap], eb_g[swap] = eb_g[swap].copy(), ea_g[swap].copy()
                for a, b in zip(ea_g, eb_g):
                    ee_set.add((int(a), int(b)))

        # --- PE: verts_a vs edges_b (both directions) ---
        for va_body, eb_body in [(bi, bj), (bj, bi)]:
            if va_body not in body_vtrees or eb_body not in body_edge_data:
                continue
            vtree, vpos, bv = body_vtrees[va_body]
            etree, _, emin, emax, be = body_edge_data[eb_body]
            max_hd = float(np.max(emax - emin)) / 2
            max_r = max_hd + d_hat

            nearby = etree.query_ball_tree(vtree, max_r)
            ei_arr, vi_arr = _flatten_query_ball_tree(nearby)
            if len(ei_arr) == 0:
                continue

            verts_global = bv[vi_arr]
            edges_verts = surf_edges_np[be[ei_arr]]
            not_adj = ((verts_global != edges_verts[:, 0]) &
                       (verts_global != edges_verts[:, 1]))
            if not np.any(not_adj):
                continue
            ei_f = ei_arr[not_adj]
            vi_f = vi_arr[not_adj]

            # AABB check
            v_p = vpos[vi_f]
            ok = np.all((v_p >= emin[ei_f]) & (v_p <= emax[ei_f]), axis=1)
            if np.any(ok):
                pe_results.append(np.column_stack([
                    bv[vi_f[ok]], be[ei_f[ok]]]).astype(np.int32))

        # --- PP: verts_a vs verts_b ---
        if bi in body_vtrees and bj in body_vtrees:
            vtree_a, vpos_a, bv_a = body_vtrees[bi]
            vtree_b, vpos_b, bv_b = body_vtrees[bj]

            nearby = vtree_a.query_ball_tree(vtree_b, d_hat * 2)
            ai_arr, bi_arr = _flatten_query_ball_tree(nearby)
            if len(ai_arr) == 0:
                continue

            # Distance check
            diff = vpos_a[ai_arr] - vpos_b[bi_arr]
            dist_sq = (diff * diff).sum(axis=1)
            close = dist_sq < (d_hat * 2) ** 2
            if np.any(close):
                va = bv_a[ai_arr[close]]
                vb = bv_b[bi_arr[close]]
                swap = va > vb
                va[swap], vb[swap] = vb[swap].copy(), va[swap].copy()
                for a, b in zip(va, vb):
                    pp_set.add((int(a), int(b)))

    # Assemble results
    pt = np.vstack(pt_results).astype(np.int32) if pt_results else empty
    ee = np.array(sorted(ee_set), dtype=np.int32) if ee_set else empty
    pe = np.vstack(pe_results).astype(np.int32) if pe_results else empty
    pp = np.array(sorted(pp_set), dtype=np.int32) if pp_set else empty

    return pt, ee, pe, pp


def _pt_pairs_for_body_pair(positions, surf_tris_np, verts_a, tris_b, d_hat):
    """Generate PT candidates between two bodies using vectorized AABB distance check."""
    if len(verts_a) == 0 or len(tris_b) == 0:
        return []

    va = np.asarray(verts_a, dtype=np.int32)
    tb = np.asarray(tris_b, dtype=np.int64)

    vpos = positions[va]

    tri_verts = surf_tris_np[tb]
    tri_pos = positions[tri_verts.flatten()].reshape(len(tb), 3, 3)
    t_min = tri_pos.min(axis=1) - d_hat
    t_max = tri_pos.max(axis=1) + d_hat

    overlap = np.all(
        (vpos[:, None, :] >= t_min[None, :, :]) &
        (vpos[:, None, :] <= t_max[None, :, :]),
        axis=2,
    )

    vi_idx, ti_idx = np.where(overlap)
    if len(vi_idx) == 0:
        return []

    result_v = va[vi_idx]
    result_t = tb[ti_idx]
    tri_v = surf_tris_np[result_t]
    not_adj = (result_v != tri_v[:, 0]) & (result_v != tri_v[:, 1]) & (result_v != tri_v[:, 2])

    if not np.any(not_adj):
        return []

    return np.column_stack([result_v[not_adj], result_t[not_adj]])


def _ee_pairs_for_body_pair(positions, surf_edges_np, edges_a, edges_b, d_hat):
    """Generate EE candidates between two bodies using vectorized AABB check."""
    if len(edges_a) == 0 or len(edges_b) == 0:
        return []

    ea = np.asarray(edges_a, dtype=np.int64)
    eb = np.asarray(edges_b, dtype=np.int64)

    ea_verts = surf_edges_np[ea]
    ea_pos = positions[ea_verts.flatten()].reshape(len(ea), 2, 3)
    ea_min = ea_pos.min(axis=1) - d_hat
    ea_max = ea_pos.max(axis=1) + d_hat

    eb_verts = surf_edges_np[eb]
    eb_pos = positions[eb_verts.flatten()].reshape(len(eb), 2, 3)
    eb_min = eb_pos.min(axis=1) - d_hat
    eb_max = eb_pos.max(axis=1) + d_hat

    overlap = np.all(
        (ea_min[:, None, :] <= eb_max[None, :, :]) &
        (eb_min[None, :, :] <= ea_max[:, None, :]),
        axis=2,
    )

    ai, bi = np.where(overlap)
    if len(ai) == 0:
        return []

    result_ea = ea[ai]
    result_eb = eb[bi]

    va = surf_edges_np[result_ea]
    vb = surf_edges_np[result_eb]
    shared = ((va[:, 0:1] == vb).any(axis=1) | (va[:, 1:2] == vb).any(axis=1))
    valid = ~shared
    if not np.any(valid):
        return []

    e_a = result_ea[valid]
    e_b = result_eb[valid]
    swap = e_a > e_b
    e_a[swap], e_b[swap] = e_b[swap].copy(), e_a[swap].copy()

    return np.column_stack([e_a, e_b])


def _pe_pairs_for_body_pair(positions, surf_edges_np, verts_a, edges_b, d_hat):
    """Generate PE candidates between two bodies using vectorized AABB check."""
    if len(verts_a) == 0 or len(edges_b) == 0:
        return []

    va = np.asarray(verts_a, dtype=np.int32)
    eb = np.asarray(edges_b, dtype=np.int64)

    vpos = positions[va]

    eb_verts = surf_edges_np[eb]
    eb_pos = positions[eb_verts.flatten()].reshape(len(eb), 2, 3)
    eb_min = eb_pos.min(axis=1) - d_hat
    eb_max = eb_pos.max(axis=1) + d_hat

    overlap = np.all(
        (vpos[:, None, :] >= eb_min[None, :, :]) &
        (vpos[:, None, :] <= eb_max[None, :, :]),
        axis=2,
    )

    vi_idx, ei_idx = np.where(overlap)
    if len(vi_idx) == 0:
        return []

    result_v = va[vi_idx]
    result_e = eb[ei_idx]
    ev = surf_edges_np[result_e]
    not_adj = (result_v != ev[:, 0]) & (result_v != ev[:, 1])
    if not np.any(not_adj):
        return []
    return np.column_stack([result_v[not_adj], result_e[not_adj]])


def _pp_pairs_for_body_pair(positions, verts_a, verts_b, d_hat):
    """Generate PP candidates between two bodies using vectorized distance check."""
    if len(verts_a) == 0 or len(verts_b) == 0:
        return []

    va = np.asarray(verts_a, dtype=np.int32)
    vb = np.asarray(verts_b, dtype=np.int32)

    pa = positions[va]
    pb = positions[vb]

    diff = pa[:, None, :] - pb[None, :, :]
    dist_sq = (diff * diff).sum(axis=2)
    d_hat_sq = (d_hat * 2.0) ** 2

    ai, bi = np.where(dist_sq < d_hat_sq)
    if len(ai) == 0:
        return []

    result_a = va[ai]
    result_b = vb[bi]
    swap = result_a > result_b
    result_a[swap], result_b[swap] = result_b[swap].copy(), result_a[swap].copy()

    return np.column_stack([result_a, result_b])


def build_pt_candidates(
    surf_verts_np, surf_tris_np, body_vert_ranges=None,
    positions=None, d_hat=0.01,
):
    """Build PT candidates with vectorized two-level broad phase."""
    if body_vert_ranges is None or len(body_vert_ranges) == 0 or positions is None:
        return _build_pt_candidates_brute(surf_verts_np, surf_tris_np, body_vert_ranges)

    n_bodies = len(body_vert_ranges)
    aabb_min, aabb_max, body_map = _compute_body_aabbs_fast(
        positions, body_vert_ranges, surf_verts_np, d_hat)
    rows, cols = _find_overlapping_body_pairs_fast(aabb_min, aabb_max)

    if len(rows) == 0:
        return np.zeros((0, 2), dtype=np.int32)

    body_verts, body_tris, _ = _build_body_prim_index(
        surf_verts_np, surf_tris_np, np.zeros((0, 2), dtype=np.int32), body_map, n_bodies)

    candidates = []
    for bi, bj in zip(rows, cols):
        candidates.extend(_pt_pairs_for_body_pair(
            positions, surf_tris_np, body_verts[bi], body_tris[bj], d_hat))
        candidates.extend(_pt_pairs_for_body_pair(
            positions, surf_tris_np, body_verts[bj], body_tris[bi], d_hat))

    if not candidates:
        return np.zeros((0, 2), dtype=np.int32)
    return np.array(candidates, dtype=np.int32)


def build_ee_candidates(
    surf_edges_np, body_vert_ranges=None,
    positions=None, d_hat=0.01, surf_verts_np=None,
):
    """Build EE candidates with vectorized two-level broad phase."""
    if body_vert_ranges is None or len(body_vert_ranges) == 0 or positions is None:
        return _build_ee_candidates_brute(surf_edges_np, body_vert_ranges)

    if surf_verts_np is None:
        surf_verts_np = np.unique(surf_edges_np.flatten()).astype(np.int32)

    n_bodies = len(body_vert_ranges)
    aabb_min, aabb_max, body_map = _compute_body_aabbs_fast(
        positions, body_vert_ranges, surf_verts_np, d_hat)
    rows, cols = _find_overlapping_body_pairs_fast(aabb_min, aabb_max)

    if len(rows) == 0:
        return np.zeros((0, 2), dtype=np.int32)

    _, _, body_edges = _build_body_prim_index(
        surf_verts_np, np.zeros((0, 3), dtype=np.int32), surf_edges_np, body_map, n_bodies)

    candidates = []
    for bi, bj in zip(rows, cols):
        candidates.extend(_ee_pairs_for_body_pair(
            positions, surf_edges_np, body_edges[bi], body_edges[bj], d_hat))

    if not candidates:
        return np.zeros((0, 2), dtype=np.int32)
    return np.unique(np.array(candidates, dtype=np.int32), axis=0)


def build_pe_candidates(
    surf_verts_np, surf_edges_np, body_vert_ranges=None,
    positions=None, d_hat=0.01,
):
    """Build PE candidates with vectorized two-level broad phase."""
    if body_vert_ranges is None or len(body_vert_ranges) == 0 or positions is None:
        return _build_pe_candidates_brute(surf_verts_np, surf_edges_np, body_vert_ranges)

    n_bodies = len(body_vert_ranges)
    aabb_min, aabb_max, body_map = _compute_body_aabbs_fast(
        positions, body_vert_ranges, surf_verts_np, d_hat)
    rows, cols = _find_overlapping_body_pairs_fast(aabb_min, aabb_max)

    if len(rows) == 0:
        return np.zeros((0, 2), dtype=np.int32)

    body_verts, _, body_edges = _build_body_prim_index(
        surf_verts_np, np.zeros((0, 3), dtype=np.int32), surf_edges_np, body_map, n_bodies)

    candidates = []
    for bi, bj in zip(rows, cols):
        candidates.extend(_pe_pairs_for_body_pair(
            positions, surf_edges_np, body_verts[bi], body_edges[bj], d_hat))
        candidates.extend(_pe_pairs_for_body_pair(
            positions, surf_edges_np, body_verts[bj], body_edges[bi], d_hat))

    if not candidates:
        return np.zeros((0, 2), dtype=np.int32)
    return np.array(candidates, dtype=np.int32)


def build_pp_candidates(
    surf_verts_np, body_vert_ranges=None,
    positions=None, d_hat=0.01,
):
    """Build PP candidates with vectorized two-level broad phase."""
    if body_vert_ranges is None or len(body_vert_ranges) == 0 or positions is None:
        return _build_pp_candidates_brute(surf_verts_np, body_vert_ranges)

    n_bodies = len(body_vert_ranges)
    aabb_min, aabb_max, body_map = _compute_body_aabbs_fast(
        positions, body_vert_ranges, surf_verts_np, d_hat)
    rows, cols = _find_overlapping_body_pairs_fast(aabb_min, aabb_max)

    if len(rows) == 0:
        return np.zeros((0, 2), dtype=np.int32)

    body_verts, _, _ = _build_body_prim_index(
        surf_verts_np, np.zeros((0, 3), dtype=np.int32), np.zeros((0, 2), dtype=np.int32),
        body_map, n_bodies)

    candidates = []
    for bi, bj in zip(rows, cols):
        candidates.extend(_pp_pairs_for_body_pair(
            positions, body_verts[bi], body_verts[bj], d_hat))

    if not candidates:
        return np.zeros((0, 2), dtype=np.int32)
    return np.unique(np.array(candidates, dtype=np.int32), axis=0)


# --- Brute-force fallbacks (for small scenes without body ranges) ---

def _build_pt_candidates_brute(surf_verts_np, surf_tris_np, body_vert_ranges):
    body_map = None
    if body_vert_ranges is not None and len(body_vert_ranges) > 0:
        max_vert = max(end for _, end in body_vert_ranges)
        body_map = _build_vert_body_map(max_vert, body_vert_ranges)
    candidates = []
    for vi in surf_verts_np:
        vi_body = body_map[vi] if body_map is not None else -1
        for ti in range(len(surf_tris_np)):
            tri = surf_tris_np[ti]
            if vi == tri[0] or vi == tri[1] or vi == tri[2]:
                continue
            if body_map is not None and vi_body >= 0:
                if body_map[tri[0]] == vi_body:
                    continue
            candidates.append([int(vi), ti])
    if not candidates:
        return np.zeros((0, 2), dtype=np.int32)
    return np.array(candidates, dtype=np.int32)


def _build_ee_candidates_brute(surf_edges_np, body_vert_ranges):
    n_edges = len(surf_edges_np)
    body_map = None
    if body_vert_ranges is not None and len(body_vert_ranges) > 0:
        max_vert = max(end for _, end in body_vert_ranges)
        body_map = _build_vert_body_map(max_vert, body_vert_ranges)
    candidates = []
    for i in range(n_edges):
        ei = surf_edges_np[i]
        ei_body = body_map[ei[0]] if body_map is not None else -1
        for j in range(i + 1, n_edges):
            ej = surf_edges_np[j]
            if ei[0] == ej[0] or ei[0] == ej[1] or ei[1] == ej[0] or ei[1] == ej[1]:
                continue
            if body_map is not None and ei_body >= 0:
                if body_map[ej[0]] == ei_body:
                    continue
            candidates.append([i, j])
    if not candidates:
        return np.zeros((0, 2), dtype=np.int32)
    return np.array(candidates, dtype=np.int32)


def _build_pe_candidates_brute(surf_verts_np, surf_edges_np, body_vert_ranges):
    body_map = None
    if body_vert_ranges is not None and len(body_vert_ranges) > 0:
        max_vert = max(end for _, end in body_vert_ranges)
        body_map = _build_vert_body_map(max_vert, body_vert_ranges)
    candidates = []
    for vi in surf_verts_np:
        vi_body = body_map[vi] if body_map is not None else -1
        for ei in range(len(surf_edges_np)):
            edge = surf_edges_np[ei]
            if vi == edge[0] or vi == edge[1]:
                continue
            if body_map is not None and vi_body >= 0:
                if body_map[edge[0]] == vi_body:
                    continue
            candidates.append([int(vi), ei])
    if not candidates:
        return np.zeros((0, 2), dtype=np.int32)
    return np.array(candidates, dtype=np.int32)


def _build_pp_candidates_brute(surf_verts_np, body_vert_ranges):
    body_map = None
    if body_vert_ranges is not None and len(body_vert_ranges) > 0:
        max_vert = max(end for _, end in body_vert_ranges)
        body_map = _build_vert_body_map(max_vert, body_vert_ranges)
    candidates = []
    n_sv = len(surf_verts_np)
    for i in range(n_sv):
        vi = surf_verts_np[i]
        vi_body = body_map[vi] if body_map is not None else -1
        for j in range(i + 1, n_sv):
            vj = surf_verts_np[j]
            if body_map is not None and vi_body >= 0:
                if body_map[vj] == vi_body:
                    continue
            candidates.append([int(vi), int(vj)])
    if not candidates:
        return np.zeros((0, 2), dtype=np.int32)
    return np.array(candidates, dtype=np.int32)
