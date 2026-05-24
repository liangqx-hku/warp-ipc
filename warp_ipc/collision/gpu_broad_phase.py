"""
GPU-accelerated broad phase for mesh-mesh contact detection.

Optimized two-level approach:
1. GPU kernel computes per-body AABBs → small download to CPU
2. CPU numpy finds overlapping body pairs (N^2 broadcast)
3. Per-body cKDTree cross-query for fine-grained candidate generation

The GPU AABB step replaces the CPU AABB computation, and the
cKDTree approach is retained for candidate generation (it's essential
for large bodies like the ball mesh with 1647 verts).
"""

import numpy as np
import warp as wp
from scipy.spatial import cKDTree
from ..core.types import vec3d


class GPUBroadPhase:
    """GPU-accelerated broad phase collision detection for ABD bodies."""

    def __init__(
        self,
        n_verts: int,
        surf_verts_np: np.ndarray,
        surf_tris_np: np.ndarray,
        surf_edges_np: np.ndarray,
        body_vert_ranges: list,
        device: str = "cuda:0",
    ):
        self.device = device
        self.n_verts = n_verts
        self.n_bodies = len(body_vert_ranges)

        # Store surface data
        self._surf_verts_np = surf_verts_np
        self._surf_tris_np = surf_tris_np
        self._surf_edges_np = surf_edges_np
        self._body_vert_ranges = body_vert_ranges

        # Build per-vertex body map
        self._body_map = np.full(n_verts, -1, dtype=np.int32)
        for bi, (start, end) in enumerate(body_vert_ranges):
            self._body_map[start:end] = bi

        # Precompute per-body surface primitives
        sv_bodies = self._body_map[surf_verts_np]
        self._body_surf_verts = self._group_by_body(surf_verts_np, sv_bodies)

        if len(surf_tris_np) > 0:
            tri_bodies = self._body_map[surf_tris_np[:, 0]]
            self._body_surf_tri_idx = self._group_by_body(
                np.arange(len(surf_tris_np), dtype=np.int64), tri_bodies)
        else:
            self._body_surf_tri_idx = [np.empty(0, dtype=np.int64)] * self.n_bodies

        if len(surf_edges_np) > 0:
            edge_bodies = self._body_map[surf_edges_np[:, 0]]
            self._body_surf_edge_idx = self._group_by_body(
                np.arange(len(surf_edges_np), dtype=np.int64), edge_bodies)
        else:
            self._body_surf_edge_idx = [np.empty(0, dtype=np.int64)] * self.n_bodies

        # GPU buffers for per-body AABBs
        self._aabb_min_flat = wp.zeros(self.n_bodies * 3, dtype=wp.float64, device=device)
        self._aabb_max_flat = wp.zeros(self.n_bodies * 3, dtype=wp.float64, device=device)

        # Per-vertex body ID and surface verts on GPU
        self._body_map_gpu = wp.array(self._body_map, dtype=wp.int32, device=device)
        self._surf_verts_gpu = wp.array(surf_verts_np.astype(np.int32), dtype=wp.int32, device=device)
        self._n_surf = len(surf_verts_np)

    def _group_by_body(self, data, labels):
        """Group data by body label using argsort."""
        result = [np.empty(0, dtype=data.dtype)] * self.n_bodies
        if len(data) == 0:
            return result
        order = np.argsort(labels, kind='stable')
        sorted_labels = labels[order]
        changes = np.where(np.diff(sorted_labels) != 0)[0] + 1
        splits = np.split(order, changes)
        for chunk in splits:
            if len(chunk) > 0:
                bi = labels[chunk[0]]
                if 0 <= bi < self.n_bodies:
                    result[bi] = data[chunk]
        return result

    def _flatten_query_ball_tree(self, nearby):
        """Flatten query_ball_tree result into (source_idx, target_idx) arrays."""
        if not nearby:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        lengths = np.array([len(x) for x in nearby], dtype=np.int64)
        total = lengths.sum()
        if total == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        source = np.repeat(np.arange(len(nearby), dtype=np.int64), lengths)
        target = np.concatenate([np.array(x, dtype=np.int64) for x in nearby if len(x) > 0])
        return source, target

    def build_all_candidates(self, positions: wp.array, d_hat: float):
        """Build all contact candidates using GPU AABB + cKDTree.

        Step 1: GPU computes per-body AABBs (no full positions download)
        Step 2: CPU finds overlapping body pairs
        Step 3: cKDTree cross-query for fine-grained candidates
        """
        empty = np.zeros((0, 2), dtype=np.int32)

        # Step 1: Compute per-body AABBs on GPU
        wp.launch(
            _init_aabb_kernel, dim=self.n_bodies * 3,
            inputs=[self._aabb_min_flat, self._aabb_max_flat],
            device=self.device,
        )
        wp.launch(
            _compute_body_aabb_kernel, dim=self._n_surf,
            inputs=[positions, self._surf_verts_gpu, self._body_map_gpu,
                    self._aabb_min_flat, self._aabb_max_flat, self.n_bodies],
            device=self.device,
        )

        # Download AABBs (small: n_bodies * 6 floats)
        aabb_min_np = self._aabb_min_flat.numpy().reshape(-1, 3) - d_hat
        aabb_max_np = self._aabb_max_flat.numpy().reshape(-1, 3) + d_hat

        # Step 2: Find overlapping body pairs
        overlap = np.all(
            (aabb_min_np[:, None, :] <= aabb_max_np[None, :, :]) &
            (aabb_min_np[None, :, :] <= aabb_max_np[:, None, :]),
            axis=2,
        )
        rows, cols = np.where(np.triu(overlap, k=1))

        if len(rows) == 0:
            return empty, empty, empty, empty

        # Step 3: Download positions and build per-body KD-trees
        positions_np = positions.numpy().reshape(-1, 3)

        active_bodies = set(np.unique(np.concatenate([rows, cols])).tolist())

        # Per-body vertex trees
        body_vtrees = {}
        for bi in active_bodies:
            bv = np.asarray(self._body_surf_verts[bi], dtype=np.int32)
            if len(bv) > 0:
                vp = positions_np[bv]
                body_vtrees[bi] = (cKDTree(vp), vp, bv)

        # Per-body triangle data
        body_tri_data = {}
        for bi in active_bodies:
            bt = np.asarray(self._body_surf_tri_idx[bi], dtype=np.int64)
            if len(bt) > 0:
                tri_v = self._surf_tris_np[bt]
                tp = positions_np[tri_v.ravel()].reshape(len(bt), 3, 3)
                tc = tp.mean(axis=1)
                hd = np.max(np.linalg.norm(tp - tc[:, None, :], axis=2), axis=1)
                body_tri_data[bi] = (cKDTree(tc), tc, tp, hd, bt)

        # Per-body edge data
        body_edge_data = {}
        for bi in active_bodies:
            be = np.asarray(self._body_surf_edge_idx[bi], dtype=np.int64)
            if len(be) > 0:
                ev = self._surf_edges_np[be]
                ep = positions_np[ev.ravel()].reshape(len(be), 2, 3)
                ec = ep.mean(axis=1)
                e_min = ep.min(axis=1) - d_hat
                e_max = ep.max(axis=1) + d_hat
                body_edge_data[bi] = (cKDTree(ec), ec, e_min, e_max, be)

        # Cross-query between all overlapping body pairs
        pt_results = []
        ee_set = set()
        pe_results = []
        pp_set = set()
        surf_tris = self._surf_tris_np
        surf_edges = self._surf_edges_np

        for bi, bj in zip(rows, cols):
            # --- PT ---
            for va_body, tb_body in [(bi, bj), (bj, bi)]:
                if va_body not in body_vtrees or tb_body not in body_tri_data:
                    continue
                vtree, vpos, bv = body_vtrees[va_body]
                ttree, tc, tp, hd, bt = body_tri_data[tb_body]
                max_r = float(np.max(hd)) + d_hat

                nearby = ttree.query_ball_tree(vtree, max_r)
                ti_arr, vi_arr = self._flatten_query_ball_tree(nearby)
                if len(ti_arr) == 0:
                    continue

                verts_global = bv[vi_arr]
                tris_global = bt[ti_arr]
                tri_verts = surf_tris[tris_global]
                not_adj = ((verts_global != tri_verts[:, 0]) &
                           (verts_global != tri_verts[:, 1]) &
                           (verts_global != tri_verts[:, 2]))
                if not np.any(not_adj):
                    continue
                ti_f = ti_arr[not_adj]
                vi_f = vi_arr[not_adj]

                v_p = vpos[vi_f]
                t_min = tp[ti_f].min(axis=1) - d_hat
                t_max = tp[ti_f].max(axis=1) + d_hat
                ok = np.all((v_p >= t_min) & (v_p <= t_max), axis=1)
                if np.any(ok):
                    pt_results.append(np.column_stack([
                        bv[vi_f[ok]], bt[ti_f[ok]]]).astype(np.int32))

            # --- EE ---
            if bi in body_edge_data and bj in body_edge_data:
                tree_a, _, emin_a, emax_a, be_a = body_edge_data[bi]
                tree_b, _, emin_b, emax_b, be_b = body_edge_data[bj]
                max_hd_a = float(np.max(emax_a - emin_a)) / 2
                max_hd_b = float(np.max(emax_b - emin_b)) / 2
                max_r = max_hd_a + max_hd_b + d_hat

                nearby = tree_a.query_ball_tree(tree_b, max_r)
                ai_arr, bi_arr = self._flatten_query_ball_tree(nearby)
                if len(ai_arr) == 0:
                    continue

                va = surf_edges[be_a[ai_arr]]
                vb = surf_edges[be_b[bi_arr]]
                shared = ((va[:, 0:1] == vb).any(axis=1) |
                          (va[:, 1:2] == vb).any(axis=1))
                mask = ~shared
                if not np.any(mask):
                    continue
                ai_f = ai_arr[mask]
                bi_f = bi_arr[mask]

                overlap_ee = (np.all(emin_a[ai_f] <= emax_b[bi_f], axis=1) &
                              np.all(emin_b[bi_f] <= emax_a[ai_f], axis=1))
                if np.any(overlap_ee):
                    ea_g = be_a[ai_f[overlap_ee]]
                    eb_g = be_b[bi_f[overlap_ee]]
                    swap = ea_g > eb_g
                    ea_g[swap], eb_g[swap] = eb_g[swap].copy(), ea_g[swap].copy()
                    for a, b in zip(ea_g, eb_g):
                        ee_set.add((int(a), int(b)))

            # --- PE ---
            for va_body, eb_body in [(bi, bj), (bj, bi)]:
                if va_body not in body_vtrees or eb_body not in body_edge_data:
                    continue
                vtree, vpos, bv = body_vtrees[va_body]
                etree, _, emin, emax, be = body_edge_data[eb_body]
                max_hd = float(np.max(emax - emin)) / 2
                max_r = max_hd + d_hat

                nearby = etree.query_ball_tree(vtree, max_r)
                ei_arr, vi_arr = self._flatten_query_ball_tree(nearby)
                if len(ei_arr) == 0:
                    continue

                verts_global = bv[vi_arr]
                edges_verts = surf_edges[be[ei_arr]]
                not_adj = ((verts_global != edges_verts[:, 0]) &
                           (verts_global != edges_verts[:, 1]))
                if not np.any(not_adj):
                    continue
                ei_f = ei_arr[not_adj]
                vi_f = vi_arr[not_adj]

                v_p = vpos[vi_f]
                ok = np.all((v_p >= emin[ei_f]) & (v_p <= emax[ei_f]), axis=1)
                if np.any(ok):
                    pe_results.append(np.column_stack([
                        bv[vi_f[ok]], be[ei_f[ok]]]).astype(np.int32))

            # --- PP ---
            if bi in body_vtrees and bj in body_vtrees:
                vtree_a, vpos_a, bv_a = body_vtrees[bi]
                vtree_b, vpos_b, bv_b = body_vtrees[bj]

                nearby = vtree_a.query_ball_tree(vtree_b, d_hat * 2)
                ai_arr, bi_arr = self._flatten_query_ball_tree(nearby)
                if len(ai_arr) == 0:
                    continue

                diff = vpos_a[ai_arr] - vpos_b[bi_arr]
                dist_sq = (diff * diff).sum(axis=1)
                close = dist_sq < (d_hat * 2) ** 2
                if np.any(close):
                    va_g = bv_a[ai_arr[close]]
                    vb_g = bv_b[bi_arr[close]]
                    swap = va_g > vb_g
                    va_g[swap], vb_g[swap] = vb_g[swap].copy(), va_g[swap].copy()
                    for a, b in zip(va_g, vb_g):
                        pp_set.add((int(a), int(b)))

        # Assemble results
        pt = np.vstack(pt_results).astype(np.int32) if pt_results else empty
        ee = np.array(sorted(ee_set), dtype=np.int32) if ee_set else empty
        pe = np.vstack(pe_results).astype(np.int32) if pe_results else empty
        pp = np.array(sorted(pp_set), dtype=np.int32) if pp_set else empty

        return pt, ee, pe, pp


# ─────────────────────────────────────────────────────────────
# GPU Kernels
# ─────────────────────────────────────────────────────────────

@wp.kernel
def _init_aabb_kernel(
    aabb_min: wp.array(dtype=wp.float64),
    aabb_max: wp.array(dtype=wp.float64),
):
    """Initialize AABB arrays to +inf / -inf."""
    tid = wp.tid()
    aabb_min[tid] = wp.float64(1.0e30)
    aabb_max[tid] = wp.float64(-1.0e30)


@wp.kernel
def _compute_body_aabb_kernel(
    positions: wp.array(dtype=vec3d),
    surf_verts: wp.array(dtype=wp.int32),
    body_map: wp.array(dtype=wp.int32),
    aabb_min: wp.array(dtype=wp.float64),
    aabb_max: wp.array(dtype=wp.float64),
    n_bodies: int,
):
    """Compute per-body AABBs using atomic min/max per component."""
    tid = wp.tid()
    vi = surf_verts[tid]
    bi = body_map[vi]
    if bi < 0 or bi >= n_bodies:
        return

    pos = positions[vi]
    base = bi * 3
    wp.atomic_min(aabb_min, base + 0, pos[0])
    wp.atomic_min(aabb_min, base + 1, pos[1])
    wp.atomic_min(aabb_min, base + 2, pos[2])
    wp.atomic_max(aabb_max, base + 0, pos[0])
    wp.atomic_max(aabb_max, base + 1, pos[1])
    wp.atomic_max(aabb_max, base + 2, pos[2])
