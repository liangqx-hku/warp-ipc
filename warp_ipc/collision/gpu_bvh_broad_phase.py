"""
GPU BVH-based broad phase for mesh-mesh contact candidate generation.

Fully GPU approach using Warp's BVH:
1. Compute per-primitive AABBs on GPU (float32 for BVH compatibility)
2. Build BVH from triangle/edge AABBs
3. GPU kernels query BVH and write candidate pairs via atomic counter
4. Download only the compact candidate arrays (not full positions)

Replaces the hybrid GPU-AABB + CPU-cKDTree approach for ~10x speedup
on contact-heavy frames.

Note: BVH uses float32 vec3, positions are float64. The d_hat expansion
ensures no candidates are missed due to float32 rounding.
"""

import numpy as np
import warp as wp
from ..core.types import vec3d, vec2i, vec3i


class GPUBvhBroadPhase:
    """GPU BVH-based broad phase for IPC mesh contact candidates."""

    def __init__(
        self,
        n_verts: int,
        surf_verts: wp.array,   # wp.int32
        surf_tris: wp.array,    # vec3i
        surf_edges: wp.array,   # vec2i
        body_vert_ranges: list,
        device: str = "cuda:0",
        codim_bodies: set = None,
        fixed_bodies: set = None,
    ):
        self.device = device
        self.n_verts = n_verts
        self.n_surf_verts = len(surf_verts)
        self.n_surf_tris = len(surf_tris)
        self.n_surf_edges = len(surf_edges)
        # libuipc only generates PE/PP candidates for codim (shell/cloth) bodies.
        # For non-codim (ABD/FEM) meshes, PE/PP contacts come from degeneration
        # of PT/EE candidates in filter_active(). Running separate PE/PP broadphase
        # queries for non-codim meshes causes the same contact to be counted
        # multiple times (PT + PE + PP), multiplying barrier forces.
        self._has_codim = codim_bodies is not None and len(codim_bodies) > 0

        # Store GPU references
        self._surf_verts = surf_verts
        self._surf_tris = surf_tris
        self._surf_edges = surf_edges

        # Build body map on GPU (vertex -> body ID)
        body_map_np = np.full(n_verts, -1, dtype=np.int32)
        for bi, (start, end) in enumerate(body_vert_ranges):
            body_map_np[start:end] = bi
        self._body_map = wp.array(body_map_np, dtype=wp.int32, device=device)

        # Codim body flag (per-body): codim bodies allow intra-body contact (self-collision)
        n_bodies = len(body_vert_ranges)
        is_codim_np = np.zeros(max(n_bodies, 1), dtype=wp.int32)
        if codim_bodies:
            for bi in codim_bodies:
                if bi < n_bodies:
                    is_codim_np[bi] = 1
        self._is_codim = wp.array(is_codim_np, dtype=wp.int32, device=device)

        # Fixed body flag (per-body): two fixed bodies can never collide
        is_fixed_np = np.zeros(max(n_bodies, 1), dtype=wp.int32)
        if fixed_bodies:
            for bi in fixed_bodies:
                if bi < n_bodies:
                    is_fixed_np[bi] = 1
        self._is_fixed = wp.array(is_fixed_np, dtype=wp.int32, device=device)

        # Allocate AABB buffers (float32 for BVH)
        self._tri_lower = wp.zeros(self.n_surf_tris, dtype=wp.vec3, device=device)
        self._tri_upper = wp.zeros(self.n_surf_tris, dtype=wp.vec3, device=device)
        self._edge_lower = wp.zeros(self.n_surf_edges, dtype=wp.vec3, device=device)
        self._edge_upper = wp.zeros(self.n_surf_edges, dtype=wp.vec3, device=device)
        self._vert_lower = wp.zeros(self.n_surf_verts, dtype=wp.vec3, device=device)
        self._vert_upper = wp.zeros(self.n_surf_verts, dtype=wp.vec3, device=device)

        # BVH objects (built lazily on first call)
        self._tri_bvh = None
        self._edge_bvh = None
        self._vert_bvh = None

        # Candidate output buffers (preallocate generous sizes)
        max_pt = max(self.n_surf_verts * 20, 100000)
        max_ee = max(self.n_surf_edges * 10, 100000)
        max_pe = max(self.n_surf_verts * 10, 100000)
        max_pp = max(self.n_surf_verts * 5, 50000)

        self._pt_buf = wp.zeros(max_pt, dtype=vec2i, device=device)
        self._ee_buf = wp.zeros(max_ee, dtype=vec2i, device=device)
        self._pe_buf = wp.zeros(max_pe, dtype=vec2i, device=device)
        self._pp_buf = wp.zeros(max_pp, dtype=vec2i, device=device)

        self._pt_count = wp.zeros(1, dtype=wp.int32, device=device)
        self._ee_count = wp.zeros(1, dtype=wp.int32, device=device)
        self._pe_count = wp.zeros(1, dtype=wp.int32, device=device)
        self._pp_count = wp.zeros(1, dtype=wp.int32, device=device)

        # Float32 positions buffer (for BVH queries)
        self._pos_f32 = wp.zeros(n_verts, dtype=wp.vec3, device=device)
        # Second float32 buffer for trajectory end positions
        self._pos_end_f32 = wp.zeros(n_verts, dtype=wp.vec3, device=device)

        # Separate BVH objects for trajectory queries (rebuilt each CCD call)
        self._traj_tri_bvh = None
        self._traj_edge_bvh = None
        self._traj_vert_bvh = None

        # Separate AABB buffers for trajectory (swept-volume)
        self._traj_tri_lower = wp.zeros(self.n_surf_tris, dtype=wp.vec3, device=device)
        self._traj_tri_upper = wp.zeros(self.n_surf_tris, dtype=wp.vec3, device=device)
        self._traj_edge_lower = wp.zeros(self.n_surf_edges, dtype=wp.vec3, device=device)
        self._traj_edge_upper = wp.zeros(self.n_surf_edges, dtype=wp.vec3, device=device)
        self._traj_vert_lower = wp.zeros(self.n_surf_verts, dtype=wp.vec3, device=device)
        self._traj_vert_upper = wp.zeros(self.n_surf_verts, dtype=wp.vec3, device=device)

    def _build_candidates_gpu(self, positions: wp.array, d_hat: float, extra_expansion: float = 0.0,
                              refit_only: bool = False):
        """GPU-side BVH build + query. Populates internal buffers and counts.

        Args:
            extra_expansion: Additional AABB expansion beyond d_hat (e.g. max thickness for codim-IPC).
            refit_only: If True and BVHs already exist, update AABBs and refit
                instead of rebuilding from scratch. Much faster (~5x) for
                subsequent Newton iterations where positions change incrementally.
        """
        # Step 1: Convert positions to float32 for BVH
        wp.launch(
            _cast_f64_to_f32_kernel, dim=self.n_verts,
            inputs=[positions, self._pos_f32],
            device=self.device,
        )

        d_hat_f32 = float(d_hat + extra_expansion)

        # Step 2: Compute per-primitive AABBs (float32, expanded by d_hat)
        if self.n_surf_tris > 0:
            wp.launch(
                _compute_tri_aabb_kernel, dim=self.n_surf_tris,
                inputs=[self._pos_f32, self._surf_tris, d_hat_f32,
                        self._tri_lower, self._tri_upper],
                device=self.device,
            )

        if self.n_surf_edges > 0:
            wp.launch(
                _compute_edge_aabb_kernel, dim=self.n_surf_edges,
                inputs=[self._pos_f32, self._surf_edges, d_hat_f32,
                        self._edge_lower, self._edge_upper],
                device=self.device,
            )

        # Vertex AABBs (point AABBs, expanded by d_hat for PP queries)
        wp.launch(
            _compute_vert_aabb_kernel, dim=self.n_surf_verts,
            inputs=[self._pos_f32, self._surf_verts, d_hat_f32,
                    self._vert_lower, self._vert_upper],
            device=self.device,
        )

        # Step 3: Build or refit BVH
        # First call or explicit rebuild: construct from scratch (LBVH).
        # Subsequent Newton iters: refit existing tree (update bounding boxes
        # without re-sorting Morton codes). Within a Newton solve, positions
        # change incrementally so the tree structure remains valid.
        can_refit = refit_only and self._tri_bvh is not None

        if can_refit:
            if self.n_surf_tris > 0:
                self._tri_bvh.refit()
            if self.n_surf_edges > 0:
                self._edge_bvh.refit()
            if self.n_surf_verts > 0:
                self._vert_bvh.refit()
        else:
            if self.n_surf_tris > 0:
                self._tri_bvh = wp.Bvh(self._tri_lower, self._tri_upper, constructor="lbvh")
            if self.n_surf_edges > 0:
                self._edge_bvh = wp.Bvh(self._edge_lower, self._edge_upper, constructor="lbvh")
            if self.n_surf_verts > 0:
                self._vert_bvh = wp.Bvh(self._vert_lower, self._vert_upper, constructor="lbvh")

        # Step 4: Query BVH for candidates
        self._pt_count.zero_()
        self._ee_count.zero_()
        self._pe_count.zero_()
        self._pp_count.zero_()

        # PT: each surface vertex queries triangle BVH
        if self.n_surf_tris > 0 and self.n_surf_verts > 0:
            wp.launch(
                _query_pt_candidates_kernel, dim=self.n_surf_verts,
                inputs=[
                    self._tri_bvh.id, self._pos_f32,
                    self._surf_verts, self._surf_tris, self._body_map,
                    self._is_codim, self._is_fixed, d_hat_f32,
                    self._pt_buf, self._pt_count, len(self._pt_buf),
                ],
                device=self.device,
            )

        # EE: each surface edge queries edge BVH
        if self.n_surf_edges > 0:
            wp.launch(
                _query_ee_candidates_kernel, dim=self.n_surf_edges,
                inputs=[
                    self._edge_bvh.id, self._pos_f32,
                    self._surf_edges, self._body_map, self._is_codim,
                    self._is_fixed, d_hat_f32,
                    self._ee_buf, self._ee_count, len(self._ee_buf),
                ],
                device=self.device,
            )

        # PE: each surface vertex queries edge BVH
        # Only for codim bodies — for non-codim, PE comes from PT/EE degeneration
        if self._has_codim and self.n_surf_edges > 0 and self.n_surf_verts > 0:
            wp.launch(
                _query_pe_candidates_kernel, dim=self.n_surf_verts,
                inputs=[
                    self._edge_bvh.id, self._pos_f32,
                    self._surf_verts, self._surf_edges, self._body_map,
                    self._is_codim, self._is_fixed, d_hat_f32,
                    self._pe_buf, self._pe_count, len(self._pe_buf),
                ],
                device=self.device,
            )

        # PP: each surface vertex queries vertex BVH
        # Only for codim bodies — for non-codim, PP comes from PT/EE degeneration
        if self._has_codim and self.n_surf_verts > 1:
            wp.launch(
                _query_pp_candidates_kernel, dim=self.n_surf_verts,
                inputs=[
                    self._vert_bvh.id,
                    self._pos_f32, self._surf_verts, self._body_map,
                    self._is_codim, self._is_fixed, d_hat_f32,
                    self._pp_buf, self._pp_count, len(self._pp_buf),
                ],
                device=self.device,
            )

    def _read_counts_raw(self):
        """Read raw candidate counts from GPU (may exceed buffer capacity)."""
        raw_pt = int(self._pt_count.numpy()[0])
        raw_ee = int(self._ee_count.numpy()[0])
        raw_pe = int(self._pe_count.numpy()[0])
        raw_pp = int(self._pp_count.numpy()[0])
        return raw_pt, raw_ee, raw_pe, raw_pp

    def _check_and_grow_buffers(self):
        """Check if any candidate buffer overflowed; if so, grow and return True."""
        raw_pt, raw_ee, raw_pe, raw_pp = self._read_counts_raw()
        grew = False
        if raw_pt > len(self._pt_buf):
            new_size = int(raw_pt * 1.5)
            self._pt_buf = wp.zeros(new_size, dtype=self._pt_buf.dtype, device=self.device)
            grew = True
        if raw_ee > len(self._ee_buf):
            new_size = int(raw_ee * 1.5)
            self._ee_buf = wp.zeros(new_size, dtype=self._ee_buf.dtype, device=self.device)
            grew = True
        if raw_pe > len(self._pe_buf):
            new_size = int(raw_pe * 1.5)
            self._pe_buf = wp.zeros(new_size, dtype=self._pe_buf.dtype, device=self.device)
            grew = True
        if raw_pp > len(self._pp_buf):
            new_size = int(raw_pp * 1.5)
            self._pp_buf = wp.zeros(new_size, dtype=self._pp_buf.dtype, device=self.device)
            grew = True
        return grew

    def _read_counts(self):
        """Read candidate counts from GPU, clamped to buffer capacity."""
        raw_pt, raw_ee, raw_pe, raw_pp = self._read_counts_raw()
        n_pt = min(raw_pt, len(self._pt_buf))
        n_ee = min(raw_ee, len(self._ee_buf))
        n_pe = min(raw_pe, len(self._pe_buf))
        n_pp = min(raw_pp, len(self._pp_buf))
        return n_pt, n_ee, n_pe, n_pp

    def build_all_candidates(self, positions: wp.array, d_hat: float, extra_expansion: float = 0.0,
                             refit_only: bool = False):
        """Build all contact candidates using GPU BVH.

        Args:
            positions: Current vertex positions (vec3d, float64)
            d_hat: Contact distance threshold
            extra_expansion: Additional AABB expansion (e.g. max thickness for codim-IPC)
            refit_only: Use BVH refit instead of rebuild (faster for incremental updates)

        Returns:
            (pt_cands, ee_cands, pe_cands, pp_cands) as numpy int32 arrays of shape (N, 2)
        """
        empty = np.zeros((0, 2), dtype=np.int32)
        self._build_candidates_gpu(positions, d_hat, extra_expansion, refit_only=refit_only)
        # Detect buffer overflow and retry with larger buffers
        if self._check_and_grow_buffers():
            self._build_candidates_gpu(positions, d_hat, extra_expansion, refit_only=refit_only)
        n_pt, n_ee, n_pe, n_pp = self._read_counts()

        pt = self._pt_buf.numpy()[:n_pt].reshape(-1, 2).astype(np.int32) if n_pt > 0 else empty
        ee = self._ee_buf.numpy()[:n_ee].reshape(-1, 2).astype(np.int32) if n_ee > 0 else empty
        pe = self._pe_buf.numpy()[:n_pe].reshape(-1, 2).astype(np.int32) if n_pe > 0 else empty
        pp = self._pp_buf.numpy()[:n_pp].reshape(-1, 2).astype(np.int32) if n_pp > 0 else empty

        return pt, ee, pe, pp

    def build_all_candidates_gpu(self, positions: wp.array, d_hat: float, extra_expansion: float = 0.0,
                                 refit_only: bool = False):
        """Build candidates and return GPU buffer references + counts (no CPU download).

        Returns:
            (n_pt, n_ee, n_pe, n_pp) — candidate counts.
            GPU candidate data is in self._pt_buf, self._ee_buf, etc.
        """
        self._build_candidates_gpu(positions, d_hat, extra_expansion, refit_only=refit_only)
        # Detect buffer overflow and retry with larger buffers
        if self._check_and_grow_buffers():
            self._build_candidates_gpu(positions, d_hat, extra_expansion, refit_only=refit_only)
        return self._read_counts()

    def build_trajectory_candidates_gpu(
        self, positions_start: wp.array, positions_end: wp.array, d_hat: float,
        extra_expansion: float = 0.0,
    ):
        """Build CCD trajectory candidates, keeping data on GPU (no CPU download).

        Returns:
            (n_pt, n_ee, n_pe, n_pp) — candidate counts.
            GPU candidate data is in self._pt_buf, self._ee_buf, etc.
        """
        # Step 1: Convert both position sets to float32
        wp.launch(
            _cast_f64_to_f32_kernel, dim=self.n_verts,
            inputs=[positions_start, self._pos_f32],
            device=self.device,
        )
        wp.launch(
            _cast_f64_to_f32_kernel, dim=self.n_verts,
            inputs=[positions_end, self._pos_end_f32],
            device=self.device,
        )

        d_hat_f32 = float(d_hat + extra_expansion)

        # Step 2: Compute swept-volume AABBs
        if self.n_surf_tris > 0:
            wp.launch(
                _compute_tri_swept_aabb_kernel, dim=self.n_surf_tris,
                inputs=[self._pos_f32, self._pos_end_f32, self._surf_tris, d_hat_f32,
                        self._traj_tri_lower, self._traj_tri_upper],
                device=self.device,
            )
        if self.n_surf_edges > 0:
            wp.launch(
                _compute_edge_swept_aabb_kernel, dim=self.n_surf_edges,
                inputs=[self._pos_f32, self._pos_end_f32, self._surf_edges, d_hat_f32,
                        self._traj_edge_lower, self._traj_edge_upper],
                device=self.device,
            )
        wp.launch(
            _compute_vert_swept_aabb_kernel, dim=self.n_surf_verts,
            inputs=[self._pos_f32, self._pos_end_f32, self._surf_verts, d_hat_f32,
                    self._traj_vert_lower, self._traj_vert_upper],
            device=self.device,
        )

        # Step 3: Build trajectory BVH
        if self.n_surf_tris > 0:
            self._traj_tri_bvh = wp.Bvh(self._traj_tri_lower, self._traj_tri_upper, constructor="lbvh")
        if self.n_surf_edges > 0:
            self._traj_edge_bvh = wp.Bvh(self._traj_edge_lower, self._traj_edge_upper, constructor="lbvh")
        if self.n_surf_verts > 0:
            self._traj_vert_bvh = wp.Bvh(self._traj_vert_lower, self._traj_vert_upper, constructor="lbvh")

        # Step 4: Query (reuse same kernels and buffers)
        self._pt_count.zero_()
        self._ee_count.zero_()
        self._pe_count.zero_()
        self._pp_count.zero_()

        if self.n_surf_tris > 0 and self.n_surf_verts > 0:
            wp.launch(
                _query_pt_traj_candidates_kernel, dim=self.n_surf_verts,
                inputs=[self._traj_tri_bvh.id, self._pos_f32, self._pos_end_f32,
                        self._surf_verts, self._surf_tris, self._body_map,
                        self._is_codim, self._is_fixed, d_hat_f32,
                        self._pt_buf, self._pt_count, len(self._pt_buf)],
                device=self.device,
            )
        if self.n_surf_edges > 0:
            wp.launch(
                _query_ee_traj_candidates_kernel, dim=self.n_surf_edges,
                inputs=[self._traj_edge_bvh.id, self._pos_f32, self._pos_end_f32,
                        self._surf_edges, self._body_map,
                        self._is_codim, self._is_fixed, d_hat_f32,
                        self._ee_buf, self._ee_count, len(self._ee_buf)],
                device=self.device,
            )
        if self._has_codim and self.n_surf_edges > 0 and self.n_surf_verts > 0:
            wp.launch(
                _query_pe_traj_candidates_kernel, dim=self.n_surf_verts,
                inputs=[self._traj_edge_bvh.id, self._pos_f32, self._pos_end_f32,
                        self._surf_verts, self._surf_edges, self._body_map,
                        self._is_codim, self._is_fixed, d_hat_f32,
                        self._pe_buf, self._pe_count, len(self._pe_buf)],
                device=self.device,
            )
        if self._has_codim and self.n_surf_verts > 1:
            wp.launch(
                _query_pp_traj_candidates_kernel, dim=self.n_surf_verts,
                inputs=[self._traj_vert_bvh.id, self._pos_f32, self._pos_end_f32,
                        self._surf_verts, self._body_map,
                        self._is_codim, self._is_fixed, d_hat_f32,
                        self._pp_buf, self._pp_count, len(self._pp_buf)],
                device=self.device,
            )

        # Detect buffer overflow and retry with larger buffers
        if self._check_and_grow_buffers():
            # Buffers grew — need to re-run trajectory queries with new buffers.
            # Re-run from step 4 only (BVHs are still valid).
            self._pt_count.zero_()
            self._ee_count.zero_()
            self._pe_count.zero_()
            self._pp_count.zero_()

            if self.n_surf_tris > 0 and self.n_surf_verts > 0:
                wp.launch(
                    _query_pt_traj_candidates_kernel, dim=self.n_surf_verts,
                    inputs=[self._traj_tri_bvh.id, self._pos_f32, self._pos_end_f32,
                            self._surf_verts, self._surf_tris, self._body_map,
                            self._is_codim, self._is_fixed, d_hat_f32,
                            self._pt_buf, self._pt_count, len(self._pt_buf)],
                    device=self.device,
                )
            if self.n_surf_edges > 0:
                wp.launch(
                    _query_ee_traj_candidates_kernel, dim=self.n_surf_edges,
                    inputs=[self._traj_edge_bvh.id, self._pos_f32, self._pos_end_f32,
                            self._surf_edges, self._body_map,
                            self._is_codim, self._is_fixed, d_hat_f32,
                            self._ee_buf, self._ee_count, len(self._ee_buf)],
                    device=self.device,
                )
            if self._has_codim and self.n_surf_edges > 0 and self.n_surf_verts > 0:
                wp.launch(
                    _query_pe_traj_candidates_kernel, dim=self.n_surf_verts,
                    inputs=[self._traj_edge_bvh.id, self._pos_f32, self._pos_end_f32,
                            self._surf_verts, self._surf_edges, self._body_map,
                            self._is_codim, self._is_fixed, d_hat_f32,
                            self._pe_buf, self._pe_count, len(self._pe_buf)],
                    device=self.device,
                )
            if self._has_codim and self.n_surf_verts > 1:
                wp.launch(
                    _query_pp_traj_candidates_kernel, dim=self.n_surf_verts,
                    inputs=[self._traj_vert_bvh.id, self._pos_f32, self._pos_end_f32,
                            self._surf_verts, self._body_map,
                            self._is_codim, self._is_fixed, d_hat_f32,
                            self._pp_buf, self._pp_count, len(self._pp_buf)],
                    device=self.device,
                )

        return self._read_counts()

    def build_trajectory_candidates(
        self, positions_start: wp.array, positions_end: wp.array, d_hat: float,
        extra_expansion: float = 0.0,
    ):
        """Build CCD trajectory candidates using swept-volume AABBs.

        Unlike build_all_candidates() which uses point AABBs at current positions,
        this builds AABBs covering the union of start AND end positions.
        This ensures ALL pairs that could potentially collide during the
        trajectory from start to end are included.

        Matches libuipc's detect_trajectory_candidates(alpha) which uses
        displacement-aware BVH broadphase.

        Args:
            positions_start: Start vertex positions (vec3d, float64)
            positions_end: End vertex positions (vec3d, float64)
            d_hat: Contact distance threshold

        Returns:
            (pt_cands, ee_cands, pe_cands, pp_cands) as numpy int32 arrays of shape (N, 2)
        """
        empty = np.zeros((0, 2), dtype=np.int32)

        # Step 1: Convert both position sets to float32
        wp.launch(
            _cast_f64_to_f32_kernel, dim=self.n_verts,
            inputs=[positions_start, self._pos_f32],
            device=self.device,
        )
        wp.launch(
            _cast_f64_to_f32_kernel, dim=self.n_verts,
            inputs=[positions_end, self._pos_end_f32],
            device=self.device,
        )

        d_hat_f32 = float(d_hat + extra_expansion)

        # Step 2: Compute swept-volume AABBs (cover both start and end positions)
        if self.n_surf_tris > 0:
            wp.launch(
                _compute_tri_swept_aabb_kernel, dim=self.n_surf_tris,
                inputs=[self._pos_f32, self._pos_end_f32, self._surf_tris, d_hat_f32,
                        self._traj_tri_lower, self._traj_tri_upper],
                device=self.device,
            )

        if self.n_surf_edges > 0:
            wp.launch(
                _compute_edge_swept_aabb_kernel, dim=self.n_surf_edges,
                inputs=[self._pos_f32, self._pos_end_f32, self._surf_edges, d_hat_f32,
                        self._traj_edge_lower, self._traj_edge_upper],
                device=self.device,
            )

        wp.launch(
            _compute_vert_swept_aabb_kernel, dim=self.n_surf_verts,
            inputs=[self._pos_f32, self._pos_end_f32, self._surf_verts, d_hat_f32,
                    self._traj_vert_lower, self._traj_vert_upper],
            device=self.device,
        )

        # Step 3: Build trajectory BVH (always rebuild for LBVH since Morton codes change)
        if self.n_surf_tris > 0:
            self._traj_tri_bvh = wp.Bvh(self._traj_tri_lower, self._traj_tri_upper, constructor="lbvh")

        if self.n_surf_edges > 0:
            self._traj_edge_bvh = wp.Bvh(self._traj_edge_lower, self._traj_edge_upper, constructor="lbvh")

        if self.n_surf_verts > 0:
            self._traj_vert_bvh = wp.Bvh(self._traj_vert_lower, self._traj_vert_upper, constructor="lbvh")

        # Step 4: Query BVH for trajectory candidates
        # Use the swept-volume vertex AABBs as query bounds
        self._pt_count.zero_()
        self._ee_count.zero_()
        self._pe_count.zero_()
        self._pp_count.zero_()

        # PT: each surface vertex queries triangle BVH using swept query AABB
        if self.n_surf_tris > 0 and self.n_surf_verts > 0:
            wp.launch(
                _query_pt_traj_candidates_kernel, dim=self.n_surf_verts,
                inputs=[
                    self._traj_tri_bvh.id,
                    self._pos_f32, self._pos_end_f32,
                    self._surf_verts, self._surf_tris, self._body_map,
                    self._is_codim, self._is_fixed, d_hat_f32,
                    self._pt_buf, self._pt_count, len(self._pt_buf),
                ],
                device=self.device,
            )

        # EE: each edge queries edge BVH using swept query AABB
        if self.n_surf_edges > 0:
            wp.launch(
                _query_ee_traj_candidates_kernel, dim=self.n_surf_edges,
                inputs=[
                    self._traj_edge_bvh.id,
                    self._pos_f32, self._pos_end_f32,
                    self._surf_edges, self._body_map,
                    self._is_codim, self._is_fixed, d_hat_f32,
                    self._ee_buf, self._ee_count, len(self._ee_buf),
                ],
                device=self.device,
            )

        # PE: each surface vertex queries swept edge BVH
        # Only for codim bodies — for non-codim, PE CCD handled by PT/EE CCD
        if self._has_codim and self.n_surf_edges > 0 and self.n_surf_verts > 0:
            wp.launch(
                _query_pe_traj_candidates_kernel, dim=self.n_surf_verts,
                inputs=[
                    self._traj_edge_bvh.id,
                    self._pos_f32, self._pos_end_f32,
                    self._surf_verts, self._surf_edges, self._body_map,
                    self._is_codim, self._is_fixed, d_hat_f32,
                    self._pe_buf, self._pe_count, len(self._pe_buf),
                ],
                device=self.device,
            )

        # PP: each surface vertex queries swept vertex BVH
        # Only for codim bodies — for non-codim, PP CCD handled by PT/EE CCD
        if self._has_codim and self.n_surf_verts > 1:
            wp.launch(
                _query_pp_traj_candidates_kernel, dim=self.n_surf_verts,
                inputs=[
                    self._traj_vert_bvh.id,
                    self._pos_f32, self._pos_end_f32,
                    self._surf_verts, self._body_map,
                    self._is_codim, self._is_fixed, d_hat_f32,
                    self._pp_buf, self._pp_count, len(self._pp_buf),
                ],
                device=self.device,
            )

        # Step 5: Download counts and candidate arrays
        n_pt, n_ee, n_pe, n_pp = self._read_counts()

        pt = self._pt_buf.numpy()[:n_pt].reshape(-1, 2).astype(np.int32) if n_pt > 0 else empty
        ee = self._ee_buf.numpy()[:n_ee].reshape(-1, 2).astype(np.int32) if n_ee > 0 else empty
        pe = self._pe_buf.numpy()[:n_pe].reshape(-1, 2).astype(np.int32) if n_pe > 0 else empty
        pp = self._pp_buf.numpy()[:n_pp].reshape(-1, 2).astype(np.int32) if n_pp > 0 else empty

        return pt, ee, pe, pp


# ─────────────────────────────────────────────────────────────
# GPU Kernels
# ─────────────────────────────────────────────────────────────

@wp.kernel
def _cast_f64_to_f32_kernel(
    src: wp.array(dtype=vec3d),
    dst: wp.array(dtype=wp.vec3),
):
    """Cast float64 vec3d positions to float32 vec3 for BVH."""
    i = wp.tid()
    v = src[i]
    dst[i] = wp.vec3(wp.float32(v[0]), wp.float32(v[1]), wp.float32(v[2]))


@wp.kernel
def _compute_tri_aabb_kernel(
    pos: wp.array(dtype=wp.vec3),
    tris: wp.array(dtype=vec3i),
    d_hat: float,
    lower: wp.array(dtype=wp.vec3),
    upper: wp.array(dtype=wp.vec3),
):
    """Compute AABB for each surface triangle, expanded by d_hat."""
    tid = wp.tid()
    t = tris[tid]
    v0 = pos[t[0]]
    v1 = pos[t[1]]
    v2 = pos[t[2]]
    lo = wp.min(wp.min(v0, v1), v2) - wp.vec3(d_hat)
    hi = wp.max(wp.max(v0, v1), v2) + wp.vec3(d_hat)
    lower[tid] = lo
    upper[tid] = hi


@wp.kernel
def _compute_edge_aabb_kernel(
    pos: wp.array(dtype=wp.vec3),
    edges: wp.array(dtype=vec2i),
    d_hat: float,
    lower: wp.array(dtype=wp.vec3),
    upper: wp.array(dtype=wp.vec3),
):
    """Compute AABB for each surface edge, expanded by d_hat."""
    eid = wp.tid()
    e = edges[eid]
    v0 = pos[e[0]]
    v1 = pos[e[1]]
    lower[eid] = wp.min(v0, v1) - wp.vec3(d_hat)
    upper[eid] = wp.max(v0, v1) + wp.vec3(d_hat)


@wp.kernel
def _compute_vert_aabb_kernel(
    pos: wp.array(dtype=wp.vec3),
    surf_verts: wp.array(dtype=wp.int32),
    d_hat: float,
    lower: wp.array(dtype=wp.vec3),
    upper: wp.array(dtype=wp.vec3),
):
    """Compute point AABB for each surface vertex, expanded by d_hat."""
    sid = wp.tid()
    vi = surf_verts[sid]
    p = pos[vi]
    lower[sid] = p - wp.vec3(d_hat)
    upper[sid] = p + wp.vec3(d_hat)


@wp.kernel
def _query_pt_candidates_kernel(
    bvh_id: wp.uint64,
    pos: wp.array(dtype=wp.vec3),
    surf_verts: wp.array(dtype=wp.int32),
    surf_tris: wp.array(dtype=vec3i),
    body_map: wp.array(dtype=wp.int32),
    is_codim: wp.array(dtype=wp.int32),
    is_fixed: wp.array(dtype=wp.int32),
    d_hat: float,
    out_pairs: wp.array(dtype=vec2i),
    out_count: wp.array(dtype=wp.int32),
    max_pairs: int,
):
    """For each surface vertex, query triangle BVH for PT candidates.

    Filters: not adjacent (vertex not part of triangle).
    For volumetric bodies: skip same-body pairs.
    For codim bodies (shell/cloth): allow same-body pairs (self-collision).
    """
    sid = wp.tid()
    vi = surf_verts[sid]
    p = pos[vi]
    body_v = body_map[vi]

    lo = p - wp.vec3(d_hat)
    hi = p + wp.vec3(d_hat)

    tri_idx = wp.int32(-1)
    query = wp.bvh_query_aabb(bvh_id, lo, hi)

    while wp.bvh_query_next(query, tri_idx):
        t = surf_tris[tri_idx]
        # Adjacency check: vertex must not be part of triangle
        if vi == t[0] or vi == t[1] or vi == t[2]:
            continue
        # Body check: skip same-body unless codim (self-collision enabled)
        body_t = body_map[t[0]]
        if body_v == body_t:
            if body_v < 0 or is_codim[body_v] == 0:
                continue
        # Skip fixed-vs-fixed body pairs
        if body_v >= 0 and body_t >= 0:
            if is_fixed[body_v] != 0 and is_fixed[body_t] != 0:
                continue

        # AABB refinement: check vertex is within triangle's tight AABB
        tv0 = pos[t[0]]
        tv1 = pos[t[1]]
        tv2 = pos[t[2]]
        t_lo = wp.min(wp.min(tv0, tv1), tv2) - wp.vec3(d_hat)
        t_hi = wp.max(wp.max(tv0, tv1), tv2) + wp.vec3(d_hat)
        if p[0] < t_lo[0] or p[0] > t_hi[0]:
            continue
        if p[1] < t_lo[1] or p[1] > t_hi[1]:
            continue
        if p[2] < t_lo[2] or p[2] > t_hi[2]:
            continue

        # Write candidate pair (vertex_global_idx, triangle_idx)
        pair_id = wp.atomic_add(out_count, 0, 1)
        if pair_id < max_pairs:
            out_pairs[pair_id] = vec2i(vi, tri_idx)


@wp.kernel
def _query_ee_candidates_kernel(
    bvh_id: wp.uint64,
    pos: wp.array(dtype=wp.vec3),
    surf_edges: wp.array(dtype=vec2i),
    body_map: wp.array(dtype=wp.int32),
    is_codim: wp.array(dtype=wp.int32),
    is_fixed: wp.array(dtype=wp.int32),
    d_hat: float,
    out_pairs: wp.array(dtype=vec2i),
    out_count: wp.array(dtype=wp.int32),
    max_pairs: int,
):
    """For each surface edge, query edge BVH for EE candidates.

    Filters: no shared vertices, canonical ordering (ea < eb).
    For volumetric bodies: skip same-body pairs.
    For codim bodies (shell/cloth): allow same-body pairs (self-collision).
    """
    eid_a = wp.tid()
    ea = surf_edges[eid_a]
    v0 = pos[ea[0]]
    v1 = pos[ea[1]]
    body_a = body_map[ea[0]]

    lo = wp.min(v0, v1) - wp.vec3(d_hat)
    hi = wp.max(v0, v1) + wp.vec3(d_hat)

    eid_b = wp.int32(-1)
    query = wp.bvh_query_aabb(bvh_id, lo, hi)

    while wp.bvh_query_next(query, eid_b):
        # Canonical ordering to avoid duplicates
        if eid_b <= eid_a:
            continue

        eb = surf_edges[eid_b]

        # Body check: skip same-body unless codim
        body_b = body_map[eb[0]]
        if body_a == body_b:
            if body_a < 0 or is_codim[body_a] == 0:
                continue

        # Skip fixed-vs-fixed body pairs
        if body_a >= 0 and body_b >= 0:
            if is_fixed[body_a] != 0 and is_fixed[body_b] != 0:
                continue

        # No shared vertices
        if ea[0] == eb[0] or ea[0] == eb[1] or ea[1] == eb[0] or ea[1] == eb[1]:
            continue

        # Tight AABB refinement (matching libuipc edge_edge_cd_broadphase):
        # Tight AABBs (no expansion), reject if gap > d_hat
        v2 = pos[eb[0]]
        v3 = pos[eb[1]]
        a_lo = wp.min(v0, v1)
        a_hi = wp.max(v0, v1)
        b_lo = wp.min(v2, v3)
        b_hi = wp.max(v2, v3)
        if a_lo[0] - b_hi[0] > d_hat or b_lo[0] - a_hi[0] > d_hat:
            continue
        if a_lo[1] - b_hi[1] > d_hat or b_lo[1] - a_hi[1] > d_hat:
            continue
        if a_lo[2] - b_hi[2] > d_hat or b_lo[2] - a_hi[2] > d_hat:
            continue

        # Write candidate pair (edge_idx_a, edge_idx_b) with a < b
        pair_id = wp.atomic_add(out_count, 0, 1)
        if pair_id < max_pairs:
            out_pairs[pair_id] = vec2i(eid_a, eid_b)


@wp.kernel
def _query_pe_candidates_kernel(
    bvh_id: wp.uint64,
    pos: wp.array(dtype=wp.vec3),
    surf_verts: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    body_map: wp.array(dtype=wp.int32),
    is_codim: wp.array(dtype=wp.int32),
    is_fixed: wp.array(dtype=wp.int32),
    d_hat: float,
    out_pairs: wp.array(dtype=vec2i),
    out_count: wp.array(dtype=wp.int32),
    max_pairs: int,
):
    """For each surface vertex, query edge BVH for PE candidates.

    Filters: vertex not part of edge.
    For volumetric bodies: skip same-body pairs.
    For codim bodies: allow same-body pairs (self-collision).
    """
    sid = wp.tid()
    vi = surf_verts[sid]
    p = pos[vi]
    body_v = body_map[vi]

    lo = p - wp.vec3(d_hat)
    hi = p + wp.vec3(d_hat)

    eid = wp.int32(-1)
    query = wp.bvh_query_aabb(bvh_id, lo, hi)

    while wp.bvh_query_next(query, eid):
        e = surf_edges[eid]
        # Not adjacent
        if vi == e[0] or vi == e[1]:
            continue
        # Body check: skip same-body unless codim
        body_e = body_map[e[0]]
        if body_v == body_e:
            if body_v < 0 or is_codim[body_v] == 0:
                continue
        # Skip fixed-vs-fixed body pairs
        if body_v >= 0 and body_e >= 0:
            if is_fixed[body_v] != 0 and is_fixed[body_e] != 0:
                continue

        # AABB refinement
        ev0 = pos[e[0]]
        ev1 = pos[e[1]]
        e_lo = wp.min(ev0, ev1) - wp.vec3(d_hat)
        e_hi = wp.max(ev0, ev1) + wp.vec3(d_hat)
        if p[0] < e_lo[0] or p[0] > e_hi[0]:
            continue
        if p[1] < e_lo[1] or p[1] > e_hi[1]:
            continue
        if p[2] < e_lo[2] or p[2] > e_hi[2]:
            continue

        # Write candidate pair (vertex_global_idx, edge_idx)
        pair_id = wp.atomic_add(out_count, 0, 1)
        if pair_id < max_pairs:
            out_pairs[pair_id] = vec2i(vi, eid)


@wp.kernel
def _query_pp_candidates_kernel(
    bvh_id: wp.uint64,
    pos: wp.array(dtype=wp.vec3),
    surf_verts: wp.array(dtype=wp.int32),
    body_map: wp.array(dtype=wp.int32),
    is_codim: wp.array(dtype=wp.int32),
    is_fixed: wp.array(dtype=wp.int32),
    d_hat: float,
    out_pairs: wp.array(dtype=vec2i),
    out_count: wp.array(dtype=wp.int32),
    max_pairs: int,
):
    """For each surface vertex, query vertex BVH for PP candidates.

    Filters: canonical ordering (sid_a < sid_b), within 2*d_hat distance.
    For volumetric bodies: skip same-body pairs.
    For codim bodies: allow same-body pairs (self-collision).
    """
    sid_a = wp.tid()
    vi_a = surf_verts[sid_a]
    pa = pos[vi_a]
    body_a = body_map[vi_a]
    d_hat_2 = d_hat * 2.0
    d_hat_2_sq = d_hat_2 * d_hat_2

    lo = pa - wp.vec3(d_hat_2)
    hi = pa + wp.vec3(d_hat_2)

    sid_b = wp.int32(-1)
    query = wp.bvh_query_aabb(bvh_id, lo, hi)

    while wp.bvh_query_next(query, sid_b):
        # Canonical ordering to avoid duplicates
        if sid_b <= sid_a:
            continue

        vi_b = surf_verts[sid_b]
        # Body check: skip same-body unless codim
        body_b = body_map[vi_b]
        if body_a == body_b:
            if body_a < 0 or is_codim[body_a] == 0:
                continue
        # Skip fixed-vs-fixed body pairs
        if body_a >= 0 and body_b >= 0:
            if is_fixed[body_a] != 0 and is_fixed[body_b] != 0:
                continue

        # Distance check
        pb = pos[vi_b]
        diff = pa - pb
        dist_sq = wp.dot(diff, diff)
        if dist_sq < d_hat_2_sq:
            va = wp.min(vi_a, vi_b)
            vb = wp.max(vi_a, vi_b)
            pair_id = wp.atomic_add(out_count, 0, 1)
            if pair_id < max_pairs:
                out_pairs[pair_id] = vec2i(va, vb)


# ─────────────────────────────────────────────────────────────
# Swept-volume AABB kernels (for CCD trajectory broadphase)
# ─────────────────────────────────────────────────────────────

@wp.kernel
def _compute_tri_swept_aabb_kernel(
    pos_start: wp.array(dtype=wp.vec3),
    pos_end: wp.array(dtype=wp.vec3),
    tris: wp.array(dtype=vec3i),
    d_hat: float,
    lower: wp.array(dtype=wp.vec3),
    upper: wp.array(dtype=wp.vec3),
):
    """Compute swept-volume AABB for triangle covering both start and end positions."""
    tid = wp.tid()
    t = tris[tid]
    s0 = pos_start[t[0]]; s1 = pos_start[t[1]]; s2 = pos_start[t[2]]
    e0 = pos_end[t[0]]; e1 = pos_end[t[1]]; e2 = pos_end[t[2]]
    lo = wp.min(wp.min(wp.min(wp.min(wp.min(s0, s1), s2), e0), e1), e2) - wp.vec3(d_hat)
    hi = wp.max(wp.max(wp.max(wp.max(wp.max(s0, s1), s2), e0), e1), e2) + wp.vec3(d_hat)
    lower[tid] = lo
    upper[tid] = hi


@wp.kernel
def _compute_edge_swept_aabb_kernel(
    pos_start: wp.array(dtype=wp.vec3),
    pos_end: wp.array(dtype=wp.vec3),
    edges: wp.array(dtype=vec2i),
    d_hat: float,
    lower: wp.array(dtype=wp.vec3),
    upper: wp.array(dtype=wp.vec3),
):
    """Compute swept-volume AABB for edge covering both start and end positions."""
    eid = wp.tid()
    e = edges[eid]
    s0 = pos_start[e[0]]; s1 = pos_start[e[1]]
    e0 = pos_end[e[0]]; e1 = pos_end[e[1]]
    lower[eid] = wp.min(wp.min(wp.min(s0, s1), e0), e1) - wp.vec3(d_hat)
    upper[eid] = wp.max(wp.max(wp.max(s0, s1), e0), e1) + wp.vec3(d_hat)


@wp.kernel
def _compute_vert_swept_aabb_kernel(
    pos_start: wp.array(dtype=wp.vec3),
    pos_end: wp.array(dtype=wp.vec3),
    surf_verts: wp.array(dtype=wp.int32),
    d_hat: float,
    lower: wp.array(dtype=wp.vec3),
    upper: wp.array(dtype=wp.vec3),
):
    """Compute swept-volume AABB for vertex covering both start and end positions."""
    sid = wp.tid()
    vi = surf_verts[sid]
    ps = pos_start[vi]
    pe = pos_end[vi]
    lower[sid] = wp.min(ps, pe) - wp.vec3(d_hat)
    upper[sid] = wp.max(ps, pe) + wp.vec3(d_hat)


# ─────────────────────────────────────────────────────────────
# Trajectory candidate query kernels
# ─────────────────────────────────────────────────────────────

@wp.kernel
def _query_pt_traj_candidates_kernel(
    bvh_id: wp.uint64,
    pos_start: wp.array(dtype=wp.vec3),
    pos_end: wp.array(dtype=wp.vec3),
    surf_verts: wp.array(dtype=wp.int32),
    surf_tris: wp.array(dtype=vec3i),
    body_map: wp.array(dtype=wp.int32),
    is_codim: wp.array(dtype=wp.int32),
    is_fixed: wp.array(dtype=wp.int32),
    d_hat: float,
    out_pairs: wp.array(dtype=vec2i),
    out_count: wp.array(dtype=wp.int32),
    max_pairs: int,
):
    """Query triangle BVH for PT trajectory candidates using swept vertex AABB."""
    sid = wp.tid()
    vi = surf_verts[sid]
    ps = pos_start[vi]
    pe = pos_end[vi]
    body_v = body_map[vi]

    # Swept vertex AABB (covers both start and end positions)
    lo = wp.min(ps, pe) - wp.vec3(d_hat)
    hi = wp.max(ps, pe) + wp.vec3(d_hat)

    tri_idx = wp.int32(-1)
    query = wp.bvh_query_aabb(bvh_id, lo, hi)

    while wp.bvh_query_next(query, tri_idx):
        t = surf_tris[tri_idx]
        if vi == t[0] or vi == t[1] or vi == t[2]:
            continue
        body_t = body_map[t[0]]
        if body_v == body_t:
            if body_v < 0 or is_codim[body_v] == 0:
                continue
        # Skip fixed-vs-fixed body pairs (two fixed bodies never collide)
        if body_v >= 0 and body_t >= 0:
            if is_fixed[body_v] != 0 and is_fixed[body_t] != 0:
                continue

        # Tight inner broadphase (matching libuipc point_triangle_ccd_broadphase):
        # Compute tight swept AABBs (NO d_hat expansion), reject if gap > d_hat
        ts0 = pos_start[t[0]]; ts1 = pos_start[t[1]]; ts2 = pos_start[t[2]]
        te0 = pos_end[t[0]]; te1 = pos_end[t[1]]; te2 = pos_end[t[2]]
        v_lo = wp.min(ps, pe)
        v_hi = wp.max(ps, pe)
        t_lo = wp.min(wp.min(wp.min(wp.min(wp.min(ts0, ts1), ts2), te0), te1), te2)
        t_hi = wp.max(wp.max(wp.max(wp.max(wp.max(ts0, ts1), ts2), te0), te1), te2)
        if v_lo[0] - t_hi[0] > d_hat or t_lo[0] - v_hi[0] > d_hat:
            continue
        if v_lo[1] - t_hi[1] > d_hat or t_lo[1] - v_hi[1] > d_hat:
            continue
        if v_lo[2] - t_hi[2] > d_hat or t_lo[2] - v_hi[2] > d_hat:
            continue

        pair_id = wp.atomic_add(out_count, 0, 1)
        if pair_id < max_pairs:
            out_pairs[pair_id] = vec2i(vi, tri_idx)


@wp.kernel
def _query_ee_traj_candidates_kernel(
    bvh_id: wp.uint64,
    pos_start: wp.array(dtype=wp.vec3),
    pos_end: wp.array(dtype=wp.vec3),
    surf_edges: wp.array(dtype=vec2i),
    body_map: wp.array(dtype=wp.int32),
    is_codim: wp.array(dtype=wp.int32),
    is_fixed: wp.array(dtype=wp.int32),
    d_hat: float,
    out_pairs: wp.array(dtype=vec2i),
    out_count: wp.array(dtype=wp.int32),
    max_pairs: int,
):
    """Query edge BVH for EE trajectory candidates using swept edge AABB."""
    eid_a = wp.tid()
    ea = surf_edges[eid_a]
    body_a = body_map[ea[0]]

    # Swept edge AABB
    s0 = pos_start[ea[0]]; s1 = pos_start[ea[1]]
    e0 = pos_end[ea[0]]; e1 = pos_end[ea[1]]
    lo = wp.min(wp.min(wp.min(s0, s1), e0), e1) - wp.vec3(d_hat)
    hi = wp.max(wp.max(wp.max(s0, s1), e0), e1) + wp.vec3(d_hat)

    eid_b = wp.int32(-1)
    query = wp.bvh_query_aabb(bvh_id, lo, hi)

    while wp.bvh_query_next(query, eid_b):
        if eid_b <= eid_a:
            continue
        eb = surf_edges[eid_b]
        body_b = body_map[eb[0]]
        if body_a == body_b:
            if body_a < 0 or is_codim[body_a] == 0:
                continue
        if ea[0] == eb[0] or ea[0] == eb[1] or ea[1] == eb[0] or ea[1] == eb[1]:
            continue
        # Skip fixed-vs-fixed body pairs
        if body_a >= 0 and body_b >= 0:
            if is_fixed[body_a] != 0 and is_fixed[body_b] != 0:
                continue

        # Tight inner broadphase (matching libuipc edge_edge_ccd_broadphase):
        # Compute tight swept AABBs (NO d_hat expansion), reject if gap > d_hat
        bs0 = pos_start[eb[0]]; bs1 = pos_start[eb[1]]
        be0 = pos_end[eb[0]]; be1 = pos_end[eb[1]]
        a_lo = wp.min(wp.min(wp.min(s0, s1), e0), e1)
        a_hi = wp.max(wp.max(wp.max(s0, s1), e0), e1)
        b_lo = wp.min(wp.min(wp.min(bs0, bs1), be0), be1)
        b_hi = wp.max(wp.max(wp.max(bs0, bs1), be0), be1)
        if a_lo[0] - b_hi[0] > d_hat or b_lo[0] - a_hi[0] > d_hat:
            continue
        if a_lo[1] - b_hi[1] > d_hat or b_lo[1] - a_hi[1] > d_hat:
            continue
        if a_lo[2] - b_hi[2] > d_hat or b_lo[2] - a_hi[2] > d_hat:
            continue

        pair_id = wp.atomic_add(out_count, 0, 1)
        if pair_id < max_pairs:
            out_pairs[pair_id] = vec2i(eid_a, eid_b)


@wp.kernel
def _query_pe_traj_candidates_kernel(
    bvh_id: wp.uint64,
    pos_start: wp.array(dtype=wp.vec3),
    pos_end: wp.array(dtype=wp.vec3),
    surf_verts: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    body_map: wp.array(dtype=wp.int32),
    is_codim: wp.array(dtype=wp.int32),
    is_fixed: wp.array(dtype=wp.int32),
    d_hat: float,
    out_pairs: wp.array(dtype=vec2i),
    out_count: wp.array(dtype=wp.int32),
    max_pairs: int,
):
    """Query edge BVH for PE trajectory candidates using swept vertex AABB."""
    sid = wp.tid()
    vi = surf_verts[sid]
    ps = pos_start[vi]
    pe = pos_end[vi]
    body_v = body_map[vi]

    lo = wp.min(ps, pe) - wp.vec3(d_hat)
    hi = wp.max(ps, pe) + wp.vec3(d_hat)

    eid = wp.int32(-1)
    query = wp.bvh_query_aabb(bvh_id, lo, hi)

    while wp.bvh_query_next(query, eid):
        e = surf_edges[eid]
        if vi == e[0] or vi == e[1]:
            continue
        body_e = body_map[e[0]]
        if body_v == body_e:
            if body_v < 0 or is_codim[body_v] == 0:
                continue
        # Skip fixed-vs-fixed body pairs
        if body_v >= 0 and body_e >= 0:
            if is_fixed[body_v] != 0 and is_fixed[body_e] != 0:
                continue

        # Tight inner broadphase (matching libuipc point_edge_ccd_broadphase):
        # Compute tight swept AABBs (NO d_hat expansion), reject if gap > d_hat
        es0 = pos_start[e[0]]; es1 = pos_start[e[1]]
        ee0 = pos_end[e[0]]; ee1 = pos_end[e[1]]
        v_lo = wp.min(ps, pe)
        v_hi = wp.max(ps, pe)
        e_lo = wp.min(wp.min(wp.min(es0, es1), ee0), ee1)
        e_hi = wp.max(wp.max(wp.max(es0, es1), ee0), ee1)
        if v_lo[0] - e_hi[0] > d_hat or e_lo[0] - v_hi[0] > d_hat:
            continue
        if v_lo[1] - e_hi[1] > d_hat or e_lo[1] - v_hi[1] > d_hat:
            continue
        if v_lo[2] - e_hi[2] > d_hat or e_lo[2] - v_hi[2] > d_hat:
            continue

        pair_id = wp.atomic_add(out_count, 0, 1)
        if pair_id < max_pairs:
            out_pairs[pair_id] = vec2i(vi, eid)


@wp.kernel
def _query_pp_traj_candidates_kernel(
    bvh_id: wp.uint64,
    pos_start: wp.array(dtype=wp.vec3),
    pos_end: wp.array(dtype=wp.vec3),
    surf_verts: wp.array(dtype=wp.int32),
    body_map: wp.array(dtype=wp.int32),
    is_codim: wp.array(dtype=wp.int32),
    is_fixed: wp.array(dtype=wp.int32),
    d_hat: float,
    out_pairs: wp.array(dtype=vec2i),
    out_count: wp.array(dtype=wp.int32),
    max_pairs: int,
):
    """Query vertex BVH for PP trajectory candidates using swept vertex AABB."""
    sid_a = wp.tid()
    vi_a = surf_verts[sid_a]
    ps = pos_start[vi_a]
    pe = pos_end[vi_a]
    body_a = body_map[vi_a]
    d_hat_2 = d_hat * 2.0

    lo = wp.min(ps, pe) - wp.vec3(d_hat_2)
    hi = wp.max(ps, pe) + wp.vec3(d_hat_2)

    sid_b = wp.int32(-1)
    query = wp.bvh_query_aabb(bvh_id, lo, hi)

    while wp.bvh_query_next(query, sid_b):
        if sid_b <= sid_a:
            continue

        vi_b = surf_verts[sid_b]
        body_b = body_map[vi_b]
        if body_a == body_b:
            if body_a < 0 or is_codim[body_a] == 0:
                continue

        # Skip fixed-vs-fixed body pairs (two fixed bodies never collide)
        if body_a >= 0 and body_b >= 0:
            if is_fixed[body_a] != 0 and is_fixed[body_b] != 0:
                continue

        # Tight inner broadphase (matching libuipc point_point_ccd_broadphase):
        # Compute tight swept AABBs (NO d_hat expansion), reject if gap > d_hat
        ps_b = pos_start[vi_b]
        pe_b = pos_end[vi_b]
        a_lo = wp.min(ps, pe)
        a_hi = wp.max(ps, pe)
        b_lo = wp.min(ps_b, pe_b)
        b_hi = wp.max(ps_b, pe_b)
        if a_lo[0] - b_hi[0] > d_hat_2 or b_lo[0] - a_hi[0] > d_hat_2:
            continue
        if a_lo[1] - b_hi[1] > d_hat_2 or b_lo[1] - a_hi[1] > d_hat_2:
            continue
        if a_lo[2] - b_hi[2] > d_hat_2 or b_lo[2] - a_hi[2] > d_hat_2:
            continue

        pair_id = wp.atomic_add(out_count, 0, 1)
        if pair_id < max_pairs:
            va = wp.min(vi_a, vi_b)
            vb = wp.max(vi_a, vi_b)
            out_pairs[pair_id] = vec2i(va, vb)
