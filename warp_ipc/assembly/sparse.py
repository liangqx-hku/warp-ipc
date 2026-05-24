"""
BSR (Block Sparse Row) Hessian assembler using Warp sparse.

Assembles element-level Hessians into a global BSR matrix with 3x3 blocks.
Supports: FEM tets, kinetic diagonal, shell (BWS), hinges (DSB),
contact barriers (PT/EE/PE/PP), and extra pairs (stitches, springs).

All terms are collected as triplets (row, col, mat33d) and assembled via
bsr_set_from_triplets, which correctly sums duplicate (row,col) entries.

Contact connectivity is dynamic (changes per frame when broad phase runs).
Call set_contact_candidates() to update, then assemble as normal.

Reference: LibUIPC src/backends/cuda/linear_system/global_linear_system.cu
"""

import numpy as np
import warp as wp
from warp.sparse import bsr_zeros, bsr_set_from_triplets, BsrMatrix
from ..core.types import WP_FLOAT, vec3d, vec4i, mat33d, mat1212d


def _expand_stencil_pairs(verts_np: np.ndarray, k: int):
    """Expand (n, k) stencil vertex array into (n*k*k,) row/col arrays.

    For each stencil of k vertices, generates all k*k (row, col) pairs.
    Vectorized: ~70x faster than Python loops for large arrays.
    """
    n = len(verts_np)
    # rows: repeat each vertex k times (for k columns), tile across stencil
    # cols: tile each vertex k times (for k rows), repeat across stencil
    # For stencil [v0, v1, v2, v3] with k=4:
    #   rows = [v0,v0,v0,v0, v1,v1,v1,v1, v2,v2,v2,v2, v3,v3,v3,v3]
    #   cols = [v0,v1,v2,v3, v0,v1,v2,v3, v0,v1,v2,v3, v0,v1,v2,v3]
    rows = np.repeat(verts_np, k, axis=1).ravel().astype(np.int32)
    cols = np.tile(verts_np, (1, k)).ravel().astype(np.int32)
    return rows, cols


class HessianAssembler:
    """Builds and maintains the BSR sparsity pattern for global Hessian assembly."""

    def __init__(
        self,
        n_verts: int,
        tet_indices_np: np.ndarray,
        device: str = "cuda:0",
        extra_pairs: np.ndarray = None,
        shell_tris_np: np.ndarray = None,
        hinge_indices_np: np.ndarray = None,
    ):
        self.n_verts = n_verts
        self.device = device
        self.n_tets = len(tet_indices_np)
        self.n_shell_tris = len(shell_tris_np) if shell_tris_np is not None else 0
        self.n_hinges = len(hinge_indices_np) if hinge_indices_np is not None else 0

        # Build STATIC triplet row/col entries (vectorized)
        parts = []
        offset = 0

        # 1. Tet elements: 16 triplets per tet
        self._tet_offset = 0
        if self.n_tets > 0:
            r, c = _expand_stencil_pairs(tet_indices_np, 4)
            parts.append((r, c))
            offset += len(r)

        # 2. Kinetic diagonal: 1 triplet per vertex
        self._kinetic_offset = offset
        diag_idx = np.arange(n_verts, dtype=np.int32)
        parts.append((diag_idx, diag_idx.copy()))
        offset += n_verts

        # 3. Shell BWS: 9 triplets per triangle
        self._shell_offset = offset
        if shell_tris_np is not None and len(shell_tris_np) > 0:
            r, c = _expand_stencil_pairs(shell_tris_np, 3)
            parts.append((r, c))
            offset += len(r)

        # 4. DSB hinges: 16 triplets per hinge
        self._hinge_offset = offset
        if hinge_indices_np is not None and len(hinge_indices_np) > 0:
            r, c = _expand_stencil_pairs(hinge_indices_np, 4)
            parts.append((r, c))
            offset += len(r)

        # 5. Extra pairs (stitches, springs)
        if extra_pairs is not None and len(extra_pairs) > 0:
            ep = extra_pairs.astype(np.int32)
            r = np.concatenate([ep[:, 0], ep[:, 1]])
            c = np.concatenate([ep[:, 1], ep[:, 0]])
            parts.append((r, c))
            offset += len(r)

        if parts:
            self._static_rows_np = np.concatenate([p[0] for p in parts])
            self._static_cols_np = np.concatenate([p[1] for p in parts])
        else:
            self._static_rows_np = np.array([], dtype=np.int32)
            self._static_cols_np = np.array([], dtype=np.int32)
        self._static_n = offset

        # Tet triplet start for scatter kernel
        if self.n_tets > 0:
            self._tet_triplet_start = wp.array(
                np.arange(self.n_tets, dtype=np.int32) * 16,
                dtype=wp.int32, device=device,
            )

        # Contact section (dynamic, empty initially)
        self._contact_rows_np = np.array([], dtype=np.int32)
        self._contact_cols_np = np.array([], dtype=np.int32)
        self._contact_n = 0
        self._pt_offset = 0
        self._ee_offset = 0
        self._pe_offset = 0
        self._pp_offset = 0
        self.n_pt = 0
        self.n_ee = 0
        self.n_pe = 0
        self.n_pp = 0

        # Upload initial GPU arrays
        self._upload_triplet_arrays()

    def _upload_triplet_arrays(self):
        """Build GPU triplet row/col/value arrays from static + contact.

        Optimization: static portion stays on GPU permanently.
        Only the contact portion is uploaded on sparsity changes.
        Pre-allocated buffers avoid repeated cudaMalloc synchronization.
        """
        total = self._static_n + self._contact_n

        # First call or buffer too small: allocate with headroom
        if not hasattr(self, '_triplet_capacity') or self._triplet_capacity < total:
            capacity = max(total, int(total * 1.5))
            self._triplet_rows_buf = wp.zeros(capacity, dtype=wp.int32, device=self.device)
            self._triplet_cols_buf = wp.zeros(capacity, dtype=wp.int32, device=self.device)
            self._triplet_values_buf = wp.zeros(capacity, dtype=mat33d, device=self.device)
            self._triplet_capacity = capacity
            # Upload static portion (only on allocation)
            _static_rows_gpu = wp.array(self._static_rows_np, dtype=wp.int32, device=self.device)
            _static_cols_gpu = wp.array(self._static_cols_np, dtype=wp.int32, device=self.device)
            wp.copy(self._triplet_rows_buf, _static_rows_gpu, count=self._static_n)
            wp.copy(self._triplet_cols_buf, _static_cols_gpu, count=self._static_n)
            self._static_uploaded = True

        # Upload contact portion into buffer after static
        if self._contact_n > 0:
            _contact_rows_gpu = wp.array(self._contact_rows_np, dtype=wp.int32, device=self.device)
            _contact_cols_gpu = wp.array(self._contact_cols_np, dtype=wp.int32, device=self.device)
            wp.copy(self._triplet_rows_buf, _contact_rows_gpu,
                    dest_offset=self._static_n, count=self._contact_n)
            wp.copy(self._triplet_cols_buf, _contact_cols_gpu,
                    dest_offset=self._static_n, count=self._contact_n)

        # Create views of the active portion
        self._triplet_rows = self._triplet_rows_buf[:total]
        self._triplet_cols = self._triplet_cols_buf[:total]
        self._triplet_values = self._triplet_values_buf[:total]
        self._n_triplets = total
        self._bsr = None
        self._pattern_cached = False

    def set_contact_candidates(
        self,
        pt_verts_np: np.ndarray,
        ee_verts_np: np.ndarray,
        pe_verts_np: np.ndarray,
        pp_verts_np: np.ndarray,
    ):
        """Set resolved contact vertex indices. Rebuilds triplet arrays.

        Uses vectorized numpy operations instead of Python loops.
        For 89K candidates (1.3M triplets), this runs in ~5ms vs ~350ms.

        Args:
            pt_verts_np: (n_pt, 4) int32 — [point, tri0, tri1, tri2]
            ee_verts_np: (n_ee, 4) int32 — [ea0, ea1, eb0, eb1]
            pe_verts_np: (n_pe, 3) int32 — [point, e0, e1]
            pp_verts_np: (n_pp, 2) int32 — [v0, v1]
        """
        parts = []
        offset = 0

        self.n_pt = len(pt_verts_np)
        self._pt_offset = self._static_n + offset
        if self.n_pt > 0:
            r, c = _expand_stencil_pairs(pt_verts_np, 4)
            parts.append((r, c))
            offset += len(r)

        self.n_ee = len(ee_verts_np)
        self._ee_offset = self._static_n + offset
        if self.n_ee > 0:
            r, c = _expand_stencil_pairs(ee_verts_np, 4)
            parts.append((r, c))
            offset += len(r)

        self.n_pe = len(pe_verts_np)
        self._pe_offset = self._static_n + offset
        if self.n_pe > 0:
            r, c = _expand_stencil_pairs(pe_verts_np, 3)
            parts.append((r, c))
            offset += len(r)

        self.n_pp = len(pp_verts_np)
        self._pp_offset = self._static_n + offset
        if self.n_pp > 0:
            r, c = _expand_stencil_pairs(pp_verts_np, 2)
            parts.append((r, c))
            offset += len(r)

        if parts:
            self._contact_rows_np = np.concatenate([p[0] for p in parts])
            self._contact_cols_np = np.concatenate([p[1] for p in parts])
        else:
            self._contact_rows_np = np.array([], dtype=np.int32)
            self._contact_cols_np = np.array([], dtype=np.int32)
        self._contact_n = offset

        self._upload_triplet_arrays()

    def set_contact_candidates_gpu(
        self,
        pt_candidates, n_pt,
        ee_candidates, n_ee,
        pe_candidates, n_pe,
        pp_candidates, n_pp,
        surf_tris, surf_edges,
    ):
        """GPU-native contact stencil resolution — zero CPU sync.

        Resolves element indices to vertex indices and generates triplet
        row/col arrays entirely on GPU, eliminating the CPU roundtrip
        that downloads candidates via .numpy().

        Args:
            pt_candidates: wp.array(vec2i) — (point, tri_idx) pairs on GPU
            n_pt: int — number of active PT candidates
            ee_candidates: wp.array(vec2i) — (edge_a_idx, edge_b_idx) on GPU
            n_ee: int — number of active EE candidates
            pe_candidates: wp.array(vec2i) — (point, edge_idx) on GPU
            n_pe: int — number of active PE candidates
            pp_candidates: wp.array(vec2i) — (v0, v1) on GPU
            n_pp: int — number of active PP candidates
            surf_tris: wp.array(vec3i) — triangle vertex indices on GPU
            surf_edges: wp.array(vec2i) — edge vertex indices on GPU
        """
        from ..core.types import vec2i, vec3i

        self.n_pt = n_pt
        self.n_ee = n_ee
        self.n_pe = n_pe
        self.n_pp = n_pp

        # Compute contact triplet count: PT=16, EE=16, PE=9, PP=4 per candidate
        contact_n = n_pt * 16 + n_ee * 16 + n_pe * 9 + n_pp * 4
        self._contact_n = contact_n
        total = self._static_n + contact_n

        # Ensure buffer capacity
        if not hasattr(self, '_triplet_capacity') or self._triplet_capacity < total:
            capacity = max(total, int(total * 1.5))
            new_rows = wp.zeros(capacity, dtype=wp.int32, device=self.device)
            new_cols = wp.zeros(capacity, dtype=wp.int32, device=self.device)
            new_vals = wp.zeros(capacity, dtype=mat33d, device=self.device)
            # Copy static portion from old buffers if they exist
            if hasattr(self, '_triplet_rows_buf') and self._static_n > 0:
                wp.copy(new_rows, self._triplet_rows_buf, count=self._static_n)
                wp.copy(new_cols, self._triplet_cols_buf, count=self._static_n)
            else:
                _static_rows_gpu = wp.array(self._static_rows_np, dtype=wp.int32, device=self.device)
                _static_cols_gpu = wp.array(self._static_cols_np, dtype=wp.int32, device=self.device)
                wp.copy(new_rows, _static_rows_gpu, count=self._static_n)
                wp.copy(new_cols, _static_cols_gpu, count=self._static_n)
            self._triplet_rows_buf = new_rows
            self._triplet_cols_buf = new_cols
            self._triplet_values_buf = new_vals
            self._triplet_capacity = capacity

        # Compute offsets for each contact type
        offset = self._static_n
        self._pt_offset = offset
        offset += n_pt * 16
        self._ee_offset = offset
        offset += n_ee * 16
        self._pe_offset = offset
        offset += n_pe * 9
        self._pp_offset = offset

        # Launch GPU kernels to resolve stencils and write triplet row/col
        if n_pt > 0:
            wp.launch(
                _expand_pt_stencil_kernel, dim=n_pt,
                inputs=[pt_candidates, surf_tris,
                        self._triplet_rows_buf, self._triplet_cols_buf,
                        self._pt_offset],
                device=self.device,
            )
        if n_ee > 0:
            wp.launch(
                _expand_ee_stencil_kernel, dim=n_ee,
                inputs=[ee_candidates, surf_edges,
                        self._triplet_rows_buf, self._triplet_cols_buf,
                        self._ee_offset],
                device=self.device,
            )
        if n_pe > 0:
            wp.launch(
                _expand_pe_stencil_kernel, dim=n_pe,
                inputs=[pe_candidates, surf_edges,
                        self._triplet_rows_buf, self._triplet_cols_buf,
                        self._pe_offset],
                device=self.device,
            )
        if n_pp > 0:
            wp.launch(
                _expand_pp_stencil_kernel, dim=n_pp,
                inputs=[pp_candidates,
                        self._triplet_rows_buf, self._triplet_cols_buf,
                        self._pp_offset],
                device=self.device,
            )

        # Update views
        self._triplet_rows = self._triplet_rows_buf[:total]
        self._triplet_cols = self._triplet_cols_buf[:total]
        self._triplet_values = self._triplet_values_buf[:total]
        self._n_triplets = total
        self._bsr = None
        self._pattern_cached = False

    # ─────────────────────────────────────────────────────────────
    # Assembly API: zero → fill all terms → finalize
    # ─────────────────────────────────────────────────────────────

    def begin_assembly(self):
        """Start new assembly cycle: zero all triplet values."""
        self._triplet_values.zero_()

    def fill_tet_hessians(self, element_hessians: wp.array, tet_indices: wp.array):
        """Fill FEM tet element Hessians (12x12 → 16 × mat33d each)."""
        if self.n_tets > 0:
            wp.launch(
                _scatter_element_hessians_kernel, dim=self.n_tets,
                inputs=[element_hessians, tet_indices,
                        self._tet_triplet_start, self._triplet_values],
                device=self.device,
            )

    def fill_kinetic(self, masses: wp.array):
        """Fill kinetic diagonal (mass × I)."""
        wp.launch(
            _add_kinetic_diagonal_kernel, dim=self.n_verts,
            inputs=[masses, self._kinetic_offset, self._triplet_values],
            device=self.device,
        )

    def fill_shell_hessians(self, positions, shell_tris, shell_IB,
                            shell_rest_area, shell_thickness,
                            shell_stretchS, shell_shearS, dt_sq):
        """Fill BWS shell Hessian triplets (9 × mat33d per triangle)."""
        if self.n_shell_tris > 0:
            from ..kernels.baraff_witkin_shell import bws_hessian_scatter_kernel
            wp.launch(
                bws_hessian_scatter_kernel, dim=self.n_shell_tris,
                inputs=[positions, shell_tris, shell_IB, shell_rest_area,
                        shell_thickness, shell_stretchS, shell_shearS, dt_sq,
                        self._shell_offset, self._triplet_values],
                device=self.device,
            )

    def fill_hinge_hessians(self, positions, hinge_indices, hinge_rest_length,
                            hinge_h_bar, hinge_theta_bar, hinge_V_bar,
                            hinge_kappa, dt_sq):
        """Fill DSB hinge Hessian triplets (16 × mat33d per hinge)."""
        if self.n_hinges > 0:
            from ..kernels.discrete_shell_bending import dsb_hessian_scatter_kernel
            wp.launch(
                dsb_hessian_scatter_kernel, dim=self.n_hinges,
                inputs=[positions, hinge_indices, hinge_rest_length,
                        hinge_h_bar, hinge_theta_bar, hinge_V_bar,
                        hinge_kappa, dt_sq,
                        self._hinge_offset, self._triplet_values],
                device=self.device,
            )

    def fill_contact_hessians(self, positions, surf_tris, surf_edges,
                              pt_candidates, pt_active,
                              ee_candidates, ee_active,
                              pe_candidates, pe_active,
                              pp_candidates, pp_active,
                              thicknesses, d_hat, pt_kappas, ee_kappas, pe_kappas, pp_kappas, dt_sq,
                              rest_positions=None):
        """Fill contact barrier Hessian triplets (codim-IPC with thickness)."""
        from ..kernels.mesh_contact import (
            pt_barrier_scatter_kernel, ee_barrier_scatter_kernel,
            pe_barrier_scatter_kernel, pp_barrier_scatter_kernel,
        )

        if self.n_pt > 0:
            wp.launch(
                pt_barrier_scatter_kernel, dim=self.n_pt,
                inputs=[positions, surf_tris, thicknesses, pt_candidates, pt_active,
                        d_hat, pt_kappas, dt_sq,
                        self._pt_offset, self._triplet_values],
                device=self.device,
            )
        if self.n_ee > 0:
            wp.launch(
                ee_barrier_scatter_kernel, dim=self.n_ee,
                inputs=[positions, surf_edges, thicknesses, ee_candidates, ee_active,
                        d_hat, ee_kappas, dt_sq,
                        rest_positions, self._ee_offset, self._triplet_values],
                device=self.device,
            )
        if self.n_pe > 0:
            wp.launch(
                pe_barrier_scatter_kernel, dim=self.n_pe,
                inputs=[positions, surf_edges, thicknesses, pe_candidates, pe_active,
                        d_hat, pe_kappas, dt_sq,
                        self._pe_offset, self._triplet_values],
                device=self.device,
            )
        if self.n_pp > 0:
            wp.launch(
                pp_barrier_scatter_kernel, dim=self.n_pp,
                inputs=[positions, thicknesses, pp_candidates, pp_active,
                        d_hat, pp_kappas, dt_sq,
                        self._pp_offset, self._triplet_values],
                device=self.device,
            )

    def finalize(self) -> BsrMatrix:
        """Build BSR from triplets."""
        if not self._pattern_cached:
            self._bsr = bsr_zeros(self.n_verts, self.n_verts, mat33d, device=self.device)

        bsr_set_from_triplets(
            self._bsr,
            self._triplet_rows,
            self._triplet_cols,
            self._triplet_values,
            prune_numerical_zeros=False,
        )
        self._pattern_cached = True
        return self._bsr

    # ─────────────────────────────────────────────────────────────
    # Legacy API (backward compatible)
    # ─────────────────────────────────────────────────────────────

    def assemble(
        self,
        element_hessians: wp.array,
        masses: wp.array,
        tet_indices: wp.array,
    ) -> BsrMatrix:
        """Legacy: assemble FEM tet + kinetic only (no shell/contact)."""
        self.begin_assembly()
        self.fill_tet_hessians(element_hessians, tet_indices)
        self.fill_kinetic(masses)
        return self.finalize()

    def assemble_dense(
        self,
        element_hessians: wp.array,
        masses: wp.array,
        tet_indices: wp.array,
    ) -> np.ndarray:
        """Assemble dense Hessian directly (no BSR), for small systems."""
        n = self.n_verts
        nd = n * 3

        if not hasattr(self, '_dense_H'):
            self._dense_H = np.zeros((nd, nd), dtype=np.float64)
            self._tet_indices_np = tet_indices.numpy()

        H = self._dense_H
        H[:] = 0.0

        if self.n_tets > 0:
            elem_H_np = element_hessians.numpy()
            tets = self._tet_indices_np
            for t in range(self.n_tets):
                eH = elem_H_np[t]
                verts = tets[t]
                for bi in range(4):
                    vi = verts[bi]
                    r3 = vi * 3
                    for bj in range(4):
                        vj = verts[bj]
                        c3 = vj * 3
                        H[r3:r3+3, c3:c3+3] += eH[bi*3:(bi+1)*3, bj*3:(bj+1)*3]

        masses_np = masses.numpy()
        for v in range(n):
            m = masses_np[v]
            v3 = v * 3
            H[v3, v3] += m
            H[v3+1, v3+1] += m
            H[v3+2, v3+2] += m

        return H

    def get_bsr(self) -> BsrMatrix:
        """Get the cached BSR matrix."""
        return self._bsr

    def get_diagonal(self, masses: wp.array) -> wp.array:
        """Get diagonal blocks for Jacobi preconditioner."""
        diag = wp.zeros(self.n_verts, dtype=mat33d, device=self.device)
        if self._bsr is not None:
            wp.launch(
                _extract_bsr_diagonal_kernel, dim=self.n_verts,
                inputs=[self._bsr.offsets, self._bsr.columns,
                        self._bsr.values, diag],
                device=self.device,
            )
        return diag


# ─────────────────────────────────────────────────────────────
# Kernels
# ─────────────────────────────────────────────────────────────

@wp.kernel
def _scatter_element_hessians_kernel(
    element_hessians: wp.array(dtype=mat1212d),
    tet_indices: wp.array(dtype=vec4i),
    tet_triplet_start: wp.array(dtype=wp.int32),
    triplet_values: wp.array(dtype=mat33d),
):
    """Scatter 12x12 element Hessians into BSR triplet values."""
    tid = wp.tid()
    H = element_hessians[tid]
    base = tet_triplet_start[tid]
    for bi in range(4):
        for bj in range(4):
            blk = mat33d()
            for r in range(3):
                for c in range(3):
                    blk[r, c] = H[bi * 3 + r, bj * 3 + c]
            triplet_values[base + bi * 4 + bj] = blk


@wp.kernel
def _add_kinetic_diagonal_kernel(
    masses: wp.array(dtype=wp.float64),
    kinetic_offset: wp.int32,
    triplet_values: wp.array(dtype=mat33d),
):
    """Add mass * I to diagonal triplet blocks."""
    vid = wp.tid()
    m = masses[vid]
    blk = mat33d()
    blk[0, 0] = m
    blk[1, 1] = m
    blk[2, 2] = m
    triplet_values[kinetic_offset + vid] = blk


@wp.kernel
def _ensure_nonzero_structure_kernel(
    triplet_values: wp.array(dtype=mat33d),
):
    """Add tiny epsilon to diagonal of each triplet block.

    Warp's bsr_set_from_triplets drops all-zero blocks, which breaks
    the sparsity pattern for entries that receive values later.
    """
    tid = wp.tid()
    blk = triplet_values[tid]
    eps = wp.float64(1.0e-30)
    blk[0, 0] = blk[0, 0] + eps
    blk[1, 1] = blk[1, 1] + eps
    blk[2, 2] = blk[2, 2] + eps
    triplet_values[tid] = blk


@wp.kernel
def _extract_bsr_diagonal_kernel(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat33d),
    diag: wp.array(dtype=mat33d),
):
    """Extract diagonal blocks from BSR matrix."""
    row = wp.tid()
    row_start = offsets[row]
    row_end = offsets[row + 1]
    for idx in range(row_start, row_end):
        if columns[idx] == row:
            diag[row] = values[idx]


# ─── GPU stencil expansion kernels (zero CPU sync) ───

vec2i = wp.types.vector(length=2, dtype=wp.int32)
vec3i = wp.types.vector(length=3, dtype=wp.int32)


@wp.kernel
def _expand_pt_stencil_kernel(
    pt_candidates: wp.array(dtype=vec2i),
    surf_tris: wp.array(dtype=vec3i),
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    base_offset: wp.int32,
):
    """Expand PT contact stencil to 16 (row, col) triplet pairs on GPU."""
    cid = wp.tid()
    pair = pt_candidates[cid]
    tri = surf_tris[pair[1]]
    # Stencil: [point, tri0, tri1, tri2]
    v0 = pair[0]; v1 = tri[0]; v2 = tri[1]; v3 = tri[2]
    out = base_offset + cid * 16
    for si in range(4):
        vi = v0
        if si == 1: vi = v1
        elif si == 2: vi = v2
        elif si == 3: vi = v3
        for sj in range(4):
            vj = v0
            if sj == 1: vj = v1
            elif sj == 2: vj = v2
            elif sj == 3: vj = v3
            rows[out + si * 4 + sj] = vi
            cols[out + si * 4 + sj] = vj


@wp.kernel
def _expand_ee_stencil_kernel(
    ee_candidates: wp.array(dtype=vec2i),
    surf_edges: wp.array(dtype=vec2i),
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    base_offset: wp.int32,
):
    """Expand EE contact stencil to 16 (row, col) triplet pairs on GPU."""
    cid = wp.tid()
    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]; eb = surf_edges[pair[1]]
    v0 = ea[0]; v1 = ea[1]; v2 = eb[0]; v3 = eb[1]
    out = base_offset + cid * 16
    for si in range(4):
        vi = v0
        if si == 1: vi = v1
        elif si == 2: vi = v2
        elif si == 3: vi = v3
        for sj in range(4):
            vj = v0
            if sj == 1: vj = v1
            elif sj == 2: vj = v2
            elif sj == 3: vj = v3
            rows[out + si * 4 + sj] = vi
            cols[out + si * 4 + sj] = vj


@wp.kernel
def _expand_pe_stencil_kernel(
    pe_candidates: wp.array(dtype=vec2i),
    surf_edges: wp.array(dtype=vec2i),
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    base_offset: wp.int32,
):
    """Expand PE contact stencil to 9 (row, col) triplet pairs on GPU."""
    cid = wp.tid()
    pair = pe_candidates[cid]
    edge = surf_edges[pair[1]]
    v0 = pair[0]; v1 = edge[0]; v2 = edge[1]
    out = base_offset + cid * 9
    for si in range(3):
        vi = v0
        if si == 1: vi = v1
        elif si == 2: vi = v2
        for sj in range(3):
            vj = v0
            if sj == 1: vj = v1
            elif sj == 2: vj = v2
            rows[out + si * 3 + sj] = vi
            cols[out + si * 3 + sj] = vj


@wp.kernel
def _expand_pp_stencil_kernel(
    pp_candidates: wp.array(dtype=vec2i),
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    base_offset: wp.int32,
):
    """Expand PP contact stencil to 4 (row, col) triplet pairs on GPU."""
    cid = wp.tid()
    pair = pp_candidates[cid]
    v0 = pair[0]; v1 = pair[1]
    out = base_offset + cid * 4
    rows[out] = v0; cols[out] = v0
    rows[out + 1] = v0; cols[out + 1] = v1
    rows[out + 2] = v1; cols[out + 2] = v0
    rows[out + 3] = v1; cols[out + 3] = v1
