"""
Unified block-sparse operator for mixed ABD + FEM/cloth/rod systems.

Stores four block categories in the unified DOF space:
  1. ABD-ABD: 12×12 blocks in block-CSR (diagonal + joint cross-body)
  2. Vert-Vert: 3×3 blocks via full-vertex BSR (direct free-vert matvec)
  3. ABD-Vert: 12×3 blocks (ABD↔soft contact coupling)
  4. Vert-ABD: 3×12 blocks (transpose of above)

DOF layout: [free_body0(12), ..., free_body_{k-1}(12), v0(3), ..., v_{m-1}(3)]

Fixed ABD bodies are excluded from DOFs.

Optimizations over v1:
- ABD-ABD: block-CSR instead of dense n²×12×12 (O(nnz) not O(n²) matvec)
- Row-owned matvec: no atomic_add in ABD-ABD or vert-vert kernels
- Free-vert BSR: direct matvec on unified DOF, no scatter/gather buffers

Reference: libuipc GlobalLinearSystem — unified triplet assembly + BCOO SpMV
"""

import numpy as np
import warp as wp
from warp.sparse import BsrMatrix
from ..core.types import vec3d, mat33d


# Custom Warp types for ABD blocks
mat12d = wp.types.matrix(shape=(12, 12), dtype=wp.float64)
vec12d = wp.types.vector(length=12, dtype=wp.float64)
mat12x3d = wp.types.matrix(shape=(12, 3), dtype=wp.float64)
mat3x12d = wp.types.matrix(shape=(3, 12), dtype=wp.float64)


class UnifiedOperator:
    """Block-sparse operator for unified DOF system."""

    def __init__(self, dof_layout, n_verts: int, device: str = "cuda:0"):
        self.dof = dof_layout
        self.device = device
        self.n_verts = n_verts
        n_free_bodies = dof_layout.n_abd_bodies
        n_free = dof_layout.n_free_verts

        # === ABD-ABD: block-CSR (initially diagonal-only) ===
        if n_free_bodies > 0:
            offsets = np.arange(n_free_bodies + 1, dtype=np.int32)
            columns = np.arange(n_free_bodies, dtype=np.int32)
            diag_idx = np.arange(n_free_bodies, dtype=np.int32)
            self._abd_csr_offsets = wp.array(offsets, dtype=wp.int32, device=device)
            self._abd_csr_columns = wp.array(columns, dtype=wp.int32, device=device)
            self._abd_csr_values = wp.zeros(n_free_bodies, dtype=mat12d, device=device)
            self._abd_csr_diag_idx = wp.array(diag_idx, dtype=wp.int32, device=device)
            self._abd_csr_nnz = n_free_bodies
        else:
            self._abd_csr_offsets = None
            self._abd_csr_columns = None
            self._abd_csr_values = None
            self._abd_csr_diag_idx = None
            self._abd_csr_nnz = 0

        # Cache for joint sparsity pattern (avoid rebuilding if same joints)
        self._abd_joint_pairs_key = None

        # CSR lookup table: dense array mapping (fi * n_free + fj) -> CSR value index
        self._abd_csr_lookup = None
        # CSR flat barrier buffer for atomic accumulation
        self._abd_csr_barrier_flat = None

        # === Vert-Vert BSR (full vertex space) ===
        self._vert_vert_bsr = None

        # === ABD-Vert coupling triplets ===
        self._n_abd_vert_triplets = 0
        self._abd_vert_body_idx = None
        self._abd_vert_vert_idx = None
        self._abd_vert_blocks = None

        # === DOF-space barrier data (for native unified matvec) ===
        self._barrier_data = []  # list of (kernel, dim, inputs) tuples

    # ─── Assembly API ───

    def begin_assembly(self):
        """Zero all blocks for a new assembly cycle."""
        if self._abd_csr_values is not None:
            self._abd_csr_values.zero_()
        self._n_abd_vert_triplets = 0
        self._barrier_data = []

    def set_vert_vert_bsr(self, bsr: BsrMatrix):
        self._vert_vert_bsr = bsr

    def set_abd_csr_sparsity(self, joint_pairs_free):
        """Rebuild ABD-ABD block-CSR sparsity for diagonal + joint cross-body pairs.

        Args:
            joint_pairs_free: list of (free_body_i, free_body_j) tuples.
                Both indices are in FREE body space (0..n_free_bodies-1).
        """
        n = self.dof.n_abd_bodies
        if n == 0:
            return

        # Check if pattern is unchanged
        key = tuple(sorted(joint_pairs_free))
        if key == self._abd_joint_pairs_key:
            return  # Same pattern, skip rebuild
        self._abd_joint_pairs_key = key

        # Build adjacency (always include diagonal)
        adj = [set([i]) for i in range(n)]
        for (fi, fj) in joint_pairs_free:
            adj[fi].add(fj)
            adj[fj].add(fi)

        # Build CSR arrays
        offsets = [0]
        columns = []
        diag_idx = []
        for i in range(n):
            cols = sorted(adj[i])
            diag_idx.append(len(columns) + cols.index(i))
            columns.extend(cols)
            offsets.append(len(columns))

        nnz = len(columns)
        self._abd_csr_offsets = wp.array(np.array(offsets, dtype=np.int32), dtype=wp.int32, device=self.device)
        self._abd_csr_columns = wp.array(np.array(columns, dtype=np.int32), dtype=wp.int32, device=self.device)
        self._abd_csr_values = wp.zeros(nnz, dtype=mat12d, device=self.device)
        self._abd_csr_diag_idx = wp.array(np.array(diag_idx, dtype=np.int32), dtype=wp.int32, device=self.device)
        self._abd_csr_nnz = nnz

        # Build dense lookup table: (fi, fj) -> CSR value index
        lookup = np.full(n * n, -1, dtype=np.int32)
        for i in range(n):
            for idx_k in range(offsets[i], offsets[i + 1]):
                j = columns[idx_k]
                lookup[i * n + j] = idx_k
        self._abd_csr_lookup = wp.array(lookup, dtype=wp.int32, device=self.device)

        # Allocate/resize flat barrier buffer
        flat_size = nnz * 144
        if self._abd_csr_barrier_flat is None or len(self._abd_csr_barrier_flat) < flat_size:
            self._abd_csr_barrier_flat = wp.zeros(flat_size, dtype=wp.float64, device=self.device)

    def add_barrier_dof_matvec(self, kernel, dim, inputs):
        """Register a DOF-space barrier/friction matvec kernel call."""
        self._barrier_data.append((kernel, dim, inputs))

    def zero_csr_barrier_flat(self):
        """Zero the CSR barrier flat buffer before accumulation."""
        if self._abd_csr_barrier_flat is not None:
            self._abd_csr_barrier_flat.zero_()

    def set_abd_vert_coupling(self, body_indices, vert_indices, blocks_np):
        n = len(body_indices)
        self._n_abd_vert_triplets = n
        if n > 0:
            self._abd_vert_body_idx = wp.array(body_indices.astype(np.int32), dtype=wp.int32, device=self.device)
            self._abd_vert_vert_idx = wp.array(vert_indices.astype(np.int32), dtype=wp.int32, device=self.device)
            self._abd_vert_blocks = wp.array(blocks_np, dtype=mat12x3d, device=self.device)

    # ─── Matvec ───

    def matvec(self, x: wp.array, y: wp.array):
        """Compute y = A * x on the unified DOF vector."""
        n_free_bodies = self.dof.n_abd_bodies
        n_free_verts = self.dof.n_free_verts
        abd_dofs = self.dof.n_abd_dofs

        y.zero_()

        # --- ABD-ABD: block-CSR matvec (row-owned, no atomic) ---
        if n_free_bodies > 0 and self._abd_csr_values is not None:
            wp.launch(
                _abd_csr_matvec_kernel, dim=n_free_bodies,
                inputs=[self._abd_csr_offsets, self._abd_csr_columns,
                        self._abd_csr_values, x, y],
                device=self.device,
            )

        # --- Vert-Vert: direct free-vert BSR matvec (no scatter/gather) ---
        if n_free_verts > 0 and self._vert_vert_bsr is not None:
            bsr = self._vert_vert_bsr
            wp.launch(
                _free_vert_bsr_matvec_kernel, dim=n_free_verts,
                inputs=[bsr.offsets, bsr.columns, bsr.values,
                        self.dof.free_vert_indices_gpu,
                        self.dof.vert_to_dof_offset_gpu,
                        x, y, abd_dofs],
                device=self.device,
            )

        # --- Barrier/friction DOF-space matvec ---
        # Barrier kernels: skip soft-soft (BSR) and ABD-ABD (CSR), handle cross only.
        # Friction kernels: skip ABD-ABD (CSR), handle soft-soft + cross.
        for kernel, dim, inputs in self._barrier_data:
            wp.launch(kernel, dim=dim, inputs=inputs + [x, y], device=self.device)

        # --- ABD-Vert coupling ---
        if self._n_abd_vert_triplets > 0:
            wp.launch(
                _abd_vert_coupling_matvec_kernel, dim=self._n_abd_vert_triplets,
                inputs=[self._abd_vert_body_idx, self._abd_vert_vert_idx,
                        self._abd_vert_blocks, x, y, abd_dofs],
                device=self.device,
            )


# ─── Warp Kernels ───

@wp.kernel
def _abd_csr_matvec_kernel(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat12d),
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
):
    """Row-owned ABD-ABD block-CSR matvec. No atomic_add."""
    i = wp.tid()
    base_i = i * 12
    start = offsets[i]
    end = offsets[i + 1]
    for r in range(12):
        acc = wp.float64(0.0)
        for idx in range(start, end):
            j = columns[idx]
            base_j = j * 12
            H = values[idx]
            for c in range(12):
                acc = acc + H[r, c] * x[base_j + c]
        y[base_i + r] = acc


@wp.kernel
def _free_vert_bsr_matvec_kernel(
    bsr_offsets: wp.array(dtype=wp.int32),
    bsr_columns: wp.array(dtype=wp.int32),
    bsr_values: wp.array(dtype=mat33d),
    free_vert_indices: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
    abd_dofs: wp.int32,
):
    """Direct free-vert BSR matvec on unified DOF. No scatter/gather, row-owned."""
    fi = wp.tid()
    vi = free_vert_indices[fi]
    base_out = abd_dofs + fi * 3

    rx = wp.float64(0.0)
    ry = wp.float64(0.0)
    rz = wp.float64(0.0)

    start = bsr_offsets[vi]
    end = bsr_offsets[vi + 1]
    for idx in range(start, end):
        col = bsr_columns[idx]
        dof_off = vert_to_dof[col]
        if dof_off >= 0:
            M = bsr_values[idx]
            vx = x[dof_off]
            vy = x[dof_off + 1]
            vz = x[dof_off + 2]
            rx = rx + M[0, 0] * vx + M[0, 1] * vy + M[0, 2] * vz
            ry = ry + M[1, 0] * vx + M[1, 1] * vy + M[1, 2] * vz
            rz = rz + M[2, 0] * vx + M[2, 1] * vy + M[2, 2] * vz

    y[base_out] = rx
    y[base_out + 1] = ry
    y[base_out + 2] = rz


@wp.kernel
def _abd_vert_coupling_matvec_kernel(
    body_indices: wp.array(dtype=wp.int32),
    vert_indices: wp.array(dtype=wp.int32),
    blocks: wp.array(dtype=mat12x3d),
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
    abd_dofs: wp.int32,
):
    """Off-diagonal ABD↔Vert coupling matvec."""
    tid = wp.tid()
    bi = body_indices[tid]
    vi = vert_indices[tid]
    H = blocks[tid]

    vbase = abd_dofs + vi * 3
    xv = vec3d(x[vbase], x[vbase + 1], x[vbase + 2])

    bbase = bi * 12

    for r in range(12):
        val = H[r, 0] * xv[0] + H[r, 1] * xv[1] + H[r, 2] * xv[2]
        wp.atomic_add(y, bbase + r, val)

    for c in range(3):
        val = wp.float64(0.0)
        for r in range(12):
            val = val + H[r, c] * x[bbase + r]
        wp.atomic_add(y, vbase + c, val)


