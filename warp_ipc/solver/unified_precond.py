"""
Preconditioners for the unified DOF system.

1. UnifiedPreconditioner: Block-diagonal Jacobi (default)
2. GaussSeidelPreconditioner: Multicolored Block Gauss-Seidel

Both operate on the flat float64 DOF vector:
  [free_body0(12), ..., free_body_{k-1}(12), v0(3), ..., v_{m-1}(3)]

Reference: libuipc ABDDiagPreconditioner + VertexDiagPreconditioner
"""

import numpy as np
import warp as wp
from ..core.types import vec3d, mat33d

mat12d = wp.types.matrix(shape=(12, 12), dtype=wp.float64)
vec12d = wp.types.vector(length=12, dtype=wp.float64)


class UnifiedPreconditioner:
    """Block-diagonal preconditioner for unified DOF system.

    Stores inverted diagonal blocks:
    - ABD: (n_free_bodies,) mat12d — 12×12 inverse per free body
    - Vert: (n_free_verts,) mat33d — 3×3 inverse per free vertex
    """

    def __init__(self, dof_layout, device: str = "cuda:0"):
        self.dof = dof_layout
        self.device = device
        n_free_bodies = dof_layout.n_abd_bodies  # only free bodies
        n_free = dof_layout.n_free_verts

        if n_free_bodies > 0:
            self._abd_diag_inv = wp.zeros(n_free_bodies, dtype=mat12d, device=device)
        else:
            self._abd_diag_inv = None

        if n_free > 0:
            self._vert_diag_inv = wp.zeros(n_free, dtype=mat33d, device=device)
        else:
            self._vert_diag_inv = None

    def build_from_operator(self, operator, friction_diag_buf=None):
        """Extract and invert diagonal blocks from the unified operator.

        Args:
            operator: UnifiedOperator
            friction_diag_buf: optional wp.array(float64, n_free_verts*9) —
                flat row-major 3x3 friction diagonal addon per free vertex.
                Added to BSR diagonal before inversion (friction soft-soft
                is in DOF-space matvec, not in BSR).
        """
        n_free_bodies = self.dof.n_abd_bodies
        n_free = self.dof.n_free_verts

        # --- ABD 12×12 block inverse from block-CSR diagonal ---
        if n_free_bodies > 0 and operator._abd_csr_values is not None:
            wp.launch(
                _extract_csr_diag_and_invert_kernel, dim=n_free_bodies,
                inputs=[operator._abd_csr_values, operator._abd_csr_diag_idx,
                        self._abd_diag_inv],
                device=self.device,
            )

        # --- Vert 3×3 block inverse (GPU kernel) ---
        if n_free > 0 and operator._vert_vert_bsr is not None:
            bsr = operator._vert_vert_bsr
            if friction_diag_buf is not None:
                wp.launch(
                    _extract_bsr_diag_add_friction_and_invert_kernel, dim=n_free,
                    inputs=[bsr.offsets, bsr.columns, bsr.values,
                            friction_diag_buf,
                            self._vert_diag_inv, self.dof.free_vert_indices_gpu],
                    device=self.device,
                )
            else:
                wp.launch(
                    _extract_and_invert_bsr_diag_kernel, dim=n_free,
                    inputs=[bsr.offsets, bsr.columns, bsr.values,
                            self._vert_diag_inv, self.dof.free_vert_indices_gpu],
                    device=self.device,
                )

    def set_abd_diag_inv(self, inv_blocks_gpu: wp.array):
        """Override ABD preconditioner with pre-computed inverses (GPU array)."""
        self._abd_diag_inv = inv_blocks_gpu

    def apply(self, r: wp.array, z: wp.array):
        """Apply preconditioner: z = M^{-1} r."""
        n_free_bodies = self.dof.n_abd_bodies
        n_free = self.dof.n_free_verts

        z.zero_()

        # ABD blocks: z_abd[i] = H_diag_inv[i] * r_abd[i]
        if n_free_bodies > 0 and self._abd_diag_inv is not None:
            wp.launch(
                _apply_abd_precond_kernel, dim=n_free_bodies,
                inputs=[r, z, self._abd_diag_inv],
                device=self.device,
            )

        # Vert blocks: z_vert[i] = D_inv[i] * r_vert[i]
        if n_free > 0 and self._vert_diag_inv is not None:
            abd_dofs = self.dof.n_abd_dofs
            wp.launch(
                _apply_vert_precond_kernel, dim=n_free,
                inputs=[r, z, self._vert_diag_inv, abd_dofs],
                device=self.device,
            )


class GaussSeidelPreconditioner:
    """Multicolored Block Gauss-Seidel preconditioner.

    Graph-colors the BSR sparsity pattern so that within each color,
    no two free vertices are coupled. Processes colors sequentially:
    each color's vertices are solved in parallel using updated z values
    from previous colors (forward GS), then reversed (backward GS)
    for symmetry (required by PCG).

    ABD bodies use block-diagonal Jacobi (12×12 inverse) regardless.
    """

    def __init__(self, dof_layout, device: str = "cuda:0"):
        self.dof = dof_layout
        self.device = device
        n_free_bodies = dof_layout.n_abd_bodies
        n_free = dof_layout.n_free_verts

        if n_free_bodies > 0:
            self._abd_diag_inv = wp.zeros(n_free_bodies, dtype=mat12d, device=device)
        else:
            self._abd_diag_inv = None

        if n_free > 0:
            self._vert_diag_inv = wp.zeros(n_free, dtype=mat33d, device=device)
        else:
            self._vert_diag_inv = None

        # Color data (built on first call to build_coloring)
        self._n_colors = 0
        self._color_groups = []  # list of wp.array(int32) per color
        self._color_counts = []  # list of int per color
        self._coloring_built = False

    def build_coloring(self, bsr):
        """Build graph coloring from BSR sparsity.

        Cached: only rebuilds when BSR nnz changes (rare within a frame).
        Uses vectorized numpy for adjacency + greedy coloring.
        """
        n_free = self.dof.n_free_verts
        if n_free == 0:
            self._n_colors = 0
            self._color_groups = []
            self._coloring_built = True
            return

        # Cache key: BSR nnz (if pattern is similar, reuse coloring)
        bsr_nnz = bsr.nnz
        if hasattr(self, '_cached_bsr_nnz') and self._cached_bsr_nnz == bsr_nnz and self._coloring_built:
            return
        self._cached_bsr_nnz = bsr_nnz

        free_indices = self.dof.free_vert_indices_gpu.numpy()
        offsets_np = bsr.offsets.numpy()
        columns_np = bsr.columns.numpy()

        # Map global vert -> free-local index (-1 if not free)
        global_to_free = np.full(bsr.shape[0], -1, dtype=np.int32)
        global_to_free[free_indices] = np.arange(n_free, dtype=np.int32)

        # Vectorized adjacency: for each free vertex, find free neighbors
        # Build CSR-style adjacency among free vertices
        adj_rows = []
        adj_cols = []
        for fi in range(n_free):
            vi = free_indices[fi]
            cols = columns_np[offsets_np[vi]:offsets_np[vi + 1]]
            cols = cols[cols != vi]  # remove self
            free_cols = global_to_free[cols]
            free_cols = free_cols[free_cols >= 0]
            adj_rows.extend([fi] * len(free_cols))
            adj_cols.extend(free_cols.tolist())

        # Greedy coloring with degree-ordered vertices for fewer colors
        degree = np.zeros(n_free, dtype=np.int32)
        adj_list = [[] for _ in range(n_free)]
        for r, c in zip(adj_rows, adj_cols):
            adj_list[r].append(c)
            degree[r] += 1

        # Process high-degree vertices first (saturation/LDO heuristic)
        order = np.argsort(-degree)
        colors = np.full(n_free, -1, dtype=np.int32)
        for fi in order:
            neighbor_colors = set()
            for fj in adj_list[fi]:
                if colors[fj] >= 0:
                    neighbor_colors.add(colors[fj])
            c = 0
            while c in neighbor_colors:
                c += 1
            colors[fi] = c

        n_colors = int(colors.max()) + 1 if n_free > 0 else 0
        self._n_colors = n_colors

        # Group free-vert indices by color
        self._color_groups = []
        self._color_counts = []
        for c in range(n_colors):
            group = np.where(colors == c)[0].astype(np.int32)
            self._color_groups.append(
                wp.array(group, dtype=wp.int32, device=self.device))
            self._color_counts.append(len(group))

        self._coloring_built = True

    def build_from_operator(self, operator, friction_diag_buf=None):
        """Extract diagonal inverses and build coloring."""
        n_free_bodies = self.dof.n_abd_bodies
        n_free = self.dof.n_free_verts

        if n_free_bodies > 0 and operator._abd_csr_values is not None:
            wp.launch(
                _extract_csr_diag_and_invert_kernel, dim=n_free_bodies,
                inputs=[operator._abd_csr_values, operator._abd_csr_diag_idx,
                        self._abd_diag_inv],
                device=self.device,
            )

        if n_free > 0 and operator._vert_vert_bsr is not None:
            bsr = operator._vert_vert_bsr
            if friction_diag_buf is not None:
                wp.launch(
                    _extract_bsr_diag_add_friction_and_invert_kernel, dim=n_free,
                    inputs=[bsr.offsets, bsr.columns, bsr.values,
                            friction_diag_buf,
                            self._vert_diag_inv, self.dof.free_vert_indices_gpu],
                    device=self.device,
                )
            else:
                wp.launch(
                    _extract_and_invert_bsr_diag_kernel, dim=n_free,
                    inputs=[bsr.offsets, bsr.columns, bsr.values,
                            self._vert_diag_inv, self.dof.free_vert_indices_gpu],
                    device=self.device,
                )
            # Rebuild coloring from BSR
            self.build_coloring(bsr)
            self._cached_bsr = bsr

    def set_abd_diag_inv(self, inv_blocks_gpu: wp.array):
        self._abd_diag_inv = inv_blocks_gpu

    def apply(self, r: wp.array, z: wp.array):
        """Apply symmetric GS preconditioner: forward sweep + backward sweep.

        Symmetric GS ensures the preconditioner is SPD (required by PCG).
        """
        n_free_bodies = self.dof.n_abd_bodies
        n_free = self.dof.n_free_verts

        z.zero_()

        # ABD: block-diagonal Jacobi (same as UnifiedPreconditioner)
        if n_free_bodies > 0 and self._abd_diag_inv is not None:
            wp.launch(
                _apply_abd_precond_kernel, dim=n_free_bodies,
                inputs=[r, z, self._abd_diag_inv],
                device=self.device,
            )

        # Vert: multicolored Gauss-Seidel
        if n_free > 0 and self._vert_diag_inv is not None and self._coloring_built:
            abd_dofs = self.dof.n_abd_dofs
            bsr = self._cached_bsr

            # Forward sweep: color 0, 1, 2, ...
            for c in range(self._n_colors):
                if self._color_counts[c] == 0:
                    continue
                wp.launch(
                    _gs_color_sweep_kernel, dim=self._color_counts[c],
                    inputs=[self._color_groups[c],
                            bsr.offsets, bsr.columns, bsr.values,
                            self._vert_diag_inv,
                            self.dof.free_vert_indices_gpu,
                            self.dof.vert_to_dof_offset_gpu,
                            r, z, abd_dofs],
                    device=self.device,
                )

            # Backward sweep: ..., 2, 1, 0 (symmetry for SPD)
            for c in range(self._n_colors - 1, -1, -1):
                if self._color_counts[c] == 0:
                    continue
                wp.launch(
                    _gs_color_sweep_kernel, dim=self._color_counts[c],
                    inputs=[self._color_groups[c],
                            bsr.offsets, bsr.columns, bsr.values,
                            self._vert_diag_inv,
                            self.dof.free_vert_indices_gpu,
                            self.dof.vert_to_dof_offset_gpu,
                            r, z, abd_dofs],
                    device=self.device,
                )
        elif n_free > 0 and self._vert_diag_inv is not None:
            # Fallback: Jacobi if coloring not built
            abd_dofs = self.dof.n_abd_dofs
            wp.launch(
                _apply_vert_precond_kernel, dim=n_free,
                inputs=[r, z, self._vert_diag_inv, abd_dofs],
                device=self.device,
            )


# ─── Warp Kernels ───

@wp.kernel
def _gs_color_sweep_kernel(
    color_indices: wp.array(dtype=wp.int32),
    bsr_offsets: wp.array(dtype=wp.int32),
    bsr_columns: wp.array(dtype=wp.int32),
    bsr_values: wp.array(dtype=mat33d),
    vert_diag_inv: wp.array(dtype=mat33d),
    free_vert_indices: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    r: wp.array(dtype=wp.float64),
    z: wp.array(dtype=wp.float64),
    abd_dofs: wp.int32,
):
    """GS sweep for one color: z_v = D_inv * (r_v - Σ A_{v,j} * z_j)."""
    tid = wp.tid()
    fi = color_indices[tid]
    vi = free_vert_indices[fi]
    base = abd_dofs + fi * 3

    # Start with r_v
    rx = r[base]
    ry = r[base + 1]
    rz = r[base + 2]

    # Subtract off-diagonal: A_{v,j} * z_j for all j != v
    start = bsr_offsets[vi]
    end = bsr_offsets[vi + 1]
    for idx in range(start, end):
        col = bsr_columns[idx]
        if col == vi:
            continue
        dof_off = vert_to_dof[col]
        if dof_off < 0:
            continue
        M = bsr_values[idx]
        zx = z[dof_off]
        zy = z[dof_off + 1]
        zz = z[dof_off + 2]
        rx = rx - (M[0, 0] * zx + M[0, 1] * zy + M[0, 2] * zz)
        ry = ry - (M[1, 0] * zx + M[1, 1] * zy + M[1, 2] * zz)
        rz = rz - (M[2, 0] * zx + M[2, 1] * zy + M[2, 2] * zz)

    # Apply diagonal inverse
    D_inv = vert_diag_inv[fi]
    z[base] = D_inv[0, 0] * rx + D_inv[0, 1] * ry + D_inv[0, 2] * rz
    z[base + 1] = D_inv[1, 0] * rx + D_inv[1, 1] * ry + D_inv[1, 2] * rz
    z[base + 2] = D_inv[2, 0] * rx + D_inv[2, 1] * ry + D_inv[2, 2] * rz


@wp.kernel
def _extract_and_invert_bsr_diag_kernel(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat33d),
    diag_inv: wp.array(dtype=mat33d),
    free_vert_indices: wp.array(dtype=wp.int32),
):
    """Extract diagonal 3×3 blocks from full-vertex BSR for free verts and invert."""
    fi = wp.tid()
    row = free_vert_indices[fi]
    start = offsets[row]
    end = offsets[row + 1]
    found = int(0)
    for idx in range(start, end):
        if columns[idx] == row:
            M = values[idx]
            det = wp.determinant(M)
            if wp.abs(det) < wp.float64(1.0e-30):
                diag_inv[fi] = mat33d(
                    wp.float64(1.0), wp.float64(0.0), wp.float64(0.0),
                    wp.float64(0.0), wp.float64(1.0), wp.float64(0.0),
                    wp.float64(0.0), wp.float64(0.0), wp.float64(1.0),
                )
            else:
                diag_inv[fi] = wp.inverse(M)
            found = 1
    if found == 0:
        diag_inv[fi] = mat33d(
            wp.float64(1.0), wp.float64(0.0), wp.float64(0.0),
            wp.float64(0.0), wp.float64(1.0), wp.float64(0.0),
            wp.float64(0.0), wp.float64(0.0), wp.float64(1.0),
        )


@wp.kernel
def _extract_bsr_diag_add_friction_and_invert_kernel(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat33d),
    friction_diag_buf: wp.array(dtype=wp.float64),
    diag_inv: wp.array(dtype=mat33d),
    free_vert_indices: wp.array(dtype=wp.int32),
):
    """Extract BSR diagonal, add friction diagonal addon, then invert."""
    fi = wp.tid()
    row = free_vert_indices[fi]
    start = offsets[row]
    end = offsets[row + 1]

    # Start with friction diagonal addon
    M = mat33d()
    base = fi * 9
    for r in range(3):
        for c in range(3):
            M[r, c] = friction_diag_buf[base + r * 3 + c]

    # Add BSR diagonal
    for idx in range(start, end):
        if columns[idx] == row:
            B = values[idx]
            for r in range(3):
                for c in range(3):
                    M[r, c] = M[r, c] + B[r, c]

    # Invert
    det = wp.determinant(M)
    if wp.abs(det) < wp.float64(1.0e-30):
        diag_inv[fi] = mat33d(
            wp.float64(1.0), wp.float64(0.0), wp.float64(0.0),
            wp.float64(0.0), wp.float64(1.0), wp.float64(0.0),
            wp.float64(0.0), wp.float64(0.0), wp.float64(1.0),
        )
    else:
        diag_inv[fi] = wp.inverse(M)


@wp.kernel
def _extract_csr_diag_and_invert_kernel(
    csr_values: wp.array(dtype=mat12d),
    diag_idx: wp.array(dtype=wp.int32),
    abd_diag_inv: wp.array(dtype=mat12d),
):
    """Extract diagonal 12×12 block from block-CSR and invert via Gauss-Jordan."""
    fi = wp.tid()
    H = csr_values[diag_idx[fi]]

    # Gauss-Jordan elimination with partial pivoting
    A = mat12d()
    Inv = mat12d()
    for i in range(12):
        for j in range(12):
            A[i, j] = H[i, j]
            if i == j:
                Inv[i, j] = wp.float64(1.0)
            else:
                Inv[i, j] = wp.float64(0.0)

    for col in range(12):
        max_val = wp.abs(A[col, col])
        max_row = col
        for row in range(col + 1, 12):
            if wp.abs(A[row, col]) > max_val:
                max_val = wp.abs(A[row, col])
                max_row = row
        if max_row != col:
            for k in range(12):
                tmp_a = A[col, k]
                A[col, k] = A[max_row, k]
                A[max_row, k] = tmp_a
                tmp_i = Inv[col, k]
                Inv[col, k] = Inv[max_row, k]
                Inv[max_row, k] = tmp_i
        pivot = A[col, col]
        if wp.abs(pivot) < wp.float64(1.0e-30):
            for k in range(12):
                if k == col:
                    Inv[col, k] = wp.float64(1.0)
                else:
                    Inv[col, k] = wp.float64(0.0)
        else:
            inv_pivot = wp.float64(1.0) / pivot
            for k in range(12):
                A[col, k] = A[col, k] * inv_pivot
                Inv[col, k] = Inv[col, k] * inv_pivot
            for row in range(12):
                if row != col:
                    factor = A[row, col]
                    for k in range(12):
                        A[row, k] = A[row, k] - factor * A[col, k]
                        Inv[row, k] = Inv[row, k] - factor * Inv[col, k]

    abd_diag_inv[fi] = Inv


@wp.kernel
def _apply_abd_precond_kernel(
    r: wp.array(dtype=wp.float64),
    z: wp.array(dtype=wp.float64),
    abd_diag_inv: wp.array(dtype=mat12d),
):
    """z_abd[i] = H_diag_inv[i] * r_abd[i] for free bodies only."""
    fi = wp.tid()
    base = fi * 12
    H_inv = abd_diag_inv[fi]
    for row in range(12):
        val = wp.float64(0.0)
        for col in range(12):
            val = val + H_inv[row, col] * r[base + col]
        z[base + row] = val


@wp.kernel
def _apply_vert_precond_kernel(
    r: wp.array(dtype=wp.float64),
    z: wp.array(dtype=wp.float64),
    vert_diag_inv: wp.array(dtype=mat33d),
    abd_dofs: wp.int32,
):
    """z_vert[i] = D_inv[i] * r_vert[i]."""
    vi = wp.tid()
    base = abd_dofs + vi * 3
    D_inv = vert_diag_inv[vi]
    r0 = r[base]
    r1 = r[base + 1]
    r2 = r[base + 2]
    z[base] = D_inv[0, 0] * r0 + D_inv[0, 1] * r1 + D_inv[0, 2] * r2
    z[base + 1] = D_inv[1, 0] * r0 + D_inv[1, 1] * r1 + D_inv[1, 2] * r2
    z[base + 2] = D_inv[2, 0] * r0 + D_inv[2, 1] * r1 + D_inv[2, 2] * r2
