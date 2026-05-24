"""
Module-level warp kernels used across multiple engine sub-modules.

These are utility kernels for matrix operations, BSR assembly, preconditioners,
and unified PCG DOF-space conversions.
"""

import warp as wp
from ..core.types import vec3d, vec4i, mat33d, mat1212d


@wp.kernel
def _add_mat1212_kernel(
    a: wp.array(dtype=mat1212d),
    b: wp.array(dtype=mat1212d),
    n: int,
):
    """a[i] += b[i]."""
    i = wp.tid()
    if i >= n:
        return
    a[i] = a[i] + b[i]


@wp.kernel
def _sum_active_kernel(
    active: wp.array(dtype=wp.int32),
    count: wp.array(dtype=wp.int32),
):
    """Count active contacts (atomic add of 0/1 flags)."""
    tid = wp.tid()
    if active[tid] > 0:
        wp.atomic_add(count, 0, 1)


@wp.kernel
def _sum_to_accum_kernel(
    src: wp.array(dtype=wp.float64),
    accum: wp.array(dtype=wp.float64),
):
    """Atomically add src[tid] to accum[0]. Used for GPU-side energy reduction."""
    tid = wp.tid()
    wp.atomic_add(accum, 0, src[tid])


@wp.kernel
def _add_mat1212d_kernel(
    a: wp.array(dtype=mat1212d),
    b: wp.array(dtype=mat1212d),
    out: wp.array(dtype=mat1212d),
):
    """out = a + b (element-wise for mat1212d arrays)."""
    tid = wp.tid()
    A = a[tid]
    B = b[tid]
    C = mat1212d()
    for i in range(12):
        for j in range(12):
            C[i, j] = A[i, j] + B[i, j]
    out[tid] = C


@wp.kernel
def _add_to_bsr_diagonal_kernel(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat33d),
    contact_verts: wp.array(dtype=wp.int32),
    hp_hessians: wp.array(dtype=mat33d),
):
    """Add half-plane Hessian blocks to BSR diagonal entries."""
    tid = wp.tid()
    vi = contact_verts[tid]
    H_hp = hp_hessians[tid]

    # Find diagonal entry for vertex vi in BSR
    row_start = offsets[vi]
    row_end = offsets[vi + 1]
    for idx in range(row_start, row_end):
        if columns[idx] == vi:
            old_val = values[idx]
            new_val = mat33d()
            for i in range(3):
                for j in range(3):
                    new_val[i, j] = old_val[i, j] + H_hp[i, j]
            values[idx] = new_val
            return


@wp.kernel
def _add_to_bsr_diagonal_skip_abd_kernel(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat33d),
    contact_verts: wp.array(dtype=wp.int32),
    hp_hessians: wp.array(dtype=mat33d),
    particle_affine: wp.array(dtype=wp.int32),
):
    """Add half-plane Hessian blocks to BSR diagonal, skipping ABD mesh vertices.

    ABD mesh vertices (particle_affine >= 0) have their Hessian redirected
    to proxy DOFs via J^T * H * J instead.
    """
    tid = wp.tid()
    vi = contact_verts[tid]

    # Skip ABD mesh vertices — their Hessian goes to proxy via redirect kernel
    if particle_affine[vi] >= 0:
        return

    H_hp = hp_hessians[tid]
    row_start = offsets[vi]
    row_end = offsets[vi + 1]
    for idx in range(row_start, row_end):
        if columns[idx] == vi:
            old_val = values[idx]
            new_val = mat33d()
            for i in range(3):
                for j in range(3):
                    new_val[i, j] = old_val[i, j] + H_hp[i, j]
            values[idx] = new_val
            return


@wp.kernel
def _apply_block_jacobi_skip_abd_kernel(
    r: wp.array(dtype=vec3d),
    diag: wp.array(dtype=mat33d),
    particle_affine: wp.array(dtype=wp.int32),
    z: wp.array(dtype=vec3d),
):
    """Block-Jacobi preconditioner that SKIPS all ABD vertices (sets z=0).

    ABD proxy vertices (-2) are handled by the 12x12 preconditioner.
    ABD mesh vertices (>=0) have zero effective DOFs, so z=0.
    Only FEM/cloth vertices (-1) use 3x3 block-Jacobi.
    """
    vid = wp.tid()
    # particle_affine: -1=FEM/cloth, -2=proxy, >=0=ABD mesh
    if particle_affine[vid] != -1:
        z[vid] = vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        return
    D = diag[vid]
    rv = r[vid]
    det = wp.determinant(D)
    if wp.abs(det) < wp.float64(1.0e-30):
        z[vid] = vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        return
    D_inv = wp.inverse(D)
    z[vid] = D_inv * rv


@wp.kernel
def _apply_abd_12x12_precond_kernel(
    r: wp.array(dtype=vec3d),
    abd_precond_inv: wp.array(dtype=mat1212d),
    abd_proxy_idx: wp.array(dtype=vec4i),
    n_bodies: wp.int32,
    z: wp.array(dtype=vec3d),
):
    """Apply 12x12 inverse preconditioner for ABD proxy vertices.

    For each body, reads residual from 4 proxy verts, multiplies by
    the 12x12 inverse of the combined Hessian, writes to z.
    """
    bid = wp.tid()
    if bid >= n_bodies:
        return
    pidx = abd_proxy_idx[bid]
    P_inv = abd_precond_inv[bid]

    # Gather 12-vector residual from 4 proxy vertices
    r0 = r[pidx[0]]
    r1 = r[pidx[1]]
    r2 = r[pidx[2]]
    r3 = r[pidx[3]]

    # Multiply by 12x12 inverse: z_12 = P_inv * r_12
    for i in range(3):
        val0 = wp.float64(0.0)
        val1 = wp.float64(0.0)
        val2 = wp.float64(0.0)
        val3 = wp.float64(0.0)
        for j in range(3):
            val0 = val0 + P_inv[i, j] * r0[j]
            val0 = val0 + P_inv[i, 3 + j] * r1[j]
            val0 = val0 + P_inv[i, 6 + j] * r2[j]
            val0 = val0 + P_inv[i, 9 + j] * r3[j]

            val1 = val1 + P_inv[3 + i, j] * r0[j]
            val1 = val1 + P_inv[3 + i, 3 + j] * r1[j]
            val1 = val1 + P_inv[3 + i, 6 + j] * r2[j]
            val1 = val1 + P_inv[3 + i, 9 + j] * r3[j]

            val2 = val2 + P_inv[6 + i, j] * r0[j]
            val2 = val2 + P_inv[6 + i, 3 + j] * r1[j]
            val2 = val2 + P_inv[6 + i, 6 + j] * r2[j]
            val2 = val2 + P_inv[6 + i, 9 + j] * r3[j]

            val3 = val3 + P_inv[9 + i, j] * r0[j]
            val3 = val3 + P_inv[9 + i, 3 + j] * r1[j]
            val3 = val3 + P_inv[9 + i, 6 + j] * r2[j]
            val3 = val3 + P_inv[9 + i, 9 + j] * r3[j]

        z[pidx[0]][i] = val0
        z[pidx[1]][i] = val1
        z[pidx[2]][i] = val2
        z[pidx[3]][i] = val3


@wp.kernel
def _scale_array_f64_kernel(
    src: wp.array(dtype=wp.float64),
    scale: wp.float64,
    dst: wp.array(dtype=wp.float64),
):
    """dst[i] = src[i] * scale."""
    tid = wp.tid()
    dst[tid] = src[tid] * scale


@wp.kernel
def _init_scalar_kernel(
    buf: wp.array(dtype=wp.float64),
    val: wp.float64,
):
    """Initialize scalar buffer to a value."""
    buf[0] = val


@wp.kernel
def _atomic_min_kernel(
    src: wp.array(dtype=wp.float64),
    result: wp.array(dtype=wp.float64),
):
    """Compute min of src array using atomic_min."""
    tid = wp.tid()
    wp.atomic_min(result, 0, src[tid])


# ─────────────────────────────────────────────────────────────
# Unified PCG: DOF-space ↔ vertex-space conversion kernels
# ─────────────────────────────────────────────────────────────

@wp.kernel
def _gather_abd_precond_kernel(
    src: wp.array(dtype=mat1212d),
    dst: wp.array(dtype=mat1212d),
    free_body_indices: wp.array(dtype=wp.int32),
):
    """Gather free-body preconditioner blocks: dst[fi] = src[free_body_indices[fi]]."""
    fi = wp.tid()
    bi = free_body_indices[fi]
    dst[fi] = src[bi]


@wp.kernel
def _unified_scatter_to_verts_kernel(
    x_dof: wp.array(dtype=wp.float64),
    p_verts: wp.array(dtype=vec3d),
    free_vert_indices: wp.array(dtype=wp.int32),
    abd_dofs: wp.int32,
):
    """Scatter free-vert DOFs from unified vector to vertex-space array."""
    fi = wp.tid()
    vi = free_vert_indices[fi]
    base = abd_dofs + fi * 3
    p_verts[vi] = vec3d(x_dof[base], x_dof[base + 1], x_dof[base + 2])


@wp.kernel
def _unified_scatter_abd_to_proxy_kernel(
    x_dof: wp.array(dtype=wp.float64),
    p_verts: wp.array(dtype=vec3d),
    abd_proxy_idx: wp.array(dtype=vec4i),
):
    """Scatter ABD body DOFs to proxy vertices (legacy: all bodies indexed by bi)."""
    bi = wp.tid()
    proxies = abd_proxy_idx[bi]
    base = bi * 12
    for p in range(4):
        vi = proxies[p]
        p_verts[vi] = vec3d(x_dof[base + p * 3], x_dof[base + p * 3 + 1], x_dof[base + p * 3 + 2])


@wp.kernel
def _unified_scatter_free_abd_to_proxy_kernel(
    x_dof: wp.array(dtype=wp.float64),
    p_verts: wp.array(dtype=vec3d),
    abd_proxy_idx: wp.array(dtype=vec4i),
    free_body_indices: wp.array(dtype=wp.int32),
):
    """Scatter free ABD body DOFs to proxy vertices in vertex-space array."""
    fi = wp.tid()
    bi = free_body_indices[fi]
    proxies = abd_proxy_idx[bi]
    base = fi * 12
    for p in range(4):
        vi = proxies[p]
        p_verts[vi] = vec3d(x_dof[base + p * 3], x_dof[base + p * 3 + 1], x_dof[base + p * 3 + 2])


@wp.kernel
def _unified_gather_from_verts_kernel(
    Ap_verts: wp.array(dtype=vec3d),
    y_dof: wp.array(dtype=wp.float64),
    free_vert_indices: wp.array(dtype=wp.int32),
    abd_dofs: wp.int32,
):
    """Gather free-vert results from vertex-space to unified DOF (accumulate)."""
    fi = wp.tid()
    vi = free_vert_indices[fi]
    base = abd_dofs + fi * 3
    v = Ap_verts[vi]
    wp.atomic_add(y_dof, base, v[0])
    wp.atomic_add(y_dof, base + 1, v[1])
    wp.atomic_add(y_dof, base + 2, v[2])


@wp.kernel
def _unified_gather_abd_from_proxy_kernel(
    Ap_verts: wp.array(dtype=vec3d),
    y_dof: wp.array(dtype=wp.float64),
    abd_proxy_idx: wp.array(dtype=vec4i),
):
    """Gather ABD body results from proxy vertices (legacy: all bodies)."""
    bi = wp.tid()
    proxies = abd_proxy_idx[bi]
    base = bi * 12
    for p in range(4):
        vi = proxies[p]
        v = Ap_verts[vi]
        wp.atomic_add(y_dof, base + p * 3, v[0])
        wp.atomic_add(y_dof, base + p * 3 + 1, v[1])
        wp.atomic_add(y_dof, base + p * 3 + 2, v[2])


@wp.kernel
def _unified_gather_free_abd_from_proxy_kernel(
    Ap_verts: wp.array(dtype=vec3d),
    y_dof: wp.array(dtype=wp.float64),
    abd_proxy_idx: wp.array(dtype=vec4i),
    free_body_indices: wp.array(dtype=wp.int32),
):
    """Gather free ABD body results from proxy vertices to unified DOF (accumulate)."""
    fi = wp.tid()
    bi = free_body_indices[fi]
    proxies = abd_proxy_idx[bi]
    base = fi * 12
    for p in range(4):
        vi = proxies[p]
        v = Ap_verts[vi]
        wp.atomic_add(y_dof, base + p * 3, v[0])
        wp.atomic_add(y_dof, base + p * 3 + 1, v[1])
        wp.atomic_add(y_dof, base + p * 3 + 2, v[2])
