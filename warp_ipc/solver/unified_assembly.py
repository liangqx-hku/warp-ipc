"""
Assembly bridge: connects existing Hessian data to the unified operator.

Takes the same data the legacy solver paths produce and feeds it into
UnifiedOperator + UnifiedPreconditioner for the unified PCG solver.

Key optimizations:
- ABD-ABD assembled into block-CSR (diagonal + joint cross-body)
- Fixed ABD bodies excluded from DOFs
- Barrier/friction integrated into operator (no extra_matvec bridge)
"""

import numpy as np
import warp as wp
from ..core.types import vec3d, vec4i, mat33d

mat12d = wp.types.matrix(shape=(12, 12), dtype=wp.float64)
vec12d = wp.types.vector(length=12, dtype=wp.float64)


def assemble_unified_system(
    operator,
    precond,
    state,
    dof_layout,
    H_bsr,
    abd_combined_hessian=None,
    abd_cross_blocks=None,
    abd_barrier_pairs=None,
    abd_precond_inv=None,
    device="cuda:0",
):
    """Assemble the unified operator from legacy Hessian data.

    Args:
        operator: UnifiedOperator — target
        precond: UnifiedPreconditioner — target
        state: SimState
        dof_layout: UnifiedDofLayout
        H_bsr: BsrMatrix (3×3 blocks) — vert-vert Hessian
        abd_combined_hessian: wp.array(mat12d, n_bodies_total) — diagonal 12×12 blocks
        abd_cross_blocks: list of (body_a, body_b, H_12x12_numpy) — joint cross-body
            blocks. body_a, body_b are TOTAL body indices (will be remapped to free).
        abd_barrier_pairs: list of (free_body_i, free_body_j) — barrier contact pairs
            in free body index space. Added to CSR sparsity pattern.
        abd_precond_inv: wp.array(mat12d, n_free_bodies) — pre-inverted ABD precond blocks
        device: CUDA device string
    """
    n_free_bodies = dof_layout.n_abd_bodies
    n_free = dof_layout.n_free_verts

    # --- Begin assembly ---
    operator.begin_assembly()

    # --- Vert-Vert: directly use existing BSR ---
    if n_free > 0 and H_bsr is not None:
        operator.set_vert_vert_bsr(H_bsr)

    # --- ABD-ABD: block-CSR assembly ---
    if n_free_bodies > 0 and abd_combined_hessian is not None:
        body_to_free = dof_layout.body_to_free_idx

        # Remap cross-body pairs to free body indices
        free_cross_pairs = []
        cross_values_list = []
        if abd_cross_blocks:
            for (body_a, body_b, H_12x12) in abd_cross_blocks:
                fa = body_to_free[body_a]
                fb = body_to_free[body_b]
                if fa < 0 or fb < 0:
                    continue  # Skip if either body is fixed
                free_cross_pairs.append((int(fa), int(fb)))
                cross_values_list.append(H_12x12)

        # Combine joint + barrier pairs for CSR sparsity
        all_pairs = free_cross_pairs
        if abd_barrier_pairs:
            all_pairs = free_cross_pairs + abd_barrier_pairs

        # Rebuild CSR sparsity if needed (cached, no-op if same pairs)
        operator.set_abd_csr_sparsity(all_pairs)

        # Fill diagonal blocks via GPU kernel
        wp.launch(
            _gather_abd_diag_to_csr_kernel, dim=n_free_bodies,
            inputs=[abd_combined_hessian, operator._abd_csr_values,
                    operator._abd_csr_diag_idx,
                    dof_layout.free_body_indices_gpu],
            device=device,
        )

        # Fill cross-body blocks (small: typically 0-10 entries)
        if free_cross_pairs:
            # Find CSR value indices for each cross pair
            offsets_np = operator._abd_csr_offsets.numpy()
            columns_np = operator._abd_csr_columns.numpy()

            cross_csr_indices = []
            cross_csr_values = []
            for (fa, fb), H_val in zip(free_cross_pairs, cross_values_list):
                # Find (fa, fb) in CSR
                for idx in range(offsets_np[fa], offsets_np[fa + 1]):
                    if columns_np[idx] == fb:
                        cross_csr_indices.append(idx)
                        cross_csr_values.append(H_val)
                        break
                # Find (fb, fa) in CSR (symmetric)
                for idx in range(offsets_np[fb], offsets_np[fb + 1]):
                    if columns_np[idx] == fa:
                        cross_csr_indices.append(idx)
                        cross_csr_values.append(H_val.T)
                        break

            if cross_csr_indices:
                cross_idx_gpu = wp.array(
                    np.array(cross_csr_indices, dtype=np.int32),
                    dtype=wp.int32, device=device)
                cross_val_gpu = wp.array(
                    np.array(cross_csr_values, dtype=np.float64),
                    dtype=mat12d, device=device)
                wp.launch(
                    _add_cross_to_csr_kernel, dim=len(cross_csr_indices),
                    inputs=[operator._abd_csr_values, cross_idx_gpu, cross_val_gpu],
                    device=device,
                )

    # --- Build preconditioner ---
    # When abd_precond_inv is provided, use it directly (legacy path).
    # Otherwise, preconditioner is built AFTER CSR barrier redirect
    # by calling precond.build_from_operator(operator) in the caller.
    if abd_precond_inv is not None and n_free_bodies > 0:
        precond.set_abd_diag_inv(abd_precond_inv)
        if n_free > 0 and operator._vert_vert_bsr is not None:
            from .unified_precond import _extract_and_invert_bsr_diag_kernel
            bsr = operator._vert_vert_bsr
            wp.launch(
                _extract_and_invert_bsr_diag_kernel,
                dim=n_free,
                inputs=[bsr.offsets, bsr.columns, bsr.values,
                        precond._vert_diag_inv, dof_layout.free_vert_indices_gpu],
                device=device,
            )
            from .unified_precond import GaussSeidelPreconditioner
            if isinstance(precond, GaussSeidelPreconditioner):
                precond.build_coloring(bsr)
                precond._cached_bsr = bsr


def build_unified_rhs(
    dof_layout,
    neg_g_verts,
    abd_proxy_idx=None,
    device="cuda:0",
):
    """Build unified RHS vector from vertex-space neg-gradient."""
    n_free_bodies = dof_layout.n_abd_bodies
    n_free = dof_layout.n_free_verts
    n_total = dof_layout.n_total_dofs

    rhs = wp.zeros(n_total, dtype=wp.float64, device=device)

    if n_free_bodies > 0 and abd_proxy_idx is not None:
        wp.launch(
            _extract_free_abd_rhs_kernel, dim=n_free_bodies,
            inputs=[neg_g_verts, abd_proxy_idx, rhs,
                    dof_layout.free_body_indices_gpu],
            device=device,
        )

    if n_free > 0:
        wp.launch(
            _scatter_vert_gradient_kernel, dim=n_free,
            inputs=[neg_g_verts, rhs, dof_layout.free_vert_indices_gpu, dof_layout.n_abd_dofs],
            device=device,
        )

    return rhs


def scatter_unified_solution(
    dof_layout,
    x_unified,
    dx_verts,
    abd_proxy_idx=None,
    rest_pos=None,
    particle_affine=None,
    device="cuda:0",
):
    """Scatter unified solution back to vertex-space displacement.

    For ABD bodies, first writes proxy vertex dx, then computes mesh vertex dx
    via forward kinematics: dx_i = J_i * dq_proxy.
    """
    n_free_bodies = dof_layout.n_abd_bodies
    n_free = dof_layout.n_free_verts

    dx_verts.zero_()

    if n_free > 0:
        wp.launch(
            _gather_vert_solution_kernel, dim=n_free,
            inputs=[x_unified, dx_verts, dof_layout.free_vert_indices_gpu, dof_layout.n_abd_dofs],
            device=device,
        )

    if n_free_bodies > 0 and abd_proxy_idx is not None:
        wp.launch(
            _scatter_free_abd_solution_kernel, dim=n_free_bodies,
            inputs=[x_unified, dx_verts, abd_proxy_idx,
                    dof_layout.free_body_indices_gpu],
            device=device,
        )
        # Compute ABD mesh vertex displacements from proxy displacements
        if rest_pos is not None and particle_affine is not None:
            n_verts = len(dx_verts)
            wp.launch(
                _abd_mesh_dx_from_proxy_kernel, dim=n_verts,
                inputs=[dx_verts, rest_pos, particle_affine, abd_proxy_idx],
                device=device,
            )


# ─── Warp Kernels ───


@wp.kernel
def _gather_abd_diag_to_csr_kernel(
    src: wp.array(dtype=mat12d),
    csr_values: wp.array(dtype=mat12d),
    diag_idx: wp.array(dtype=wp.int32),
    free_body_indices: wp.array(dtype=wp.int32),
):
    """Gather free body diagonal blocks into CSR value array at diagonal positions."""
    fi = wp.tid()
    bi = free_body_indices[fi]
    csr_values[diag_idx[fi]] = src[bi]


@wp.kernel
def _add_cross_to_csr_kernel(
    csr_values: wp.array(dtype=mat12d),
    indices: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat12d),
):
    """Add cross-body blocks at specified CSR value positions."""
    tid = wp.tid()
    idx = indices[tid]
    csr_values[idx] = csr_values[idx] + values[tid]


@wp.kernel
def _extract_free_abd_rhs_kernel(
    neg_g_verts: wp.array(dtype=vec3d),
    abd_proxy_idx: wp.array(dtype=vec4i),
    rhs: wp.array(dtype=wp.float64),
    free_body_indices: wp.array(dtype=wp.int32),
):
    """Extract free ABD body neg-gradient from proxy vertex gradients."""
    fi = wp.tid()
    bi = free_body_indices[fi]
    proxies = abd_proxy_idx[bi]
    base = fi * 12
    for p in range(4):
        vi = proxies[p]
        g = neg_g_verts[vi]
        rhs[base + p * 3] = g[0]
        rhs[base + p * 3 + 1] = g[1]
        rhs[base + p * 3 + 2] = g[2]


@wp.kernel
def _scatter_vert_gradient_kernel(
    grad: wp.array(dtype=vec3d),
    rhs: wp.array(dtype=wp.float64),
    free_vert_indices: wp.array(dtype=wp.int32),
    abd_dofs: wp.int32,
):
    """Copy free vertex gradient to unified RHS."""
    fi = wp.tid()
    vi = free_vert_indices[fi]
    g = grad[vi]
    base = abd_dofs + fi * 3
    rhs[base] = g[0]
    rhs[base + 1] = g[1]
    rhs[base + 2] = g[2]


@wp.kernel
def _gather_vert_solution_kernel(
    x_unified: wp.array(dtype=wp.float64),
    dx_verts: wp.array(dtype=vec3d),
    free_vert_indices: wp.array(dtype=wp.int32),
    abd_dofs: wp.int32,
):
    """Scatter unified solution back to per-vertex displacement."""
    fi = wp.tid()
    vi = free_vert_indices[fi]
    base = abd_dofs + fi * 3
    dx_verts[vi] = vec3d(x_unified[base], x_unified[base + 1], x_unified[base + 2])


@wp.kernel
def _scatter_free_abd_solution_kernel(
    x_unified: wp.array(dtype=wp.float64),
    dx_verts: wp.array(dtype=vec3d),
    abd_proxy_idx: wp.array(dtype=vec4i),
    free_body_indices: wp.array(dtype=wp.int32),
):
    """Scatter free ABD body solution to proxy vertices."""
    fi = wp.tid()
    bi = free_body_indices[fi]
    proxies = abd_proxy_idx[bi]
    base = fi * 12
    for p in range(4):
        vi = proxies[p]
        dx_verts[vi] = vec3d(
            x_unified[base + p * 3],
            x_unified[base + p * 3 + 1],
            x_unified[base + p * 3 + 2],
        )


@wp.kernel
def _abd_mesh_dx_from_proxy_kernel(
    dx_verts: wp.array(dtype=vec3d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
):
    """Compute ABD mesh vertex displacements from proxy vertex displacements.

    For each ABD mesh vertex i with body = particle_affine[i]:
        dx_i = [dot(dp0, r_i), dot(dp1, r_i), dot(dp2, r_i)] + dp3
    where dp0..dp3 are the proxy vertex displacements already in dx_verts,
    and r_i is the rest position.

    Skips non-ABD vertices (particle_affine[i] < 0).
    """
    i = wp.tid()
    affine_id = particle_affine[i]
    if affine_id < 0:
        return

    proxies = abd_proxy_idx[affine_id]
    dp0 = dx_verts[proxies[0]]
    dp1 = dx_verts[proxies[1]]
    dp2 = dx_verts[proxies[2]]
    dp3 = dx_verts[proxies[3]]

    r = rest_pos[i]
    dx_verts[i] = vec3d(
        wp.dot(dp0, r),
        wp.dot(dp1, r),
        wp.dot(dp2, r),
    ) + dp3
