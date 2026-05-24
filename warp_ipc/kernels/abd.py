"""
Affine Body Dynamics (ABD) kernels.

Each ABD body has 4 proxy DOFs [a1, a2, a3, p] stored as regular vertices.
Mesh vertex position: x_i = [dot(a1, r_i), dot(a2, r_i), dot(a3, r_i)] + p
where r_i is the rest position in the body's local frame.

Reference: SAPIENIPC abd_utils_kernels.py, affine_kernels.py
"""

import warp as wp
from ..core.types import vec3d, vec3i, vec4i, mat33d, mat66d, mat99d, mat1212d, vec2i

_ZERO = wp.constant(wp.float64(0.0))
_ONE = wp.constant(wp.float64(1.0))
_TWO = wp.constant(wp.float64(2.0))
_FOUR = wp.constant(wp.float64(4.0))


# ─────────────────────────────────────────────────────────────────
# ABD mapping functions
# ─────────────────────────────────────────────────────────────────

@wp.func
def abd_apply_func(
    x: wp.array(dtype=vec3d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
    i: int,
) -> vec3d:
    """Compute world position of vertex i from proxy DOFs.

    For FEM/kinematic (affine_id < 0): returns x[i] directly.
    For ABD mesh vertex: x_i = [dot(a1, r_i), dot(a2, r_i), dot(a3, r_i)] + p
    """
    affine_id = particle_affine[i]
    if affine_id < 0:
        return x[i]

    proxies = abd_proxy_idx[affine_id]
    a1_id = proxies[0]
    a2_id = proxies[1]
    a3_id = proxies[2]
    p_id = proxies[3]

    r = rest_pos[i]
    return vec3d(
        wp.dot(x[a1_id], r),
        wp.dot(x[a2_id], r),
        wp.dot(x[a3_id], r),
    ) + x[p_id]


@wp.func
def abd_accum_func(
    grad: wp.array(dtype=vec3d),
    update: vec3d,
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
    i: int,
):
    """Accumulate J^T * update on proxy DOFs.

    For FEM/kinematic: atomic_add on vertex i directly.
    For ABD mesh vertex: distribute to 4 proxies via chain rule.
    """
    affine_id = particle_affine[i]
    if affine_id < 0:
        wp.atomic_add(grad, i, update)
        return

    proxies = abd_proxy_idx[affine_id]
    a1_id = proxies[0]
    a2_id = proxies[1]
    a3_id = proxies[2]
    p_id = proxies[3]

    r = rest_pos[i]
    wp.atomic_add(grad, p_id, update)
    wp.atomic_add(grad, a1_id, r * update[0])
    wp.atomic_add(grad, a2_id, r * update[1])
    wp.atomic_add(grad, a3_id, r * update[2])


# ─────────────────────────────────────────────────────────────────
# Mesh position update kernel
# ─────────────────────────────────────────────────────────────────

@wp.kernel
def abd_update_mesh_positions_kernel(
    x: wp.array(dtype=vec3d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
    mesh_start: int,
    mesh_end: int,
):
    """Update ABD mesh vertex positions from proxy DOFs (single body)."""
    tid = wp.tid()
    i = mesh_start + tid
    if i >= mesh_end:
        return
    x[i] = abd_apply_func(x, rest_pos, particle_affine, abd_proxy_idx, i)


@wp.kernel
def abd_update_all_mesh_positions_kernel(
    x: wp.array(dtype=vec3d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
):
    """Update ALL ABD mesh vertex positions in one kernel launch.

    Skips non-ABD vertices (particle_affine[i] < 0).
    """
    i = wp.tid()
    if particle_affine[i] < 0:
        return
    x[i] = abd_apply_func(x, rest_pos, particle_affine, abd_proxy_idx, i)


# ─────────────────────────────────────────────────────────────────
# ABD gradient redirect kernel
# ─────────────────────────────────────────────────────────────────

@wp.kernel
def abd_redirect_gradient_kernel(
    grad: wp.array(dtype=vec3d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
    mesh_start: int,
    mesh_end: int,
):
    """Redirect gradient from ABD mesh vertices to proxy DOFs (single body)."""
    tid = wp.tid()
    i = mesh_start + tid
    if i >= mesh_end:
        return

    g_i = grad[i]
    grad[i] = vec3d(_ZERO, _ZERO, _ZERO)
    abd_accum_func(grad, g_i, rest_pos, particle_affine, abd_proxy_idx, i)


@wp.kernel
def abd_redirect_all_gradient_kernel(
    grad: wp.array(dtype=vec3d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
):
    """Redirect gradient for ALL ABD mesh vertices in one kernel launch.

    Skips non-ABD vertices (particle_affine[i] < 0).
    """
    i = wp.tid()
    if particle_affine[i] < 0:
        return

    g_i = grad[i]
    grad[i] = vec3d(_ZERO, _ZERO, _ZERO)
    abd_accum_func(grad, g_i, rest_pos, particle_affine, abd_proxy_idx, i)


@wp.kernel
def abd_zero_non_abd_kernel(
    vec: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
):
    """Zero entries for non-ABD vertices (cloth DOFs).

    Used to prevent double-counting when barrier is in both BSR and extra_matvec.
    After ABD redirect, cloth entries in temp buffer are zeroed so only
    ABD proxy contributions survive for addition to Ap_vec.
    """
    i = wp.tid()
    if particle_affine[i] < 0:
        vec[i] = vec3d(_ZERO, _ZERO, _ZERO)


@wp.kernel
def zero_masked_cached_H_12x12(
    cached_H: wp.array(dtype=mat1212d),
    cloth_only_mask: wp.array(dtype=wp.int32),
):
    """Zero cached Hessian for cloth-only contact candidates.

    When barrier is in BSR for cloth-cloth pairs, the cached matvec
    should skip those pairs to avoid double-counting. Zeroing cached_H
    makes the matvec produce zero output for those candidates.
    """
    cid = wp.tid()
    if cloth_only_mask[cid] == 1:
        cached_H[cid] = mat1212d()


@wp.kernel
def zero_masked_cached_H_9x9(
    cached_H: wp.array(dtype=mat99d),
    cloth_only_mask: wp.array(dtype=wp.int32),
):
    cid = wp.tid()
    if cloth_only_mask[cid] == 1:
        cached_H[cid] = mat99d()


@wp.kernel
def zero_masked_cached_H_6x6(
    cached_H: wp.array(dtype=mat66d),
    cloth_only_mask: wp.array(dtype=wp.int32),
):
    cid = wp.tid()
    if cloth_only_mask[cid] == 1:
        cached_H[cid] = mat66d()


@wp.kernel
def zero_non_cloth_triplets_16(
    cloth_only_mask: wp.array(dtype=wp.int32),
    triplet_offset: wp.int32,
    triplet_values: wp.array(dtype=mat33d),
):
    """Zero BSR triplet blocks for non-cloth-only candidates (16 blocks per PT/EE pair)."""
    cid = wp.tid()
    if cloth_only_mask[cid] == 0:
        base = triplet_offset + cid * 16
        zero = mat33d()
        for k in range(16):
            triplet_values[base + k] = zero


@wp.kernel
def zero_non_cloth_triplets_9(
    cloth_only_mask: wp.array(dtype=wp.int32),
    triplet_offset: wp.int32,
    triplet_values: wp.array(dtype=mat33d),
):
    """Zero BSR triplet blocks for non-cloth-only candidates (9 blocks per PE pair)."""
    cid = wp.tid()
    if cloth_only_mask[cid] == 0:
        base = triplet_offset + cid * 9
        zero = mat33d()
        for k in range(9):
            triplet_values[base + k] = zero


@wp.kernel
def zero_non_cloth_triplets_4(
    cloth_only_mask: wp.array(dtype=wp.int32),
    triplet_offset: wp.int32,
    triplet_values: wp.array(dtype=mat33d),
):
    """Zero BSR triplet blocks for non-cloth-only candidates (4 blocks per PP pair)."""
    cid = wp.tid()
    if cloth_only_mask[cid] == 0:
        base = triplet_offset + cid * 4
        zero = mat33d()
        for k in range(4):
            triplet_values[base + k] = zero


# ─────────────────────────────────────────────────────────────────
# ABD DBC: zero gradient / Ap at fixed body proxy DOFs
# ─────────────────────────────────────────────────────────────────

@wp.kernel
def abd_zero_fixed_gradient_kernel(
    grad: wp.array(dtype=vec3d),
    abd_proxy_idx: wp.array(dtype=vec4i),
    abd_is_fixed: wp.array(dtype=wp.int32),
    n_bodies: int,
):
    """Zero gradient at proxy DOFs of fixed ABD bodies (true DBC).

    Matching libuipc: fixed bodies have gradient = 0, Hessian = I,
    so their search direction dx = 0 (body doesn't move).
    """
    bid = wp.tid()
    if bid >= n_bodies:
        return
    if abd_is_fixed[bid] == 0:
        return
    proxies = abd_proxy_idx[bid]
    z = vec3d(_ZERO, _ZERO, _ZERO)
    grad[proxies[0]] = z
    grad[proxies[1]] = z
    grad[proxies[2]] = z
    grad[proxies[3]] = z


# ─────────────────────────────────────────────────────────────────
# ABD proxy kinetic energy & gradient
# ─────────────────────────────────────────────────────────────────
# ABD prediction fix: gravity should only apply to the translation
# proxy DOF (p), not to rotation DOFs (a1, a2, a3).
# Reference: libuipc abd_bdf1_time_integrator.cu uses M^{-1}*F_gravity
# which only affects translation; SAPIEN IPC only applies gravity to
# proxy index 3 (translation).

@wp.kernel
def abd_fix_proxy_x_tilde_kernel(
    x_tilde: wp.array(dtype=vec3d),
    positions: wp.array(dtype=vec3d),
    velocities: wp.array(dtype=vec3d),
    proxy_indices: wp.array(dtype=vec4i),
    dt: wp.float64,
    n_bodies: int,
):
    """Remove gravity from rotation proxy x_tilde (a1, a2, a3).

    After predict_positions_kernel, rotation proxy x_tilde wrongly includes
    gravity. Fix: x_tilde[a_i] = pos[a_i] + dt * vel[a_i] (no gravity).
    Translation proxy (p) keeps gravity.
    """
    bid = wp.tid()
    if bid >= n_bodies:
        return
    proxies = proxy_indices[bid]
    # Only fix rotation proxies (indices 0, 1, 2 = a1, a2, a3)
    for i in range(3):
        vi = proxies[i]
        x_tilde[vi] = positions[vi] + dt * velocities[vi]


# ─────────────────────────────────────────────────────────────────
# ABD proxy vertices have mass=0 in the per-vertex mass array,
# so the standard kinetic kernels (0.5*m*||x-x_tilde||^2) produce
# zero for proxies. Instead, ABD kinetic uses the precomputed
# proxy mass matrix: E = 0.5*(q-q_tilde)^T * M_proxy * (q-q_tilde)
# where q is the 12-vector of proxy DOFs.

@wp.kernel
def abd_proxy_kinetic_energy_kernel(
    x: wp.array(dtype=vec3d),
    x_tilde: wp.array(dtype=vec3d),
    proxy_indices: wp.array(dtype=vec4i),
    proxy_mass: wp.array(dtype=mat1212d),
    n_bodies: int,
    energy: wp.array(dtype=wp.float64),
):
    """ABD proxy kinetic energy: E = 0.5 * dq^T * M * dq per body."""
    bid = wp.tid()
    if bid >= n_bodies:
        return

    proxies = proxy_indices[bid]
    M = proxy_mass[bid]

    # Build dq = q - q_tilde (12-vector: [a1_diff, a2_diff, a3_diff, p_diff])
    # and compute 0.5 * dq^T * M * dq
    E = _ZERO
    for i in range(4):
        vi = proxies[i]
        di = x[vi] - x_tilde[vi]
        for j in range(4):
            vj = proxies[j]
            dj = x[vj] - x_tilde[vj]
            # Sum M[3*i+r, 3*j+s] * di[r] * dj[s]
            for r in range(3):
                for s in range(3):
                    E = E + M[i * 3 + r, j * 3 + s] * di[r] * dj[s]

    energy[bid] = wp.float64(0.5) * E


@wp.kernel
def abd_proxy_kinetic_gradient_kernel(
    x: wp.array(dtype=vec3d),
    x_tilde: wp.array(dtype=vec3d),
    proxy_indices: wp.array(dtype=vec4i),
    proxy_mass: wp.array(dtype=mat1212d),
    n_bodies: int,
    gradient: wp.array(dtype=vec3d),
):
    """ABD proxy kinetic gradient: g = M * (q - q_tilde), accumulated on proxy DOFs."""
    bid = wp.tid()
    if bid >= n_bodies:
        return

    proxies = proxy_indices[bid]
    M = proxy_mass[bid]

    # Build dq = q - q_tilde
    # For each proxy i, g_i = sum_j M[3*i:3*i+3, 3*j:3*j+3] * dq_j
    for i in range(4):
        vi = proxies[i]
        gx = _ZERO
        gy = _ZERO
        gz = _ZERO
        for j in range(4):
            vj = proxies[j]
            dj = x[vj] - x_tilde[vj]
            # Row r=0
            gx = gx + M[i*3+0, j*3+0]*dj[0] + M[i*3+0, j*3+1]*dj[1] + M[i*3+0, j*3+2]*dj[2]
            # Row r=1
            gy = gy + M[i*3+1, j*3+0]*dj[0] + M[i*3+1, j*3+1]*dj[1] + M[i*3+1, j*3+2]*dj[2]
            # Row r=2
            gz = gz + M[i*3+2, j*3+0]*dj[0] + M[i*3+2, j*3+1]*dj[1] + M[i*3+2, j*3+2]*dj[2]
        wp.atomic_add(gradient, vi, vec3d(gx, gy, gz))


# ─────────────────────────────────────────────────────────────────
# ABD orthogonality energy
# ─────────────────────────────────────────────────────────────────

@wp.kernel
def abd_orthogonality_energy_kernel(
    x: wp.array(dtype=vec3d),
    proxy_indices: wp.array(dtype=vec4i),
    abd_volumes: wp.array(dtype=wp.float64),
    kappa_affine: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    n_bodies: int,
    energy: wp.array(dtype=wp.float64),
):
    """ABD orthogonality energy: keeps proxy vectors orthonormal.

    E = kappa * V * dt^2 * (sum_i (||a_i||^2 - 1)^2 + 2 * sum_{i<j} dot(a_i, a_j)^2)

    Matches libuipc: E_ortho = kappa * ||A^T A - I||_F^2, scaled by V * dt^2.
    """
    bid = wp.tid()
    if bid >= n_bodies:
        return

    proxies = proxy_indices[bid]
    a1 = x[proxies[0]]
    a2 = x[proxies[1]]
    a3 = x[proxies[2]]

    V = abd_volumes[bid]
    kappa = kappa_affine[bid]

    # Diagonal terms: (||a_i||^2 - 1)^2
    E = _ZERO
    d1 = wp.dot(a1, a1) - _ONE
    d2 = wp.dot(a2, a2) - _ONE
    d3 = wp.dot(a3, a3) - _ONE
    E = E + d1 * d1
    E = E + d2 * d2
    E = E + d3 * d3

    # Off-diagonal terms: 2 * dot(a_i, a_j)^2  (Frobenius norm includes both triangles)
    c12 = wp.dot(a1, a2)
    c13 = wp.dot(a1, a3)
    c23 = wp.dot(a2, a3)
    E = E + _TWO * c12 * c12
    E = E + _TWO * c13 * c13
    E = E + _TWO * c23 * c23

    energy[bid] = kappa * V * dt_sq * E


@wp.kernel
def abd_orthogonality_gradient_kernel(
    x: wp.array(dtype=vec3d),
    proxy_indices: wp.array(dtype=vec4i),
    abd_volumes: wp.array(dtype=wp.float64),
    kappa_affine: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    n_bodies: int,
    gradient: wp.array(dtype=vec3d),
):
    """ABD orthogonality gradient w.r.t. proxy DOFs, scaled by V * dt^2."""
    bid = wp.tid()
    if bid >= n_bodies:
        return

    proxies = proxy_indices[bid]
    a1_id = proxies[0]
    a2_id = proxies[1]
    a3_id = proxies[2]

    a1 = x[a1_id]
    a2 = x[a2_id]
    a3 = x[a3_id]

    V = abd_volumes[bid]
    scale = _FOUR * kappa_affine[bid] * V * dt_sq

    # dE/da1 = 4*kappa*V * [ (||a1||^2 - 1)*a1 + dot(a1,a2)*a2 + dot(a1,a3)*a3 ]
    g1 = (wp.dot(a1, a1) - _ONE) * a1 + wp.dot(a1, a2) * a2 + wp.dot(a1, a3) * a3
    g2 = (wp.dot(a2, a2) - _ONE) * a2 + wp.dot(a1, a2) * a1 + wp.dot(a2, a3) * a3
    g3 = (wp.dot(a3, a3) - _ONE) * a3 + wp.dot(a1, a3) * a1 + wp.dot(a2, a3) * a2

    wp.atomic_add(gradient, a1_id, scale * g1)
    wp.atomic_add(gradient, a2_id, scale * g2)
    wp.atomic_add(gradient, a3_id, scale * g3)


@wp.kernel
def abd_orthogonality_hessian_kernel(
    x: wp.array(dtype=vec3d),
    proxy_indices: wp.array(dtype=vec4i),
    abd_volumes: wp.array(dtype=wp.float64),
    kappa_affine: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    n_bodies: int,
    element_hessians: wp.array(dtype=mat1212d),
):
    """ABD orthogonality Hessian as 12x12 element matrix (4 proxies), scaled by V * dt^2."""
    bid = wp.tid()
    if bid >= n_bodies:
        return

    proxies = proxy_indices[bid]
    a1 = x[proxies[0]]
    a2 = x[proxies[1]]
    a3 = x[proxies[2]]

    V = abd_volumes[bid]
    scale = _FOUR * kappa_affine[bid] * V * dt_sq

    eye3 = wp.identity(n=3, dtype=wp.float64)

    H = mat1212d()

    # d^2E/da_i da_j blocks (3x3 each)
    # Following SAPIENIPC's affine_diff_kernel pattern
    for a in range(3):
        for b in range(3):
            x_a = x[proxies[a]]
            x_b = x[proxies[b]]

            block = mat33d()
            if a == b:
                # d^2[(||a||^2-1)^2]/da^2 = 4*(||a||^2-1)*I + 8*outer(a,a)
                # Plus cross-terms from dot(a,other)^2: 4*outer(other,other)
                block = (eye3 * (wp.dot(x_a, x_a) - _ONE) + wp.outer(x_a, x_a) * _TWO) * scale
                # Add contributions from off-diagonal terms
                for c in range(3):
                    if c != a:
                        x_c = x[proxies[c]]
                        block = block + wp.outer(x_c, x_c) * scale
            else:
                # d^2[dot(a_i,a_j)^2]/da_i da_j = 4*(dot(a_i,a_j)*I + outer(a_j,a_i))
                block = (eye3 * wp.dot(x_a, x_b) + wp.outer(x_b, x_a)) * scale

            for r in range(3):
                for s in range(3):
                    H[a * 3 + r, b * 3 + s] = block[r, s]

    # Proxy 3 (p) has no orthogonality contribution — rows/cols 9..11 stay zero
    element_hessians[bid] = H


# ─────────────────────────────────────────────────────────────────
# Combined: orth Hessian + SPD projection + mass/DBC/STC combine (all GPU)
# ─────────────────────────────────────────────────────────────────

@wp.func
def _spd_project_9x9(H: mat1212d) -> mat1212d:
    """SPD-project the upper-left 9×9 block of a 12×12 matrix in-place.

    Uses cyclic Jacobi eigendecomposition: 5 sweeps of 36 rotations each.
    Clamps negative eigenvalues to zero. Leaves rows/cols 9-11 unchanged.
    """
    # Copy 9×9 into local vars for eigendecomposition
    # A = V * D * V^T, we want V * max(D, 0) * V^T
    # Jacobi: apply sequence of Givens rotations to diagonalize

    # Work on the 9×9 block
    # V starts as identity
    V = mat1212d()
    for i in range(12):
        for j in range(12):
            if i == j:
                V[i, j] = _ONE
            else:
                V[i, j] = _ZERO

    A = mat1212d()
    for i in range(12):
        for j in range(12):
            A[i, j] = H[i, j]

    # 5 sweeps of cyclic Jacobi on the 9×9 block
    for _sweep in range(5):
        for p in range(9):
            for q in range(p + 1, 9):
                apq = A[p, q]
                if wp.abs(apq) < wp.float64(1.0e-15):
                    continue
                app = A[p, p]
                aqq = A[q, q]
                tau = (aqq - app) / (apq * _TWO)
                disc_sq = _ONE + tau * tau
                disc = wp.sqrt(disc_sq)
                if tau >= _ZERO:
                    t = _ONE / (tau + disc)
                else:
                    neg_tau = _ZERO - tau
                    t = _ZERO - _ONE / (neg_tau + disc)
                c_sq = _ONE + t * t
                c = _ONE / wp.sqrt(c_sq)
                s = t * c

                # Apply rotation to A: rows/cols p, q
                for i in range(9):
                    if i != p and i != q:
                        aip = A[i, p]
                        aiq = A[i, q]
                        A[i, p] = c * aip - s * aiq
                        A[p, i] = A[i, p]
                        A[i, q] = s * aip + c * aiq
                        A[q, i] = A[i, q]
                A[p, p] = c * c * app - _TWO * c * s * apq + s * s * aqq
                A[q, q] = s * s * app + _TWO * c * s * apq + c * c * aqq
                A[p, q] = _ZERO
                A[q, p] = _ZERO

                # Update V
                for i in range(9):
                    vip = V[i, p]
                    viq = V[i, q]
                    V[i, p] = c * vip - s * viq
                    V[i, q] = s * vip + c * viq

    # Reconstruct: H_9x9 = V * max(D, 0) * V^T
    result = mat1212d()
    for i in range(12):
        for j in range(12):
            result[i, j] = H[i, j]

    # Overwrite 9×9 block with SPD-projected version
    for i in range(9):
        for j in range(9):
            val = _ZERO
            for k in range(9):
                dk = A[k, k]
                if dk < _ZERO:
                    dk = _ZERO
                val = val + V[i, k] * dk * V[j, k]
            result[i, j] = val

    return result


@wp.kernel
def abd_build_combined_hessian_kernel(
    x: wp.array(dtype=vec3d),
    proxy_indices: wp.array(dtype=vec4i),
    abd_volumes: wp.array(dtype=wp.float64),
    kappa_affine: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    abd_proxy_mass: wp.array(dtype=mat1212d),
    abd_stc_mass: wp.array(dtype=mat1212d),
    has_stc: int,
    n_bodies: int,
    combined_hessian: wp.array(dtype=mat1212d),
):
    """Compute combined ABD Hessian: SPD(orth) + mass + STC, all on GPU.

    Replaces the CPU-side SPD projection + numpy combine loop.
    """
    bid = wp.tid()
    if bid >= n_bodies:
        return

    proxies = proxy_indices[bid]
    a1 = x[proxies[0]]
    a2 = x[proxies[1]]
    a3 = x[proxies[2]]

    V = abd_volumes[bid]
    scale = _FOUR * kappa_affine[bid] * V * dt_sq
    eye3 = wp.identity(n=3, dtype=wp.float64)

    H = mat1212d()

    # Compute orth Hessian (same as abd_orthogonality_hessian_kernel)
    for a in range(3):
        for b in range(3):
            x_a = x[proxies[a]]
            x_b = x[proxies[b]]
            block = mat33d()
            if a == b:
                block = (eye3 * (wp.dot(x_a, x_a) - _ONE) + wp.outer(x_a, x_a) * _TWO) * scale
                for c in range(3):
                    if c != a:
                        x_c = x[proxies[c]]
                        block = block + wp.outer(x_c, x_c) * scale
            else:
                block = (eye3 * wp.dot(x_a, x_b) + wp.outer(x_b, x_a)) * scale
            for r in range(3):
                for s in range(3):
                    H[a * 3 + r, b * 3 + s] = block[r, s]

    # SPD-project the 9×9 block
    H = _spd_project_9x9(H)

    # Add mass
    mass = abd_proxy_mass[bid]
    for i in range(12):
        for j in range(12):
            H[i, j] = H[i, j] + mass[i, j]

    # Add STC
    if has_stc != 0:
        stc = abd_stc_mass[bid]
        for i in range(12):
            for j in range(12):
                H[i, j] = H[i, j] + stc[i, j]

    combined_hessian[bid] = H


# ─────────────────────────────────────────────────────────────────
# ABD DBC override: set combined Hessian to identity for fixed bodies
# ─────────────────────────────────────────────────────────────────

@wp.kernel
def abd_dbc_override_kernel(
    combined_hessian: wp.array(dtype=mat1212d),
    is_fixed: wp.array(dtype=wp.int32),
    n_bodies: int,
):
    """Override combined_hessian[bid] = I for fixed bodies (GPU, no CPU roundtrip)."""
    bid = wp.tid()
    if bid >= n_bodies:
        return
    if is_fixed[bid] == 0:
        return
    H = mat1212d()
    for i in range(12):
        for j in range(12):
            if i == j:
                H[i, j] = _ONE
            else:
                H[i, j] = _ZERO
    combined_hessian[bid] = H


@wp.kernel
def abd_contact_diag_reduce_kernel(
    contact_diag: wp.array(dtype=wp.float64),
    rest_positions: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    rr_sum: wp.array2d(dtype=wp.float64),
    dr_sum: wp.array2d(dtype=wp.float64),
    d_sum: wp.array(dtype=wp.float64),
    n_verts: int,
):
    """Per-body reduction of contact diagonal for J^T*(d*I)*J redirect.

    Accumulates per body:
      rr_sum[bid, 0..8] = flattened d_i * (r_i ⊗ r_i)  (3×3)
      dr_sum[bid, 0..2] = d_i * r_i                      (3)
      d_sum[bid]         = d_i                            (scalar)
    """
    vid = wp.tid()
    if vid >= n_verts:
        return
    bid = particle_affine[vid]
    if bid < 0:
        return
    d = contact_diag[vid]
    if d == _ZERO:
        return
    r = rest_positions[vid]
    # Atomic add outer product (flattened 3×3)
    for i in range(3):
        for j in range(3):
            wp.atomic_add(rr_sum, bid, i * 3 + j, d * r[i] * r[j])
    # Atomic add d*r
    for i in range(3):
        wp.atomic_add(dr_sum, bid, i, d * r[i])
    # Atomic add d
    wp.atomic_add(d_sum, bid, d)


@wp.kernel
def abd_apply_diag_redirect_kernel(
    rr_sum: wp.array2d(dtype=wp.float64),
    dr_sum: wp.array2d(dtype=wp.float64),
    d_sum: wp.array(dtype=wp.float64),
    combined_hessian: wp.array(dtype=mat1212d),
    n_bodies: int,
):
    """Apply pre-reduced contact diagonal redirect to combined Hessian.

    combined[bid][a*3+k, b*3+k] += rr_sum[bid, a*3+b]  for k=0,1,2
    combined[bid][a*3+k, 9+k] += dr_sum[bid, a]        for k=0,1,2
    combined[bid][9+k, a*3+k] += dr_sum[bid, a]        for k=0,1,2
    combined[bid][9+k, 9+k] += d_sum[bid]              for k=0,1,2
    """
    bid = wp.tid()
    if bid >= n_bodies:
        return
    H = combined_hessian[bid]
    ds = d_sum[bid]

    for a in range(3):
        for b in range(3):
            val = rr_sum[bid, a * 3 + b]
            for k in range(3):
                H[a * 3 + k, b * 3 + k] = H[a * 3 + k, b * 3 + k] + val
        dra = dr_sum[bid, a]
        for k in range(3):
            H[a * 3 + k, 9 + k] = H[a * 3 + k, 9 + k] + dra
            H[9 + k, a * 3 + k] = H[9 + k, a * 3 + k] + dra
    for k in range(3):
        H[9 + k, 9 + k] = H[9 + k, 9 + k] + ds

    combined_hessian[bid] = H


@wp.kernel
def abd_precond_inverse_kernel(
    combined_hessian: wp.array(dtype=mat1212d),
    precond_inv: wp.array(dtype=mat1212d),
    n_bodies: int,
):
    """Compute 12×12 inverse of combined Hessian for ABD preconditioner (GPU).

    Uses Gauss-Jordan elimination with partial pivoting.
    """
    bid = wp.tid()
    if bid >= n_bodies:
        return

    # Augmented matrix [A | I]
    A = mat1212d()
    Inv = mat1212d()
    H = combined_hessian[bid]
    for i in range(12):
        for j in range(12):
            A[i, j] = H[i, j]
            if i == j:
                Inv[i, j] = _ONE
            else:
                Inv[i, j] = _ZERO

    # Gauss-Jordan elimination with partial pivoting
    for col in range(12):
        # Find pivot
        max_val = wp.abs(A[col, col])
        max_row = col
        for row in range(col + 1, 12):
            val = wp.abs(A[row, col])
            if val > max_val:
                max_val = val
                max_row = row

        # Swap rows
        if max_row != col:
            for j in range(12):
                tmp = A[col, j]
                A[col, j] = A[max_row, j]
                A[max_row, j] = tmp
                tmp = Inv[col, j]
                Inv[col, j] = Inv[max_row, j]
                Inv[max_row, j] = tmp

        # Scale pivot row
        pivot = A[col, col]
        if wp.abs(pivot) < wp.float64(1.0e-30):
            continue
        inv_pivot = _ONE / pivot
        for j in range(12):
            A[col, j] = A[col, j] * inv_pivot
            Inv[col, j] = Inv[col, j] * inv_pivot

        # Eliminate column
        for row in range(12):
            if row != col:
                factor = A[row, col]
                if wp.abs(factor) > wp.float64(1.0e-30):
                    for j in range(12):
                        A[row, j] = A[row, j] - factor * A[col, j]
                        Inv[row, j] = Inv[row, j] - factor * Inv[col, j]

    precond_inv[bid] = Inv


# ABD Hessian assembly into BSR
# ─────────────────────────────────────────────────────────────────

@wp.kernel
def add_abd_hessians_to_bsr_kernel(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat33d),
    proxy_idx: wp.array(dtype=vec4i),
    element_hessians: wp.array(dtype=mat1212d),
    n_bodies: int,
):
    """Add 12x12 ABD element Hessians (mass + orthogonality) to BSR matrix.

    Each body's 4 proxies form a fully-connected 4-vertex element.
    """
    bid = wp.tid()
    if bid >= n_bodies:
        return

    H = element_hessians[bid]
    proxies = proxy_idx[bid]

    for bi in range(4):
        vi = proxies[bi]
        row_start = offsets[vi]
        row_end = offsets[vi + 1]

        for bj in range(4):
            vj = proxies[bj]
            # Find (vi, vj) entry in BSR row
            for idx in range(row_start, row_end):
                if columns[idx] == vj:
                    old = values[idx]
                    for r in range(3):
                        for c in range(3):
                            old[r, c] = old[r, c] + H[bi * 3 + r, bj * 3 + c]
                    values[idx] = old
                    break


# ─────────────────────────────────────────────────────────────────
# Cross-body Hessian scatter to BSR using pre-cached indices
# ─────────────────────────────────────────────────────────────────

@wp.kernel
def scatter_cross_body_to_bsr_kernel(
    bsr_values: wp.array(dtype=mat33d),
    cross_bsr_indices: wp.array(dtype=wp.int32),
    cross_hessians: wp.array(dtype=mat1212d),
):
    """Scatter cross-body 12x12 Hessians to BSR using pre-cached entry indices.

    Each thread handles one cross-body pair.
    cross_bsr_indices: flat array, 16 ints per pair (4x4 grid of BSR entry indices).
    Index -1 means skip (entry not in BSR pattern).
    """
    pid = wp.tid()
    H = cross_hessians[pid]
    base = pid * 16

    for bi in range(4):
        for bj in range(4):
            bsr_idx = cross_bsr_indices[base + bi * 4 + bj]
            if bsr_idx >= 0:
                old = bsr_values[bsr_idx]
                for r in range(3):
                    for c in range(3):
                        old[r, c] = old[r, c] + H[bi * 3 + r, bj * 3 + c]
                bsr_values[bsr_idx] = old


# ─────────────────────────────────────────────────────────────────
# ABD barrier Hessian redirect: J^T * H_3x3 * J → 12×12 proxy
# ─────────────────────────────────────────────────────────────────

@wp.kernel
def abd_redirect_hp_hessian_kernel(
    contact_verts: wp.array(dtype=wp.int32),
    hessian_vals: wp.array(dtype=mat33d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
    proxy_hessians_flat: wp.array(dtype=wp.float64),
    n_bodies: int,
):
    """Redirect 3×3 barrier/friction Hessian from mesh vertices to proxy DOFs.

    For ABD mesh vertex i with rest position r and Hessian H (3×3):
      J^T * H * J (12×12) blocks:
        [a][b] = H[a,b] * outer(r, r)     for a,b < 3
        [a][3] = outer(r, H[a,:])          for a < 3
        [3][b] = outer(H[:,b], r)          for b < 3
        [3][3] = H

    Uses atomic_add on flat float64 buffer to avoid race conditions when
    multiple vertices of the same body are processed in parallel.
    proxy_hessians_flat has size n_bodies * 144 (12×12 per body).

    Non-ABD vertices are skipped (handled by BSR diagonal directly).
    """
    tid = wp.tid()
    vi = contact_verts[tid]
    affine_id = particle_affine[vi]
    if affine_id < 0:
        return  # Not an ABD vertex, skip

    H = hessian_vals[tid]
    r = rest_pos[vi]
    base = affine_id * 144

    # Blocks [a][b] for a,b < 3: H[a,b] * outer(r, r)
    for a in range(3):
        for b in range(3):
            hab = H[a, b]
            for i in range(3):
                rik = r[i]
                for j in range(3):
                    wp.atomic_add(proxy_hessians_flat, base + (a * 3 + i) * 12 + (b * 3 + j), hab * rik * r[j])

    # Blocks [a][3] for a < 3: outer(r, H[a,:])
    for a in range(3):
        for i in range(3):
            rik = r[i]
            for j in range(3):
                wp.atomic_add(proxy_hessians_flat, base + (a * 3 + i) * 12 + (9 + j), rik * H[a, j])

    # Blocks [3][b] for b < 3: outer(H[:,b], r)
    for b in range(3):
        for i in range(3):
            dib = H[i, b]
            for j in range(3):
                wp.atomic_add(proxy_hessians_flat, base + (9 + i) * 12 + (b * 3 + j), dib * r[j])

    # Block [3][3] = H
    for i in range(3):
        for j in range(3):
            wp.atomic_add(proxy_hessians_flat, base + (9 + i) * 12 + (9 + j), H[i, j])


@wp.kernel
def abd_add_flat_to_combined_kernel(
    proxy_hessians_flat: wp.array(dtype=wp.float64),
    combined_hessian: wp.array(dtype=mat1212d),
    n_bodies: int,
):
    """Add atomic HP redirect contributions (flat buffer) back to mat1212d combined buffer.

    After abd_redirect_hp_hessian_kernel accumulates into the flat buffer,
    this kernel adds those values to the mat1212d combined_hessian.
    """
    bid = wp.tid()
    if bid >= n_bodies:
        return
    base = bid * 144
    H = combined_hessian[bid]
    for i in range(12):
        for j in range(12):
            H[i, j] = H[i, j] + proxy_hessians_flat[base + i * 12 + j]
    combined_hessian[bid] = H


# ─────────────────────────────────────────────────────────────────
# ABD convergence check kernels (matching libuipc's dual tolerance)
# ─────────────────────────────────────────────────────────────────

@wp.kernel
def abd_max_affine_change_kernel(
    dx: wp.array(dtype=vec3d),
    proxy_indices: wp.array(dtype=vec4i),
    n_bodies: int,
    result: wp.array(dtype=wp.float64),
):
    """Compute max |dx[affine_proxy][component]| across all ABD bodies.

    Matches libuipc ABDToleranceChecker: checks dq[3..12] (rotation/scaling),
    skips dq[0..3] (translation).
    """
    bid = wp.tid()
    if bid >= n_bodies:
        return
    proxies = proxy_indices[bid]
    # a1, a2, a3 are affine columns (indices 0,1,2 in vec4i)
    # p is translation (index 3) — skipped
    for k in range(3):
        d = dx[proxies[k]]
        for c in range(3):
            v = d[c]
            if v < _ZERO:
                v = _ZERO - v
            wp.atomic_max(result, 0, v)


@wp.kernel
def abd_max_vertex_displacement_kernel(
    dx: wp.array(dtype=vec3d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
    result: wp.array(dtype=wp.float64),
):
    """Compute max |vertex_displacement[component]| for ABD mesh vertices.

    Maps proxy DOF dx to actual vertex displacements via affine transform,
    then tracks max absolute scalar component (L-inf norm over all components).
    Matches libuipc MaxTranslationChecker (compute_axis_max_displacement).

    For FEM vertices (particle_affine < 0): uses dx[i] directly.
    For ABD mesh vertices (particle_affine >= 0): computes from proxy DOFs.
    For ABD proxy vertices (particle_affine == -2): skipped.
    """
    i = wp.tid()
    affine_id = particle_affine[i]

    if affine_id == -2:
        return  # proxy vertex, skip

    d = vec3d(_ZERO, _ZERO, _ZERO)
    if affine_id < 0:
        # FEM or kinematic vertex: dx is the displacement
        d = dx[i]
    else:
        # ABD mesh vertex: compute displacement from proxy DOFs
        proxies = abd_proxy_idx[affine_id]
        r = rest_pos[i]
        d = vec3d(
            wp.dot(dx[proxies[0]], r),
            wp.dot(dx[proxies[1]], r),
            wp.dot(dx[proxies[2]], r),
        ) + dx[proxies[3]]

    for c in range(3):
        v = d[c]
        if v < _ZERO:
            v = _ZERO - v
        wp.atomic_max(result, 0, v)


@wp.kernel
def abd_external_force_energy_kernel(
    x: wp.array(dtype=vec3d),
    proxy_indices: wp.array(dtype=vec4i),
    ext_forces: wp.array(dtype=vec3d),
    dt_sq: wp.float64,
    n_bodies: int,
    energy: wp.array(dtype=wp.float64),
):
    """ABD external body force energy: E = -dt^2 * sum(f_i . x_i) for 4 proxy DOFs."""
    bid = wp.tid()
    if bid >= n_bodies:
        return
    proxies = proxy_indices[bid]
    base = bid * 4
    E = _ZERO
    for k in range(4):
        fi = ext_forces[base + k]
        xi = x[proxies[k]]
        E = E - dt_sq * wp.dot(fi, xi)
    energy[bid] = E


@wp.kernel
def abd_external_force_gradient_kernel(
    x: wp.array(dtype=vec3d),
    proxy_indices: wp.array(dtype=vec4i),
    ext_forces: wp.array(dtype=vec3d),
    dt_sq: wp.float64,
    n_bodies: int,
    gradient: wp.array(dtype=vec3d),
):
    """ABD external body force gradient: g_i = -dt^2 * f_i on proxy DOFs."""
    bid = wp.tid()
    if bid >= n_bodies:
        return
    proxies = proxy_indices[bid]
    base = bid * 4
    for k in range(4):
        fi = ext_forces[base + k]
        gi = vec3d(
            _ZERO - dt_sq * fi[0],
            _ZERO - dt_sq * fi[1],
            _ZERO - dt_sq * fi[2],
        )
        wp.atomic_add(gradient, proxies[k], gi)


# ─────────────────────────────────────────────────────────────────
# ABD combined Hessian matvec: Ap += H_combined * p at proxy DOFs
# ─────────────────────────────────────────────────────────────────

@wp.kernel
def abd_combined_matvec_kernel(
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
    combined_H: wp.array(dtype=mat1212d),
    proxy_idx: wp.array(dtype=vec4i),
    abd_is_fixed: wp.array(dtype=wp.int32),
    n_bodies: int,
):
    """12x12 block-diagonal matvec: Ap[proxies] = H_combined * p[proxies].

    For each free body, reads p at 4 proxy vertices (12 scalars),
    multiplies by the 12x12 combined Hessian, WRITES result to Ap.
    Replaces BSR scatter + BSR matvec for ABD-only scenes.
    Each body has unique proxy vertices, so no atomic needed.
    """
    bid = wp.tid()
    if bid >= n_bodies:
        return
    if abd_is_fixed[bid] != 0:
        return

    pidx = proxy_idx[bid]
    H = combined_H[bid]

    p0 = p_vec[pidx[0]]
    p1 = p_vec[pidx[1]]
    p2 = p_vec[pidx[2]]
    p3 = p_vec[pidx[3]]

    # Manual 12x12 matvec matching preconditioner kernel structure
    # Compute (Hp)_0..2 for proxy 0, (Hp)_3..5 for proxy 1, etc.
    Ap0_x = wp.float64(0.0); Ap0_y = wp.float64(0.0); Ap0_z = wp.float64(0.0)
    Ap1_x = wp.float64(0.0); Ap1_y = wp.float64(0.0); Ap1_z = wp.float64(0.0)
    Ap2_x = wp.float64(0.0); Ap2_y = wp.float64(0.0); Ap2_z = wp.float64(0.0)
    Ap3_x = wp.float64(0.0); Ap3_y = wp.float64(0.0); Ap3_z = wp.float64(0.0)

    for j in range(3):
        # Row 0 (proxy 0, x-component)
        Ap0_x = Ap0_x + H[0, j] * p0[j] + H[0, 3 + j] * p1[j] + H[0, 6 + j] * p2[j] + H[0, 9 + j] * p3[j]
        # Row 1 (proxy 0, y-component)
        Ap0_y = Ap0_y + H[1, j] * p0[j] + H[1, 3 + j] * p1[j] + H[1, 6 + j] * p2[j] + H[1, 9 + j] * p3[j]
        # Row 2 (proxy 0, z-component)
        Ap0_z = Ap0_z + H[2, j] * p0[j] + H[2, 3 + j] * p1[j] + H[2, 6 + j] * p2[j] + H[2, 9 + j] * p3[j]
        # Row 3 (proxy 1, x-component)
        Ap1_x = Ap1_x + H[3, j] * p0[j] + H[3, 3 + j] * p1[j] + H[3, 6 + j] * p2[j] + H[3, 9 + j] * p3[j]
        # Row 4 (proxy 1, y-component)
        Ap1_y = Ap1_y + H[4, j] * p0[j] + H[4, 3 + j] * p1[j] + H[4, 6 + j] * p2[j] + H[4, 9 + j] * p3[j]
        # Row 5 (proxy 1, z-component)
        Ap1_z = Ap1_z + H[5, j] * p0[j] + H[5, 3 + j] * p1[j] + H[5, 6 + j] * p2[j] + H[5, 9 + j] * p3[j]
        # Row 6 (proxy 2, x-component)
        Ap2_x = Ap2_x + H[6, j] * p0[j] + H[6, 3 + j] * p1[j] + H[6, 6 + j] * p2[j] + H[6, 9 + j] * p3[j]
        # Row 7 (proxy 2, y-component)
        Ap2_y = Ap2_y + H[7, j] * p0[j] + H[7, 3 + j] * p1[j] + H[7, 6 + j] * p2[j] + H[7, 9 + j] * p3[j]
        # Row 8 (proxy 2, z-component)
        Ap2_z = Ap2_z + H[8, j] * p0[j] + H[8, 3 + j] * p1[j] + H[8, 6 + j] * p2[j] + H[8, 9 + j] * p3[j]
        # Row 9 (proxy 3, x-component)
        Ap3_x = Ap3_x + H[9, j] * p0[j] + H[9, 3 + j] * p1[j] + H[9, 6 + j] * p2[j] + H[9, 9 + j] * p3[j]
        # Row 10 (proxy 3, y-component)
        Ap3_y = Ap3_y + H[10, j] * p0[j] + H[10, 3 + j] * p1[j] + H[10, 6 + j] * p2[j] + H[10, 9 + j] * p3[j]
        # Row 11 (proxy 3, z-component)
        Ap3_z = Ap3_z + H[11, j] * p0[j] + H[11, 3 + j] * p1[j] + H[11, 6 + j] * p2[j] + H[11, 9 + j] * p3[j]

    Ap_vec[pidx[0]] = vec3d(Ap0_x, Ap0_y, Ap0_z)
    Ap_vec[pidx[1]] = vec3d(Ap1_x, Ap1_y, Ap1_z)
    Ap_vec[pidx[2]] = vec3d(Ap2_x, Ap2_y, Ap2_z)
    Ap_vec[pidx[3]] = vec3d(Ap3_x, Ap3_y, Ap3_z)


# ─────────────────────────────────────────────────────────────────
# ABD preconditioner redirect: J^T * H_contact * J via flat buffer
# ─────────────────────────────────────────────────────────────────

@wp.func
def _accum_JtDJ_to_flat(
    body_H_flat: wp.array(dtype=wp.float64),
    bid: int,
    ri: vec3d,
    rj: vec3d,
    D: mat33d,
):
    """Accumulate J_vi^T * D_3x3 * J_vj to flat buffer for body bid (float64)."""
    base = bid * 144
    for a in range(3):
        for b in range(3):
            dab = D[a, b]
            for k in range(3):
                rik = ri[k]
                for l in range(3):
                    wp.atomic_add(body_H_flat, base + (a * 3 + k) * 12 + (b * 3 + l), dab * rik * rj[l])
    for a in range(3):
        for k in range(3):
            rik = ri[k]
            for l in range(3):
                wp.atomic_add(body_H_flat, base + (a * 3 + k) * 12 + (9 + l), rik * D[a, l])
    for b in range(3):
        for k in range(3):
            dkb = D[k, b]
            for l in range(3):
                wp.atomic_add(body_H_flat, base + (9 + k) * 12 + (b * 3 + l), dkb * rj[l])
    for k in range(3):
        for l in range(3):
            wp.atomic_add(body_H_flat, base + (9 + k) * 12 + (9 + l), D[k, l])


@wp.func
def _accum_JtDJ_to_flat_f32(
    body_H_flat: wp.array(dtype=wp.float32),
    bid: int,
    ri: vec3d,
    rj: vec3d,
    D: mat33d,
):
    """Accumulate J_vi^T * D_3x3 * J_vj to float32 flat buffer (faster atomics)."""
    base = bid * 144
    for a in range(3):
        for b in range(3):
            dab = D[a, b]
            for k in range(3):
                rik = ri[k]
                for l in range(3):
                    wp.atomic_add(body_H_flat, base + (a * 3 + k) * 12 + (b * 3 + l),
                                  wp.float32(dab * rik * rj[l]))
    for a in range(3):
        for k in range(3):
            rik = ri[k]
            for l in range(3):
                wp.atomic_add(body_H_flat, base + (a * 3 + k) * 12 + (9 + l),
                              wp.float32(rik * D[a, l]))
    for b in range(3):
        for k in range(3):
            dkb = D[k, b]
            for l in range(3):
                wp.atomic_add(body_H_flat, base + (9 + k) * 12 + (b * 3 + l),
                              wp.float32(dkb * rj[l]))
    for k in range(3):
        for l in range(3):
            wp.atomic_add(body_H_flat, base + (9 + k) * 12 + (9 + l),
                          wp.float32(D[k, l]))


@wp.kernel
def abd_pt_extract_vert_diag_kernel(
    cached_H: wp.array(dtype=mat1212d),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    surf_tris: wp.array(dtype=vec3i),
    vert_diag: wp.array(dtype=wp.float64),
    n_candidates: int,
):
    """Extract per-vertex diagonal 3x3 blocks from PT barrier Hessians.

    For each stencil vertex at position s, accumulates H[3s:3s+3, 3s:3s+3]
    to vert_diag[v*9 + a*3+b] via atomic_add.
    """
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if pt_active[cid] == 0:
        return

    pair = pt_candidates[cid]
    tri = surf_tris[pair[1]]
    H = cached_H[cid]

    for s in range(4):
        if s == 0:
            v = pair[0]
        elif s == 1:
            v = tri[0]
        elif s == 2:
            v = tri[1]
        else:
            v = tri[2]

        base = v * 9
        for a in range(3):
            for b in range(3):
                wp.atomic_add(vert_diag, base + a * 3 + b, H[s * 3 + a, s * 3 + b])


@wp.kernel
def abd_ee_extract_vert_diag_kernel(
    cached_H: wp.array(dtype=mat1212d),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    vert_diag: wp.array(dtype=wp.float64),
    n_candidates: int,
):
    """Extract per-vertex diagonal 3x3 blocks from EE barrier Hessians."""
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if ee_active[cid] == 0:
        return

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]
    H = cached_H[cid]

    for s in range(4):
        if s == 0:
            v = ea[0]
        elif s == 1:
            v = ea[1]
        elif s == 2:
            v = eb[0]
        else:
            v = eb[1]

        base = v * 9
        for a in range(3):
            for b in range(3):
                wp.atomic_add(vert_diag, base + a * 3 + b, H[s * 3 + a, s * 3 + b])


@wp.kernel
def abd_vert_diag_redirect_kernel(
    vert_diag: wp.array(dtype=wp.float64),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    body_H_flat: wp.array(dtype=wp.float64),
    n_verts: int,
):
    """Redirect per-vertex 3x3 diagonal blocks to body 12x12 via J^T*D*J.

    For each ABD mesh vertex with non-zero D, computes J_v^T * D_v * J_v
    and atomic_adds to the body's flat buffer.
    vert_diag layout: [v*9 + a*3+b] for 3x3 block.
    """
    vid = wp.tid()
    if vid >= n_verts:
        return
    bid = particle_affine[vid]
    if bid < 0:
        return

    # Quick check: skip if D is zero (no contacts at this vertex)
    base_d = vid * 9
    d_sum = _ZERO
    for i in range(9):
        v = vert_diag[base_d + i]
        if v < _ZERO:
            v = _ZERO - v
        d_sum = d_sum + v
    if d_sum < wp.float64(1.0e-30):
        return

    # Reconstruct D as mat33d
    D = mat33d()
    for a in range(3):
        for b in range(3):
            D[a, b] = vert_diag[base_d + a * 3 + b]

    r = rest_pos[vid]
    _accum_JtDJ_to_flat(body_H_flat, bid, r, r, D)


@wp.kernel
def abd_pt_precond_redirect_kernel(
    cached_H: wp.array(dtype=mat1212d),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    surf_tris: wp.array(dtype=vec3i),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    body_H_flat: wp.array(dtype=wp.float64),
    n_candidates: int,
):
    """Redirect PT barrier Hessian to body preconditioner via J^T * H * J.

    For each active PT candidate with stencil [vi, t0, t1, t2]:
    For each same-body vertex pair (si, sj), extracts 3x3 sub-block
    and accumulates J^T * D * J to the body's flat buffer.
    """
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if pt_active[cid] == 0:
        return

    pair = pt_candidates[cid]
    tri = surf_tris[pair[1]]

    # Stencil vertices: [vi, t0, t1, t2]
    sv0 = pair[0]
    sv1 = tri[0]
    sv2 = tri[1]
    sv3 = tri[2]

    bid0 = particle_affine[sv0]
    bid1 = particle_affine[sv1]
    bid2 = particle_affine[sv2]
    bid3 = particle_affine[sv3]

    H = cached_H[cid]

    # Check all 16 pairs (si, sj) for same-body membership
    for si in range(4):
        if si == 0:
            vi_s = sv0
            bid_i = bid0
        elif si == 1:
            vi_s = sv1
            bid_i = bid1
        elif si == 2:
            vi_s = sv2
            bid_i = bid2
        else:
            vi_s = sv3
            bid_i = bid3

        if bid_i < 0:
            continue

        ri = rest_pos[vi_s]

        for sj in range(4):
            if sj == 0:
                vj_s = sv0
                bid_j = bid0
            elif sj == 1:
                vj_s = sv1
                bid_j = bid1
            elif sj == 2:
                vj_s = sv2
                bid_j = bid2
            else:
                vj_s = sv3
                bid_j = bid3

            if bid_j != bid_i:
                continue

            rj = rest_pos[vj_s]

            # Extract 3x3 sub-block D = H[3*si:3*si+3, 3*sj:3*sj+3]
            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]

            _accum_JtDJ_to_flat(body_H_flat, bid_i, ri, rj, D)


@wp.kernel
def abd_ee_precond_redirect_kernel(
    cached_H: wp.array(dtype=mat1212d),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    body_H_flat: wp.array(dtype=wp.float64),
    n_candidates: int,
):
    """Redirect EE barrier Hessian to body preconditioner via J^T * H * J.

    For each active EE candidate with stencil [ea0, ea1, eb0, eb1]:
    For each same-body vertex pair (si, sj), extracts 3x3 sub-block
    and accumulates J^T * D * J to the body's flat buffer.
    """
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if ee_active[cid] == 0:
        return

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]

    # Stencil vertices: [ea0, ea1, eb0, eb1]
    sv0 = ea[0]
    sv1 = ea[1]
    sv2 = eb[0]
    sv3 = eb[1]

    bid0 = particle_affine[sv0]
    bid1 = particle_affine[sv1]
    bid2 = particle_affine[sv2]
    bid3 = particle_affine[sv3]

    H = cached_H[cid]

    for si in range(4):
        if si == 0:
            vi_s = sv0
            bid_i = bid0
        elif si == 1:
            vi_s = sv1
            bid_i = bid1
        elif si == 2:
            vi_s = sv2
            bid_i = bid2
        else:
            vi_s = sv3
            bid_i = bid3

        if bid_i < 0:
            continue

        ri = rest_pos[vi_s]

        for sj in range(4):
            if sj == 0:
                vj_s = sv0
                bid_j = bid0
            elif sj == 1:
                vj_s = sv1
                bid_j = bid1
            elif sj == 2:
                vj_s = sv2
                bid_j = bid2
            else:
                vj_s = sv3
                bid_j = bid3

            if bid_j != bid_i:
                continue

            rj = rest_pos[vj_s]

            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]

            _accum_JtDJ_to_flat(body_H_flat, bid_i, ri, rj, D)


@wp.kernel
def abd_pe_precond_redirect_kernel(
    cached_H: wp.array(dtype=mat99d),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    body_H_flat: wp.array(dtype=wp.float64),
    n_candidates: int,
):
    """Redirect PE barrier Hessian to body preconditioner via J^T * H * J.

    PE stencil: [point, edge0, edge1] -> 3 vertices, 9x9 Hessian.
    """
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if pe_active[cid] == 0:
        return

    pair = pe_candidates[cid]
    edge = surf_edges[pair[1]]

    sv0 = pair[0]   # point
    sv1 = edge[0]   # edge vertex 0
    sv2 = edge[1]   # edge vertex 1

    bid0 = particle_affine[sv0]
    bid1 = particle_affine[sv1]
    bid2 = particle_affine[sv2]

    H = cached_H[cid]

    for si in range(3):
        if si == 0:
            vi_s = sv0
            bid_i = bid0
        elif si == 1:
            vi_s = sv1
            bid_i = bid1
        else:
            vi_s = sv2
            bid_i = bid2

        if bid_i < 0:
            continue

        ri = rest_pos[vi_s]

        for sj in range(3):
            if sj == 0:
                vj_s = sv0
                bid_j = bid0
            elif sj == 1:
                vj_s = sv1
                bid_j = bid1
            else:
                vj_s = sv2
                bid_j = bid2

            if bid_j != bid_i:
                continue

            rj = rest_pos[vj_s]

            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]

            _accum_JtDJ_to_flat(body_H_flat, bid_i, ri, rj, D)


@wp.kernel
def abd_pp_precond_redirect_kernel(
    cached_H: wp.array(dtype=mat66d),
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    body_H_flat: wp.array(dtype=wp.float64),
    n_candidates: int,
):
    """Redirect PP barrier Hessian to body preconditioner via J^T * H * J.

    PP stencil: [point0, point1] -> 2 vertices, 6x6 Hessian.
    """
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if pp_active[cid] == 0:
        return

    pair = pp_candidates[cid]
    sv0 = pair[0]
    sv1 = pair[1]

    bid0 = particle_affine[sv0]
    bid1 = particle_affine[sv1]

    H = cached_H[cid]

    for si in range(2):
        if si == 0:
            vi_s = sv0
            bid_i = bid0
        else:
            vi_s = sv1
            bid_i = bid1

        if bid_i < 0:
            continue

        ri = rest_pos[vi_s]

        for sj in range(2):
            if sj == 0:
                vj_s = sv0
                bid_j = bid0
            else:
                vj_s = sv1
                bid_j = bid1

            if bid_j != bid_i:
                continue

            rj = rest_pos[vj_s]

            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]

            _accum_JtDJ_to_flat(body_H_flat, bid_i, ri, rj, D)


@wp.kernel
def abd_precond_flat_to_combined_kernel(
    body_H_flat: wp.array(dtype=wp.float64),
    combined_hessian: wp.array(dtype=mat1212d),
    n_bodies: int,
):
    """Add flat buffer contact contributions to combined Hessian."""
    bid = wp.tid()
    if bid >= n_bodies:
        return

    H = combined_hessian[bid]
    base = bid * 144
    for i in range(12):
        for j in range(12):
            H[i, j] = H[i, j] + body_H_flat[base + i * 12 + j]
    combined_hessian[bid] = H


@wp.kernel
def abd_pt_precond_redirect_f32_kernel(
    cached_H: wp.array(dtype=mat1212d),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    surf_tris: wp.array(dtype=vec3i),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    body_H_flat: wp.array(dtype=wp.float32),
    n_candidates: int,
):
    """PT barrier J^T*H*J redirect with float32 atomics (faster on Ada GPUs)."""
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if pt_active[cid] == 0:
        return

    pair = pt_candidates[cid]
    tri = surf_tris[pair[1]]

    sv0 = pair[0]; sv1 = tri[0]; sv2 = tri[1]; sv3 = tri[2]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]
    bid2 = particle_affine[sv2]; bid3 = particle_affine[sv3]

    H = cached_H[cid]

    for si in range(4):
        if si == 0:
            vi_s = sv0; bid_i = bid0
        elif si == 1:
            vi_s = sv1; bid_i = bid1
        elif si == 2:
            vi_s = sv2; bid_i = bid2
        else:
            vi_s = sv3; bid_i = bid3

        if bid_i < 0:
            continue
        ri = rest_pos[vi_s]

        for sj in range(4):
            if sj == 0:
                vj_s = sv0; bid_j = bid0
            elif sj == 1:
                vj_s = sv1; bid_j = bid1
            elif sj == 2:
                vj_s = sv2; bid_j = bid2
            else:
                vj_s = sv3; bid_j = bid3

            if bid_j != bid_i:
                continue
            rj = rest_pos[vj_s]
            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]
            _accum_JtDJ_to_flat_f32(body_H_flat, bid_i, ri, rj, D)


@wp.kernel
def abd_ee_precond_redirect_f32_kernel(
    cached_H: wp.array(dtype=mat1212d),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    body_H_flat: wp.array(dtype=wp.float32),
    n_candidates: int,
):
    """EE barrier J^T*H*J redirect with float32 atomics (faster on Ada GPUs)."""
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if ee_active[cid] == 0:
        return

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]; eb = surf_edges[pair[1]]

    sv0 = ea[0]; sv1 = ea[1]; sv2 = eb[0]; sv3 = eb[1]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]
    bid2 = particle_affine[sv2]; bid3 = particle_affine[sv3]

    H = cached_H[cid]

    for si in range(4):
        if si == 0:
            vi_s = sv0; bid_i = bid0
        elif si == 1:
            vi_s = sv1; bid_i = bid1
        elif si == 2:
            vi_s = sv2; bid_i = bid2
        else:
            vi_s = sv3; bid_i = bid3

        if bid_i < 0:
            continue
        ri = rest_pos[vi_s]

        for sj in range(4):
            if sj == 0:
                vj_s = sv0; bid_j = bid0
            elif sj == 1:
                vj_s = sv1; bid_j = bid1
            elif sj == 2:
                vj_s = sv2; bid_j = bid2
            else:
                vj_s = sv3; bid_j = bid3

            if bid_j != bid_i:
                continue
            rj = rest_pos[vj_s]
            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]
            _accum_JtDJ_to_flat_f32(body_H_flat, bid_i, ri, rj, D)


@wp.kernel
def abd_precond_flat_f32_to_combined_kernel(
    body_H_flat: wp.array(dtype=wp.float32),
    combined_hessian: wp.array(dtype=mat1212d),
    n_bodies: int,
):
    """Add float32 flat buffer contact contributions to float64 combined Hessian."""
    bid = wp.tid()
    if bid >= n_bodies:
        return

    H = combined_hessian[bid]
    base = bid * 144
    for i in range(12):
        for j in range(12):
            H[i, j] = H[i, j] + wp.float64(body_H_flat[base + i * 12 + j])
    combined_hessian[bid] = H


# ─────────────────────────────────────────────────────────────────
# Full reduced dense matrix: J^T * H_contact * J for ALL body pairs
# ─────────────────────────────────────────────────────────────────

@wp.func
def _accum_JtDJ_to_full(
    full_H: wp.array(dtype=wp.float64),
    bi: int,
    bj: int,
    n_bodies: int,
    ri: vec3d,
    rj: vec3d,
    D: mat33d,
):
    """Accumulate J_vi^T * D_3x3 * J_vj to full body-pair matrix.

    Layout: full_H[(bi * n_bodies + bj) * 144 + row * 12 + col].
    """
    base = (bi * n_bodies + bj) * 144
    for a in range(3):
        for b in range(3):
            dab = D[a, b]
            for k in range(3):
                rik = ri[k]
                for l in range(3):
                    wp.atomic_add(full_H, base + (a * 3 + k) * 12 + (b * 3 + l), dab * rik * rj[l])
    for a in range(3):
        for k in range(3):
            rik = ri[k]
            for l in range(3):
                wp.atomic_add(full_H, base + (a * 3 + k) * 12 + (9 + l), rik * D[a, l])
    for b in range(3):
        for k in range(3):
            dkb = D[k, b]
            for l in range(3):
                wp.atomic_add(full_H, base + (9 + k) * 12 + (b * 3 + l), dkb * rj[l])
    for k in range(3):
        for l in range(3):
            wp.atomic_add(full_H, base + (9 + k) * 12 + (9 + l), D[k, l])


@wp.kernel
def abd_pt_full_redirect_kernel(
    cached_H: wp.array(dtype=mat1212d),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    surf_tris: wp.array(dtype=vec3i),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    full_H: wp.array(dtype=wp.float64),
    n_bodies: int,
    n_candidates: int,
):
    """Redirect PT Hessian to full reduced body-pair matrix (ALL pairs)."""
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if pt_active[cid] == 0:
        return

    pair = pt_candidates[cid]
    tri = surf_tris[pair[1]]
    sv0 = pair[0]; sv1 = tri[0]; sv2 = tri[1]; sv3 = tri[2]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]
    bid2 = particle_affine[sv2]; bid3 = particle_affine[sv3]
    H = cached_H[cid]

    for si in range(4):
        if si == 0:
            vi_s = sv0; bid_i = bid0
        elif si == 1:
            vi_s = sv1; bid_i = bid1
        elif si == 2:
            vi_s = sv2; bid_i = bid2
        else:
            vi_s = sv3; bid_i = bid3
        if bid_i < 0:
            continue
        ri = rest_pos[vi_s]
        for sj in range(4):
            if sj == 0:
                vj_s = sv0; bid_j = bid0
            elif sj == 1:
                vj_s = sv1; bid_j = bid1
            elif sj == 2:
                vj_s = sv2; bid_j = bid2
            else:
                vj_s = sv3; bid_j = bid3
            if bid_j < 0:
                continue
            rj = rest_pos[vj_s]
            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]
            _accum_JtDJ_to_full(full_H, bid_i, bid_j, n_bodies, ri, rj, D)


@wp.kernel
def abd_ee_full_redirect_kernel(
    cached_H: wp.array(dtype=mat1212d),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    full_H: wp.array(dtype=wp.float64),
    n_bodies: int,
    n_candidates: int,
):
    """Redirect EE Hessian to full reduced body-pair matrix (ALL pairs)."""
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if ee_active[cid] == 0:
        return

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]; eb = surf_edges[pair[1]]
    sv0 = ea[0]; sv1 = ea[1]; sv2 = eb[0]; sv3 = eb[1]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]
    bid2 = particle_affine[sv2]; bid3 = particle_affine[sv3]
    H = cached_H[cid]

    for si in range(4):
        if si == 0:
            vi_s = sv0; bid_i = bid0
        elif si == 1:
            vi_s = sv1; bid_i = bid1
        elif si == 2:
            vi_s = sv2; bid_i = bid2
        else:
            vi_s = sv3; bid_i = bid3
        if bid_i < 0:
            continue
        ri = rest_pos[vi_s]
        for sj in range(4):
            if sj == 0:
                vj_s = sv0; bid_j = bid0
            elif sj == 1:
                vj_s = sv1; bid_j = bid1
            elif sj == 2:
                vj_s = sv2; bid_j = bid2
            else:
                vj_s = sv3; bid_j = bid3
            if bid_j < 0:
                continue
            rj = rest_pos[vj_s]
            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]
            _accum_JtDJ_to_full(full_H, bid_i, bid_j, n_bodies, ri, rj, D)


@wp.kernel
def abd_pe_full_redirect_kernel(
    cached_H: wp.array(dtype=mat99d),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    full_H: wp.array(dtype=wp.float64),
    n_bodies: int,
    n_candidates: int,
):
    """Redirect PE Hessian to full reduced body-pair matrix (ALL pairs)."""
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if pe_active[cid] == 0:
        return

    pair = pe_candidates[cid]
    edge = surf_edges[pair[1]]
    sv0 = pair[0]; sv1 = edge[0]; sv2 = edge[1]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]; bid2 = particle_affine[sv2]
    H = cached_H[cid]

    for si in range(3):
        if si == 0:
            vi_s = sv0; bid_i = bid0
        elif si == 1:
            vi_s = sv1; bid_i = bid1
        else:
            vi_s = sv2; bid_i = bid2
        if bid_i < 0:
            continue
        ri = rest_pos[vi_s]
        for sj in range(3):
            if sj == 0:
                vj_s = sv0; bid_j = bid0
            elif sj == 1:
                vj_s = sv1; bid_j = bid1
            else:
                vj_s = sv2; bid_j = bid2
            if bid_j < 0:
                continue
            rj = rest_pos[vj_s]
            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]
            _accum_JtDJ_to_full(full_H, bid_i, bid_j, n_bodies, ri, rj, D)


@wp.kernel
def abd_pp_full_redirect_kernel(
    cached_H: wp.array(dtype=mat66d),
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    full_H: wp.array(dtype=wp.float64),
    n_bodies: int,
    n_candidates: int,
):
    """Redirect PP Hessian to full reduced body-pair matrix (ALL pairs)."""
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if pp_active[cid] == 0:
        return

    pair = pp_candidates[cid]
    sv0 = pair[0]; sv1 = pair[1]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]
    H = cached_H[cid]

    for si in range(2):
        if si == 0:
            vi_s = sv0; bid_i = bid0
        else:
            vi_s = sv1; bid_i = bid1
        if bid_i < 0:
            continue
        ri = rest_pos[vi_s]
        for sj in range(2):
            if sj == 0:
                vj_s = sv0; bid_j = bid0
            else:
                vj_s = sv1; bid_j = bid1
            if bid_j < 0:
                continue
            rj = rest_pos[vj_s]
            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]
            _accum_JtDJ_to_full(full_H, bid_i, bid_j, n_bodies, ri, rj, D)


@wp.kernel
def abd_copy_diag_to_full_kernel(
    combined_hessian: wp.array(dtype=mat1212d),
    full_H: wp.array(dtype=wp.float64),
    n_bodies: int,
):
    """Copy combined_hessian diagonal blocks to full reduced matrix diagonal."""
    bid = wp.tid()
    if bid >= n_bodies:
        return
    H = combined_hessian[bid]
    base = (bid * n_bodies + bid) * 144
    for i in range(12):
        for j in range(12):
            full_H[base + i * 12 + j] = H[i, j]


@wp.kernel
def abd_symmetrize_full_kernel(
    full_H: wp.array(dtype=wp.float64),
    n_bodies: int,
):
    """Symmetrize the full reduced body-pair matrix: H = (H + H^T) / 2.

    Launch with dim = n_bodies * n_bodies.
    Fixes non-deterministic atomic_add accumulation that breaks PCG symmetry.
    """
    tid = wp.tid()
    i = tid // n_bodies
    j = tid % n_bodies
    if i > j:
        return
    base_ij = (i * n_bodies + j) * 144
    base_ji = (j * n_bodies + i) * 144
    if i == j:
        # Symmetrize diagonal block
        for r in range(12):
            for c in range(r + 1, 12):
                avg = wp.float64(0.5) * (full_H[base_ij + r * 12 + c] + full_H[base_ij + c * 12 + r])
                full_H[base_ij + r * 12 + c] = avg
                full_H[base_ij + c * 12 + r] = avg
    else:
        # Symmetrize off-diagonal pair: H[i,j] and H[j,i]^T
        for r in range(12):
            for c in range(12):
                idx_ij = base_ij + r * 12 + c
                idx_ji = base_ji + c * 12 + r
                avg = wp.float64(0.5) * (full_H[idx_ij] + full_H[idx_ji])
                full_H[idx_ij] = avg
                full_H[idx_ji] = avg


@wp.kernel
def abd_extract_diag_from_full_kernel(
    full_H: wp.array(dtype=wp.float64),
    precond: wp.array(dtype=mat1212d),
    n_bodies: int,
):
    """Extract diagonal 12x12 blocks from full reduced matrix for preconditioner."""
    bid = wp.tid()
    if bid >= n_bodies:
        return
    H = mat1212d()
    base = (bid * n_bodies + bid) * 144
    for i in range(12):
        for j in range(12):
            H[i, j] = full_H[base + i * 12 + j]
    precond[bid] = H


@wp.kernel
def abd_reduced_dense_matvec_kernel(
    full_H: wp.array(dtype=wp.float64),
    p_flat: wp.array(dtype=wp.float64),
    Ap_flat: wp.array(dtype=wp.float64),
    n_bodies: int,
):
    """Dense GEMV on full reduced body-pair matrix.

    Thread (bi, row): computes Ap_flat[bi*12 + row] = sum_bj H[bi,bj] @ p[bj].
    Launch dim = n_bodies * 12.
    """
    tid = wp.tid()
    bi = tid / 12
    row = tid - bi * 12
    if bi >= n_bodies:
        return

    val = _ZERO
    for bj in range(n_bodies):
        base = (bi * n_bodies + bj) * 144 + row * 12
        for col in range(12):
            val = val + full_H[base + col] * p_flat[bj * 12 + col]
    Ap_flat[bi * 12 + row] = val


@wp.kernel
def abd_extract_proxy_to_flat_kernel(
    vertex_vec: wp.array(dtype=vec3d),
    proxy_idx: wp.array(dtype=vec4i),
    flat_vec: wp.array(dtype=wp.float64),
    n_bodies: int,
):
    """Extract proxy DOFs from vertex-space vec3d to flat f64 array."""
    bid = wp.tid()
    if bid >= n_bodies:
        return
    pidx = proxy_idx[bid]
    for k in range(4):
        if k == 0:
            v = pidx[0]
        elif k == 1:
            v = pidx[1]
        elif k == 2:
            v = pidx[2]
        else:
            v = pidx[3]
        val = vertex_vec[v]
        flat_vec[bid * 12 + k * 3 + 0] = val[0]
        flat_vec[bid * 12 + k * 3 + 1] = val[1]
        flat_vec[bid * 12 + k * 3 + 2] = val[2]


@wp.kernel
def abd_scatter_flat_to_proxy_kernel(
    flat_vec: wp.array(dtype=wp.float64),
    proxy_idx: wp.array(dtype=vec4i),
    vertex_vec: wp.array(dtype=vec3d),
    n_bodies: int,
):
    """Scatter flat f64 array back to vertex-space vec3d at proxy vertices."""
    bid = wp.tid()
    if bid >= n_bodies:
        return
    pidx = proxy_idx[bid]
    for k in range(4):
        if k == 0:
            v = pidx[0]
        elif k == 1:
            v = pidx[1]
        elif k == 2:
            v = pidx[2]
        else:
            v = pidx[3]
        vertex_vec[v] = vec3d(
            flat_vec[bid * 12 + k * 3 + 0],
            flat_vec[bid * 12 + k * 3 + 1],
            flat_vec[bid * 12 + k * 3 + 2],
        )


@wp.kernel
def abd_extract_free_submatrix_kernel(
    full_H: wp.array(dtype=wp.float64),
    free_H: wp.array(dtype=wp.float64),
    free_body_indices: wp.array(dtype=wp.int32),
    n_total: wp.int32,
    n_free: wp.int32,
):
    """Extract free-body submatrix from total-body full reduced matrix.

    full_H: flat (n_total*n_total*144) total-body matrix
    free_H: flat (n_free*n_free*144) free-body matrix (output)
    Thread per free-body pair: dim = n_free * n_free
    """
    tid = wp.tid()
    fi = tid / n_free
    fj = tid - fi * n_free
    if fi >= n_free or fj >= n_free:
        return
    bi = free_body_indices[fi]
    bj = free_body_indices[fj]
    src_base = (bi * n_total + bj) * 144
    dst_base = (fi * n_free + fj) * 144
    for k in range(144):
        free_H[dst_base + k] = full_H[src_base + k]


# ─────────────────────────────────────────────────────────────────
# CSR redirect kernels: accumulate J^T*H*J into block-CSR
# ─────────────────────────────────────────────────────────────────

@wp.func
def _accum_JtDJ_to_csr(
    csr_flat: wp.array(dtype=wp.float64),
    csr_lookup: wp.array(dtype=wp.int32),
    body_to_free: wp.array(dtype=wp.int32),
    bi: int,
    bj: int,
    n_free: int,
    ri: vec3d,
    rj: vec3d,
    D: mat33d,
):
    """Accumulate J_vi^T * D_3x3 * J_vj to CSR flat buffer.

    csr_flat: flat float64 array, nnz * 144 entries.
    csr_lookup: dense lookup, lookup[fi * n_free + fj] = csr_value_index.
    body_to_free: total body index -> free body index (-1 if fixed).
    Layout per CSR entry: csr_flat[idx * 144 + row * 12 + col].
    """
    fi = body_to_free[bi]
    fj = body_to_free[bj]
    if fi < 0 or fj < 0:
        return
    idx = csr_lookup[fi * n_free + fj]
    if idx < 0:
        return
    base = idx * 144
    for a in range(3):
        for b in range(3):
            dab = D[a, b]
            for k in range(3):
                rik = ri[k]
                for l in range(3):
                    wp.atomic_add(csr_flat, base + (a * 3 + k) * 12 + (b * 3 + l), dab * rik * rj[l])
    for a in range(3):
        for k in range(3):
            rik = ri[k]
            for l in range(3):
                wp.atomic_add(csr_flat, base + (a * 3 + k) * 12 + (9 + l), rik * D[a, l])
    for b in range(3):
        for k in range(3):
            dkb = D[k, b]
            for l in range(3):
                wp.atomic_add(csr_flat, base + (9 + k) * 12 + (b * 3 + l), dkb * rj[l])
    for k in range(3):
        for l in range(3):
            wp.atomic_add(csr_flat, base + (9 + k) * 12 + (9 + l), D[k, l])


@wp.kernel
def abd_pt_csr_redirect_kernel(
    cached_H: wp.array(dtype=mat1212d),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    surf_tris: wp.array(dtype=vec3i),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    csr_flat: wp.array(dtype=wp.float64),
    csr_lookup: wp.array(dtype=wp.int32),
    body_to_free: wp.array(dtype=wp.int32),
    n_free: int,
    n_candidates: int,
):
    """Redirect PT barrier/friction Hessian to block-CSR (ABD pairs only)."""
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if pt_active[cid] == 0:
        return

    pair = pt_candidates[cid]
    tri = surf_tris[pair[1]]
    sv0 = pair[0]; sv1 = tri[0]; sv2 = tri[1]; sv3 = tri[2]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]
    bid2 = particle_affine[sv2]; bid3 = particle_affine[sv3]
    H = cached_H[cid]

    for si in range(4):
        if si == 0:
            vi_s = sv0; bid_i = bid0
        elif si == 1:
            vi_s = sv1; bid_i = bid1
        elif si == 2:
            vi_s = sv2; bid_i = bid2
        else:
            vi_s = sv3; bid_i = bid3
        if bid_i < 0:
            continue
        ri = rest_pos[vi_s]
        for sj in range(4):
            if sj == 0:
                vj_s = sv0; bid_j = bid0
            elif sj == 1:
                vj_s = sv1; bid_j = bid1
            elif sj == 2:
                vj_s = sv2; bid_j = bid2
            else:
                vj_s = sv3; bid_j = bid3
            if bid_j < 0:
                continue
            rj = rest_pos[vj_s]
            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]
            _accum_JtDJ_to_csr(csr_flat, csr_lookup, body_to_free,
                               bid_i, bid_j, n_free, ri, rj, D)


@wp.kernel
def abd_ee_csr_redirect_kernel(
    cached_H: wp.array(dtype=mat1212d),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    csr_flat: wp.array(dtype=wp.float64),
    csr_lookup: wp.array(dtype=wp.int32),
    body_to_free: wp.array(dtype=wp.int32),
    n_free: int,
    n_candidates: int,
):
    """Redirect EE barrier/friction Hessian to block-CSR (ABD pairs only)."""
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if ee_active[cid] == 0:
        return

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]; eb = surf_edges[pair[1]]
    sv0 = ea[0]; sv1 = ea[1]; sv2 = eb[0]; sv3 = eb[1]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]
    bid2 = particle_affine[sv2]; bid3 = particle_affine[sv3]
    H = cached_H[cid]

    for si in range(4):
        if si == 0:
            vi_s = sv0; bid_i = bid0
        elif si == 1:
            vi_s = sv1; bid_i = bid1
        elif si == 2:
            vi_s = sv2; bid_i = bid2
        else:
            vi_s = sv3; bid_i = bid3
        if bid_i < 0:
            continue
        ri = rest_pos[vi_s]
        for sj in range(4):
            if sj == 0:
                vj_s = sv0; bid_j = bid0
            elif sj == 1:
                vj_s = sv1; bid_j = bid1
            elif sj == 2:
                vj_s = sv2; bid_j = bid2
            else:
                vj_s = sv3; bid_j = bid3
            if bid_j < 0:
                continue
            rj = rest_pos[vj_s]
            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]
            _accum_JtDJ_to_csr(csr_flat, csr_lookup, body_to_free,
                               bid_i, bid_j, n_free, ri, rj, D)


@wp.kernel
def abd_pe_csr_redirect_kernel(
    cached_H: wp.array(dtype=mat99d),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    csr_flat: wp.array(dtype=wp.float64),
    csr_lookup: wp.array(dtype=wp.int32),
    body_to_free: wp.array(dtype=wp.int32),
    n_free: int,
    n_candidates: int,
):
    """Redirect PE barrier/friction Hessian to block-CSR (ABD pairs only)."""
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if pe_active[cid] == 0:
        return

    pair = pe_candidates[cid]
    edge = surf_edges[pair[1]]
    sv0 = pair[0]; sv1 = edge[0]; sv2 = edge[1]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]; bid2 = particle_affine[sv2]
    H = cached_H[cid]

    for si in range(3):
        if si == 0:
            vi_s = sv0; bid_i = bid0
        elif si == 1:
            vi_s = sv1; bid_i = bid1
        else:
            vi_s = sv2; bid_i = bid2
        if bid_i < 0:
            continue
        ri = rest_pos[vi_s]
        for sj in range(3):
            if sj == 0:
                vj_s = sv0; bid_j = bid0
            elif sj == 1:
                vj_s = sv1; bid_j = bid1
            else:
                vj_s = sv2; bid_j = bid2
            if bid_j < 0:
                continue
            rj = rest_pos[vj_s]
            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]
            _accum_JtDJ_to_csr(csr_flat, csr_lookup, body_to_free,
                               bid_i, bid_j, n_free, ri, rj, D)


@wp.kernel
def abd_pp_csr_redirect_kernel(
    cached_H: wp.array(dtype=mat66d),
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    csr_flat: wp.array(dtype=wp.float64),
    csr_lookup: wp.array(dtype=wp.int32),
    body_to_free: wp.array(dtype=wp.int32),
    n_free: int,
    n_candidates: int,
):
    """Redirect PP barrier/friction Hessian to block-CSR (ABD pairs only)."""
    cid = wp.tid()
    if cid >= n_candidates:
        return
    if pp_active[cid] == 0:
        return

    pair = pp_candidates[cid]
    sv0 = pair[0]; sv1 = pair[1]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]
    H = cached_H[cid]

    for si in range(2):
        if si == 0:
            vi_s = sv0; bid_i = bid0
        else:
            vi_s = sv1; bid_i = bid1
        if bid_i < 0:
            continue
        ri = rest_pos[vi_s]
        for sj in range(2):
            if sj == 0:
                vj_s = sv0; bid_j = bid0
            else:
                vj_s = sv1; bid_j = bid1
            if bid_j < 0:
                continue
            rj = rest_pos[vj_s]
            D = mat33d()
            for a in range(3):
                for b in range(3):
                    D[a, b] = H[si * 3 + a, sj * 3 + b]
            _accum_JtDJ_to_csr(csr_flat, csr_lookup, body_to_free,
                               bid_i, bid_j, n_free, ri, rj, D)


# ─────────────────────────────────────────────────────────────────
# GPU barrier pair scanning kernels
# ─────────────────────────────────────────────────────────────────

@wp.func
def _mark_abd_pair(
    bitmap: wp.array(dtype=wp.int32),
    body_to_free: wp.array(dtype=wp.int32),
    n_free: int,
    bid_i: int,
    bid_j: int,
):
    """Mark (fi, fj) in bitmap if both are free ABD bodies and different."""
    if bid_i < 0 or bid_j < 0:
        return
    fi = body_to_free[bid_i]
    fj = body_to_free[bid_j]
    if fi < 0 or fj < 0 or fi == fj:
        return
    wp.atomic_max(bitmap, fi * n_free + fj, 1)
    wp.atomic_max(bitmap, fj * n_free + fi, 1)


@wp.kernel
def abd_scan_pt_pairs_kernel(
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    surf_tris: wp.array(dtype=vec3i),
    particle_affine: wp.array(dtype=wp.int32),
    body_to_free: wp.array(dtype=wp.int32),
    bitmap: wp.array(dtype=wp.int32),
    n_free: int,
    n_cands: int,
):
    """Scan PT contacts for ABD body pairs, mark in bitmap."""
    cid = wp.tid()
    if cid >= n_cands:
        return
    if pt_active[cid] == 0:
        return
    pair = pt_candidates[cid]
    tri = surf_tris[pair[1]]
    bids_0 = particle_affine[pair[0]]
    bids_1 = particle_affine[tri[0]]
    bids_2 = particle_affine[tri[1]]
    bids_3 = particle_affine[tri[2]]
    # Mark all distinct ABD body pairs
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_0, bids_1)
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_0, bids_2)
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_0, bids_3)
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_1, bids_2)
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_1, bids_3)
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_2, bids_3)


@wp.kernel
def abd_scan_ee_pairs_kernel(
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    particle_affine: wp.array(dtype=wp.int32),
    body_to_free: wp.array(dtype=wp.int32),
    bitmap: wp.array(dtype=wp.int32),
    n_free: int,
    n_cands: int,
):
    """Scan EE contacts for ABD body pairs, mark in bitmap."""
    cid = wp.tid()
    if cid >= n_cands:
        return
    if ee_active[cid] == 0:
        return
    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]
    bids_0 = particle_affine[ea[0]]
    bids_1 = particle_affine[ea[1]]
    bids_2 = particle_affine[eb[0]]
    bids_3 = particle_affine[eb[1]]
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_0, bids_1)
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_0, bids_2)
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_0, bids_3)
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_1, bids_2)
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_1, bids_3)
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_2, bids_3)


@wp.kernel
def abd_scan_pe_pairs_kernel(
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    particle_affine: wp.array(dtype=wp.int32),
    body_to_free: wp.array(dtype=wp.int32),
    bitmap: wp.array(dtype=wp.int32),
    n_free: int,
    n_cands: int,
):
    """Scan PE contacts for ABD body pairs, mark in bitmap."""
    cid = wp.tid()
    if cid >= n_cands:
        return
    if pe_active[cid] == 0:
        return
    pair = pe_candidates[cid]
    edge = surf_edges[pair[1]]
    bids_0 = particle_affine[pair[0]]
    bids_1 = particle_affine[edge[0]]
    bids_2 = particle_affine[edge[1]]
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_0, bids_1)
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_0, bids_2)
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_1, bids_2)


@wp.kernel
def abd_scan_pp_pairs_kernel(
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    particle_affine: wp.array(dtype=wp.int32),
    body_to_free: wp.array(dtype=wp.int32),
    bitmap: wp.array(dtype=wp.int32),
    n_free: int,
    n_cands: int,
):
    """Scan PP contacts for ABD body pairs, mark in bitmap."""
    cid = wp.tid()
    if cid >= n_cands:
        return
    if pp_active[cid] == 0:
        return
    pair = pp_candidates[cid]
    bids_0 = particle_affine[pair[0]]
    bids_1 = particle_affine[pair[1]]
    _mark_abd_pair(bitmap, body_to_free, n_free, bids_0, bids_1)


@wp.kernel
def abd_add_csr_flat_to_values_kernel(
    csr_flat: wp.array(dtype=wp.float64),
    csr_values: wp.array(dtype=mat1212d),
    nnz: int,
):
    """Add flat barrier accumulation buffer to CSR mat12d values."""
    tid = wp.tid()
    if tid >= nnz:
        return
    base = tid * 144
    H = csr_values[tid]
    for r in range(12):
        for c in range(12):
            H[r, c] = H[r, c] + csr_flat[base + r * 12 + c]
    csr_values[tid] = H


@wp.kernel
def abd_symmetrize_csr_kernel(
    csr_flat: wp.array(dtype=wp.float64),
    csr_offsets: wp.array(dtype=wp.int32),
    csr_columns: wp.array(dtype=wp.int32),
    csr_lookup: wp.array(dtype=wp.int32),
    n_free: int,
):
    """Symmetrize CSR barrier values: for each (i,j) with j>i, average with (j,i)^T."""
    i = wp.tid()
    if i >= n_free:
        return
    start = csr_offsets[i]
    end = csr_offsets[i + 1]
    for idx in range(start, end):
        j = csr_columns[idx]
        if j <= i:
            continue
        jdx = csr_lookup[j * n_free + i]
        if jdx < 0:
            continue
        base_ij = idx * 144
        base_ji = jdx * 144
        for r in range(12):
            for c in range(12):
                a = csr_flat[base_ij + r * 12 + c]
                b = csr_flat[base_ji + c * 12 + r]
                avg = (a + b) * wp.float64(0.5)
                csr_flat[base_ij + r * 12 + c] = avg
                csr_flat[base_ji + c * 12 + r] = avg
