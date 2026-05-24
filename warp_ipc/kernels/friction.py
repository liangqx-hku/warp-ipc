"""
IPC friction kernels for vertex-halfplane contacts.

The friction model uses a C1 smooth approximation to Coulomb friction:
    E_f = mu * lambda_n * f0(||u_t||)

where:
- mu is the friction coefficient
- lambda_n is the (lagged) normal force from the barrier at the previous positions
- f0 is a smooth C1 mollifier: f0(x) approx x, f0(0)=0, f0'(0)=0
- u_t is the tangential relative displacement projected onto the tangent plane

The tangent displacement is mapped to a 2D space via:
    u_t = [e1 . (x - x_prev), e2 . (x - x_prev)]

where (e1, e2) is an orthonormal tangent basis perpendicular to the contact normal.

Reference: LibUIPC src/backends/cuda/contact_system/contact_models/
    - codim_ipc_contact_function.h  (f0, f1, f2, friction_energy, friction_gradient, friction_hessian)
    - ipc_vertex_half_plane_contact_function.h  (PH_friction_energy, PH_friction_gradient_hessian)
    - ipc_vertex_half_plane_frictional_contact.cu  (kernel launches, scaling)
"""

import warp as wp
from ..core.types import WP_FLOAT, vec2d, vec3d, mat22d, mat33d, mat32d
from .barrier import barrier_gradient

# Float64 constants
_ZERO = wp.constant(wp.float64(0.0))
_ONE = wp.constant(wp.float64(1.0))
_TWO = wp.constant(wp.float64(2.0))
_THREE = wp.constant(wp.float64(3.0))
_POINT_NINE = wp.constant(wp.float64(0.9))
_ONE_THIRD = wp.constant(wp.float64(1.0 / 3.0))
_EPS = wp.constant(wp.float64(1e-20))


# ─────────────────────────────────────────────────────────────────────
# Tangent basis
# ─────────────────────────────────────────────────────────────────────

@wp.func
def compute_tangent_basis_e1(N: vec3d) -> vec3d:
    """Compute first tangent vector from normal (matches libuipc compute_tan_basis).

    Uses UnitX as trial, falls back to UnitZ if nearly parallel.
    """
    # trial = (1,0,0)
    dot_trial = wp.abs(N[0])

    e1 = vec3d()
    if dot_trial > _POINT_NINE:
        # trial = (0,0,1), e1 = trial x N
        e1 = vec3d(
            _ZERO * N[0] - _ONE * N[1],
            _ONE * N[0] - _ZERO * N[2],
            _ZERO * N[2] - _ZERO * N[1],
        )
    else:
        # trial = (1,0,0), e1 = trial x N
        e1 = vec3d(
            _ZERO * N[2] - _ZERO * N[1],
            _ZERO * N[0] - _ONE * N[2],
            _ONE * N[1] - _ZERO * N[0],
        )

    # normalize
    e1_len = wp.sqrt(wp.dot(e1, e1) + _EPS)
    return e1 / e1_len


@wp.func
def compute_tangent_basis_e2(N: vec3d, e1: vec3d) -> vec3d:
    """Compute second tangent vector: e2 = N x e1."""
    return vec3d(
        N[1] * e1[2] - N[2] * e1[1],
        N[2] * e1[0] - N[0] * e1[2],
        N[0] * e1[1] - N[1] * e1[0],
    )


# ─────────────────────────────────────────────────────────────────────
# Tangential relative displacement
# ─────────────────────────────────────────────────────────────────────

@wp.func
def tangential_displacement(v: vec3d, v_prev: vec3d, e1: vec3d, e2: vec3d) -> vec2d:
    """Compute tangential relative displacement.

    TR = [e1 . (v - v_prev), e2 . (v - v_prev)]

    Matches libuipc sym::vertex_half_plane_distance::TR().
    """
    dv = v - v_prev
    return vec2d(wp.dot(e1, dv), wp.dot(e2, dv))


# ─────────────────────────────────────────────────────────────────────
# C1 smooth friction mollifier
# Reference: codim_ipc_contact_function.h :: f0, f1_div_rel_dx_norm, f2_term
# ─────────────────────────────────────────────────────────────────────

@wp.func
def smooth_f0(x2: wp.float64, eps_vh: wp.float64) -> wp.float64:
    """C1 clamped friction approximation.

    f0(x) = sqrt(x2)                                        if x2 >= eps_vh^2
    f0(x) = x2*(-sqrt(x2)/3 + eps_vh)/(eps_vh^2) + eps_vh/3   otherwise

    Args:
        x2: ||u_t||^2 (squared norm of tangential displacement)
        eps_vh: Mollifier threshold (eps_v * dt)

    Returns:
        Smooth approximation to ||u_t||
    """
    eps2 = eps_vh * eps_vh
    if x2 >= eps2:
        return wp.sqrt(x2)
    sqx = wp.sqrt(x2)
    return x2 * (eps_vh - sqx * _ONE_THIRD) / eps2 + eps_vh * _ONE_THIRD


@wp.func
def smooth_f1_div(x2: wp.float64, eps_vh: wp.float64) -> wp.float64:
    """f1 / ||u_t|| for friction gradient computation.

    f1_div = 1/sqrt(x2)                             if x2 >= eps_vh^2
    f1_div = (-sqrt(x2) + 2*eps_vh) / eps_vh^2      otherwise

    Args:
        x2: ||u_t||^2
        eps_vh: Mollifier threshold

    Returns:
        f0(||u||) / (||u|| * ||u||) term
    """
    eps2 = eps_vh * eps_vh
    if x2 >= eps2:
        return _ONE / wp.sqrt(x2)
    sqx = wp.sqrt(x2)
    if sqx > _EPS:
        return (_TWO * eps_vh - sqx) / eps2
    return _TWO / eps_vh


@wp.func
def smooth_f2_term(x2: wp.float64, eps_vh: wp.float64) -> wp.float64:
    """f2 term for friction Hessian computation.

    f2_term = -1 / eps_vh^2    (same for both regimes in C1 clamped friction)
    """
    return (_ZERO - _ONE) / (eps_vh * eps_vh)


# ─────────────────────────────────────────────────────────────────────
# Normal force from barrier (lagged)
# Reference: codim_ipc_contact_function.h :: normal_force
# ─────────────────────────────────────────────────────────────────────

@wp.func
def compute_normal_force(
    D: wp.float64,
    d_hat_sq: wp.float64,
    kappa_dt2: wp.float64,
) -> wp.float64:
    """Compute normal force magnitude from barrier gradient (standard IPC, no thickness).

    f = -dB/dd = -(dB/dD * 2d)  where d = sqrt(D)
    The result is positive for active contacts (D < d_hat_sq).
    """
    if D >= d_hat_sq or D <= _EPS:
        return _ZERO

    d = wp.sqrt(D)
    dBdD = barrier_gradient(D, d_hat_sq, kappa_dt2)
    dBdd = dBdD * _TWO * d
    return _ZERO - dBdd


@wp.func
def compute_normal_force_codim(
    D: wp.float64,
    d_hat: wp.float64,
    xi: wp.float64,
    kappa_dt2: wp.float64,
) -> wp.float64:
    """Compute normal force magnitude from codim-IPC barrier gradient.

    f = -dB/dd = -(dB/dD * 2d)
    Uses codim barrier with thickness xi.
    """
    x0 = xi * xi
    x1 = d_hat * d_hat + _TWO * d_hat * xi
    upper = x0 + x1
    D_shifted = D - x0
    if D >= upper or D_shifted <= _EPS:
        return _ZERO

    d = wp.sqrt(D)
    # dB/dD from codim barrier
    x2 = d_hat * d_hat
    x3 = d_hat * xi
    x4 = x2 + _TWO * x3
    diff = D - x0 - x4
    dBdD = kappa_dt2 * (_TWO * diff * wp.log(D_shifted / x4) + diff * diff / D_shifted) * (_ZERO - _ONE)
    dBdd = dBdD * _TWO * d
    return _ZERO - dBdd


# ─────────────────────────────────────────────────────────────────────
# Friction energy / gradient / Hessian in tangent space
# ─────────────────────────────────────────────────────────────────────

@wp.func
def friction_energy_2d(
    mu: wp.float64,
    lambda_n: wp.float64,
    eps_vh: wp.float64,
    tan_disp: vec2d,
) -> wp.float64:
    """Friction energy = mu * lambda_n * f0(||u_t||)."""
    x2 = wp.dot(tan_disp, tan_disp)
    f0_val = smooth_f0(x2, eps_vh)
    return mu * lambda_n * f0_val


@wp.func
def friction_gradient_2d(
    mu: wp.float64,
    lambda_n: wp.float64,
    eps_vh: wp.float64,
    tan_disp: vec2d,
) -> vec2d:
    """Friction gradient in 2D tangent space.

    G2 = mu * lambda_n * f1_div * u_t
    """
    x2 = wp.dot(tan_disp, tan_disp)
    f1_val = smooth_f1_div(x2, eps_vh)
    return mu * lambda_n * f1_val * tan_disp


@wp.func
def friction_hessian_2d(
    mu: wp.float64,
    lambda_n: wp.float64,
    eps_vh: wp.float64,
    tan_disp: vec2d,
) -> mat22d:
    """Friction Hessian in 2D tangent space with SPD projection.

    Three regimes:
    1. ||u||^2 >= eps^2: H = mu*lambda*f1_div/x2 * ubar*ubar^T  (rank-1, already SPD)
    2. ||u||^2 == 0:     H = mu*lambda*f1_div * I  (isotropic, already SPD)
    3. Otherwise:        H = f2/||u|| * u*u^T + f1*I, then SPD project, then *mu*lambda

    Reference: codim_ipc_contact_function.h :: friction_hessian
    """
    x2 = wp.dot(tan_disp, tan_disp)
    eps2 = eps_vh * eps_vh
    f1_val = smooth_f1_div(x2, eps_vh)

    H = mat22d()

    if x2 >= eps2:
        # Regime 1: no SPD projection needed
        # ubar = (-u[1], u[0])
        ubar = vec2d(_ZERO - tan_disp[1], tan_disp[0])
        scale = mu * lambda_n * f1_val / x2
        H = mat22d(
            scale * ubar[0] * ubar[0], scale * ubar[0] * ubar[1],
            scale * ubar[1] * ubar[0], scale * ubar[1] * ubar[1],
        )
    elif x2 < _EPS:
        # Regime 2: zero displacement, isotropic
        scale = mu * lambda_n * f1_val
        H = mat22d(scale, _ZERO, _ZERO, scale)
    else:
        # Regime 3: mollifier region — need SPD projection
        f2_val = smooth_f2_term(x2, eps_vh)
        rel_dx_norm = wp.sqrt(x2)

        # H = f2/||u|| * u*u^T + f1 * I
        outer_scale = f2_val / rel_dx_norm
        H = mat22d(
            outer_scale * tan_disp[0] * tan_disp[0] + f1_val,
            outer_scale * tan_disp[0] * tan_disp[1],
            outer_scale * tan_disp[1] * tan_disp[0],
            outer_scale * tan_disp[1] * tan_disp[1] + f1_val,
        )

        # SPD project 2x2 via eigendecomposition
        H = _make_spd_2x2(H)

        H = mat22d(
            mu * lambda_n * H[0, 0], mu * lambda_n * H[0, 1],
            mu * lambda_n * H[1, 0], mu * lambda_n * H[1, 1],
        )

    return H


@wp.func
def _make_spd_2x2(M: mat22d) -> mat22d:
    """Project a 2x2 symmetric matrix to SPD via eigendecomposition.

    For a 2x2 symmetric matrix [[a, b], [b, c]]:
    eigenvalues = ((a+c) +/- sqrt((a-c)^2 + 4b^2)) / 2
    """
    a = M[0, 0]
    b = M[0, 1]
    c = M[1, 1]

    trace = a + c
    diff = a - c
    disc = wp.sqrt(diff * diff + _TWO * _TWO * b * b)

    lam0 = (trace + disc) / _TWO
    lam1 = (trace - disc) / _TWO

    # Clamp eigenvalues to non-negative
    if lam0 < _ZERO:
        lam0 = _ZERO
    if lam1 < _ZERO:
        lam1 = _ZERO

    # Reconstruct from eigenvectors
    # If disc ~ 0, matrix is already scalar * I
    if disc < _EPS:
        return mat22d(lam0, _ZERO, _ZERO, lam0)

    # Eigenvector for lam0: (b, lam0 - a) normalized
    # (or (lam0 - c, b) also works)
    v0x = b
    v0y = lam0 - a
    v0_len = wp.sqrt(v0x * v0x + v0y * v0y)
    if v0_len < _EPS:
        v0x = _ONE
        v0y = _ZERO
    else:
        v0x = v0x / v0_len
        v0y = v0y / v0_len

    # v1 is perpendicular to v0
    v1x = _ZERO - v0y
    v1y = v0x

    # M_spd = lam0 * v0*v0^T + lam1 * v1*v1^T
    return mat22d(
        lam0 * v0x * v0x + lam1 * v1x * v1x,
        lam0 * v0x * v0y + lam1 * v1x * v1y,
        lam0 * v0y * v0x + lam1 * v1y * v1x,
        lam0 * v0y * v0y + lam1 * v1y * v1y,
    )


# ─────────────────────────────────────────────────────────────────────
# Map 2D friction to 3D via Jacobian J = [e1; e2] (2x3)
# G_3d = J^T * G_2d     (3x1 = 3x2 * 2x1)
# H_3d = J^T * H_2d * J (3x3 = 3x2 * 2x2 * 2x3)
# ─────────────────────────────────────────────────────────────────────

@wp.func
def _map_gradient_to_3d(G2: vec2d, e1: vec3d, e2: vec3d) -> vec3d:
    """Map 2D tangent gradient to 3D: G = e1*G2[0] + e2*G2[1]."""
    return G2[0] * e1 + G2[1] * e2


@wp.func
def _map_hessian_to_3d(H2: mat22d, e1: vec3d, e2: vec3d) -> mat33d:
    """Map 2D tangent Hessian to 3D: H = J^T * H2 * J where J = [e1; e2].

    J^T = [e1 | e2] (3x2 matrix with columns e1, e2)
    H2 is 2x2 symmetric
    Result is 3x3 symmetric.
    """
    # H2*J columns: col_k = H2 * [e1[k], e2[k]]
    # Then H3[i,k] = e1[i] * (H2*J)[0,k] + e2[i] * (H2*J)[1,k]
    H = mat33d()
    for i in range(3):
        for j in range(3):
            # H[i,j] = sum_a sum_b J^T[i,a] * H2[a,b] * J[b,j]
            #         = sum_a sum_b e_a[i] * H2[a,b] * e_b[j]
            val = (H2[0, 0] * e1[i] * e1[j]
                   + H2[0, 1] * e1[i] * e2[j]
                   + H2[1, 0] * e2[i] * e1[j]
                   + H2[1, 1] * e2[i] * e2[j])
            H[i, j] = val
    return H


# ─────────────────────────────────────────────────────────────────────
# Combined half-plane friction device functions
# ─────────────────────────────────────────────────────────────────────

@wp.func
def half_plane_distance_squared(v: vec3d, P: vec3d, N: vec3d) -> wp.float64:
    """D = (N . (v - P))^2."""
    d = wp.dot(N, v - P)
    return d * d


@wp.func
def hp_friction_energy(
    kappa_dt2: wp.float64,
    d_hat: wp.float64,
    xi: wp.float64,
    mu: wp.float64,
    eps_vh: wp.float64,
    prev_v: vec3d,
    v: vec3d,
    P: vec3d,
    N: vec3d,
) -> wp.float64:
    """Compute half-plane friction energy for one vertex (codim-IPC with thickness).

    Uses lagged normal force from previous positions.
    """
    prev_D = half_plane_distance_squared(prev_v, P, N)
    f = compute_normal_force_codim(prev_D, d_hat, xi, kappa_dt2)

    if f <= _EPS:
        return _ZERO

    e1 = compute_tangent_basis_e1(N)
    e2 = compute_tangent_basis_e2(N, e1)
    tan_dV = tangential_displacement(v, prev_v, e1, e2)

    return friction_energy_2d(mu, f, eps_vh, tan_dV)


@wp.func
def hp_friction_gradient(
    kappa_dt2: wp.float64,
    d_hat: wp.float64,
    xi: wp.float64,
    mu: wp.float64,
    eps_vh: wp.float64,
    prev_v: vec3d,
    v: vec3d,
    P: vec3d,
    N: vec3d,
) -> vec3d:
    """Compute half-plane friction gradient for one vertex (codim-IPC with thickness)."""
    prev_D = half_plane_distance_squared(prev_v, P, N)
    f = compute_normal_force_codim(prev_D, d_hat, xi, kappa_dt2)

    if f <= _EPS:
        return vec3d(_ZERO, _ZERO, _ZERO)

    e1 = compute_tangent_basis_e1(N)
    e2 = compute_tangent_basis_e2(N, e1)
    tan_dV = tangential_displacement(v, prev_v, e1, e2)

    G2 = friction_gradient_2d(mu, f, eps_vh, tan_dV)
    return _map_gradient_to_3d(G2, e1, e2)


@wp.func
def hp_friction_gradient_hessian(
    kappa_dt2: wp.float64,
    d_hat: wp.float64,
    xi: wp.float64,
    mu: wp.float64,
    eps_vh: wp.float64,
    prev_v: vec3d,
    v: vec3d,
    P: vec3d,
    N: vec3d,
) -> mat33d:
    """Compute half-plane friction Hessian for one vertex (codim-IPC with thickness)."""
    prev_D = half_plane_distance_squared(prev_v, P, N)
    f = compute_normal_force_codim(prev_D, d_hat, xi, kappa_dt2)

    if f <= _EPS:
        return mat33d()

    e1 = compute_tangent_basis_e1(N)
    e2 = compute_tangent_basis_e2(N, e1)
    tan_dV = tangential_displacement(v, prev_v, e1, e2)

    H2 = friction_hessian_2d(mu, f, eps_vh, tan_dV)
    return _map_hessian_to_3d(H2, e1, e2)


# ─────────────────────────────────────────────────────────────────────
# GPU Kernels for half-plane friction
# ─────────────────────────────────────────────────────────────────────

@wp.kernel
def eval_hp_friction_energy_kernel(
    contact_verts: wp.array(dtype=wp.int32),
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    plane_P: vec3d,
    plane_N: vec3d,
    d_hats: wp.array(dtype=wp.float64),
    kappa_dt2: wp.float64,
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    hp_element_id: wp.int32,
    eps_vh: wp.float64,
    # output
    energy: wp.array(dtype=wp.float64),
):
    """Evaluate friction energy for each vertex-halfplane contact (codim-IPC)."""
    tid = wp.tid()
    vi = contact_verts[tid]
    d_hat = d_hats[vi]
    v = positions[vi]
    prev_v = prev_positions[vi]
    xi = thicknesses[vi]  # half-plane has 0 thickness
    mu = contact_table_mu[contact_element_ids[vi] * n_contact_elements + hp_element_id]

    energy[tid] = hp_friction_energy(
        kappa_dt2, d_hat, xi, mu, eps_vh, prev_v, v, plane_P, plane_N,
    )


@wp.kernel
def eval_hp_friction_gradient_kernel(
    contact_verts: wp.array(dtype=wp.int32),
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    plane_P: vec3d,
    plane_N: vec3d,
    d_hats: wp.array(dtype=wp.float64),
    kappa_dt2: wp.float64,
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    hp_element_id: wp.int32,
    eps_vh: wp.float64,
    # output
    gradient: wp.array(dtype=vec3d),
):
    """Evaluate and scatter friction gradient for vertex-halfplane contacts (codim-IPC)."""
    tid = wp.tid()
    vi = contact_verts[tid]
    d_hat = d_hats[vi]
    v = positions[vi]
    prev_v = prev_positions[vi]
    xi = thicknesses[vi]
    mu = contact_table_mu[contact_element_ids[vi] * n_contact_elements + hp_element_id]

    G = hp_friction_gradient(
        kappa_dt2, d_hat, xi, mu, eps_vh, prev_v, v, plane_P, plane_N,
    )
    wp.atomic_add(gradient, vi, G)


@wp.kernel
def eval_hp_friction_hessian_kernel(
    contact_verts: wp.array(dtype=wp.int32),
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    plane_P: vec3d,
    plane_N: vec3d,
    d_hats: wp.array(dtype=wp.float64),
    kappa_dt2: wp.float64,
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    hp_element_id: wp.int32,
    eps_vh: wp.float64,
    # output: per-contact 3x3 Hessian diagonal blocks
    hessian_diag_rows: wp.array(dtype=wp.int32),
    hessian_diag_cols: wp.array(dtype=wp.int32),
    hessian_diag_values: wp.array(dtype=mat33d),
):
    """Evaluate friction Hessian for vertex-halfplane contacts (codim-IPC).

    Output is sparse triplets (row, col, mat33d) for BSR assembly.
    Each contact contributes a single diagonal block (vertex-vertex).
    The 3x3 Hessian is SPD-projected before output.
    """
    tid = wp.tid()
    vi = contact_verts[tid]
    d_hat = d_hats[vi]
    v = positions[vi]
    prev_v = prev_positions[vi]
    xi = thicknesses[vi]
    mu = contact_table_mu[contact_element_ids[vi] * n_contact_elements + hp_element_id]

    H = hp_friction_gradient_hessian(
        kappa_dt2, d_hat, xi, mu, eps_vh, prev_v, v, plane_P, plane_N,
    )

    # No SPD on 3x3: J^T * SPD(H2) * J is already PSD (matching libuipc)

    hessian_diag_rows[tid] = vi
    hessian_diag_cols[tid] = vi
    hessian_diag_values[tid] = H


@wp.func
def _make_spd_3x3(H: mat33d) -> mat33d:
    """Project a 3x3 symmetric matrix to SPD via Gershgorin diagonal shift."""
    min_lb = H[0, 0]
    for i in range(3):
        off_sum = _ZERO
        for j in range(3):
            if i != j:
                off_sum = off_sum + wp.abs(H[i, j])
        lb = H[i, i] - off_sum
        if lb < min_lb:
            min_lb = lb

    result = mat33d()
    shift = _ZERO
    if min_lb < _ZERO:
        shift = _ZERO - min_lb + _EPS
    for i in range(3):
        for j in range(3):
            result[i, j] = H[i, j]
        result[i, i] = result[i, i] + shift
    return result
