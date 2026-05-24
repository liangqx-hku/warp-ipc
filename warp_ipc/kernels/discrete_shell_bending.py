"""
Discrete Shell Bending (DSB) GPU kernels.

Bending energy for shell/cloth using dihedral angle formulation.
Each interior edge (shared by two triangles) forms a 4-node hinge stencil.

Energy density (per hinge):
    E = kappa * L0 * (theta - theta_bar)^2 / h_bar
Total energy: E * V_bar * dt^2

Reference: py_ipc/constitutions/discrete_shell_bending.py
Reference: LibUIPC src/backends/cuda/finite_element/constitutions/discrete_shell_bending.cu
"""

import warp as wp
from ..core.types import vec3d, vec4i, vec12d, mat33d, mat1212d
from .distance_hessian import _make_spd_12x12

_ZERO = wp.constant(wp.float64(0.0))
_HALF = wp.constant(wp.float64(0.5))
_ONE = wp.constant(wp.float64(1.0))
_TWO = wp.constant(wp.float64(2.0))
_EPS = wp.constant(wp.float64(1.0e-30))


# ── Dihedral angle ──

@wp.func
def _dihedral_angle(v0: vec3d, v1: vec3d, v2: vec3d, v3: vec3d) -> wp.float64:
    """Dihedral angle between triangles (v0,v1,v2) and (v3,v2,v1).
    v0,v3 opposite vertices; (v1,v2) shared edge."""
    n1 = wp.cross(v1 - v0, v2 - v0)
    n2 = wp.cross(v2 - v3, v1 - v3)

    n1_norm = wp.length(n1)
    n2_norm = wp.length(n2)

    if n1_norm < _EPS or n2_norm < _EPS:
        return _ZERO

    cos_theta = wp.clamp(wp.dot(n1, n2) / (n1_norm * n2_norm), wp.float64(-1.0), _ONE)
    theta = wp.acos(cos_theta)

    if wp.dot(wp.cross(n2, n1), v1 - v2) < _ZERO:
        theta = _ZERO - theta

    return theta


# ── Dihedral angle gradient (12-vector) ──

@wp.func
def _dihedral_angle_gradient(v0: vec3d, v1: vec3d, v2: vec3d, v3: vec3d) -> vec12d:
    """Gradient of dihedral angle w.r.t. [v0, v1, v2, v3]."""
    e0 = v2 - v1
    e1 = v0 - v1
    e2 = v3 - v1
    e3 = v0 - v2
    e4 = v3 - v2

    n1 = wp.cross(e0, e1)
    n2 = wp.cross(e2, e0)

    n1_sq = wp.dot(n1, n1)
    n2_sq = wp.dot(n2, n2)
    e0_norm = wp.length(e0)

    grad = vec12d()
    if n1_sq < _EPS or n2_sq < _EPS or e0_norm < _EPS:
        return grad

    # v0
    c = _ZERO - e0_norm / n1_sq
    grad[0] = c * n1[0]; grad[1] = c * n1[1]; grad[2] = c * n1[2]

    # v1
    d_e0_e3 = wp.dot(e0, e3)
    d_e0_e4 = wp.dot(e0, e4)
    for i in range(3):
        grad[3 + i] = (_ZERO - d_e0_e3 / (e0_norm * n1_sq)) * n1[i] + (_ZERO - d_e0_e4 / (e0_norm * n2_sq)) * n2[i]

    # v2
    d_e0_e1 = wp.dot(e0, e1)
    d_e0_e2 = wp.dot(e0, e2)
    for i in range(3):
        grad[6 + i] = (d_e0_e1 / (e0_norm * n1_sq)) * n1[i] + (d_e0_e2 / (e0_norm * n2_sq)) * n2[i]

    # v3
    c3 = _ZERO - e0_norm / n2_sq
    grad[9] = c3 * n2[0]; grad[10] = c3 * n2[1]; grad[11] = c3 * n2[2]

    return grad


# ── mHat helper for Hessian ──

@wp.func
def _compute_m_hat(xp: vec3d, xe0: vec3d, xe1: vec3d) -> vec3d:
    e = xe1 - xe0
    e_sq = wp.dot(e, e)
    if e_sq < _EPS:
        return vec3d(_ZERO, _ZERO, _ZERO)
    proj = xe0 + wp.dot(xp - xe0, e) / e_sq * e - xp
    norm = wp.length(proj)
    if norm < _EPS:
        return vec3d(_ZERO, _ZERO, _ZERO)
    return proj / norm


# ── Dihedral angle Hessian (12x12) ──

@wp.func
def _dihedral_angle_hessian(v0: vec3d, v1: vec3d, v2: vec3d, v3: vec3d) -> mat1212d:
    """Full 12x12 Hessian of dihedral angle."""
    e0 = v2 - v1; e1 = v0 - v1; e2 = v3 - v1; e3 = v0 - v2; e4 = v3 - v2

    n1 = wp.cross(e0, e1)
    n2 = wp.cross(e2, e0)
    n1norm = wp.length(n1)
    n2norm = wp.length(n2)
    e0_norm = wp.length(e0)

    H = mat1212d()
    if n1norm < _EPS or n2norm < _EPS or e0_norm < _EPS:
        return H

    n1_sq = wp.dot(n1, n1)
    n2_sq = wp.dot(n2, n2)

    mHat1 = _compute_m_hat(v2, v1, v0)
    mHat2 = _compute_m_hat(v2, v1, v3)
    mHat3 = _compute_m_hat(v1, v2, v0)
    mHat4 = _compute_m_hat(v1, v2, v3)
    mHat01 = _compute_m_hat(v0, v1, v2)
    mHat02 = _compute_m_hat(v3, v1, v2)

    norm_e1 = wp.length(e1); norm_e2 = wp.length(e2)
    norm_e3 = wp.length(e3); norm_e4 = wp.length(e4)

    cosalpha1 = _ZERO; cosalpha2 = _ZERO; cosalpha3 = _ZERO; cosalpha4 = _ZERO
    if e0_norm * norm_e1 > _EPS:
        cosalpha1 = wp.dot(e0, e1) / (e0_norm * norm_e1)
    if e0_norm * norm_e2 > _EPS:
        cosalpha2 = wp.dot(e0, e2) / (e0_norm * norm_e2)
    if e0_norm * norm_e3 > _EPS:
        cosalpha3 = _ZERO - wp.dot(e0, e3) / (e0_norm * norm_e3)
    if e0_norm * norm_e4 > _EPS:
        cosalpha4 = _ZERO - wp.dot(e0, e4) / (e0_norm * norm_e4)

    h1 = n1norm / norm_e1 if norm_e1 > _EPS else _ONE
    h2 = n2norm / norm_e2 if norm_e2 > _EPS else _ONE
    h3 = n1norm / norm_e3 if norm_e3 > _EPS else _ONE
    h4 = n2norm / norm_e4 if norm_e4 > _EPS else _ONE
    h01 = n1norm / e0_norm
    h02 = n2norm / e0_norm

    # Build H using the Rusinkiewicz formulation
    # Helper: outer product contribution to specific 3x3 block
    for i in range(3):
        for j in range(3):
            # N1_01 = outer(n1, mHat01) / (h01*h01*n1norm)
            N1_01 = n1[i] * mHat01[j] / (h01 * h01 * n1norm)
            N1_3  = n1[i] * mHat3[j]  / (h01 * h3  * n1norm)
            N1_1  = n1[i] * mHat1[j]  / (h01 * h1  * n1norm)
            N2_4  = n2[i] * mHat4[j]  / (h02 * h4  * n2norm)
            N2_2  = n2[i] * mHat2[j]  / (h02 * h2  * n2norm)
            N2_02 = n2[i] * mHat02[j] / (h02 * h02 * n2norm)

            M3_01_1 = cosalpha3 / (h3 * h01 * n1norm) * mHat01[i] * n1[j]
            M1_01_1 = cosalpha1 / (h1 * h01 * n1norm) * mHat01[i] * n1[j]
            M1_1_1  = cosalpha1 / (h1 * h1  * n1norm) * mHat1[i]  * n1[j]
            M3_3_1  = cosalpha3 / (h3 * h3  * n1norm) * mHat3[i]  * n1[j]
            M3_1_1  = cosalpha3 / (h3 * h1  * n1norm) * mHat1[i]  * n1[j]
            M1_3_1  = cosalpha1 / (h1 * h3  * n1norm) * mHat3[i]  * n1[j]
            M4_02_2 = cosalpha4 / (h4 * h02 * n2norm) * mHat02[i] * n2[j]
            M2_02_2 = cosalpha2 / (h2 * h02 * n2norm) * mHat02[i] * n2[j]
            M4_4_2  = cosalpha4 / (h4 * h4  * n2norm) * mHat4[i]  * n2[j]
            M2_4_2  = cosalpha2 / (h2 * h4  * n2norm) * mHat4[i]  * n2[j]
            M4_2_2  = cosalpha4 / (h4 * h2  * n2norm) * mHat2[i]  * n2[j]
            M2_2_2  = cosalpha2 / (h2 * h2  * n2norm) * mHat2[i]  * n2[j]
            B1 = n1[i] * mHat01[j] / (e0_norm * e0_norm * n1norm)
            B2 = n2[i] * mHat02[j] / (e0_norm * e0_norm * n2norm)

            # (0,0) block
            H[i, j] = _ZERO - (N1_01 + n1[j] * mHat01[i] / (h01 * h01 * n1norm))

            # (1,0) block
            H[3 + i, j] = M3_01_1 - N1_3
            H[j, 3 + i] = H[3 + i, j]  # symmetric

            # (2,0) block
            H[6 + i, j] = M1_01_1 - N1_1
            H[j, 6 + i] = H[6 + i, j]

            # (3,0) block = 0
            H[9 + i, j] = _ZERO
            H[j, 9 + i] = _ZERO

            # (1,1) block
            H[3 + i, 3 + j] = M3_3_1 + cosalpha3 / (h3 * h3 * n1norm) * mHat3[j] * n1[i] - B1 + M4_4_2 + cosalpha4 / (h4 * h4 * n2norm) * mHat4[j] * n2[i] - B2

            # (1,2) block
            H[3 + i, 6 + j] = M3_1_1 + cosalpha1 / (h1 * h3 * n1norm) * mHat3[j] * n1[i] + B1 + M4_2_2 + cosalpha2 / (h2 * h4 * n2norm) * mHat4[j] * n2[i] + B2
            H[6 + j, 3 + i] = H[3 + i, 6 + j]

            # (1,3) block
            H[3 + i, 9 + j] = M4_02_2 - N2_4
            H[9 + j, 3 + i] = H[3 + i, 9 + j]

            # (2,2) block
            H[6 + i, 6 + j] = M1_1_1 + cosalpha1 / (h1 * h1 * n1norm) * mHat1[j] * n1[i] - B1 + M2_2_2 + cosalpha2 / (h2 * h2 * n2norm) * mHat2[j] * n2[i] - B2

            # (2,3) block
            H[6 + i, 9 + j] = M2_02_2 - N2_2
            H[9 + j, 6 + i] = H[6 + i, 9 + j]

            # (3,3) block
            H[9 + i, 9 + j] = _ZERO - (N2_02 + n2[j] * mHat02[i] / (h02 * h02 * n2norm))

    return H


# ═══════════════════════════════════════════════════════════════════
# Element-level kernels
# ═══════════════════════════════════════════════════════════════════

@wp.kernel
def eval_dsb_energy_kernel(
    positions: wp.array(dtype=vec3d),
    hinge_indices: wp.array(dtype=vec4i),
    hinge_rest_length: wp.array(dtype=wp.float64),
    hinge_h_bar: wp.array(dtype=wp.float64),
    hinge_theta_bar: wp.array(dtype=wp.float64),
    hinge_V_bar: wp.array(dtype=wp.float64),
    hinge_kappa: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    energy_out: wp.array(dtype=wp.float64),
):
    tid = wp.tid()
    idx = hinge_indices[tid]
    v0 = positions[idx[0]]; v1 = positions[idx[1]]
    v2 = positions[idx[2]]; v3 = positions[idx[3]]

    theta = _dihedral_angle(v0, v1, v2, v3)
    diff = theta - hinge_theta_bar[tid]
    L0 = hinge_rest_length[tid]
    h_bar = hinge_h_bar[tid]
    kappa = hinge_kappa[tid]

    E = kappa * L0 * diff * diff / h_bar
    energy_out[tid] = E * hinge_V_bar[tid] * dt_sq


@wp.kernel
def eval_dsb_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    hinge_indices: wp.array(dtype=vec4i),
    hinge_rest_length: wp.array(dtype=wp.float64),
    hinge_h_bar: wp.array(dtype=wp.float64),
    hinge_theta_bar: wp.array(dtype=wp.float64),
    hinge_V_bar: wp.array(dtype=wp.float64),
    hinge_kappa: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    gradient: wp.array(dtype=vec3d),
):
    tid = wp.tid()
    idx = hinge_indices[tid]
    v0 = positions[idx[0]]; v1 = positions[idx[1]]
    v2 = positions[idx[2]]; v3 = positions[idx[3]]

    theta = _dihedral_angle(v0, v1, v2, v3)
    diff = theta - hinge_theta_bar[tid]
    L0 = hinge_rest_length[tid]
    h_bar = hinge_h_bar[tid]
    kappa = hinge_kappa[tid]
    V_bar = hinge_V_bar[tid]

    dEdtheta = kappa * L0 * _TWO * diff / h_bar
    dthetadx = _dihedral_angle_gradient(v0, v1, v2, v3)

    scale = dEdtheta * V_bar * dt_sq
    wp.atomic_add(gradient, idx[0], vec3d(dthetadx[0] * scale, dthetadx[1] * scale, dthetadx[2] * scale))
    wp.atomic_add(gradient, idx[1], vec3d(dthetadx[3] * scale, dthetadx[4] * scale, dthetadx[5] * scale))
    wp.atomic_add(gradient, idx[2], vec3d(dthetadx[6] * scale, dthetadx[7] * scale, dthetadx[8] * scale))
    wp.atomic_add(gradient, idx[3], vec3d(dthetadx[9] * scale, dthetadx[10] * scale, dthetadx[11] * scale))


@wp.kernel
def dsb_hessian_matvec_kernel(
    positions: wp.array(dtype=vec3d),
    hinge_indices: wp.array(dtype=vec4i),
    hinge_rest_length: wp.array(dtype=wp.float64),
    hinge_h_bar: wp.array(dtype=wp.float64),
    hinge_theta_bar: wp.array(dtype=wp.float64),
    hinge_V_bar: wp.array(dtype=wp.float64),
    hinge_kappa: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Hessian-vector product for DSB using full Hessian + SPD projection.

    Full Hessian: H = ddE/dθ² * ∇θ⊗∇θ + dE/dθ * ∇²θ
    Matches libuipc discrete_shell_bending_function.h:106 + make_spd().
    """
    tid = wp.tid()
    idx = hinge_indices[tid]
    v0 = positions[idx[0]]; v1 = positions[idx[1]]
    v2 = positions[idx[2]]; v3 = positions[idx[3]]

    L0 = hinge_rest_length[tid]
    h_bar = hinge_h_bar[tid]
    kappa = hinge_kappa[tid]
    V_bar = hinge_V_bar[tid]

    theta = _dihedral_angle(v0, v1, v2, v3)
    diff = theta - hinge_theta_bar[tid]
    dEdtheta = kappa * L0 * _TWO * diff / h_bar
    ddEddtheta = kappa * L0 * _TWO / h_bar

    dthetadx = _dihedral_angle_gradient(v0, v1, v2, v3)
    ddthetaddx = _dihedral_angle_hessian(v0, v1, v2, v3)

    scale = V_bar * dt_sq

    # Full Hessian: H = ddEddtheta * ∇θ⊗∇θ + dEdtheta * ∇²θ
    H = mat1212d()
    for i in range(12):
        for j in range(12):
            H[i, j] = (ddEddtheta * dthetadx[i] * dthetadx[j] + dEdtheta * ddthetaddx[i, j]) * scale

    # SPD projection via Jacobi EVD
    H = _make_spd_12x12(H)

    # Gather p
    p0 = p_vec[idx[0]]; p1 = p_vec[idx[1]]; p2 = p_vec[idx[2]]; p3 = p_vec[idx[3]]
    p_local = vec12d(
        p0[0], p0[1], p0[2], p1[0], p1[1], p1[2],
        p2[0], p2[1], p2[2], p3[0], p3[1], p3[2],
    )

    # Full Hessian matvec: Hp = H @ p
    Hp = vec12d()
    for i in range(12):
        val = _ZERO
        for j in range(12):
            val = val + H[i, j] * p_local[j]
        Hp[i] = val

    wp.atomic_add(Ap_vec, idx[0], vec3d(Hp[0], Hp[1], Hp[2]))
    wp.atomic_add(Ap_vec, idx[1], vec3d(Hp[3], Hp[4], Hp[5]))
    wp.atomic_add(Ap_vec, idx[2], vec3d(Hp[6], Hp[7], Hp[8]))
    wp.atomic_add(Ap_vec, idx[3], vec3d(Hp[9], Hp[10], Hp[11]))


@wp.kernel
def dsb_diagonal_kernel(
    positions: wp.array(dtype=vec3d),
    hinge_indices: wp.array(dtype=vec4i),
    hinge_rest_length: wp.array(dtype=wp.float64),
    hinge_h_bar: wp.array(dtype=wp.float64),
    hinge_theta_bar: wp.array(dtype=wp.float64),
    hinge_V_bar: wp.array(dtype=wp.float64),
    hinge_kappa: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    diag_out: wp.array(dtype=wp.float64),
):
    """Accumulate diagonal of DSB full Hessian + SPD (scalar per vertex) for preconditioner."""
    tid = wp.tid()
    idx = hinge_indices[tid]
    v0 = positions[idx[0]]; v1 = positions[idx[1]]
    v2 = positions[idx[2]]; v3 = positions[idx[3]]

    L0 = hinge_rest_length[tid]
    h_bar = hinge_h_bar[tid]
    kappa = hinge_kappa[tid]
    V_bar = hinge_V_bar[tid]

    theta = _dihedral_angle(v0, v1, v2, v3)
    diff = theta - hinge_theta_bar[tid]
    dEdtheta = kappa * L0 * _TWO * diff / h_bar
    ddEddtheta = kappa * L0 * _TWO / h_bar

    dthetadx = _dihedral_angle_gradient(v0, v1, v2, v3)
    ddthetaddx = _dihedral_angle_hessian(v0, v1, v2, v3)

    scale = V_bar * dt_sq

    # Full Hessian + SPD projection
    H = mat1212d()
    for i in range(12):
        for j in range(12):
            H[i, j] = (ddEddtheta * dthetadx[i] * dthetadx[j] + dEdtheta * ddthetaddx[i, j]) * scale

    H = _make_spd_12x12(H)

    # Extract diagonal
    for v in range(4):
        d = _ZERO
        for k in range(3):
            d = d + H[v * 3 + k, v * 3 + k]
        wp.atomic_add(diag_out, idx[v], d)


@wp.kernel
def dsb_hessian_scatter_kernel(
    positions: wp.array(dtype=vec3d),
    hinge_indices: wp.array(dtype=vec4i),
    hinge_rest_length: wp.array(dtype=wp.float64),
    hinge_h_bar: wp.array(dtype=wp.float64),
    hinge_theta_bar: wp.array(dtype=wp.float64),
    hinge_V_bar: wp.array(dtype=wp.float64),
    hinge_kappa: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    triplet_offset: wp.int32,
    triplet_values: wp.array(dtype=mat33d),
):
    """Scatter DSB full 12x12 Hessian + SPD projection into 16 mat33d triplet blocks.

    Full Hessian: H = ddE/dθ² * ∇θ⊗∇θ + dE/dθ * ∇²θ
    Matches libuipc discrete_shell_bending_function.h:106 + make_spd().
    """
    tid = wp.tid()
    idx = hinge_indices[tid]
    v0 = positions[idx[0]]; v1 = positions[idx[1]]
    v2 = positions[idx[2]]; v3 = positions[idx[3]]

    L0 = hinge_rest_length[tid]
    h_bar = hinge_h_bar[tid]
    kap = hinge_kappa[tid]
    V_bar = hinge_V_bar[tid]

    theta = _dihedral_angle(v0, v1, v2, v3)
    diff = theta - hinge_theta_bar[tid]
    dEdtheta = kap * L0 * _TWO * diff / h_bar
    ddEddtheta = kap * L0 * _TWO / h_bar

    dthetadx = _dihedral_angle_gradient(v0, v1, v2, v3)
    ddthetaddx = _dihedral_angle_hessian(v0, v1, v2, v3)

    scale = V_bar * dt_sq

    # Full Hessian: H = ddEddtheta * ∇θ⊗∇θ + dEdtheta * ∇²θ
    H = mat1212d()
    for i in range(12):
        for j in range(12):
            H[i, j] = (ddEddtheta * dthetadx[i] * dthetadx[j] + dEdtheta * ddthetaddx[i, j]) * scale

    # SPD projection via Jacobi EVD
    H = _make_spd_12x12(H)

    base = triplet_offset + tid * 16
    for bi in range(4):
        for bj in range(4):
            blk = mat33d()
            for r in range(3):
                for c in range(3):
                    blk[r, c] = H[bi * 3 + r, bj * 3 + c]
            triplet_values[base + bi * 4 + bj] = blk
