"""
Strain-Limiting Baraff-Witkin Shell (SLBWS) GPU kernels.

Anisotropic membrane energy for shell/cloth with strain limiting.
Reference: py_ipc/constitutions/baraff_witkin_shell.py
Reference: LibUIPC src/backends/cuda/finite_element/constitutions/strain_limiting_baraff_witkin_shell_2d.h

Energy density:
    E = stretchS * E_stretch + shearS * E_shear
    E_stretch = (sigma_u - 1)^2 + [sigma_u > 1]*strainRate*(sigma_u - 1)^3
              + (sigma_v - 1)^2 + [sigma_v > 1]*strainRate*(sigma_v - 1)^3
    E_shear   = I6^2

Total element energy: E * V * dt^2, where V = 2 * rest_area * thickness
"""

import warp as wp
from ..core.types import (
    vec3d, vec3i, vec6d, vec9d, mat22d, mat32d, mat33d, mat66d, mat99d,
)

_ZERO = wp.constant(wp.float64(0.0))
_HALF = wp.constant(wp.float64(0.5))
_ONE = wp.constant(wp.float64(1.0))
_TWO = wp.constant(wp.float64(2.0))
_THREE = wp.constant(wp.float64(3.0))
_1_5 = wp.constant(wp.float64(1.5))
_12 = wp.constant(wp.float64(12.0))
_EPS = wp.constant(wp.float64(1.0e-30))
_STRAIN_RATE = wp.constant(wp.float64(100.0))


# ── Deformation gradient F (3x2) ──

@wp.func
def _compute_F_shell(x0: vec3d, x1: vec3d, x2: vec3d, IB: mat22d) -> mat32d:
    """F = Ds @ IB, Ds = [x1-x0, x2-x0] (3x2)."""
    d0 = x1 - x0
    d1 = x2 - x0
    F = mat32d(
        d0[0] * IB[0, 0] + d1[0] * IB[1, 0],
        d0[0] * IB[0, 1] + d1[0] * IB[1, 1],
        d0[1] * IB[0, 0] + d1[1] * IB[1, 0],
        d0[1] * IB[0, 1] + d1[1] * IB[1, 1],
        d0[2] * IB[0, 0] + d1[2] * IB[1, 0],
        d0[2] * IB[0, 1] + d1[2] * IB[1, 1],
    )
    return F


# ── Energy ──

@wp.func
def _slbws_energy(F: mat32d, stretchS: wp.float64, shearS: wp.float64) -> wp.float64:
    # fu = F.col(0), fv = F.col(1)
    fu_x = F[0, 0]; fu_y = F[1, 0]; fu_z = F[2, 0]
    fv_x = F[0, 1]; fv_y = F[1, 1]; fv_z = F[2, 1]

    I5u = fu_x * fu_x + fu_y * fu_y + fu_z * fu_z
    I5v = fv_x * fv_x + fv_y * fv_y + fv_z * fv_z
    I6 = fu_x * fv_x + fu_y * fv_y + fu_z * fv_z

    sigma_u = wp.sqrt(wp.max(I5u, _EPS))
    sigma_v = wp.sqrt(wp.max(I5v, _EPS))

    E_stretch = (sigma_u - _ONE) * (sigma_u - _ONE) + (sigma_v - _ONE) * (sigma_v - _ONE)
    if sigma_u > _ONE:
        E_stretch = E_stretch + _STRAIN_RATE * (sigma_u - _ONE) * (sigma_u - _ONE) * (sigma_u - _ONE)
    if sigma_v > _ONE:
        E_stretch = E_stretch + _STRAIN_RATE * (sigma_v - _ONE) * (sigma_v - _ONE) * (sigma_v - _ONE)

    E_shear = I6 * I6

    return stretchS * E_stretch + shearS * E_shear


# ── Gradient dE/dF (6-vector: [dE/dF_col0; dE/dF_col1]) ──

@wp.func
def _slbws_gradient_F(F: mat32d, stretchS: wp.float64, shearS: wp.float64) -> vec6d:
    fu_x = F[0, 0]; fu_y = F[1, 0]; fu_z = F[2, 0]
    fv_x = F[0, 1]; fv_y = F[1, 1]; fv_z = F[2, 1]

    I5u = fu_x * fu_x + fu_y * fu_y + fu_z * fu_z
    I5v = fv_x * fv_x + fv_y * fv_y + fv_z * fv_z
    I6 = fu_x * fv_x + fu_y * fv_y + fu_z * fv_z

    sigma_u = wp.sqrt(wp.max(I5u, _EPS))
    sigma_v = wp.sqrt(wp.max(I5v, _EPS))

    ucoeff = _ONE - _ONE / sigma_u
    vcoeff = _ONE - _ONE / sigma_v
    if sigma_u > _ONE:
        ucoeff = ucoeff + _1_5 * _STRAIN_RATE * (sigma_u + _ONE / sigma_u - _TWO)
    if sigma_v > _ONE:
        vcoeff = vcoeff + _1_5 * _STRAIN_RATE * (sigma_v + _ONE / sigma_v - _TWO)

    # dE/dF = stretch part + shear part
    g = vec6d(
        stretchS * _TWO * ucoeff * fu_x + shearS * _TWO * I6 * fv_x,
        stretchS * _TWO * ucoeff * fu_y + shearS * _TWO * I6 * fv_y,
        stretchS * _TWO * ucoeff * fu_z + shearS * _TWO * I6 * fv_z,
        stretchS * _TWO * vcoeff * fv_x + shearS * _TWO * I6 * fu_x,
        stretchS * _TWO * vcoeff * fv_y + shearS * _TWO * I6 * fu_y,
        stretchS * _TWO * vcoeff * fv_z + shearS * _TWO * I6 * fu_z,
    )
    return g


# ── dF/dX chain rule: maps 6-vector gradient to 9-vector vertex gradient ──

@wp.func
def _dFdX_T_mul(IB: mat22d, g_F: vec6d) -> vec9d:
    """Compute dFdX^T @ g_F (9x1 = 9x6 @ 6x1)."""
    d0 = IB[0, 0]; d1 = IB[1, 0]; d2 = IB[0, 1]; d3 = IB[1, 1]
    s0 = d0 + d1
    s1 = d2 + d3
    # g_F = [g0, g1, g2, g3, g4, g5]
    # vertex 0: -s0 * g_F[:3] - s1 * g_F[3:6]
    # vertex 1:  d0 * g_F[:3] + d2 * g_F[3:6]
    # vertex 2:  d1 * g_F[:3] + d3 * g_F[3:6]
    r = vec9d()
    for i in range(3):
        r[i] = (_ZERO - s0) * g_F[i] + (_ZERO - s1) * g_F[i + 3]
        r[i + 3] = d0 * g_F[i] + d2 * g_F[i + 3]
        r[i + 6] = d1 * g_F[i] + d3 * g_F[i + 3]
    return r


# ── Hessian d²E/dF² (6x6) ──

@wp.func
def _slbws_hessian_F(F: mat32d, stretchS: wp.float64, shearS: wp.float64) -> mat66d:
    fu_x = F[0, 0]; fu_y = F[1, 0]; fu_z = F[2, 0]
    fv_x = F[0, 1]; fv_y = F[1, 1]; fv_z = F[2, 1]

    I5u = fu_x * fu_x + fu_y * fu_y + fu_z * fu_z
    I5v = fv_x * fv_x + fv_y * fv_y + fv_z * fv_z
    I6 = fu_x * fv_x + fu_y * fv_y + fu_z * fv_z

    sigma_u = wp.sqrt(wp.max(I5u, _EPS))
    sigma_v = wp.sqrt(wp.max(I5v, _EPS))

    fu_hat_x = fu_x / sigma_u; fu_hat_y = fu_y / sigma_u; fu_hat_z = fu_z / sigma_u
    fv_hat_x = fv_x / sigma_v; fv_hat_y = fv_y / sigma_v; fv_hat_z = fv_z / sigma_v

    H = mat66d()

    # ── Stretch hessian (block-diagonal) ──
    # u-block (top-left 3x3)
    uCoeff = _TWO
    if sigma_u > _ONE:
        diag_u = (sigma_u - _ONE) * (_THREE * sigma_u * _STRAIN_RATE - _THREE * _STRAIN_RATE + _TWO) / sigma_u
        for i in range(3):
            H[i, i] = H[i, i] + stretchS * diag_u
        uCoeff = (_THREE * I5u * _STRAIN_RATE - _THREE * _STRAIN_RATE + _TWO) / sigma_u

    # outer(fu_hat, fu_hat) * uCoeff
    fu_h = vec3d(fu_hat_x, fu_hat_y, fu_hat_z)
    for i in range(3):
        for j in range(3):
            H[i, j] = H[i, j] + stretchS * uCoeff * fu_h[i] * fu_h[j]

    # v-block (bottom-right 3x3)
    vCoeff = _TWO
    if sigma_v > _ONE:
        diag_v = (sigma_v - _ONE) * (_THREE * sigma_v * _STRAIN_RATE - _THREE * _STRAIN_RATE + _TWO) / sigma_v
        for i in range(3):
            H[i + 3, i + 3] = H[i + 3, i + 3] + stretchS * diag_v
        vCoeff = (_THREE * I5v * _STRAIN_RATE - _THREE * _STRAIN_RATE + _TWO) / sigma_v

    fv_h = vec3d(fv_hat_x, fv_hat_y, fv_hat_z)
    for i in range(3):
        for j in range(3):
            H[i + 3, j + 3] = H[i + 3, j + 3] + stretchS * vCoeff * fv_h[i] * fv_h[j]

    # ── Shear hessian (SPD-projected, Xu et al.) ──
    # vec_g = [fv; fu] (the swap)
    gv = vec6d(fv_x, fv_y, fv_z, fu_x, fu_y, fu_z)

    I2 = I5u + I5v
    lambda0 = _HALF * (I2 + wp.sqrt(wp.max(I2 * I2 + _12 * I6 * I6, _ZERO)))

    # q0 = normalize(I6 * H_swap @ gv + lambda0 * gv)
    # H_swap @ gv = [fu; fv] for gv=[fv;fu] → swap = [gv[3:6]; gv[0:3]]
    swap_gv = vec6d(fu_x, fu_y, fu_z, fv_x, fv_y, fv_z)
    q0_raw = vec6d()
    for i in range(6):
        q0_raw[i] = I6 * swap_gv[i] + lambda0 * gv[i]

    q0_norm_sq = _ZERO
    for i in range(6):
        q0_norm_sq = q0_norm_sq + q0_raw[i] * q0_raw[i]
    q0_norm = wp.sqrt(wp.max(q0_norm_sq, _EPS))

    q0 = vec6d()
    for i in range(6):
        q0[i] = q0_raw[i] / q0_norm

    sign_I6 = _ONE
    if I6 < _ZERO:
        sign_I6 = _ZERO - _ONE

    # T = 0.5*(I + sign*H_swap), Tq = T @ q0
    Tq = vec6d()
    for i in range(3):
        Tq[i] = _HALF * (q0[i] + sign_I6 * q0[i + 3])
        Tq[i + 3] = _HALF * (q0[i + 3] + sign_I6 * q0[i])

    Tq_sq = _ZERO
    for i in range(6):
        Tq_sq = Tq_sq + Tq[i] * Tq[i]

    abs_I6 = wp.abs(I6)

    # H_shear = 2*(|I6|*(T - Tq*Tq^T/Tq_sq) + lambda0*q0*q0^T)
    for i in range(6):
        for j in range(6):
            # T[i,j] contribution
            T_ij = _ZERO
            if i == j:
                T_ij = _HALF
            # off-diagonal swap: T[i, i+3] or T[i+3, i] = sign*0.5
            if i < 3 and j == i + 3:
                T_ij = T_ij + sign_I6 * _HALF
            if i >= 3 and j == i - 3:
                T_ij = T_ij + sign_I6 * _HALF

            shear_val = _ZERO
            if Tq_sq > _EPS:
                shear_val = _TWO * (abs_I6 * (T_ij - Tq[i] * Tq[j] / Tq_sq)
                                    + lambda0 * q0[i] * q0[j])
            else:
                shear_val = _TWO * lambda0 * q0[i] * q0[j]

            H[i, j] = H[i, j] + shearS * shear_val

    return H


# ── dFdX^T @ H_F @ dFdX (9x9 vertex hessian) ──

@wp.func
def _dFdX_T_H_dFdX(IB: mat22d, H_F: mat66d) -> mat99d:
    """Compute dFdX^T @ H_F @ dFdX (9x9)."""
    d0 = IB[0, 0]; d1 = IB[1, 0]; d2 = IB[0, 1]; d3 = IB[1, 1]
    s0 = d0 + d1
    s1 = d2 + d3

    # Build dFdX (6x9) and compute product
    # dFdX[i, i]     = -s0 for i=0,1,2  (col0 part, vertex 0)
    # dFdX[i, i+3]   =  d0 for i=0,1,2  (col0 part, vertex 1)
    # dFdX[i, i+6]   =  d1 for i=0,1,2  (col0 part, vertex 2)
    # dFdX[i+3, i]   = -s1 for i=0,1,2  (col1 part, vertex 0)
    # dFdX[i+3, i+3] =  d2 for i=0,1,2  (col1 part, vertex 1)
    # dFdX[i+3, i+6] =  d3 for i=0,1,2  (col1 part, vertex 2)

    # Coefficients per vertex pair
    # c[a][b] where a,b in {0,1,2} for vertices
    # c_ab = sum_k sum_l coeff_a[k] * H_F[k,l] * coeff_b[l]
    # vertex 0 coeffs: row k -> -s0 (k<3), -s1 (k>=3) at spatial index k%3
    # vertex 1 coeffs: row k -> d0 (k<3), d2 (k>=3) at spatial index k%3
    # vertex 2 coeffs: row k -> d1 (k<3), d3 (k>=3) at spatial index k%3

    # For spatial indices i,j: H_vert[3*a+i, 3*b+j] = sum over F-rows with same spatial
    # Only F-rows (i) and (i+3) map to spatial index i

    H_vert = mat99d()

    # Vertex coefficient vectors (for F-col 0 and F-col 1)
    cv0_0 = _ZERO - s0; cv0_1 = _ZERO - s1  # vertex 0
    cv1_0 = d0; cv1_1 = d2                   # vertex 1
    cv2_0 = d1; cv2_1 = d3                   # vertex 2

    for va in range(3):
        ca0 = _ZERO - s0; ca1 = _ZERO - s1
        if va == 1:
            ca0 = d0; ca1 = d2
        if va == 2:
            ca0 = d1; ca1 = d3
        for vb in range(3):
            cb0 = _ZERO - s0; cb1 = _ZERO - s1
            if vb == 1:
                cb0 = d0; cb1 = d2
            if vb == 2:
                cb0 = d1; cb1 = d3
            for si in range(3):
                for sj in range(3):
                    # H_vert[3*va+si, 3*vb+sj] = ca0*cb0*H_F[si,sj]
                    #                           + ca0*cb1*H_F[si,sj+3]
                    #                           + ca1*cb0*H_F[si+3,sj]
                    #                           + ca1*cb1*H_F[si+3,sj+3]
                    val = (ca0 * cb0 * H_F[si, sj]
                         + ca0 * cb1 * H_F[si, sj + 3]
                         + ca1 * cb0 * H_F[si + 3, sj]
                         + ca1 * cb1 * H_F[si + 3, sj + 3])
                    H_vert[3 * va + si, 3 * vb + sj] = val

    return H_vert


# ═══════════════════════════════════════════════════════════════════
# Element-level kernels
# ═══════════════════════════════════════════════════════════════════

@wp.kernel
def eval_bws_energy_kernel(
    positions: wp.array(dtype=vec3d),
    shell_tris: wp.array(dtype=vec3i),
    shell_IB: wp.array(dtype=mat22d),
    shell_rest_area: wp.array(dtype=wp.float64),
    shell_thickness: wp.array(dtype=wp.float64),
    shell_stretchS: wp.array(dtype=wp.float64),
    shell_shearS: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    energy_out: wp.array(dtype=wp.float64),
):
    tid = wp.tid()
    tri = shell_tris[tid]
    x0 = positions[tri[0]]
    x1 = positions[tri[1]]
    x2 = positions[tri[2]]

    F = _compute_F_shell(x0, x1, x2, shell_IB[tid])
    E_density = _slbws_energy(F, shell_stretchS[tid], shell_shearS[tid])

    V = _TWO * shell_rest_area[tid] * shell_thickness[tid]
    energy_out[tid] = E_density * V * dt_sq


@wp.kernel
def eval_bws_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    shell_tris: wp.array(dtype=vec3i),
    shell_IB: wp.array(dtype=mat22d),
    shell_rest_area: wp.array(dtype=wp.float64),
    shell_thickness: wp.array(dtype=wp.float64),
    shell_stretchS: wp.array(dtype=wp.float64),
    shell_shearS: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    gradient: wp.array(dtype=vec3d),
):
    tid = wp.tid()
    tri = shell_tris[tid]
    x0 = positions[tri[0]]
    x1 = positions[tri[1]]
    x2 = positions[tri[2]]

    IB = shell_IB[tid]
    F = _compute_F_shell(x0, x1, x2, IB)
    g_F = _slbws_gradient_F(F, shell_stretchS[tid], shell_shearS[tid])

    V = _TWO * shell_rest_area[tid] * shell_thickness[tid]
    g_vert = _dFdX_T_mul(IB, g_F)

    scale = V * dt_sq
    wp.atomic_add(gradient, tri[0], vec3d(g_vert[0] * scale, g_vert[1] * scale, g_vert[2] * scale))
    wp.atomic_add(gradient, tri[1], vec3d(g_vert[3] * scale, g_vert[4] * scale, g_vert[5] * scale))
    wp.atomic_add(gradient, tri[2], vec3d(g_vert[6] * scale, g_vert[7] * scale, g_vert[8] * scale))


@wp.kernel
def eval_bws_hessian_kernel(
    positions: wp.array(dtype=vec3d),
    shell_tris: wp.array(dtype=vec3i),
    shell_IB: wp.array(dtype=mat22d),
    shell_rest_area: wp.array(dtype=wp.float64),
    shell_thickness: wp.array(dtype=wp.float64),
    shell_stretchS: wp.array(dtype=wp.float64),
    shell_shearS: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    hessians_out: wp.array(dtype=mat99d),
):
    """Store per-element 9x9 Hessian (analytically SPD)."""
    tid = wp.tid()
    tri = shell_tris[tid]
    x0 = positions[tri[0]]
    x1 = positions[tri[1]]
    x2 = positions[tri[2]]

    IB = shell_IB[tid]
    F = _compute_F_shell(x0, x1, x2, IB)
    H_F = _slbws_hessian_F(F, shell_stretchS[tid], shell_shearS[tid])

    V = _TWO * shell_rest_area[tid] * shell_thickness[tid]
    H_vert = _dFdX_T_H_dFdX(IB, H_F)

    scale = V * dt_sq
    H_scaled = mat99d()
    for i in range(9):
        for j in range(9):
            H_scaled[i, j] = H_vert[i, j] * scale

    hessians_out[tid] = H_scaled


@wp.kernel
def bws_hessian_matvec_kernel(
    positions: wp.array(dtype=vec3d),
    shell_tris: wp.array(dtype=vec3i),
    shell_IB: wp.array(dtype=mat22d),
    shell_rest_area: wp.array(dtype=wp.float64),
    shell_thickness: wp.array(dtype=wp.float64),
    shell_stretchS: wp.array(dtype=wp.float64),
    shell_shearS: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Hessian-vector product for BWS: Ap += H_elem @ p_elem."""
    tid = wp.tid()
    tri = shell_tris[tid]
    x0 = positions[tri[0]]
    x1 = positions[tri[1]]
    x2 = positions[tri[2]]

    IB = shell_IB[tid]
    F = _compute_F_shell(x0, x1, x2, IB)
    H_F = _slbws_hessian_F(F, shell_stretchS[tid], shell_shearS[tid])
    H_vert = _dFdX_T_H_dFdX(IB, H_F)

    V = _TWO * shell_rest_area[tid] * shell_thickness[tid]
    scale = V * dt_sq

    # Gather p
    p0 = p_vec[tri[0]]; p1 = p_vec[tri[1]]; p2 = p_vec[tri[2]]
    p_local = vec9d(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2])

    # H @ p
    Hp = vec9d()
    for i in range(9):
        val = _ZERO
        for j in range(9):
            val = val + H_vert[i, j] * p_local[j]
        Hp[i] = val * scale

    wp.atomic_add(Ap_vec, tri[0], vec3d(Hp[0], Hp[1], Hp[2]))
    wp.atomic_add(Ap_vec, tri[1], vec3d(Hp[3], Hp[4], Hp[5]))
    wp.atomic_add(Ap_vec, tri[2], vec3d(Hp[6], Hp[7], Hp[8]))


@wp.kernel
def bws_diagonal_kernel(
    positions: wp.array(dtype=vec3d),
    shell_tris: wp.array(dtype=vec3i),
    shell_IB: wp.array(dtype=mat22d),
    shell_rest_area: wp.array(dtype=wp.float64),
    shell_thickness: wp.array(dtype=wp.float64),
    shell_stretchS: wp.array(dtype=wp.float64),
    shell_shearS: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    diag_out: wp.array(dtype=wp.float64),
):
    """Accumulate diagonal of BWS Hessian (scalar per vertex)."""
    tid = wp.tid()
    tri = shell_tris[tid]
    x0 = positions[tri[0]]
    x1 = positions[tri[1]]
    x2 = positions[tri[2]]

    IB = shell_IB[tid]
    F = _compute_F_shell(x0, x1, x2, IB)
    H_F = _slbws_hessian_F(F, shell_stretchS[tid], shell_shearS[tid])
    H_vert = _dFdX_T_H_dFdX(IB, H_F)

    V = _TWO * shell_rest_area[tid] * shell_thickness[tid]
    scale = V * dt_sq

    # Sum diagonal 3x3 block trace for each vertex
    for v in range(3):
        d = _ZERO
        for k in range(3):
            d = d + H_vert[3 * v + k, 3 * v + k]
        wp.atomic_add(diag_out, tri[v], d * scale)


@wp.kernel
def bws_hessian_scatter_kernel(
    positions: wp.array(dtype=vec3d),
    shell_tris: wp.array(dtype=vec3i),
    shell_IB: wp.array(dtype=mat22d),
    shell_rest_area: wp.array(dtype=wp.float64),
    shell_thickness: wp.array(dtype=wp.float64),
    shell_stretchS: wp.array(dtype=wp.float64),
    shell_shearS: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    triplet_offset: wp.int32,
    triplet_values: wp.array(dtype=mat33d),
):
    """Scatter BWS 9x9 vertex Hessian into 9 mat33d triplet blocks."""
    tid = wp.tid()
    tri = shell_tris[tid]
    x0 = positions[tri[0]]
    x1 = positions[tri[1]]
    x2 = positions[tri[2]]

    IB = shell_IB[tid]
    F = _compute_F_shell(x0, x1, x2, IB)
    H_F = _slbws_hessian_F(F, shell_stretchS[tid], shell_shearS[tid])
    H_vert = _dFdX_T_H_dFdX(IB, H_F)

    V = _TWO * shell_rest_area[tid] * shell_thickness[tid]
    scale = V * dt_sq

    base = triplet_offset + tid * 9
    for bi in range(3):
        for bj in range(3):
            blk = mat33d()
            for r in range(3):
                for c in range(3):
                    blk[r, c] = H_vert[bi * 3 + r, bj * 3 + c] * scale
            triplet_values[base + bi * 3 + bj] = blk
