"""
Standard (non-stabilized) Neo-Hookean constitutive model as Warp kernels.

Ports SAPIENIPC's elastic_kernels.py to GPU with float64.
Reference: sapienipc/ipc_kernels/energy_kernels/elastic_kernels.py

Energy density:
    E(F) = (mu/2)*(tr(F^T F) - 3) - mu*log(J) + (lambda/2)*(log(J))^2

Hessian pipeline (aligned with libuipc):
    ddEddF (9x9 in F-space) -> * Vdt2 -> make_spd_9x9 -> dFdx^T * ddEddF * dFdx -> 12x12
"""

import warp as wp
from ..core.types import vec3d, vec4i, vec9d, vec12d, mat33d, mat99d, mat1212d
from .fem_utils import compute_Ds, compute_F
from .constitution import _scatter_dFdx_gradient, _scatter_dFdx_hessian, make_spd_9x9

# Float64 constants
_ZERO = wp.constant(wp.float64(0.0))
_HALF = wp.constant(wp.float64(0.5))
_ONE = wp.constant(wp.float64(1.0))
_TWO = wp.constant(wp.float64(2.0))
_THREE = wp.constant(wp.float64(3.0))
_FOUR = wp.constant(wp.float64(4.0))


# ─────────────────────────────────────────────────────────────────────
# Device functions for NH energy / gradient / Hessian w.r.t. F
# ─────────────────────────────────────────────────────────────────────

@wp.func
def nh_energy_density(F: mat33d, mu: wp.float64, lmbda: wp.float64) -> wp.float64:
    """Standard Neo-Hookean energy density."""
    J = wp.determinant(F)
    log_J = wp.log(J)
    # tr(F^T F)
    Ic = _ZERO
    for i in range(3):
        for j in range(3):
            Ic = Ic + F[i, j] * F[i, j]
    return _HALF * mu * (Ic - _THREE) - mu * log_J + _HALF * lmbda * log_J * log_J


@wp.func
def nh_gradient_F(F: mat33d, mu: wp.float64, lmbda: wp.float64) -> mat33d:
    """Gradient of NH energy w.r.t. F: P = mu*(F - F_inv^T) + lambda*log(J)*F_inv^T."""
    J = wp.determinant(F)
    log_J = wp.log(J)
    F_inv = wp.inverse(F)
    F_inv_T = wp.transpose(F_inv)
    P = mat33d()
    for i in range(3):
        for j in range(3):
            P[i, j] = mu * (F[i, j] - F_inv_T[i, j]) + lmbda * log_J * F_inv_T[i, j]
    return P


@wp.func
def nh_hessian_F(F: mat33d, mu: wp.float64, lmbda: wp.float64) -> mat99d:
    """9x9 Hessian of NH energy w.r.t. vec(F), in pure F-space.

    d²E / dF_{ij} dF_{kl} = μ * δ_{ik} δ_{jl}
                            + (μ - λ·logJ) · F^{-T}_{il} · F^{-T}_{kj}
                            + λ · F^{-T}_{ij} · F^{-T}_{kl}

    vec(F) ordering: p = j*3+i (column-major), q = l*3+k.
    Matches libuipc's make_spd pipeline: compute in F-space, then transform.
    """
    J = wp.determinant(F)
    log_J = wp.log(J)
    F_inv = wp.inverse(F)
    F_inv_T = wp.transpose(F_inv)

    coeff2 = mu - lmbda * log_J  # coefficient for the second term

    H = mat99d()
    for j in range(3):
        for i in range(3):
            p = j * 3 + i
            for l in range(3):
                for k in range(3):
                    q = l * 3 + k
                    val = _ZERO
                    # Term 1: μ * δ_{ik} δ_{jl}
                    if i == k and j == l:
                        val = val + mu
                    # Term 2: (μ - λ·logJ) * F_inv_T[i,l] * F_inv_T[k,j]
                    val = val + coeff2 * F_inv_T[i, l] * F_inv_T[k, j]
                    # Term 3: λ * F_inv_T[i,j] * F_inv_T[k,l]
                    val = val + lmbda * F_inv_T[i, j] * F_inv_T[k, l]
                    H[p, q] = val
    return H


# ─────────────────────────────────────────────────────────────────────
# Element-level kernels
# ─────────────────────────────────────────────────────────────────────

@wp.kernel
def eval_nh_energy_kernel(
    positions: wp.array(dtype=vec3d),
    tet_indices: wp.array(dtype=vec4i),
    Dm_inv: wp.array(dtype=mat33d),
    volumes: wp.array(dtype=wp.float64),
    tet_mu: wp.array(dtype=wp.float64),
    tet_lambda: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    energy: wp.array(dtype=wp.float64),
):
    tid = wp.tid()
    idx = tet_indices[tid]
    y0 = positions[idx[0]]
    y1 = positions[idx[1]]
    y2 = positions[idx[2]]
    y3 = positions[idx[3]]
    Ds_val = compute_Ds(y0, y1, y2, y3)
    F = compute_F(Ds_val, Dm_inv[tid])
    E = nh_energy_density(F, tet_mu[tid], tet_lambda[tid])
    energy[tid] = dt_sq * volumes[tid] * E


@wp.kernel
def eval_nh_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    tet_indices: wp.array(dtype=vec4i),
    Dm_inv: wp.array(dtype=mat33d),
    volumes: wp.array(dtype=wp.float64),
    tet_mu: wp.array(dtype=wp.float64),
    tet_lambda: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    gradient: wp.array(dtype=vec3d),
):
    tid = wp.tid()
    idx = tet_indices[tid]
    y0 = positions[idx[0]]
    y1 = positions[idx[1]]
    y2 = positions[idx[2]]
    y3 = positions[idx[3]]
    Ds_val = compute_Ds(y0, y1, y2, y3)
    F = compute_F(Ds_val, Dm_inv[tid])

    # dE/dF as 3x3 matrix
    P = nh_gradient_F(F, tet_mu[tid], tet_lambda[tid])

    # Flatten to vec9d (column-major) and scatter via dFdx
    vec_dEdF = vec9d()
    for j in range(3):
        for i in range(3):
            vec_dEdF[j * 3 + i] = P[i, j]

    scale = dt_sq * volumes[tid]
    for k in range(9):
        vec_dEdF[k] = vec_dEdF[k] * scale

    grad12 = _scatter_dFdx_gradient(Dm_inv[tid], vec_dEdF)

    wp.atomic_add(gradient, idx[0], vec3d(grad12[0], grad12[1], grad12[2]))
    wp.atomic_add(gradient, idx[1], vec3d(grad12[3], grad12[4], grad12[5]))
    wp.atomic_add(gradient, idx[2], vec3d(grad12[6], grad12[7], grad12[8]))
    wp.atomic_add(gradient, idx[3], vec3d(grad12[9], grad12[10], grad12[11]))


@wp.kernel
def eval_nh_hessian_kernel(
    positions: wp.array(dtype=vec3d),
    tet_indices: wp.array(dtype=vec4i),
    Dm_inv: wp.array(dtype=mat33d),
    volumes: wp.array(dtype=wp.float64),
    tet_mu: wp.array(dtype=wp.float64),
    tet_lambda: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    element_hessians: wp.array(dtype=mat1212d),
):
    tid = wp.tid()
    idx = tet_indices[tid]
    y0 = positions[idx[0]]
    y1 = positions[idx[1]]
    y2 = positions[idx[2]]
    y3 = positions[idx[3]]
    Ds_val = compute_Ds(y0, y1, y2, y3)
    F = compute_F(Ds_val, Dm_inv[tid])

    # 9x9 Hessian in F-space
    H_F = nh_hessian_F(F, tet_mu[tid], tet_lambda[tid])

    # Scale by Vdt2 (matches libuipc: ddEddF *= Vdt2)
    Vdt2 = dt_sq * volumes[tid]
    for i in range(9):
        for j in range(9):
            H_F[i, j] = H_F[i, j] * Vdt2

    # SPD projection in F-space (matches libuipc: make_spd(ddEddF))
    H_F = make_spd_9x9(H_F)

    # Transform to vertex space: H_x = dFdx^T * H_F * dFdx
    H_x = _scatter_dFdx_hessian(Dm_inv[tid], H_F)

    element_hessians[tid] = H_x
