"""
Stable Neo-Hookean constitutive model as Warp kernels.

Ports py_ipc/constitutions/stable_neo_hookean.py to GPU.
Reference: LibUIPC src/backends/cuda/finite_element/constitutions/stable_neo_hookean_3d.cu

Energy density:
    E(F) = 0.5*lambda*(J - alpha)^2 + 0.5*mu*(Ic - 3) - 0.5*mu*log(Ic + 1)
"""

import warp as wp
from ..core.types import WP_FLOAT, vec3d, vec4i, vec9d, vec12d, mat33d, mat99d, mat1212d
from .fem_utils import compute_Ds, compute_F, compute_J, compute_Ic, cofactor_matrix, skew_symmetric
from .distance_hessian import _make_spd_9x9 as _evd_make_spd_9x9

# Float64 constants for use inside kernels
_F0 = wp.constant(wp.float64(0.0))
_F0_5 = wp.constant(wp.float64(0.5))
_F0_75 = wp.constant(wp.float64(0.75))
_F1 = wp.constant(wp.float64(1.0))
_F2 = wp.constant(wp.float64(2.0))
_F3 = wp.constant(wp.float64(3.0))
_F4 = wp.constant(wp.float64(4.0))
_SPD_EPS = wp.constant(wp.float64(1.0e-10))


# ─────────────────────────────────────────────────────────────────────
# Device functions for SNH energy / gradient / Hessian w.r.t. F
# ─────────────────────────────────────────────────────────────────────

@wp.func
def snh_energy_density(F: mat33d, mu: wp.float64, lmbda: wp.float64) -> wp.float64:
    J = compute_J(F)
    Ic = compute_Ic(F)
    alpha = _F1 + _F0_75 * mu / lmbda
    E_vol = _F0_5 * lmbda * (J - alpha) * (J - alpha)
    E_dist = _F0_5 * mu * (Ic - _F3)
    E_reg = _F0_5 * mu * wp.log(Ic + _F1)
    return E_vol + E_dist - E_reg


@wp.func
def snh_gradient_F(F: mat33d, mu: wp.float64, lmbda: wp.float64) -> mat33d:
    J = compute_J(F)
    Ic = compute_Ic(F)
    alpha = _F1 + _F0_75 * mu / lmbda
    cofF = cofactor_matrix(F)
    coeff = mu * (_F1 - _F1 / (Ic + _F1))
    vol_coeff = lmbda * (J - alpha)
    dEdF = mat33d()
    for i in range(3):
        for j in range(3):
            dEdF[i, j] = coeff * F[i, j] + vol_coeff * cofF[i, j]
    return dEdF


@wp.func
def _det_hessian(F: mat33d) -> mat99d:
    f0 = vec3d(F[0, 0], F[1, 0], F[2, 0])
    f1 = vec3d(F[0, 1], F[1, 1], F[2, 1])
    f2 = vec3d(F[0, 2], F[1, 2], F[2, 2])
    f0hat = skew_symmetric(f0)
    f1hat = skew_symmetric(f1)
    f2hat = skew_symmetric(f2)
    HJ = mat99d()
    for i in range(3):
        for j in range(3):
            HJ[i, 3 + j] = -f2hat[i, j]
            HJ[i, 6 + j] = f1hat[i, j]
            HJ[3 + i, j] = f2hat[i, j]
            HJ[3 + i, 6 + j] = -f0hat[i, j]
            HJ[6 + i, j] = -f1hat[i, j]
            HJ[6 + i, 3 + j] = f0hat[i, j]
    return HJ


@wp.func
def snh_hessian_F(F: mat33d, mu: wp.float64, lmbda: wp.float64) -> mat99d:
    J = compute_J(F)
    Ic = compute_Ic(F)
    alpha = _F1 + _F0_75 * mu / lmbda

    g1 = vec9d()
    for j in range(3):
        for i in range(3):
            g1[j * 3 + i] = _F2 * F[i, j]

    cofF = cofactor_matrix(F)
    gJ = vec9d()
    for j in range(3):
        for i in range(3):
            gJ[j * 3 + i] = cofF[i, j]

    HJ = _det_hessian(F)

    H = mat99d()
    ic1 = Ic + _F1
    c1 = (Ic * mu) / (_F2 * ic1)
    c2 = lmbda * (J - alpha)
    c3 = mu / (_F2 * ic1 * ic1)
    c4 = lmbda

    for i in range(9):
        for j in range(9):
            val = c2 * HJ[i, j] + c3 * g1[i] * g1[j] + c4 * gJ[i] * gJ[j]
            if i == j:
                val = val + c1 * _F2
            H[i, j] = val

    return H


# ─────────────────────────────────────────────────────────────────────
# dF/dx chain rule helpers
# ─────────────────────────────────────────────────────────────────────

@wp.func
def _scatter_dFdx_gradient(Dm_inv: mat33d, vec_dEdF: vec9d) -> vec12d:
    grad = vec12d()
    for col_F in range(3):
        for row_F in range(3):
            f_idx = col_F * 3 + row_F
            val = vec_dEdF[f_idx]
            neg_sum = _F0
            for k in range(3):
                neg_sum = neg_sum + Dm_inv[k, col_F]
            grad[row_F] = grad[row_F] + val * (-neg_sum)
            for k in range(3):
                grad[(k + 1) * 3 + row_F] = grad[(k + 1) * 3 + row_F] + val * Dm_inv[k, col_F]
    return grad


@wp.func
def _scatter_dFdx_hessian(Dm_inv: mat33d, H_F: mat99d) -> mat1212d:
    H_x = mat1212d()
    for vi in range(4):
        for vj in range(4):
            block = mat33d()
            for fi in range(3):
                ci = _F0
                if vi == 0:
                    for k in range(3):
                        ci = ci - Dm_inv[k, fi]
                else:
                    ci = Dm_inv[vi - 1, fi]
                for fj in range(3):
                    cj = _F0
                    if vj == 0:
                        for k in range(3):
                            cj = cj - Dm_inv[k, fj]
                    else:
                        cj = Dm_inv[vj - 1, fj]
                    for r in range(3):
                        for s in range(3):
                            block[r, s] = block[r, s] + ci * H_F[fi * 3 + r, fj * 3 + s] * cj
            for r in range(3):
                for s in range(3):
                    H_x[vi * 3 + r, vj * 3 + s] = H_x[vi * 3 + r, vj * 3 + s] + block[r, s]
    return H_x


# ─────────────────────────────────────────────────────────────────────
# SPD projection
# ─────────────────────────────────────────────────────────────────────

@wp.func
def make_spd_9x9(H: mat99d) -> mat99d:
    """SPD projection via Jacobi eigenvalue decomposition.

    Matches libuipc's make_spd.h: clamp negative eigenvalues to 0,
    reconstruct H = V * max(D,0) * V^T. This preserves the eigenvector
    structure instead of adding a uniform diagonal shift (Gershgorin)
    which corrupts already-PD Hessians and causes linear convergence.
    """
    return _evd_make_spd_9x9(H)


# ─────────────────────────────────────────────────────────────────────
# Element-level kernels
# ─────────────────────────────────────────────────────────────────────

@wp.kernel
def eval_snh_energy_kernel(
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
    E = snh_energy_density(F, tet_mu[tid], tet_lambda[tid])
    energy[tid] = dt_sq * volumes[tid] * E


@wp.kernel
def eval_snh_gradient_kernel(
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
    dEdF = snh_gradient_F(F, tet_mu[tid], tet_lambda[tid])

    vec_dEdF = vec9d()
    for j in range(3):
        for i in range(3):
            vec_dEdF[j * 3 + i] = dEdF[i, j]

    grad12 = _scatter_dFdx_gradient(Dm_inv[tid], vec_dEdF)
    scale = dt_sq * volumes[tid]

    wp.atomic_add(gradient, idx[0], scale * vec3d(grad12[0], grad12[1], grad12[2]))
    wp.atomic_add(gradient, idx[1], scale * vec3d(grad12[3], grad12[4], grad12[5]))
    wp.atomic_add(gradient, idx[2], scale * vec3d(grad12[6], grad12[7], grad12[8]))
    wp.atomic_add(gradient, idx[3], scale * vec3d(grad12[9], grad12[10], grad12[11]))


@wp.kernel
def eval_snh_hessian_kernel(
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
    H_F = snh_hessian_F(F, tet_mu[tid], tet_lambda[tid])
    H_F = make_spd_9x9(H_F)
    H_x = _scatter_dFdx_hessian(Dm_inv[tid], H_F)

    scale = dt_sq * volumes[tid]
    H_scaled = mat1212d()
    for i in range(12):
        for j in range(12):
            H_scaled[i, j] = scale * H_x[i, j]
    element_hessians[tid] = H_scaled


# ─────────────────────────────────────────────────────────────────────
# Lame parameter helpers (host-side, no need for wp.constant)
# ─────────────────────────────────────────────────────────────────────

def lame_parameters(E: float, nu: float):
    mu = E / (2.0 * (1.0 + nu))
    lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, lmbda


def snh_reparameterize(mu: float, lmbda: float):
    snh_mu = 4.0 * mu / 3.0
    snh_lmbda = lmbda + 5.0 * mu / 6.0
    return snh_mu, snh_lmbda
