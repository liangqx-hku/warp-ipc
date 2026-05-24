"""
Hookean Spring (1D) constitutive model — GPU kernels via Warp.

Linear spring connecting two vertices with energy:
    E = 0.5 * kappa * ((L - L0) / L0)^2

Scaled by volume * dt^2:
    E_total = V * dt^2 * 0.5 * kappa * ((L - L0) / L0)^2
    where V = L0 * pi * r^2  (cylindrical element volume)

For simplicity in warp_ipc, we precompute a per-edge effective stiffness:
    kappa_eff = kappa * V * dt^2 = kappa * L0 * pi * r^2 * dt^2

and store it so the kernel only needs:
    E = 0.5 * kappa_eff * ((L - L0) / L0)^2

Reference: LibUIPC src/backends/cuda/finite_element/constitutions/hookean_spring_1d.cu
Reference: py_ipc/constitutions/hookean_spring.py
"""

import warp as wp
from ..core.types import vec3d, vec2i, mat33d

_ZERO = wp.constant(wp.float64(0.0))
_HALF = wp.constant(wp.float64(0.5))
_ONE = wp.constant(wp.float64(1.0))
_EPS = wp.constant(wp.float64(1e-20))


@wp.kernel
def eval_spring_energy_kernel(
    positions: wp.array(dtype=vec3d),
    spring_edges: wp.array(dtype=vec2i),
    rest_lengths: wp.array(dtype=wp.float64),
    kappa_effs: wp.array(dtype=wp.float64),
    energy_out: wp.array(dtype=wp.float64),
):
    """Compute spring energy: E = 0.5 * kappa_eff * ((L - L0)/L0)^2."""
    sid = wp.tid()
    edge = spring_edges[sid]
    x0 = positions[edge[0]]
    x1 = positions[edge[1]]
    L0 = rest_lengths[sid]

    dx = x1 - x0
    L_sq = wp.dot(dx, dx)
    L = wp.sqrt(L_sq)

    if L0 < _EPS:
        energy_out[sid] = _ZERO
        return

    strain = (L - L0) / L0
    energy_out[sid] = _HALF * kappa_effs[sid] * strain * strain


@wp.kernel
def eval_spring_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    spring_edges: wp.array(dtype=vec2i),
    rest_lengths: wp.array(dtype=wp.float64),
    kappa_effs: wp.array(dtype=wp.float64),
    gradient: wp.array(dtype=vec3d),
):
    """Compute spring gradient and scatter to global gradient via atomic_add.

    dE/dL = kappa_eff * (L - L0) / L0^2
    dL/dx0 = -n, dL/dx1 = n  where n = (x1-x0)/L
    """
    sid = wp.tid()
    edge = spring_edges[sid]
    v0 = edge[0]
    v1 = edge[1]
    x0 = positions[v0]
    x1 = positions[v1]
    L0 = rest_lengths[sid]

    dx = x1 - x0
    L_sq = wp.dot(dx, dx)

    if L_sq < _EPS or L0 < _EPS:
        return

    L = wp.sqrt(L_sq)
    n = vec3d(dx[0] / L, dx[1] / L, dx[2] / L)

    # dE/dL = kappa_eff * (L - L0) / L0^2
    dEdL = kappa_effs[sid] * (L - L0) / (L0 * L0)

    # dE/dx0 = -dEdL * n, dE/dx1 = dEdL * n
    g0 = vec3d(_ZERO - dEdL * n[0], _ZERO - dEdL * n[1], _ZERO - dEdL * n[2])
    g1 = vec3d(dEdL * n[0], dEdL * n[1], dEdL * n[2])

    wp.atomic_add(gradient, v0, g0)
    wp.atomic_add(gradient, v1, g1)


@wp.kernel
def add_spring_hessian_to_bsr_kernel(
    positions: wp.array(dtype=vec3d),
    spring_edges: wp.array(dtype=vec2i),
    rest_lengths: wp.array(dtype=wp.float64),
    kappa_effs: wp.array(dtype=wp.float64),
    bsr_offsets: wp.array(dtype=wp.int32),
    bsr_columns: wp.array(dtype=wp.int32),
    bsr_values: wp.array(dtype=mat33d),
):
    """Compute spring Hessian and add directly to BSR.

    H = dEdL * P + d2EdL2 * n n^T
    where P = (I - n n^T) / L  (tangent-plane projection)

    The 6x6 Hessian has block structure:
        H00 = H11 =  dEdL*P + d2EdL2*nnT
        H01 = H10 = -dEdL*P - d2EdL2*nnT = -(H00)

    After SPD projection: if dEdL < 0 (compression), clamp tangent eigenvalue to 0.
    """
    sid = wp.tid()
    edge = spring_edges[sid]
    v0 = edge[0]
    v1 = edge[1]
    x0 = positions[v0]
    x1 = positions[v1]
    L0 = rest_lengths[sid]
    kappa_eff = kappa_effs[sid]

    dx = x1 - x0
    L_sq = wp.dot(dx, dx)

    if L_sq < _EPS or L0 < _EPS:
        return

    L = wp.sqrt(L_sq)
    L0_sq = L0 * L0

    # Direction
    nx = dx[0] / L
    ny = dx[1] / L
    nz = dx[2] / L

    # dEdL = kappa_eff * (L - L0) / L0^2
    dEdL = kappa_eff * (L - L0) / L0_sq

    # d2EdL2 = kappa_eff / L0^2
    d2EdL2 = kappa_eff / L0_sq

    # SPD projection: tangent eigenvalue is dEdL/L, normal eigenvalue is d2EdL2
    # If dEdL < 0 (compression), clamp tangent eigenvalue to 0
    tangent_coeff = dEdL / L
    if tangent_coeff < _ZERO:
        tangent_coeff = _ZERO

    # H00 = tangent_coeff * (I - nnT) + d2EdL2 * nnT
    #      = tangent_coeff * I + (d2EdL2 - tangent_coeff) * nnT
    diag_val = tangent_coeff
    outer_val = d2EdL2 - tangent_coeff

    H00 = mat33d()
    H00[0, 0] = diag_val + outer_val * nx * nx
    H00[0, 1] = outer_val * nx * ny
    H00[0, 2] = outer_val * nx * nz
    H00[1, 0] = outer_val * ny * nx
    H00[1, 1] = diag_val + outer_val * ny * ny
    H00[1, 2] = outer_val * ny * nz
    H00[2, 0] = outer_val * nz * nx
    H00[2, 1] = outer_val * nz * ny
    H00[2, 2] = diag_val + outer_val * nz * nz

    # H01 = -H00
    H01 = mat33d()
    for i in range(3):
        for j in range(3):
            H01[i, j] = _ZERO - H00[i, j]

    # Add blocks to BSR: (v0,v0), (v0,v1), (v1,v0), (v1,v1)
    _add_to_bsr_block(bsr_offsets, bsr_columns, bsr_values, v0, v0, H00)
    _add_to_bsr_block(bsr_offsets, bsr_columns, bsr_values, v0, v1, H01)
    _add_to_bsr_block(bsr_offsets, bsr_columns, bsr_values, v1, v0, H01)
    _add_to_bsr_block(bsr_offsets, bsr_columns, bsr_values, v1, v1, H00)


@wp.func
def _add_to_bsr_block(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat33d),
    row: wp.int32,
    col: wp.int32,
    block: mat33d,
):
    """Add a 3x3 block to BSR matrix at position (row, col)."""
    row_start = offsets[row]
    row_end = offsets[row + 1]
    for idx in range(row_start, row_end):
        if columns[idx] == col:
            old_val = values[idx]
            new_val = mat33d()
            for i in range(3):
                for j in range(3):
                    new_val[i, j] = old_val[i, j] + block[i, j]
            values[idx] = new_val
            return
