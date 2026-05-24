"""
Soft Vertex Stitch GPU kernels.

Penalty-based constraint pulling vertex pairs toward each other.
Used for seaming/stitching mesh pieces together.

Energy per stitch:
    E = 0.5 * kappa * ||x_i - x_j||^2

Gradient:
    g_i = kappa * (x_i - x_j)
    g_j = -kappa * (x_i - x_j)

Hessian:
    H_ii = +kappa * I_3x3
    H_jj = +kappa * I_3x3
    H_ij = -kappa * I_3x3
    H_ji = -kappa * I_3x3

Reference: py_ipc/constraints/soft_vertex_stitch.py
"""

import warp as wp
from ..core.types import vec3d, mat33d, vec2i

_ZERO = wp.constant(wp.float64(0.0))
_HALF = wp.constant(wp.float64(0.5))
_NEG_ONE = wp.constant(wp.float64(-1.0))


@wp.kernel
def eval_stitch_energy_kernel(
    positions: wp.array(dtype=vec3d),
    stitch_pairs: wp.array(dtype=vec2i),
    stitch_kappas: wp.array(dtype=wp.float64),
    energy: wp.array(dtype=wp.float64),
):
    """Compute per-stitch energy: E = 0.5 * kappa * ||x_i - x_j||^2."""
    sid = wp.tid()
    pair = stitch_pairs[sid]
    vi = pair[0]
    vj = pair[1]
    k = stitch_kappas[sid]

    diff = positions[vi] - positions[vj]
    sq_dist = wp.dot(diff, diff)
    energy[sid] = _HALF * k * sq_dist


@wp.kernel
def eval_stitch_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    stitch_pairs: wp.array(dtype=vec2i),
    stitch_kappas: wp.array(dtype=wp.float64),
    gradient: wp.array(dtype=vec3d),
):
    """Compute stitch gradient: g_i += kappa*(x_i - x_j), g_j -= kappa*(x_i - x_j)."""
    sid = wp.tid()
    pair = stitch_pairs[sid]
    vi = pair[0]
    vj = pair[1]
    k = stitch_kappas[sid]

    diff = positions[vi] - positions[vj]
    g = k * diff

    wp.atomic_add(gradient, vi, g)
    wp.atomic_add(gradient, vj, _NEG_ONE * g)


@wp.kernel
def add_stitch_to_bsr_kernel(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat33d),
    stitch_pairs: wp.array(dtype=vec2i),
    stitch_kappas: wp.array(dtype=wp.float64),
):
    """Add stitch Hessian to BSR matrix.

    For each stitch (i, j):
        H[i,i] += kappa * I
        H[j,j] += kappa * I
        H[i,j] += -kappa * I
        H[j,i] += -kappa * I
    """
    sid = wp.tid()
    pair = stitch_pairs[sid]
    vi = pair[0]
    vj = pair[1]
    k = stitch_kappas[sid]
    neg_k = _ZERO - k

    # Add to diagonal block (vi, vi): +kappa * I
    _add_scaled_identity_to_bsr_block(offsets, columns, values, vi, vi, k)
    # Add to diagonal block (vj, vj): +kappa * I
    _add_scaled_identity_to_bsr_block(offsets, columns, values, vj, vj, k)
    # Add to off-diagonal block (vi, vj): -kappa * I
    _add_scaled_identity_to_bsr_block(offsets, columns, values, vi, vj, neg_k)
    # Add to off-diagonal block (vj, vi): -kappa * I
    _add_scaled_identity_to_bsr_block(offsets, columns, values, vj, vi, neg_k)


@wp.func
def _add_scaled_identity_to_bsr_block(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat33d),
    row: int,
    col: int,
    scale: wp.float64,
):
    """Find BSR block (row, col) and add scale * I to it."""
    row_start = offsets[row]
    row_end = offsets[row + 1]
    for idx in range(row_start, row_end):
        if columns[idx] == col:
            old_val = values[idx]
            new_val = mat33d()
            for i in range(3):
                for j in range(3):
                    new_val[i, j] = old_val[i, j]
                new_val[i, i] = new_val[i, i] + scale
            values[idx] = new_val
            return
