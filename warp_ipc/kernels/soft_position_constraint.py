"""
Soft Position Constraint (SPC) kernels.

Per-vertex soft spring to target position for animation and boundary conditions.

Energy:  E_i = 0.5 * strength_i * mass_i * ||x_i - x_aim_i||^2
Gradient: g_i = strength_i * mass_i * (x_i - x_aim_i)
Hessian:  H_ii = strength_i * mass_i * I_3x3  (purely diagonal)

Note: SPC energy is NOT scaled by dt^2 (unlike elastic energy).

Reference: LibUIPC src/backends/cuda/affine_body/constraints/soft_position_constraint.cu
           py_ipc/constraints/soft_position_constraint.py
"""

import warp as wp
from ..core.types import vec3d, mat33d

_ZERO = wp.constant(wp.float64(0.0))
_HALF = wp.constant(wp.float64(0.5))


@wp.kernel
def eval_spc_energy_kernel(
    positions: wp.array(dtype=vec3d),
    aim_positions: wp.array(dtype=vec3d),
    masses: wp.array(dtype=wp.float64),
    strengths: wp.array(dtype=wp.float64),
    is_constrained: wp.array(dtype=wp.int32),
    # output
    energy: wp.array(dtype=wp.float64),
):
    """Compute per-vertex SPC energy: E_i = 0.5 * s * m * ||x - x_aim||^2."""
    vid = wp.tid()
    if is_constrained[vid] == 0:
        energy[vid] = _ZERO
        return
    diff = positions[vid] - aim_positions[vid]
    sq_dist = wp.dot(diff, diff)
    energy[vid] = _HALF * strengths[vid] * masses[vid] * sq_dist


@wp.kernel
def eval_spc_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    aim_positions: wp.array(dtype=vec3d),
    masses: wp.array(dtype=wp.float64),
    strengths: wp.array(dtype=wp.float64),
    is_constrained: wp.array(dtype=wp.int32),
    # output (atomic_add into gradient)
    gradient: wp.array(dtype=vec3d),
):
    """Add SPC gradient: g_i = s * m * (x - x_aim)."""
    vid = wp.tid()
    if is_constrained[vid] == 0:
        return
    diff = positions[vid] - aim_positions[vid]
    scale = strengths[vid] * masses[vid]
    wp.atomic_add(gradient, vid, scale * diff)


@wp.kernel
def add_spc_to_bsr_diagonal_kernel(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat33d),
    masses: wp.array(dtype=wp.float64),
    strengths: wp.array(dtype=wp.float64),
    is_constrained: wp.array(dtype=wp.int32),
):
    """Add SPC Hessian (s*m*I) to BSR diagonal blocks."""
    vid = wp.tid()
    if is_constrained[vid] == 0:
        return
    diag_val = strengths[vid] * masses[vid]

    # Find diagonal entry for vertex vid in BSR
    row_start = offsets[vid]
    row_end = offsets[vid + 1]
    for idx in range(row_start, row_end):
        if columns[idx] == vid:
            old_val = values[idx]
            new_val = mat33d()
            for i in range(3):
                for j in range(3):
                    new_val[i, j] = old_val[i, j]
                new_val[i, i] = new_val[i, i] + diag_val
            values[idx] = new_val
            return
