"""
FEM utility functions as Warp device functions.

Ports py_ipc/math/fem_utils.py to @wp.func for GPU execution.
Reference: LibUIPC src/backends/cuda/finite_element/
"""

import warp as wp
from ..core.types import WP_FLOAT, vec3d, mat33d

# Float64 constants for use inside kernels
_ZERO = wp.constant(wp.float64(0.0))
_SIX = wp.constant(wp.float64(6.0))


@wp.func
def compute_Ds(y0: vec3d, y1: vec3d, y2: vec3d, y3: vec3d) -> mat33d:
    """Deformed shape matrix Ds = [y1-y0 | y2-y0 | y3-y0]."""
    e0 = y1 - y0
    e1 = y2 - y0
    e2 = y3 - y0
    return mat33d(
        e0[0], e1[0], e2[0],
        e0[1], e1[1], e2[1],
        e0[2], e1[2], e2[2],
    )


@wp.func
def compute_F(Ds: mat33d, Dm_inv: mat33d) -> mat33d:
    """Deformation gradient F = Ds * Dm_inv."""
    return Ds * Dm_inv


@wp.func
def compute_J(F: mat33d) -> wp.float64:
    """Jacobian determinant J = det(F)."""
    return wp.determinant(F)


@wp.func
def compute_Ic(F: mat33d) -> wp.float64:
    """First invariant Ic = ||F||_F^2 = trace(F^T F)."""
    s = wp.float64(0.0)
    for i in range(3):
        for j in range(3):
            s = s + F[i, j] * F[i, j]
    return s


@wp.func
def cofactor_matrix(F: mat33d) -> mat33d:
    """Cofactor matrix C of F. C = dJ/dF."""
    return mat33d(
        F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1],
        -(F[1, 0] * F[2, 2] - F[1, 2] * F[2, 0]),
        F[1, 0] * F[2, 1] - F[1, 1] * F[2, 0],
        -(F[0, 1] * F[2, 2] - F[0, 2] * F[2, 1]),
        F[0, 0] * F[2, 2] - F[0, 2] * F[2, 0],
        -(F[0, 0] * F[2, 1] - F[0, 1] * F[2, 0]),
        F[0, 1] * F[1, 2] - F[0, 2] * F[1, 1],
        -(F[0, 0] * F[1, 2] - F[0, 2] * F[1, 0]),
        F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0],
    )


@wp.func
def skew_symmetric(v: vec3d) -> mat33d:
    """Skew-symmetric (hat) matrix [v]_x."""
    return mat33d(
        _ZERO, -v[2], v[1],
        v[2], _ZERO, -v[0],
        -v[1], v[0], _ZERO,
    )


@wp.func
def compute_element_volume(x0: vec3d, x1: vec3d, x2: vec3d, x3: vec3d) -> wp.float64:
    """Volume of a tetrahedron: V = |det(Dm)| / 6."""
    Dm = compute_Ds(x0, x1, x2, x3)
    return wp.abs(wp.determinant(Dm)) / _SIX


@wp.func
def compute_Dm_inv(x0: vec3d, x1: vec3d, x2: vec3d, x3: vec3d) -> mat33d:
    """Inverse reference shape matrix Dm^{-1}."""
    Dm = compute_Ds(x0, x1, x2, x3)
    return wp.inverse(Dm)
