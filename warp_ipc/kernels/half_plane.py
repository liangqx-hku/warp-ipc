"""
Half-plane contact kernels for IPC with codim-IPC thickness support.

Distance: D = (N . (v - P))^2  (squared signed distance)
Gradient: dD/dv = 2 * (N . (v - P)) * N
Hessian:  d2D/dv2 = 2 * N * N^T

CCD: Simple line-plane intersection with thickness offset.

Reference: LibUIPC
  - src/backends/cuda/contact_system/contact_models/ipc_vertex_half_plane_contact_function.h
  - src/backends/cuda/collision_detection/filters/easy_vertex_half_plane_trajectory_filter.cu
  - src/backends/cuda/utils/codim_thickness.h
"""

import warp as wp
from ..core.types import WP_FLOAT, vec3d, mat33d
from .barrier import (
    codim_barrier_function, codim_barrier_gradient, codim_barrier_hessian,
    codim_is_active,
)

# Float64 constants
_ZERO = wp.constant(wp.float64(0.0))
_ONE = wp.constant(wp.float64(1.0))
_TWO = wp.constant(wp.float64(2.0))
_EPS = wp.constant(wp.float64(1e-20))
_TOI_MISS = wp.constant(wp.float64(1.1))
_CCD_ETA = wp.constant(wp.float64(0.1))


# ---------------------------------------------------------------------
# Distance device functions
# ---------------------------------------------------------------------

@wp.func
def half_plane_distance_squared(v: vec3d, P: vec3d, N: vec3d) -> wp.float64:
    """D = (N . (v - P))^2."""
    d = wp.dot(N, v - P)
    return d * d


@wp.func
def half_plane_signed_distance(v: vec3d, P: vec3d, N: vec3d) -> wp.float64:
    """Signed distance from vertex to half-plane (positive = outside)."""
    return wp.dot(N, v - P)


@wp.func
def half_plane_distance_gradient(v: vec3d, P: vec3d, N: vec3d) -> vec3d:
    """dD/dv = 2 * (N . (v - P)) * N."""
    d = wp.dot(N, v - P)
    return _TWO * d * N


@wp.func
def half_plane_distance_hessian(N: vec3d) -> mat33d:
    """d2D/dv2 = 2 * N * N^T."""
    return mat33d(
        _TWO * N[0] * N[0], _TWO * N[0] * N[1], _TWO * N[0] * N[2],
        _TWO * N[1] * N[0], _TWO * N[1] * N[1], _TWO * N[1] * N[2],
        _TWO * N[2] * N[0], _TWO * N[2] * N[1], _TWO * N[2] * N[2],
    )


# ---------------------------------------------------------------------
# Contact detection kernel (with thickness)
# ---------------------------------------------------------------------

@wp.kernel
def detect_half_plane_contacts_kernel(
    positions: wp.array(dtype=vec3d),
    surf_verts: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    plane_P: vec3d,
    plane_N: vec3d,
    d_hats: wp.array(dtype=wp.float64),
    contact_flags: wp.array(dtype=wp.int32),
):
    """Mark surface vertices within codim active range of a half-plane.

    Active range: xi^2 < D < (xi + d_hat)^2, where xi = vertex thickness.
    Half-plane has 0 thickness, so xi = thickness_vertex.
    """
    tid = wp.tid()
    vi = surf_verts[tid]
    d_hat = d_hats[vi]
    D = half_plane_distance_squared(positions[vi], plane_P, plane_N)
    xi = thicknesses[vi]  # half-plane thickness = 0, so xi = vertex thickness
    if codim_is_active(D, xi, d_hat) == 1:
        contact_flags[tid] = 1
    else:
        contact_flags[tid] = 0


# ---------------------------------------------------------------------
# Barrier energy / gradient / Hessian kernels (with thickness)
# ---------------------------------------------------------------------

@wp.kernel
def eval_half_plane_barrier_energy_kernel(
    contact_verts: wp.array(dtype=wp.int32),
    positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    plane_P: vec3d,
    plane_N: vec3d,
    d_hats: wp.array(dtype=wp.float64),
    kappa: wp.float64,
    dt_sq: wp.float64,
    energy: wp.array(dtype=wp.float64),
):
    """Evaluate codim-IPC barrier energy for each vertex-halfplane contact."""
    tid = wp.tid()
    vi = contact_verts[tid]
    d_hat = d_hats[vi]
    v = positions[vi]
    D = half_plane_distance_squared(v, plane_P, plane_N)
    xi = thicknesses[vi]
    energy[tid] = dt_sq * codim_barrier_function(D, kappa, d_hat, xi)


@wp.kernel
def eval_half_plane_barrier_gradient_kernel(
    contact_verts: wp.array(dtype=wp.int32),
    positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    plane_P: vec3d,
    plane_N: vec3d,
    d_hats: wp.array(dtype=wp.float64),
    kappa: wp.float64,
    dt_sq: wp.float64,
    gradient: wp.array(dtype=vec3d),
):
    """Evaluate and scatter codim-IPC barrier gradient for vertex-halfplane contacts."""
    tid = wp.tid()
    vi = contact_verts[tid]
    d_hat = d_hats[vi]
    v = positions[vi]
    D = half_plane_distance_squared(v, plane_P, plane_N)
    xi = thicknesses[vi]
    if codim_is_active(D, xi, d_hat) == 0:
        return

    dBdD = codim_barrier_gradient(D, kappa, d_hat, xi)
    dDdv = half_plane_distance_gradient(v, plane_P, plane_N)
    wp.atomic_add(gradient, vi, dt_sq * dBdD * dDdv)


@wp.kernel
def eval_half_plane_barrier_hessian_kernel(
    contact_verts: wp.array(dtype=wp.int32),
    positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    plane_P: vec3d,
    plane_N: vec3d,
    d_hats: wp.array(dtype=wp.float64),
    kappa: wp.float64,
    dt_sq: wp.float64,
    # output: per-contact 3x3 Hessian blocks (vertex-vertex diagonal)
    hessian_diag_rows: wp.array(dtype=wp.int32),
    hessian_diag_cols: wp.array(dtype=wp.int32),
    hessian_diag_values: wp.array(dtype=mat33d),
):
    """Evaluate codim-IPC barrier Hessian for vertex-halfplane contacts.

    H = d2B/dD2 * dD/dv * dD/dv^T + dB/dD * d2D/dv2
    """
    tid = wp.tid()
    vi = contact_verts[tid]
    d_hat = d_hats[vi]
    v = positions[vi]
    D = half_plane_distance_squared(v, plane_P, plane_N)
    xi = thicknesses[vi]
    if codim_is_active(D, xi, d_hat) == 0:
        hessian_diag_rows[tid] = vi
        hessian_diag_cols[tid] = vi
        hessian_diag_values[tid] = mat33d()
        return

    dBdD = codim_barrier_gradient(D, kappa, d_hat, xi)
    d2BdD2 = codim_barrier_hessian(D, kappa, d_hat, xi)
    dDdv = half_plane_distance_gradient(v, plane_P, plane_N)
    d2Ddv2 = half_plane_distance_hessian(plane_N)

    # Full Hessian: H = d2B/dD2 * dD/dv * dD/dv^T + dB/dD * d2D/dv2
    # Matching libuipc ipc_vertex_half_plane_contact_function.h line 57:
    #   H = ddBddD * dDdx * dDdx.transpose() + dBdD * ddDddx;
    # No SPD projection needed: the global system is PD with kinetic energy.
    H = mat33d()
    for i in range(3):
        for j in range(3):
            H[i, j] = dt_sq * (d2BdD2 * dDdv[i] * dDdv[j] + dBdD * d2Ddv2[i, j])

    hessian_diag_rows[tid] = vi
    hessian_diag_cols[tid] = vi
    hessian_diag_values[tid] = H


# ---------------------------------------------------------------------
# CCD: vertex-halfplane trajectory filtering (with thickness)
# Reference: easy_vertex_half_plane_trajectory_filter.cu
# ---------------------------------------------------------------------

@wp.kernel
def ccd_half_plane_kernel(
    contact_verts: wp.array(dtype=wp.int32),
    x_start: wp.array(dtype=vec3d),
    x_end: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    plane_P: vec3d,
    plane_N: vec3d,
    toi_out: wp.array(dtype=wp.float64),
):
    """Compute TOI for each vertex moving toward a half-plane.

    CCD prevents vertex from reaching thickness distance from plane.
    t0 = signed_distance - thickness
    toi = t0 / speed * (1 - eta)

    Reference: easy_vertex_half_plane_trajectory_filter.cu line 189
    """
    tid = wp.tid()
    vi = contact_verts[tid]
    v0 = x_start[vi]
    v1 = x_end[vi]
    dv = v1 - v0

    # Approach speed along normal
    speed = wp.dot(plane_N, dv) * (_ZERO - _ONE)  # = -N.dv

    if speed <= _ZERO:
        # Moving away from plane
        toi_out[tid] = _TOI_MISS
        return

    # Current signed distance minus thickness
    thickness = thicknesses[vi]
    diff = plane_P - v0
    t0 = wp.dot(plane_N, diff) * (_ZERO - _ONE) - thickness

    if t0 <= _ZERO:
        # Already past the thickness boundary
        toi_out[tid] = _ZERO
        return

    # toi = t0 / speed * (1 - eta)
    toi = t0 / speed * (_ONE - _CCD_ETA)
    toi_out[tid] = toi


@wp.kernel
def ccd_half_plane_all_surf_kernel(
    surf_verts: wp.array(dtype=wp.int32),
    x_start: wp.array(dtype=vec3d),
    x_end: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    plane_P: vec3d,
    plane_N: vec3d,
    toi_min: wp.array(dtype=wp.float64),
):
    """CCD for ALL surface vertices against a half-plane.

    Unlike ccd_half_plane_kernel, this takes surf_verts (all surface verts)
    and writes the minimum TOI via atomic_min to toi_min[0].
    Used to prevent penetration even when no HP contacts were pre-detected.
    """
    tid = wp.tid()
    vi = surf_verts[tid]
    v0 = x_start[vi]
    v1 = x_end[vi]
    dv = v1 - v0

    speed = wp.dot(plane_N, dv) * (_ZERO - _ONE)
    if speed <= _ZERO:
        return

    thickness = thicknesses[vi]
    diff = plane_P - v0
    t0 = wp.dot(plane_N, diff) * (_ZERO - _ONE) - thickness

    if t0 <= _ZERO:
        wp.atomic_min(toi_min, 0, _ZERO)
        return

    toi = t0 / speed * (_ONE - _CCD_ETA)
    wp.atomic_min(toi_min, 0, toi)


# =====================================================================
# CFL kernels (unchanged - CFL doesn't need thickness)
# =====================================================================

@wp.kernel
def cfl_step_size_kernel(
    dx: wp.array(dtype=vec3d),
    d_hat: wp.float64,
    max_disp_sq: wp.array(dtype=wp.float64),
):
    """Compute maximum squared displacement for CFL condition."""
    vid = wp.tid()
    d = dx[vid]
    d2 = wp.dot(d, d)
    wp.atomic_max(max_disp_sq, 0, d2)


@wp.kernel
def cfl_step_size_surf_kernel(
    dx: wp.array(dtype=vec3d),
    surf_verts: wp.array(dtype=wp.int32),
    max_disp_sq: wp.array(dtype=wp.float64),
):
    """CFL over surface vertices only (excludes ABD proxy DOFs)."""
    tid = wp.tid()
    vid = surf_verts[tid]
    d = dx[vid]
    d2 = wp.dot(d, d)
    wp.atomic_max(max_disp_sq, 0, d2)


@wp.kernel
def cfl_world_space_surf_kernel(
    positions: wp.array(dtype=vec3d),
    x_trial: wp.array(dtype=vec3d),
    surf_verts: wp.array(dtype=wp.int32),
    max_disp_sq: wp.array(dtype=wp.float64),
):
    """CFL using world-space displacement between positions and x_trial."""
    tid = wp.tid()
    vid = surf_verts[tid]
    d = x_trial[vid] - positions[vid]
    d2 = wp.dot(d, d)
    wp.atomic_max(max_disp_sq, 0, d2)


@wp.kernel
def cfl_world_space_active_kernel(
    positions: wp.array(dtype=vec3d),
    x_trial: wp.array(dtype=vec3d),
    surf_verts: wp.array(dtype=wp.int32),
    vert_is_active: wp.array(dtype=wp.int32),
    max_disp_sq: wp.array(dtype=wp.float64),
):
    """CFL using world-space displacement, only for active contact vertices."""
    tid = wp.tid()
    vid = surf_verts[tid]
    if vert_is_active[vid] == 0:
        return
    d = x_trial[vid] - positions[vid]
    d2 = wp.dot(d, d)
    wp.atomic_max(max_disp_sq, 0, d2)


@wp.kernel
def cfl_active_kernel(
    dx: wp.array(dtype=vec3d),
    vert_is_active: wp.array(dtype=wp.int32),
    max_disp_sq: wp.array(dtype=wp.float64),
):
    """CFL over active contact vertices only (non-ABD path)."""
    vid = wp.tid()
    if vert_is_active[vid] == 0:
        return
    d = dx[vid]
    d2 = wp.dot(d, d)
    wp.atomic_max(max_disp_sq, 0, d2)


@wp.kernel
def label_hp_active_verts_kernel(
    contact_verts: wp.array(dtype=wp.int32),
    positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    plane_P: vec3d,
    plane_N: vec3d,
    d_hats: wp.array(dtype=wp.float64),
    vert_is_active: wp.array(dtype=wp.int32),
):
    """Label vertices near a half-plane as active contact vertices."""
    tid = wp.tid()
    vid = contact_verts[tid]
    d_hat = d_hats[vid]
    p = positions[vid]
    diff = p - plane_P
    signed_d = wp.dot(diff, plane_N)
    D = signed_d * signed_d
    xi = thicknesses[vid]
    if codim_is_active(D, xi, d_hat) == 1:
        vert_is_active[vid] = 1
