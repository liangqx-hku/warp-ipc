"""
Kinetic energy kernels for BDF1 time integration.

Ports py_ipc/time_integration/bdf1.py to Warp GPU kernels.
Reference: LibUIPC src/backends/cuda/time_integrator/
"""

import warp as wp
from ..core.types import WP_FLOAT, vec3d


@wp.kernel
def predict_positions_kernel(
    positions: wp.array(dtype=vec3d),
    velocities: wp.array(dtype=vec3d),
    masses: wp.array(dtype=wp.float64),
    gravity: vec3d,
    dt: wp.float64,
    # output
    x_tilde: wp.array(dtype=vec3d),
):
    """x_tilde = x + v*dt + g*dt^2."""
    vid = wp.tid()
    x_tilde[vid] = positions[vid] + dt * velocities[vid] + (dt * dt) * gravity


@wp.kernel
def eval_kinetic_energy_kernel(
    positions: wp.array(dtype=vec3d),
    x_tilde: wp.array(dtype=vec3d),
    masses: wp.array(dtype=wp.float64),
    # output
    energy: wp.array(dtype=wp.float64),
):
    """E_k = 0.5 * m * ||x - x_tilde||^2 (per vertex).

    Note: libuipc convention has NO 1/dt^2 in kinetic energy.
    """
    vid = wp.tid()
    diff = positions[vid] - x_tilde[vid]
    energy[vid] = wp.float64(0.5) * masses[vid] * wp.dot(diff, diff)


@wp.kernel
def eval_kinetic_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    x_tilde: wp.array(dtype=vec3d),
    masses: wp.array(dtype=wp.float64),
    # output
    gradient: wp.array(dtype=vec3d),
):
    """g_k = m * (x - x_tilde)."""
    vid = wp.tid()
    diff = positions[vid] - x_tilde[vid]
    gradient[vid] = masses[vid] * diff


@wp.kernel
def update_velocity_kernel(
    x_new: wp.array(dtype=vec3d),
    x_old: wp.array(dtype=vec3d),
    dt: wp.float64,
    # output
    velocities: wp.array(dtype=vec3d),
):
    """v = (x_new - x_old) / dt."""
    vid = wp.tid()
    velocities[vid] = (x_new[vid] - x_old[vid]) / dt


@wp.kernel
def copy_positions_kernel(
    src: wp.array(dtype=vec3d),
    dst: wp.array(dtype=vec3d),
):
    vid = wp.tid()
    dst[vid] = src[vid]


@wp.kernel
def axpy_kernel(
    x: wp.array(dtype=vec3d),
    dx: wp.array(dtype=vec3d),
    alpha: wp.float64,
    # output
    result: wp.array(dtype=vec3d),
):
    """result = x + alpha * dx."""
    vid = wp.tid()
    result[vid] = x[vid] + alpha * dx[vid]


@wp.kernel
def scale_array_kernel(
    arr: wp.array(dtype=vec3d),
    s: wp.float64,
):
    """arr *= s (in-place scale)."""
    vid = wp.tid()
    arr[vid] = s * arr[vid]
