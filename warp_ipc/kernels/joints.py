"""
GPU kernels for joint energy and gradient evaluation.

Revolute Joint: constrains rotation between two ABD bodies at an axis.
  E = 0.5 * kappa * (|x0-x2|^2 + |x1-x3|^2)
  where x_i = A_body * r_i + p_body

Prismatic Joint: constrains perpendicular displacement, allows axial sliding.
  E = 0.5 * kappa * (|P*(x0-x2)|^2 + |P*(x1-x3)|^2)
  where P = I - t*t^T projects out the axial component.

Each joint operates on proxy DOFs of two ABD bodies (8 proxy verts total).
"""

import warp as wp
from ..core.types import vec3d, vec4i

_ZERO = wp.constant(wp.float64(0.0))
_HALF = wp.constant(wp.float64(0.5))
_ONE = wp.constant(wp.float64(1.0))


@wp.func
def abd_transform_point(
    positions: wp.array(dtype=vec3d),
    proxy: vec4i,
    r: vec3d,
) -> vec3d:
    """Compute world position x = [dot(a1,r), dot(a2,r), dot(a3,r)] + p."""
    a1 = positions[proxy[0]]
    a2 = positions[proxy[1]]
    a3 = positions[proxy[2]]
    p = positions[proxy[3]]
    return vec3d(wp.dot(a1, r), wp.dot(a2, r), wp.dot(a3, r)) + p


# ─────────────────────────────────────────────────────────────────
# Revolute Joint
# ─────────────────────────────────────────────────────────────────

@wp.kernel
def revolute_joint_energy_kernel(
    positions: wp.array(dtype=vec3d),
    proxy_idx: wp.array(dtype=vec4i),
    body_ids: wp.array(dtype=wp.int32),      # (n_joints * 2,) flattened [body_a, body_b]
    rest_points: wp.array(dtype=vec3d),       # (n_joints * 4,) flattened [r0, r1, r2, r3]
    kappas: wp.array(dtype=wp.float64),       # (n_joints,)
    energy_buf: wp.array(dtype=wp.float64),   # (n_joints,) output
):
    """Compute revolute joint energy per joint."""
    ji = wp.tid()
    body_a = body_ids[ji * 2]
    body_b = body_ids[ji * 2 + 1]
    kappa = kappas[ji]
    r0 = rest_points[ji * 4 + 0]
    r1 = rest_points[ji * 4 + 1]
    r2 = rest_points[ji * 4 + 2]
    r3 = rest_points[ji * 4 + 3]

    pa = proxy_idx[body_a]
    pb = proxy_idx[body_b]

    x0 = abd_transform_point(positions, pa, r0)
    x1 = abd_transform_point(positions, pa, r1)
    x2 = abd_transform_point(positions, pb, r2)
    x3 = abd_transform_point(positions, pb, r3)

    d0 = x0 - x2
    d1 = x1 - x3
    energy_buf[ji] = _HALF * kappa * (wp.dot(d0, d0) + wp.dot(d1, d1))


@wp.kernel
def revolute_joint_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    proxy_idx: wp.array(dtype=vec4i),
    body_ids: wp.array(dtype=wp.int32),
    rest_points: wp.array(dtype=vec3d),
    kappas: wp.array(dtype=wp.float64),
    gradient: wp.array(dtype=vec3d),          # output (atomic_add)
):
    """Add revolute joint gradient to proxy DOFs (atomic_add)."""
    ji = wp.tid()
    body_a = body_ids[ji * 2]
    body_b = body_ids[ji * 2 + 1]
    kappa = kappas[ji]
    r0 = rest_points[ji * 4 + 0]
    r1 = rest_points[ji * 4 + 1]
    r2 = rest_points[ji * 4 + 2]
    r3 = rest_points[ji * 4 + 3]

    pa = proxy_idx[body_a]
    pb = proxy_idx[body_b]

    x0 = abd_transform_point(positions, pa, r0)
    x1 = abd_transform_point(positions, pa, r1)
    x2 = abd_transform_point(positions, pb, r2)
    x3 = abd_transform_point(positions, pb, r3)

    d0 = x0 - x2
    d1 = x1 - x3

    # Body A: g_ak = kappa * (d0[k]*r0 + d1[k]*r1) for affine rows, g_p = kappa*(d0+d1)
    for k in range(3):
        g_ak = kappa * (d0[k] * r0 + d1[k] * r1)
        wp.atomic_add(gradient, pa[k], g_ak)
    wp.atomic_add(gradient, pa[3], kappa * (d0 + d1))

    # Body B: g_bk = kappa * (-d0[k]*r2 - d1[k]*r3), g_p = kappa*(-d0-d1)
    for k in range(3):
        g_bk = kappa * ((_ZERO - d0[k]) * r2 + (_ZERO - d1[k]) * r3)
        wp.atomic_add(gradient, pb[k], g_bk)
    wp.atomic_add(gradient, pb[3], kappa * ((_ZERO - _ONE) * d0 + (_ZERO - _ONE) * d1))


# ─────────────────────────────────────────────────────────────────
# Prismatic Joint
# ─────────────────────────────────────────────────────────────────

@wp.kernel
def prismatic_joint_energy_kernel(
    positions: wp.array(dtype=vec3d),
    proxy_idx: wp.array(dtype=vec4i),
    body_ids: wp.array(dtype=wp.int32),
    rest_points: wp.array(dtype=vec3d),       # (n_joints * 4,) [r0_a, r1_a, r0_b, r1_b]
    kappas: wp.array(dtype=wp.float64),
    axes: wp.array(dtype=vec3d),              # (n_joints,) world-space axis direction
    energy_buf: wp.array(dtype=wp.float64),
):
    """Compute prismatic joint energy per joint."""
    ji = wp.tid()
    body_a = body_ids[ji * 2]
    body_b = body_ids[ji * 2 + 1]
    kappa = kappas[ji]
    t = axes[ji]
    r0_a = rest_points[ji * 4 + 0]
    r1_a = rest_points[ji * 4 + 1]
    r0_b = rest_points[ji * 4 + 2]
    r1_b = rest_points[ji * 4 + 3]

    pa = proxy_idx[body_a]
    pb = proxy_idx[body_b]

    x0 = abd_transform_point(positions, pa, r0_a)
    x1 = abd_transform_point(positions, pa, r1_a)
    x2 = abd_transform_point(positions, pb, r0_b)
    x3 = abd_transform_point(positions, pb, r1_b)

    d0 = x0 - x2
    d1 = x1 - x3
    # Project out axial component: d_perp = d - (d·t)*t
    d0_perp = d0 - wp.dot(d0, t) * t
    d1_perp = d1 - wp.dot(d1, t) * t

    energy_buf[ji] = _HALF * kappa * (wp.dot(d0_perp, d0_perp) + wp.dot(d1_perp, d1_perp))


@wp.kernel
def prismatic_joint_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    proxy_idx: wp.array(dtype=vec4i),
    body_ids: wp.array(dtype=wp.int32),
    rest_points: wp.array(dtype=vec3d),
    kappas: wp.array(dtype=wp.float64),
    axes: wp.array(dtype=vec3d),
    gradient: wp.array(dtype=vec3d),
):
    """Add prismatic joint gradient to proxy DOFs (atomic_add)."""
    ji = wp.tid()
    body_a = body_ids[ji * 2]
    body_b = body_ids[ji * 2 + 1]
    kappa = kappas[ji]
    t = axes[ji]
    r0_a = rest_points[ji * 4 + 0]
    r1_a = rest_points[ji * 4 + 1]
    r0_b = rest_points[ji * 4 + 2]
    r1_b = rest_points[ji * 4 + 3]

    pa = proxy_idx[body_a]
    pb = proxy_idx[body_b]

    x0 = abd_transform_point(positions, pa, r0_a)
    x1 = abd_transform_point(positions, pa, r1_a)
    x2 = abd_transform_point(positions, pb, r0_b)
    x3 = abd_transform_point(positions, pb, r1_b)

    d0 = x0 - x2
    d1 = x1 - x3
    d0_perp = d0 - wp.dot(d0, t) * t
    d1_perp = d1 - wp.dot(d1, t) * t

    # Body A: g_ak = kappa * (d0_perp[k]*r0_a + d1_perp[k]*r1_a), g_p = kappa*(d0_perp+d1_perp)
    for k in range(3):
        g_ak = kappa * (d0_perp[k] * r0_a + d1_perp[k] * r1_a)
        wp.atomic_add(gradient, pa[k], g_ak)
    wp.atomic_add(gradient, pa[3], kappa * (d0_perp + d1_perp))

    # Body B: negative
    for k in range(3):
        g_bk = kappa * ((_ZERO - d0_perp[k]) * r0_b + (_ZERO - d1_perp[k]) * r1_b)
        wp.atomic_add(gradient, pb[k], g_bk)
    wp.atomic_add(gradient, pb[3], kappa * ((_ZERO - _ONE) * d0_perp + (_ZERO - _ONE) * d1_perp))
