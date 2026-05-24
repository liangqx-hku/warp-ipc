"""
Distance computations as Warp device functions.

Ports py_ipc/distance/ to @wp.func for GPU execution.
Includes PP, PE, PT, and EE distance + gradient + Hessian.

Reference: LibUIPC src/backends/cuda/utils/distance/
"""

import warp as wp
from ..core.types import (
    WP_FLOAT, EPS, vec3d, vec6d, vec9d, vec12d,
    mat33d, mat66d, mat99d, mat1212d,
)

# ─────────────────────────────────────────────────────────────────────
# PT flag constants
# ─────────────────────────────────────────────────────────────────────
PT_FACE = 0
PT_EDGE_01 = 1
PT_EDGE_12 = 2
PT_EDGE_20 = 3
PT_VERTEX_0 = 4
PT_VERTEX_1 = 5
PT_VERTEX_2 = 6

# EE flag constants
EE_INTERIOR = 0
EE_E0_START = 1
EE_E0_END = 2
EE_E1_START = 3
EE_E1_END = 4
EE_PP_A0_B0 = 5
EE_PP_A0_B1 = 6
EE_PP_A1_B0 = 7
EE_PP_A1_B1 = 8


# =====================================================================
# Point-Point Distance
# =====================================================================

@wp.func
def pp_distance_squared(p0: vec3d, p1: vec3d) -> wp.float64:
    d = p0 - p1
    return wp.dot(d, d)


@wp.func
def pp_distance_gradient(p0: vec3d, p1: vec3d) -> vec6d:
    d = p0 - p1
    g = vec6d()
    g[0] = 2.0 * d[0]; g[1] = 2.0 * d[1]; g[2] = 2.0 * d[2]
    g[3] = -2.0 * d[0]; g[4] = -2.0 * d[1]; g[5] = -2.0 * d[2]
    return g


@wp.func
def pp_distance_hessian(p0: vec3d, p1: vec3d) -> mat66d:
    H = mat66d()
    for i in range(3):
        H[i, i] = 2.0
        H[i, i + 3] = -2.0
        H[i + 3, i] = -2.0
        H[i + 3, i + 3] = 2.0
    return H


# =====================================================================
# Point-Edge Distance
# =====================================================================

@wp.func
def _pe_compute_t(p: vec3d, e0: vec3d, e1: vec3d) -> wp.float64:
    edge = e1 - e0
    edge_len_sq = wp.dot(edge, edge)
    if edge_len_sq < EPS:
        return 0.0
    t = wp.dot(p - e0, edge) / edge_len_sq
    return wp.clamp(t, 0.0, 1.0)


@wp.func
def pe_distance_squared(p: vec3d, e0: vec3d, e1: vec3d) -> wp.float64:
    t = _pe_compute_t(p, e0, e1)
    closest = e0 + t * (e1 - e0)
    d = p - closest
    return wp.dot(d, d)


@wp.func
def pe_distance_gradient(p: vec3d, e0: vec3d, e1: vec3d) -> vec9d:
    t = _pe_compute_t(p, e0, e1)
    closest = e0 + t * (e1 - e0)
    d = p - closest
    g = vec9d()
    s = 1.0 - t
    for i in range(3):
        g[i] = 2.0 * d[i]
        g[3 + i] = -2.0 * s * d[i]
        g[6 + i] = -2.0 * t * d[i]
    return g


@wp.func
def pe_distance_hessian(p: vec3d, e0: vec3d, e1: vec3d) -> mat99d:
    t = _pe_compute_t(p, e0, e1)
    s = 1.0 - t
    H = mat99d()
    coeffs_0 = 1.0
    coeffs_1 = -s
    coeffs_2 = -t
    c = wp.vec3d(coeffs_0, coeffs_1, coeffs_2)
    for i in range(3):
        for j in range(3):
            val = 2.0 * c[i] * c[j]
            for k in range(3):
                H[3 * i + k, 3 * j + k] = val
    return H


# =====================================================================
# Point-Triangle Distance
# =====================================================================

@wp.func
def pt_closest_point_flag(
    p: vec3d, t0: vec3d, t1: vec3d, t2: vec3d
) -> wp.int32:
    """Classify PT distance type (7 cases). Returns flag and sets bary coords."""
    ab = t1 - t0
    ac = t2 - t0
    ap = p - t0

    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return PT_VERTEX_0

    bp = p - t1
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return PT_VERTEX_1

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return PT_EDGE_01

    cp = p - t2
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return PT_VERTEX_2

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return PT_EDGE_20

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        return PT_EDGE_12

    return PT_FACE


@wp.func
def _pt_bary(
    p: vec3d, t0: vec3d, t1: vec3d, t2: vec3d, flag: wp.int32
) -> vec3d:
    """Compute barycentric coordinates for the closest point."""
    if flag == PT_VERTEX_0:
        return vec3d(1.0, 0.0, 0.0)
    if flag == PT_VERTEX_1:
        return vec3d(0.0, 1.0, 0.0)
    if flag == PT_VERTEX_2:
        return vec3d(0.0, 0.0, 1.0)

    ab = t1 - t0
    ac = t2 - t0
    ap = p - t0

    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    bp = p - t1
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    cp = p - t2
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)

    if flag == PT_EDGE_01:
        v = d1 / (d1 - d3)
        return vec3d(1.0 - v, v, 0.0)
    if flag == PT_EDGE_12:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return vec3d(0.0, 1.0 - w, w)
    if flag == PT_EDGE_20:
        w = d2 / (d2 - d6)
        return vec3d(1.0 - w, 0.0, w)

    # PT_FACE
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return vec3d(1.0 - v - w, v, w)


@wp.func
def pt_distance_squared(
    p: vec3d, t0: vec3d, t1: vec3d, t2: vec3d
) -> wp.float64:
    flag = pt_closest_point_flag(p, t0, t1, t2)
    bary = _pt_bary(p, t0, t1, t2, flag)
    closest = bary[0] * t0 + bary[1] * t1 + bary[2] * t2
    d = p - closest
    return wp.dot(d, d)


@wp.func
def pt_distance_gradient(
    p: vec3d, t0: vec3d, t1: vec3d, t2: vec3d
) -> vec12d:
    flag = pt_closest_point_flag(p, t0, t1, t2)
    bary = _pt_bary(p, t0, t1, t2, flag)
    closest = bary[0] * t0 + bary[1] * t1 + bary[2] * t2
    d = p - closest
    g = vec12d()
    # coeffs: [1, -b0, -b1, -b2]
    c0 = 1.0
    c1 = -bary[0]
    c2 = -bary[1]
    c3 = -bary[2]
    for i in range(3):
        g[i] = 2.0 * c0 * d[i]
        g[3 + i] = 2.0 * c1 * d[i]
        g[6 + i] = 2.0 * c2 * d[i]
        g[9 + i] = 2.0 * c3 * d[i]
    return g


@wp.func
def pt_distance_hessian(
    p: vec3d, t0: vec3d, t1: vec3d, t2: vec3d
) -> mat1212d:
    flag = pt_closest_point_flag(p, t0, t1, t2)
    bary = _pt_bary(p, t0, t1, t2, flag)
    H = mat1212d()
    c0 = 1.0
    c1 = -bary[0]
    c2 = -bary[1]
    c3 = -bary[2]
    # Build 4x4 block Hessian
    # H[3i+k, 3j+k] = 2 * ci * cj for k=0,1,2
    coeffs = wp.vec4d(c0, c1, c2, c3)
    for i in range(4):
        for j in range(4):
            val = 2.0 * coeffs[i] * coeffs[j]
            for k in range(3):
                H[3 * i + k, 3 * j + k] = val
    return H


# =====================================================================
# Edge-Edge Distance
# =====================================================================

@wp.func
def _ee_closest_params(
    a0: vec3d, a1: vec3d, b0: vec3d, b1: vec3d
) -> wp.vec2d:
    """Returns (s, t) parameters for closest points on two edges."""
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    a = wp.dot(d1, d1)
    e = wp.dot(d2, d2)
    f = wp.dot(d2, r)
    s = 0.0
    t = 0.0

    if a <= EPS and e <= EPS:
        return wp.vec2d(0.0, 0.0)

    if a <= EPS:
        s = 0.0
        t = wp.clamp(f / e, 0.0, 1.0)
    elif e <= EPS:
        t = 0.0
        s = wp.clamp(-wp.dot(d1, r) / a, 0.0, 1.0)
    else:
        b_val = wp.dot(d1, d2)
        c = wp.dot(d1, r)
        denom = a * e - b_val * b_val
        if denom < EPS:
            s = 0.0
            t = wp.clamp(f / e, 0.0, 1.0)
        else:
            s = wp.clamp((b_val * f - c * e) / denom, 0.0, 1.0)
            t = (b_val * s + f) / e
            if t < 0.0:
                t = 0.0
                s = wp.clamp(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t = 1.0
                s = wp.clamp((b_val - c) / a, 0.0, 1.0)

    return wp.vec2d(s, t)


@wp.func
def ee_distance_squared(
    a0: vec3d, a1: vec3d, b0: vec3d, b1: vec3d
) -> wp.float64:
    params = _ee_closest_params(a0, a1, b0, b1)
    s = params[0]
    t = params[1]
    ca = a0 + s * (a1 - a0)
    cb = b0 + t * (b1 - b0)
    d = ca - cb
    return wp.dot(d, d)


@wp.func
def ee_distance_gradient(
    a0: vec3d, a1: vec3d, b0: vec3d, b1: vec3d
) -> vec12d:
    params = _ee_closest_params(a0, a1, b0, b1)
    s = params[0]
    t = params[1]
    ca = a0 + s * (a1 - a0)
    cb = b0 + t * (b1 - b0)
    d = ca - cb
    g = vec12d()
    s1 = 1.0 - s
    t1 = 1.0 - t
    for i in range(3):
        g[i] = 2.0 * s1 * d[i]
        g[3 + i] = 2.0 * s * d[i]
        g[6 + i] = -2.0 * t1 * d[i]
        g[9 + i] = -2.0 * t * d[i]
    return g


@wp.func
def ee_distance_hessian(
    a0: vec3d, a1: vec3d, b0: vec3d, b1: vec3d
) -> mat1212d:
    params = _ee_closest_params(a0, a1, b0, b1)
    s = params[0]
    t = params[1]
    H = mat1212d()
    coeffs = wp.vec4d(1.0 - s, s, -(1.0 - t), -t)
    for i in range(4):
        for j in range(4):
            val = 2.0 * coeffs[i] * coeffs[j]
            for k in range(3):
                H[3 * i + k, 3 * j + k] = val
    return H


@wp.func
def ee_cross_norm_squared(
    a0: vec3d, a1: vec3d, b0: vec3d, b1: vec3d
) -> wp.float64:
    ea = a1 - a0
    eb = b1 - b0
    c = wp.cross(ea, eb)
    return wp.dot(c, c)


@wp.func
def ee_parallel_threshold(
    a0: vec3d, a1: vec3d, b0: vec3d, b1: vec3d, eps_x: wp.float64
) -> wp.float64:
    ea = a1 - a0
    eb = b1 - b0
    return eps_x * eps_x * wp.dot(ea, ea) * wp.dot(eb, eb)
