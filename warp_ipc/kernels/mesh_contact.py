"""
Mesh-mesh contact barrier GPU kernels.

Computes IPC barrier energy/gradient/Hessian for:
- Point-Triangle (PT) contact pairs
- Edge-Edge (EE) contact pairs

Uses chain rule: E = B(D(x)), where B is the log-barrier and D is squared distance.
  dE/dx = dB/dD * dD/dx
  d²E/dx² = d²B/dD² * (dD/dx)(dD/dx)^T + dB/dD * d²D/dx²

The Hessian is applied as a matrix-vector product (no BSR storage needed).
Contact pairs change every Newton iteration, so we use a callback approach.

Reference: py_ipc/contact/normal_contact.py
"""

import warp as wp
from ..core.types import vec3d, vec2i, vec3i, vec4i, vec6d, vec9d, vec12d, mat33d, mat66d, mat99d, mat1212d
from .distance_hessian import (
    _pp_dist_hess, _pe_dist_hess, _pe_dist_hess_pe3d,
    _ee_dist_hess, _ee_dist_hess_ee4, _ee_flag,
    _pt_dist_hess, _pt_dist_hess_pt4,
    _make_spd_6x6, _make_spd_9x9, _make_spd_12x12,
    _make_spd_12x12_pt_flagged, _make_spd_12x12_ee_flagged,
)
from .ee_mollifier import (
    ee_mollifier_threshold, ee_mollifier, ee_mollifier_gradient, ee_mollifier_hessian,
)

_ZERO = wp.constant(wp.float64(0.0))
_ONE = wp.constant(wp.float64(1.0))
_TWO = wp.constant(wp.float64(2.0))
_THREE = wp.constant(wp.float64(3.0))
_FOUR = wp.constant(wp.float64(4.0))
_EPS = wp.constant(wp.float64(1e-20))
_HALF = wp.constant(wp.float64(0.5))
_NEG_ONE = wp.constant(wp.float64(-1.0))
_NEG_TWO = wp.constant(wp.float64(-2.0))
_EPS_PARALLEL = wp.constant(wp.float64(1e-3))
_LARGE = wp.constant(wp.float64(1e20))


# ── Inline codim-IPC barrier functions with thickness (xi) ──
# Reference: libuipc codim_ipc_contact.inl (KappaBarrier, dKappaBarrierdD, ddKappaBarrierddD)
# B(D) = -κ * (D - ξ² - d̂² - 2d̂ξ)² * log((D - ξ²) / (d̂² + 2d̂ξ))
# Active range: ξ² < D < (ξ + d̂)²
# When ξ = 0, reduces to standard IPC barrier.

@wp.func
def _codim_is_active(D: wp.float64, xi: wp.float64, d_hat: wp.float64) -> wp.int32:
    lower = xi * xi
    upper = xi + d_hat
    upper = upper * upper
    if D > lower and D < upper:
        return 1
    return 0

@wp.func
def _barrier_fn(D: wp.float64, kappa: wp.float64, d_hat: wp.float64, xi: wp.float64) -> wp.float64:
    x0 = xi * xi
    x1 = d_hat * d_hat + _TWO * d_hat * xi
    D_shifted = D - x0
    upper = x0 + x1
    if D >= upper:
        return _ZERO
    if D_shifted <= _EPS:
        return _LARGE * kappa
    diff = D - x0 - x1
    log_term = wp.log(D_shifted / x1)
    return kappa * diff * diff * log_term * (_ZERO - _ONE)

@wp.func
def _barrier_grad(D: wp.float64, kappa: wp.float64, d_hat: wp.float64, xi: wp.float64) -> wp.float64:
    x0 = xi * xi
    x1 = D - x0
    x2 = d_hat * d_hat
    x3 = d_hat * xi
    x4 = x2 + _TWO * x3
    upper = x0 + x4
    if D >= upper:
        return _ZERO
    if x1 <= _EPS:
        return _LARGE * kappa * (_ZERO - _ONE)
    diff = D - x0 - x4
    return kappa * (_TWO * diff * wp.log(x1 / x4) + diff * diff / x1) * (_ZERO - _ONE)

@wp.func
def _barrier_hess(D: wp.float64, kappa: wp.float64, d_hat: wp.float64, xi: wp.float64) -> wp.float64:
    x0 = xi * xi
    x1 = D - x0
    x2 = d_hat * d_hat
    x3 = d_hat * xi
    x4 = x2 + _TWO * x3
    upper = x0 + x4
    if D >= upper:
        return _ZERO
    if x1 <= _EPS:
        return _LARGE * kappa
    x5 = _TWO * kappa
    diff = D - x0 - x4
    return kappa * diff * diff / (x1 * x1) - x5 * wp.log(x1 / x4) - x5 * (_TWO * D - _TWO * x0 - _TWO * x2 - _FOUR * x3) / x1


# ── Inline PT distance functions ──

@wp.func
def _pt_flag(p: vec3d, t0: vec3d, t1: vec3d, t2: vec3d) -> wp.int32:
    ab = t1 - t0
    ac = t2 - t0
    ap = p - t0
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return 4  # PT_VERTEX_0
    bp = p - t1
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return 5  # PT_VERTEX_1
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return 1  # PT_EDGE_01
    cp = p - t2
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return 6  # PT_VERTEX_2
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return 3  # PT_EDGE_20
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        return 2  # PT_EDGE_12
    return 0  # PT_FACE


@wp.func
def _pt_bary(p: vec3d, t0: vec3d, t1: vec3d, t2: vec3d, flag: wp.int32) -> vec3d:
    if flag == 4:
        return vec3d(_ONE, _ZERO, _ZERO)
    if flag == 5:
        return vec3d(_ZERO, _ONE, _ZERO)
    if flag == 6:
        return vec3d(_ZERO, _ZERO, _ONE)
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
    if flag == 1:  # EDGE_01
        v = d1 / (d1 - d3)
        return vec3d(_ONE - v, v, _ZERO)
    if flag == 2:  # EDGE_12
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return vec3d(_ZERO, _ONE - w, w)
    if flag == 3:  # EDGE_20
        w = d2 / (d2 - d6)
        return vec3d(_ONE - w, _ZERO, w)
    # FACE
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = _ONE / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return vec3d(_ONE - v - w, v, w)


@wp.func
def _pt_dist_sq(p: vec3d, t0: vec3d, t1: vec3d, t2: vec3d) -> wp.float64:
    flag = _pt_flag(p, t0, t1, t2)
    bary = _pt_bary(p, t0, t1, t2, flag)
    closest = bary[0] * t0 + bary[1] * t1 + bary[2] * t2
    d = p - closest
    return wp.dot(d, d)


@wp.func
def _pt_dist_grad(p: vec3d, t0: vec3d, t1: vec3d, t2: vec3d) -> vec12d:
    flag = _pt_flag(p, t0, t1, t2)
    bary = _pt_bary(p, t0, t1, t2, flag)
    closest = bary[0] * t0 + bary[1] * t1 + bary[2] * t2
    d = p - closest
    g = vec12d()
    c0 = _ONE
    c1 = _ZERO - bary[0]
    c2 = _ZERO - bary[1]
    c3 = _ZERO - bary[2]
    for i in range(3):
        g[i] = _TWO * c0 * d[i]
        g[3 + i] = _TWO * c1 * d[i]
        g[6 + i] = _TWO * c2 * d[i]
        g[9 + i] = _TWO * c3 * d[i]
    return g


# ── Inline EE distance functions ──

@wp.func
def _ee_params(a0: vec3d, a1: vec3d, b0: vec3d, b1: vec3d) -> wp.vec2d:
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    a = wp.dot(d1, d1)
    e = wp.dot(d2, d2)
    f = wp.dot(d2, r)
    s = _ZERO
    t = _ZERO
    if a <= 1e-20 and e <= 1e-20:
        return wp.vec2d(_ZERO, _ZERO)
    if a <= 1e-20:
        s = _ZERO
        t = wp.clamp(f / e, _ZERO, _ONE)
    elif e <= 1e-20:
        t = _ZERO
        s = wp.clamp((_ZERO - wp.dot(d1, r)) / a, _ZERO, _ONE)
    else:
        b_val = wp.dot(d1, d2)
        c = wp.dot(d1, r)
        denom = a * e - b_val * b_val
        if denom < 1e-20:
            s = _ZERO
            t = wp.clamp(f / e, _ZERO, _ONE)
        else:
            s = wp.clamp((b_val * f - c * e) / denom, _ZERO, _ONE)
            t = (b_val * s + f) / e
            if t < 0.0:
                t = _ZERO
                s = wp.clamp((_ZERO - c) / a, _ZERO, _ONE)
            elif t > 1.0:
                t = _ONE
                s = wp.clamp((b_val - c) / a, _ZERO, _ONE)
    return wp.vec2d(s, t)


@wp.func
def _ee_dist_sq(a0: vec3d, a1: vec3d, b0: vec3d, b1: vec3d) -> wp.float64:
    params = _ee_params(a0, a1, b0, b1)
    s = params[0]
    t = params[1]
    ca = a0 + s * (a1 - a0)
    cb = b0 + t * (b1 - b0)
    d = ca - cb
    return wp.dot(d, d)


@wp.func
def _ee_dist_grad(a0: vec3d, a1: vec3d, b0: vec3d, b1: vec3d) -> vec12d:
    params = _ee_params(a0, a1, b0, b1)
    s = params[0]
    t = params[1]
    ca = a0 + s * (a1 - a0)
    cb = b0 + t * (b1 - b0)
    d = ca - cb
    g = vec12d()
    s1 = _ONE - s
    t1 = _ONE - t
    for i in range(3):
        g[i] = _TWO * s1 * d[i]
        g[3 + i] = _TWO * s * d[i]
        g[6 + i] = _NEG_TWO * t1 * d[i]
        g[9 + i] = _NEG_TWO * t * d[i]
    return g


# =====================================================================
# Distance evaluation kernels (used for active set detection)
# =====================================================================

@wp.kernel
def eval_pt_distances_kernel(
    positions: wp.array(dtype=vec3d),
    surf_tris: wp.array(dtype=vec3i),
    thicknesses: wp.array(dtype=wp.float64),
    pt_candidates: wp.array(dtype=vec2i),
    pt_distances: wp.array(dtype=wp.float64),
    pt_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
):
    """Compute PT distances for all candidates; flag active ones (codim-IPC)."""
    cid = wp.tid()
    # Per-pair d_hat (matching libuipc primitive_d_hat.h)
    pair_tmp = pt_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_tris[pair_tmp[1]][0]]) * _HALF
    pair = pt_candidates[cid]
    vi = pair[0]
    ti = pair[1]

    tri = surf_tris[ti]
    p = positions[vi]
    t0 = positions[tri[0]]
    t1 = positions[tri[1]]
    t2 = positions[tri[2]]

    D = _pt_dist_sq(p, t0, t1, t2)
    pt_distances[cid] = D

    # xi = thickness_P + thickness_T (use tri[0] as representative)
    xi = thicknesses[vi] + thicknesses[tri[0]]

    # Keep ALL active PT candidates (including degenerated PE/PP cases).
    # The clamped barycentric distance gives the correct distance regardless
    # of degeneration type. libuipc routes degenerated PT→PE/PP to separate
    # lists but still computes barriers for all of them.
    if _codim_is_active(D, xi, d_hat) == 1:
        pt_active[cid] = 1
    else:
        pt_active[cid] = 0


@wp.kernel
def eval_ee_distances_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    ee_candidates: wp.array(dtype=vec2i),
    ee_distances: wp.array(dtype=wp.float64),
    ee_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
):
    """Compute EE distances for all candidates; flag active ones (codim-IPC)."""
    cid = wp.tid()
    pair_tmp = ee_candidates[cid]
    d_hat = (d_hats[surf_edges[pair_tmp[0]][0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF
    pair = ee_candidates[cid]
    ea_idx = pair[0]
    eb_idx = pair[1]

    ea = surf_edges[ea_idx]
    eb = surf_edges[eb_idx]

    a0 = positions[ea[0]]
    a1 = positions[ea[1]]
    b0 = positions[eb[0]]
    b1 = positions[eb[1]]

    D = _ee_dist_sq(a0, a1, b0, b1)
    ee_distances[cid] = D

    # Keep ALL active EE candidates (including degenerated PE/PP cases).
    # Matching libuipc (distance_flagged.h): edge_edge_distance_flag classifies
    # each EE pair but ALL contribute barrier forces. Degenerate EE→PE/PP cases
    # are handled by the clamped distance functions (_ee_dist_sq, _ee_dist_grad)
    # and by flag-based dispatch in the Hessian (_ee_dist_hess via _ee_flag).
    xi = thicknesses[ea[0]] + thicknesses[eb[0]]
    if _codim_is_active(D, xi, d_hat) == 1:
        ee_active[cid] = 1
    else:
        ee_active[cid] = 0


# =====================================================================
# PT Contact Kernels
# =====================================================================

@wp.kernel
def eval_pt_barrier_energy_kernel(
    positions: wp.array(dtype=vec3d),
    surf_tris: wp.array(dtype=vec3i),
    thicknesses: wp.array(dtype=wp.float64),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    energy: wp.array(dtype=wp.float64),
):
    """Compute codim-IPC barrier energy for active PT pairs: E = dt² * B(D)."""
    cid = wp.tid()
    if pt_active[cid] == 0:
        return
    kappa = kappas[cid]
    # Per-pair d_hat (matching libuipc primitive_d_hat.h)
    pair_tmp = pt_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_tris[pair_tmp[1]][0]]) * _HALF

    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]

    p = positions[vi]
    t0 = positions[tri[0]]
    t1 = positions[tri[1]]
    t2 = positions[tri[2]]

    D = _pt_dist_sq(p, t0, t1, t2)
    xi = thicknesses[vi] + thicknesses[tri[0]]
    E = _barrier_fn(D, kappa, d_hat, xi)
    energy[cid] = dt_sq * E


@wp.kernel
def eval_pt_barrier_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    surf_tris: wp.array(dtype=vec3i),
    thicknesses: wp.array(dtype=wp.float64),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    gradient: wp.array(dtype=vec3d),
):
    """Compute codim-IPC barrier gradient for active PT pairs."""
    cid = wp.tid()
    if pt_active[cid] == 0:
        return
    kappa = kappas[cid]
    # Per-pair d_hat (matching libuipc primitive_d_hat.h)
    pair_tmp = pt_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_tris[pair_tmp[1]][0]]) * _HALF

    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]

    p = positions[vi]
    t0 = positions[tri[0]]
    t1 = positions[tri[1]]
    t2 = positions[tri[2]]

    D = _pt_dist_sq(p, t0, t1, t2)
    xi = thicknesses[vi] + thicknesses[tri[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return

    bG = _barrier_grad(D, kappa, d_hat, xi)
    dG = _pt_dist_grad(p, t0, t1, t2)

    scale = dt_sq * bG

    wp.atomic_add(gradient, vi, vec3d(scale * dG[0], scale * dG[1], scale * dG[2]))
    wp.atomic_add(gradient, tri[0], vec3d(scale * dG[3], scale * dG[4], scale * dG[5]))
    wp.atomic_add(gradient, tri[1], vec3d(scale * dG[6], scale * dG[7], scale * dG[8]))
    wp.atomic_add(gradient, tri[2], vec3d(scale * dG[9], scale * dG[10], scale * dG[11]))


@wp.kernel
def pt_barrier_hessian_matvec_kernel(
    positions: wp.array(dtype=vec3d),
    surf_tris: wp.array(dtype=vec3i),
    thicknesses: wp.array(dtype=wp.float64),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Compute Hessian-vector product for PT barrier (codim-IPC)."""
    cid = wp.tid()
    if pt_active[cid] == 0:
        return
    kappa = kappas[cid]
    # Per-pair d_hat (matching libuipc primitive_d_hat.h)
    pair_tmp = pt_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_tris[pair_tmp[1]][0]]) * _HALF

    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]
    t0i = tri[0]
    t1i = tri[1]
    t2i = tri[2]

    p = positions[vi]
    t0 = positions[t0i]
    t1 = positions[t1i]
    t2 = positions[t2i]

    D = _pt_dist_sq(p, t0, t1, t2)
    xi = thicknesses[vi] + thicknesses[tri[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return

    kappa = kappas[cid]
    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _pt_dist_grad(p, t0, t1, t2)

    # Build 12-vector from p_vec entries
    pv = vec12d()
    pp = p_vec[vi]
    pt0 = p_vec[t0i]
    pt1 = p_vec[t1i]
    pt2 = p_vec[t2i]
    for i in range(3):
        pv[i] = pp[i]
        pv[3 + i] = pt0[i]
        pv[6 + i] = pt1[i]
        pv[9 + i] = pt2[i]

    # Rank-1 approximation: H ≈ d²B/dD² * (∇D ⊗ ∇D), drop dB/dD * ∇²D term.
    # Full Hessian with Gershgorin SPD is too expensive per PCG iteration
    # (each contact pair × each PCG iter needs 12×12 SPD projection).
    # The BSR scatter path uses full Hessian; matvec uses rank-1 for efficiency.
    dG_dot_v = _ZERO
    for i in range(12):
        dG_dot_v = dG_dot_v + dG[i] * pv[i]

    bH_clamped = wp.max(bH, _ZERO)
    scale_r1 = dt_sq * bH_clamped * dG_dot_v

    result = vec12d()
    for i in range(12):
        result[i] = scale_r1 * dG[i]

    # Scatter to Ap_vec
    wp.atomic_add(Ap_vec, vi, vec3d(result[0], result[1], result[2]))
    wp.atomic_add(Ap_vec, t0i, vec3d(result[3], result[4], result[5]))
    wp.atomic_add(Ap_vec, t1i, vec3d(result[6], result[7], result[8]))
    wp.atomic_add(Ap_vec, t2i, vec3d(result[9], result[10], result[11]))


# =====================================================================
# EE Contact Kernels
# =====================================================================

@wp.kernel
def eval_ee_barrier_energy_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    rest_positions: wp.array(dtype=vec3d),
    energy: wp.array(dtype=wp.float64),
):
    """Compute codim-IPC mollified barrier energy for active EE pairs: E = dt² * ek * B(D)."""
    cid = wp.tid()
    if ee_active[cid] == 0:
        return
    kappa = kappas[cid]
    pair_tmp = ee_candidates[cid]
    d_hat = (d_hats[surf_edges[pair_tmp[0]][0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]

    a0 = positions[ea[0]]
    a1 = positions[ea[1]]
    b0 = positions[eb[0]]
    b1 = positions[eb[1]]

    D = _ee_dist_sq(a0, a1, b0, b1)
    xi = thicknesses[ea[0]] + thicknesses[eb[0]]
    B = _barrier_fn(D, kappa, d_hat, xi)

    # EE mollifier: ek * B
    eps_x = ee_mollifier_threshold(rest_positions[ea[0]], rest_positions[ea[1]],
                                   rest_positions[eb[0]], rest_positions[eb[1]])
    ek = ee_mollifier(a0, a1, b0, b1, eps_x)
    energy[cid] = dt_sq * ek * B


@wp.kernel
def eval_ee_barrier_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    rest_positions: wp.array(dtype=vec3d),
    gradient: wp.array(dtype=vec3d),
):
    """Compute codim-IPC mollified barrier gradient for active EE pairs.

    G = ∇ek * B + ek * ∇B  (product rule)
    """
    cid = wp.tid()
    if ee_active[cid] == 0:
        return
    kappa = kappas[cid]
    pair_tmp = ee_candidates[cid]
    d_hat = (d_hats[surf_edges[pair_tmp[0]][0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]

    a0 = positions[ea[0]]
    a1 = positions[ea[1]]
    b0 = positions[eb[0]]
    b1 = positions[eb[1]]

    D = _ee_dist_sq(a0, a1, b0, b1)
    xi = thicknesses[ea[0]] + thicknesses[eb[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return

    B = _barrier_fn(D, kappa, d_hat, xi)
    bG_scalar = _barrier_grad(D, kappa, d_hat, xi)
    dG = _ee_dist_grad(a0, a1, b0, b1)

    # Mollifier
    eps_x = ee_mollifier_threshold(rest_positions[ea[0]], rest_positions[ea[1]],
                                   rest_positions[eb[0]], rest_positions[eb[1]])
    ek = ee_mollifier(a0, a1, b0, b1, eps_x)
    grad_ek = ee_mollifier_gradient(a0, a1, b0, b1, eps_x)

    # G = ∇ek * B + ek * ∇B, where ∇B = dB/dD * ∇D
    result = vec12d()
    for i in range(12):
        result[i] = dt_sq * (grad_ek[i] * B + ek * bG_scalar * dG[i])

    wp.atomic_add(gradient, ea[0], vec3d(result[0], result[1], result[2]))
    wp.atomic_add(gradient, ea[1], vec3d(result[3], result[4], result[5]))
    wp.atomic_add(gradient, eb[0], vec3d(result[6], result[7], result[8]))
    wp.atomic_add(gradient, eb[1], vec3d(result[9], result[10], result[11]))


@wp.kernel
def ee_barrier_hessian_matvec_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    rest_positions: wp.array(dtype=vec3d),
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Compute Hessian-vector product for mollified EE barrier (rank-1 approx)."""
    cid = wp.tid()
    if ee_active[cid] == 0:
        return
    kappa = kappas[cid]
    pair_tmp = ee_candidates[cid]
    d_hat = (d_hats[surf_edges[pair_tmp[0]][0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]
    a0i = ea[0]
    a1i = ea[1]
    b0i = eb[0]
    b1i = eb[1]

    a0 = positions[a0i]
    a1 = positions[a1i]
    b0 = positions[b0i]
    b1 = positions[b1i]

    D = _ee_dist_sq(a0, a1, b0, b1)
    xi = thicknesses[ea[0]] + thicknesses[eb[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return

    kappa = kappas[cid]
    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _ee_dist_grad(a0, a1, b0, b1)

    # Mollifier
    eps_x = ee_mollifier_threshold(rest_positions[a0i], rest_positions[a1i],
                                   rest_positions[b0i], rest_positions[b1i])
    ek = ee_mollifier(a0, a1, b0, b1, eps_x)

    # Build 12-vector from p_vec entries
    pv = vec12d()
    pa0 = p_vec[a0i]
    pa1 = p_vec[a1i]
    pb0 = p_vec[b0i]
    pb1 = p_vec[b1i]
    for i in range(3):
        pv[i] = pa0[i]
        pv[3 + i] = pa1[i]
        pv[6 + i] = pb0[i]
        pv[9 + i] = pb1[i]

    # Rank-1 approximation with mollifier: H ≈ ek * d²B/dD² * (∇D ⊗ ∇D)
    dG_dot_v = _ZERO
    for i in range(12):
        dG_dot_v = dG_dot_v + dG[i] * pv[i]

    bH_clamped = wp.max(bH, _ZERO)
    scale_r1 = dt_sq * ek * bH_clamped * dG_dot_v

    result = vec12d()
    for i in range(12):
        result[i] = scale_r1 * dG[i]

    # Scatter to Ap_vec
    wp.atomic_add(Ap_vec, a0i, vec3d(result[0], result[1], result[2]))
    wp.atomic_add(Ap_vec, a1i, vec3d(result[3], result[4], result[5]))
    wp.atomic_add(Ap_vec, b0i, vec3d(result[6], result[7], result[8]))
    wp.atomic_add(Ap_vec, b1i, vec3d(result[9], result[10], result[11]))


# =====================================================================
# PE (Point-Edge) Contact Kernels — for codimensional objects
# =====================================================================

@wp.func
def _pe_compute_t(p: vec3d, e0: vec3d, e1: vec3d) -> wp.float64:
    edge = e1 - e0
    edge_len_sq = wp.dot(edge, edge)
    if edge_len_sq < 1e-20:
        return _ZERO
    t = wp.dot(p - e0, edge) / edge_len_sq
    return wp.clamp(t, _ZERO, _ONE)


@wp.func
def _pe_dist_sq(p: vec3d, e0: vec3d, e1: vec3d) -> wp.float64:
    t = _pe_compute_t(p, e0, e1)
    closest = e0 + t * (e1 - e0)
    d = p - closest
    return wp.dot(d, d)


@wp.func
def _pe_dist_grad(p: vec3d, e0: vec3d, e1: vec3d) -> vec9d:
    t = _pe_compute_t(p, e0, e1)
    closest = e0 + t * (e1 - e0)
    d = p - closest
    g = vec9d()
    s = _ONE - t
    for i in range(3):
        g[i] = _TWO * d[i]
        g[3 + i] = _NEG_TWO * s * d[i]
        g[6 + i] = _NEG_TWO * t * d[i]
    return g


@wp.kernel
def eval_pe_distances_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    pe_candidates: wp.array(dtype=vec2i),
    pe_distances: wp.array(dtype=wp.float64),
    pe_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
):
    """Compute PE distances for all candidates; flag active ones."""
    cid = wp.tid()
    pair_tmp = pe_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF
    pair = pe_candidates[cid]
    vi = pair[0]
    ei = pair[1]

    edge = surf_edges[ei]
    p = positions[vi]
    e0 = positions[edge[0]]
    e1 = positions[edge[1]]

    D = _pe_dist_sq(p, e0, e1)
    pe_distances[cid] = D

    # Degeneracy classification: only keep true PE contacts where the
    # closest point on the edge is strictly interior (0 < t < 1).
    # If t is at an endpoint (0 or 1), the pair degenerates to PP
    # and will be handled by the PP candidate list instead.
    t_param = _pe_compute_t(p, e0, e1)
    is_interior = 1
    if t_param <= _ZERO or t_param >= _ONE:
        is_interior = 0

    xi = thicknesses[vi] + thicknesses[edge[0]]
    if _codim_is_active(D, xi, d_hat) == 1 and is_interior == 1:
        pe_active[cid] = 1
    else:
        pe_active[cid] = 0


@wp.kernel
def eval_pe_barrier_energy_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    energy: wp.array(dtype=wp.float64),
):
    """Compute barrier energy for active PE pairs: E = dt² * B(D)."""
    cid = wp.tid()
    if pe_active[cid] == 0:
        return
    kappa = kappas[cid]
    pair_tmp = pe_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF

    pair = pe_candidates[cid]
    vi = pair[0]
    edge = surf_edges[pair[1]]

    p = positions[vi]
    e0 = positions[edge[0]]
    e1 = positions[edge[1]]

    D = _pe_dist_sq(p, e0, e1)
    xi = thicknesses[vi] + thicknesses[edge[0]]
    E = _barrier_fn(D, kappa, d_hat, xi)
    energy[cid] = dt_sq * E


@wp.kernel
def eval_pe_barrier_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    gradient: wp.array(dtype=vec3d),
):
    """Compute barrier gradient for active PE pairs (atomic_add to global gradient)."""
    cid = wp.tid()
    if pe_active[cid] == 0:
        return
    kappa = kappas[cid]
    pair_tmp = pe_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF

    pair = pe_candidates[cid]
    vi = pair[0]
    edge = surf_edges[pair[1]]
    e0i = edge[0]
    e1i = edge[1]

    p = positions[vi]
    e0 = positions[e0i]
    e1 = positions[e1i]

    D = _pe_dist_sq(p, e0, e1)
    xi = thicknesses[vi] + thicknesses[edge[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return

    bG = _barrier_grad(D, kappa, d_hat, xi)
    dG = _pe_dist_grad(p, e0, e1)

    scale = dt_sq * bG

    wp.atomic_add(gradient, vi, vec3d(scale * dG[0], scale * dG[1], scale * dG[2]))
    wp.atomic_add(gradient, e0i, vec3d(scale * dG[3], scale * dG[4], scale * dG[5]))
    wp.atomic_add(gradient, e1i, vec3d(scale * dG[6], scale * dG[7], scale * dG[8]))


@wp.kernel
def pe_barrier_hessian_matvec_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Compute Hessian-vector product for PE barrier (atomic_add to Ap_vec)."""
    cid = wp.tid()
    if pe_active[cid] == 0:
        return
    kappa = kappas[cid]
    pair_tmp = pe_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF

    pair = pe_candidates[cid]
    vi = pair[0]
    edge = surf_edges[pair[1]]
    e0i = edge[0]
    e1i = edge[1]

    p = positions[vi]
    e0 = positions[e0i]
    e1 = positions[e1i]

    D = _pe_dist_sq(p, e0, e1)
    xi = thicknesses[vi] + thicknesses[e0i]
    if _codim_is_active(D, xi, d_hat) == 0:
        return

    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _pe_dist_grad(p, e0, e1)

    # Build 9-vector from p_vec entries
    pv = vec9d()
    pp = p_vec[vi]
    pe0 = p_vec[e0i]
    pe1 = p_vec[e1i]
    for i in range(3):
        pv[i] = pp[i]
        pv[3 + i] = pe0[i]
        pv[6 + i] = pe1[i]

    # Rank-1 approximation (see PT kernel comment for rationale)
    dG_dot_v = _ZERO
    for i in range(9):
        dG_dot_v = dG_dot_v + dG[i] * pv[i]

    bH_clamped = wp.max(bH, _ZERO)
    scale_r1 = dt_sq * bH_clamped * dG_dot_v

    result = vec9d()
    for i in range(9):
        result[i] = scale_r1 * dG[i]

    wp.atomic_add(Ap_vec, vi, vec3d(result[0], result[1], result[2]))
    wp.atomic_add(Ap_vec, e0i, vec3d(result[3], result[4], result[5]))
    wp.atomic_add(Ap_vec, e1i, vec3d(result[6], result[7], result[8]))


# =====================================================================
# PP (Point-Point) Contact Kernels — for codimensional objects
# =====================================================================

@wp.func
def _pp_dist_sq(p0: vec3d, p1: vec3d) -> wp.float64:
    d = p0 - p1
    return wp.dot(d, d)


@wp.func
def _pp_dist_grad(p0: vec3d, p1: vec3d) -> vec6d:
    d = p0 - p1
    g = vec6d()
    for i in range(3):
        g[i] = _TWO * d[i]
        g[3 + i] = _NEG_TWO * d[i]
    return g


@wp.kernel
def eval_pp_distances_kernel(
    positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    pp_candidates: wp.array(dtype=vec2i),
    pp_distances: wp.array(dtype=wp.float64),
    pp_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
):
    """Compute PP distances for all candidates; flag active ones."""
    cid = wp.tid()
    pair_tmp = pp_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[pair_tmp[1]]) * _HALF
    pair = pp_candidates[cid]
    p0 = positions[pair[0]]
    p1 = positions[pair[1]]

    D = _pp_dist_sq(p0, p1)
    pp_distances[cid] = D

    xi = thicknesses[pair[0]] + thicknesses[pair[1]]
    if _codim_is_active(D, xi, d_hat) == 1:
        pp_active[cid] = 1
    else:
        pp_active[cid] = 0


@wp.kernel
def eval_pp_barrier_energy_kernel(
    positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    energy: wp.array(dtype=wp.float64),
):
    """Compute barrier energy for active PP pairs."""
    cid = wp.tid()
    if pp_active[cid] == 0:
        return
    kappa = kappas[cid]
    pair_tmp = pp_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[pair_tmp[1]]) * _HALF
    pair = pp_candidates[cid]
    p0 = positions[pair[0]]
    p1 = positions[pair[1]]
    D = _pp_dist_sq(p0, p1)
    xi = thicknesses[pair[0]] + thicknesses[pair[1]]
    E = _barrier_fn(D, kappa, d_hat, xi)
    energy[cid] = dt_sq * E


@wp.kernel
def eval_pp_barrier_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    gradient: wp.array(dtype=vec3d),
):
    """Compute barrier gradient for active PP pairs."""
    cid = wp.tid()
    if pp_active[cid] == 0:
        return
    kappa = kappas[cid]
    pair_tmp = pp_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[pair_tmp[1]]) * _HALF
    pair = pp_candidates[cid]
    v0i = pair[0]
    v1i = pair[1]
    p0 = positions[v0i]
    p1 = positions[v1i]
    D = _pp_dist_sq(p0, p1)
    xi = thicknesses[pair[0]] + thicknesses[pair[1]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return
    bG = _barrier_grad(D, kappa, d_hat, xi)
    dG = _pp_dist_grad(p0, p1)
    scale = dt_sq * bG
    wp.atomic_add(gradient, v0i, vec3d(scale * dG[0], scale * dG[1], scale * dG[2]))
    wp.atomic_add(gradient, v1i, vec3d(scale * dG[3], scale * dG[4], scale * dG[5]))


@wp.kernel
def pp_barrier_hessian_matvec_kernel(
    positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Compute Hessian-vector product for PP barrier."""
    cid = wp.tid()
    if pp_active[cid] == 0:
        return
    kappa = kappas[cid]
    pair_tmp = pp_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[pair_tmp[1]]) * _HALF
    pair = pp_candidates[cid]
    v0i = pair[0]
    v1i = pair[1]
    p0 = positions[v0i]
    p1 = positions[v1i]
    D = _pp_dist_sq(p0, p1)
    xi = thicknesses[v0i] + thicknesses[v1i]
    if _codim_is_active(D, xi, d_hat) == 0:
        return
    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _pp_dist_grad(p0, p1)

    pv = vec6d()
    pv0 = p_vec[v0i]
    pv1 = p_vec[v1i]
    for i in range(3):
        pv[i] = pv0[i]
        pv[3 + i] = pv1[i]

    # Rank-1 approximation (see PT kernel comment for rationale)
    dG_dot_v = _ZERO
    for i in range(6):
        dG_dot_v = dG_dot_v + dG[i] * pv[i]

    bH_clamped = wp.max(bH, _ZERO)
    scale_r1 = dt_sq * bH_clamped * dG_dot_v

    result = vec6d()
    for i in range(6):
        result[i] = scale_r1 * dG[i]

    wp.atomic_add(Ap_vec, v0i, vec3d(result[0], result[1], result[2]))
    wp.atomic_add(Ap_vec, v1i, vec3d(result[3], result[4], result[5]))


# =====================================================================
# Barrier Hessian scatter-to-triplet kernels (for BSR assembly)
# =====================================================================

@wp.kernel
def pt_barrier_scatter_kernel(
    positions: wp.array(dtype=vec3d),
    surf_tris: wp.array(dtype=vec3i),
    thicknesses: wp.array(dtype=wp.float64),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    triplet_offset: wp.int32,
    triplet_values: wp.array(dtype=mat33d),
):
    """Scatter PT barrier full Hessian into 16 mat33d triplet blocks.

    H = d²B/dD² * (∇D ⊗ ∇D) + dB/dD * ∇²D, then SPD projected.
    """
    cid = wp.tid()
    # Per-pair d_hat (matching libuipc primitive_d_hat.h)
    pair_tmp = pt_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_tris[pair_tmp[1]][0]]) * _HALF
    base = triplet_offset + cid * 16
    if pt_active[cid] == 0:
        return

    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]
    p = positions[vi]
    t0 = positions[tri[0]]
    t1 = positions[tri[1]]
    t2 = positions[tri[2]]

    D = _pt_dist_sq(p, t0, t1, t2)
    xi = thicknesses[vi] + thicknesses[tri[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return

    kappa = kappas[cid]
    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _pt_dist_grad(p, t0, t1, t2)
    flag = _pt_flag(p, t0, t1, t2)
    H_dist = _pt_dist_hess(p, t0, t1, t2, flag)

    # Full Hessian: H = d²B/dD² * (∇D ⊗ ∇D) + dB/dD * ∇²D
    H_full = mat1212d()
    for i in range(12):
        for j in range(12):
            H_full[i, j] = dt_sq * (bH * dG[i] * dG[j] + bG * H_dist[i, j])

    H_full = _make_spd_12x12(H_full)

    for bi in range(4):
        for bj in range(4):
            blk = mat33d()
            for r in range(3):
                for c in range(3):
                    blk[r, c] = H_full[bi * 3 + r, bj * 3 + c]
            triplet_values[base + bi * 4 + bj] = blk


@wp.kernel
def ee_barrier_scatter_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    rest_positions: wp.array(dtype=vec3d),
    triplet_offset: wp.int32,
    triplet_values: wp.array(dtype=mat33d),
):
    """Scatter mollified EE barrier full Hessian into 16 mat33d triplet blocks.

    H = ∇²ek*B + ∇ek*∇B^T + ∇B*∇ek^T + ek*∇²B, then SPD projected.
    """
    cid = wp.tid()
    pair_tmp = ee_candidates[cid]
    d_hat = (d_hats[surf_edges[pair_tmp[0]][0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF
    base = triplet_offset + cid * 16
    if ee_active[cid] == 0:
        return

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]
    a0 = positions[ea[0]]
    a1 = positions[ea[1]]
    b0 = positions[eb[0]]
    b1 = positions[eb[1]]

    D = _ee_dist_sq(a0, a1, b0, b1)
    xi = thicknesses[ea[0]] + thicknesses[eb[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return

    kappa = kappas[cid]
    B = _barrier_fn(D, kappa, d_hat, xi)
    bG_scalar = _barrier_grad(D, kappa, d_hat, xi)
    bH_scalar = _barrier_hess(D, kappa, d_hat, xi)
    dG = _ee_dist_grad(a0, a1, b0, b1)
    H_dist = _ee_dist_hess(a0, a1, b0, b1)

    # Barrier gradient/Hessian in x-space
    # ∇B = dB/dD * ∇D
    # ∇²B = d²B/dD² * (∇D ⊗ ∇D) + dB/dD * ∇²D

    # Mollifier
    eps_x = ee_mollifier_threshold(rest_positions[ea[0]], rest_positions[ea[1]],
                                   rest_positions[eb[0]], rest_positions[eb[1]])
    ek = ee_mollifier(a0, a1, b0, b1, eps_x)
    grad_ek = ee_mollifier_gradient(a0, a1, b0, b1, eps_x)
    hess_ek = ee_mollifier_hessian(a0, a1, b0, b1, eps_x)

    # Compute ∇B (12-vector)
    GradB = vec12d()
    for i in range(12):
        GradB[i] = bG_scalar * dG[i]

    # Full mollified Hessian:
    # H = ∇²ek*B + ∇ek*∇B^T + ∇B*∇ek^T + ek*∇²B
    H_full = mat1212d()
    for i in range(12):
        for j in range(12):
            HessB_ij = bH_scalar * dG[i] * dG[j] + bG_scalar * H_dist[i, j]
            H_full[i, j] = dt_sq * (hess_ek[i, j] * B
                                     + grad_ek[i] * GradB[j]
                                     + GradB[i] * grad_ek[j]
                                     + ek * HessB_ij)

    H_full = _make_spd_12x12(H_full)

    for bi in range(4):
        for bj in range(4):
            blk = mat33d()
            for r in range(3):
                for c in range(3):
                    blk[r, c] = H_full[bi * 3 + r, bj * 3 + c]
            triplet_values[base + bi * 4 + bj] = blk


@wp.kernel
def pe_barrier_scatter_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    triplet_offset: wp.int32,
    triplet_values: wp.array(dtype=mat33d),
):
    """Scatter PE barrier full Hessian into 9 mat33d triplet blocks.

    H = d²B/dD² * (∇D ⊗ ∇D) + dB/dD * ∇²D, then SPD projected.
    """
    cid = wp.tid()
    pair_tmp = pe_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF
    base = triplet_offset + cid * 9
    if pe_active[cid] == 0:
        return

    pair = pe_candidates[cid]
    vi = pair[0]
    edge = surf_edges[pair[1]]
    p = positions[vi]
    e0 = positions[edge[0]]
    e1 = positions[edge[1]]

    D = _pe_dist_sq(p, e0, e1)
    xi = thicknesses[vi] + thicknesses[edge[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return

    kappa = kappas[cid]
    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _pe_dist_grad(p, e0, e1)
    H_dist = _pe_dist_hess(p, e0, e1)

    # Full Hessian: H = d²B/dD² * (∇D ⊗ ∇D) + dB/dD * ∇²D
    H_full = mat99d()
    for i in range(9):
        for j in range(9):
            H_full[i, j] = dt_sq * (bH * dG[i] * dG[j] + bG * H_dist[i, j])

    H_full = _make_spd_9x9(H_full)

    for bi in range(3):
        for bj in range(3):
            blk = mat33d()
            for r in range(3):
                for c in range(3):
                    blk[r, c] = H_full[bi * 3 + r, bj * 3 + c]
            triplet_values[base + bi * 3 + bj] = blk


@wp.kernel
def pp_barrier_scatter_kernel(
    positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    triplet_offset: wp.int32,
    triplet_values: wp.array(dtype=mat33d),
):
    """Scatter PP barrier full Hessian into 4 mat33d triplet blocks.

    H = d²B/dD² * (∇D ⊗ ∇D) + dB/dD * ∇²D, then SPD projected.
    """
    cid = wp.tid()
    pair_tmp = pp_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[pair_tmp[1]]) * _HALF
    base = triplet_offset + cid * 4
    if pp_active[cid] == 0:
        return

    pair = pp_candidates[cid]
    p0 = positions[pair[0]]
    p1 = positions[pair[1]]

    D = _pp_dist_sq(p0, p1)
    xi = thicknesses[pair[0]] + thicknesses[pair[1]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return

    kappa = kappas[cid]
    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _pp_dist_grad(p0, p1)
    H_dist = _pp_dist_hess(p0, p1)

    # Full Hessian: H = d²B/dD² * (∇D ⊗ ∇D) + dB/dD * ∇²D
    H_full = mat66d()
    for i in range(6):
        for j in range(6):
            H_full[i, j] = dt_sq * (bH * dG[i] * dG[j] + bG * H_dist[i, j])

    H_full = _make_spd_6x6(H_full)

    for bi in range(2):
        for bj in range(2):
            blk = mat33d()
            for r in range(3):
                for c in range(3):
                    blk[r, c] = H_full[bi * 3 + r, bj * 3 + c]
            triplet_values[base + bi * 2 + bj] = blk


# =====================================================================
# Diagonal preconditioner contribution kernels
# =====================================================================

@wp.kernel
def pt_barrier_diagonal_kernel(
    positions: wp.array(dtype=vec3d),
    surf_tris: wp.array(dtype=vec3i),
    thicknesses: wp.array(dtype=wp.float64),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    diag_scalar: wp.array(dtype=wp.float64),
):
    """Compute diagonal preconditioner contribution from PT barrier Hessian.

    Accumulates a scalar per vertex (max over diagonal entries).
    """
    cid = wp.tid()
    if pt_active[cid] == 0:
        return
    kappa = kappas[cid]
    # Per-pair d_hat (matching libuipc primitive_d_hat.h)
    pair_tmp = pt_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_tris[pair_tmp[1]][0]]) * _HALF

    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]

    p = positions[vi]
    t0 = positions[tri[0]]
    t1 = positions[tri[1]]
    t2 = positions[tri[2]]

    D = _pt_dist_sq(p, t0, t1, t2)
    xi = thicknesses[vi] + thicknesses[tri[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return

    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _pt_dist_grad(p, t0, t1, t2)

    flag = _pt_flag(p, t0, t1, t2)
    bary = _pt_bary(p, t0, t1, t2, flag)
    c0 = _ONE
    c1 = _ZERO - bary[0]
    c2 = _ZERO - bary[1]
    c3 = _ZERO - bary[2]

    _atomic_add_diag_contrib(diag_scalar, vi, dt_sq, bH, bG, dG, c0, 0)
    _atomic_add_diag_contrib(diag_scalar, tri[0], dt_sq, bH, bG, dG, c1, 3)
    _atomic_add_diag_contrib(diag_scalar, tri[1], dt_sq, bH, bG, dG, c2, 6)
    _atomic_add_diag_contrib(diag_scalar, tri[2], dt_sq, bH, bG, dG, c3, 9)


@wp.kernel
def ee_barrier_diagonal_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    rest_positions: wp.array(dtype=vec3d),
    diag_scalar: wp.array(dtype=wp.float64),
):
    """Compute diagonal preconditioner contribution from mollified EE barrier Hessian."""
    cid = wp.tid()
    if ee_active[cid] == 0:
        return
    kappa = kappas[cid]
    pair_tmp = ee_candidates[cid]
    d_hat = (d_hats[surf_edges[pair_tmp[0]][0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]

    a0 = positions[ea[0]]
    a1 = positions[ea[1]]
    b0 = positions[eb[0]]
    b1 = positions[eb[1]]

    D = _ee_dist_sq(a0, a1, b0, b1)
    xi = thicknesses[ea[0]] + thicknesses[eb[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return

    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _ee_dist_grad(a0, a1, b0, b1)

    # Mollifier scaling for diagonal (conservative: scale by ek)
    eps_x = ee_mollifier_threshold(rest_positions[ea[0]], rest_positions[ea[1]],
                                   rest_positions[eb[0]], rest_positions[eb[1]])
    ek = ee_mollifier(a0, a1, b0, b1, eps_x)

    # Scale bH by ek for the rank-1 diagonal approximation
    bH_mollified = bH * ek

    params = _ee_params(a0, a1, b0, b1)
    s = params[0]
    t = params[1]
    c0 = _ONE - s
    c1 = s
    c2 = _ZERO - (_ONE - t)
    c3 = _ZERO - t

    _atomic_add_diag_contrib(diag_scalar, ea[0], dt_sq, bH_mollified, bG, dG, c0, 0)
    _atomic_add_diag_contrib(diag_scalar, ea[1], dt_sq, bH_mollified, bG, dG, c1, 3)
    _atomic_add_diag_contrib(diag_scalar, eb[0], dt_sq, bH_mollified, bG, dG, c2, 6)
    _atomic_add_diag_contrib(diag_scalar, eb[1], dt_sq, bH_mollified, bG, dG, c3, 9)


@wp.func
def _atomic_add_diag_contrib(
    diag_scalar: wp.array(dtype=wp.float64),
    vi: wp.int32,
    dt_sq: wp.float64,
    bH: wp.float64,
    bG: wp.float64,
    dG: vec12d,
    ci: wp.float64,
    offset: wp.int32,
):
    """Atomically accumulate diagonal Hessian contribution (max over k dims).

    SPD-projected: only rank-1 term bH * dG[offset+k]² (drop NSD bG term).
    """
    bH_c = wp.max(bH, _ZERO)
    max_val = _ZERO
    for k in range(3):
        val = dt_sq * bH_c * dG[offset + k] * dG[offset + k]
        if val > max_val:
            max_val = val
    wp.atomic_add(diag_scalar, vi, max_val)


@wp.func
def _atomic_add_diag_contrib_simple(
    diag_scalar: wp.array(dtype=wp.float64),
    vi: wp.int32,
    dt_sq: wp.float64,
    bH: wp.float64,
    bG: wp.float64,
    dG_k0: wp.float64,
    dG_k1: wp.float64,
    dG_k2: wp.float64,
    ci: wp.float64,
):
    """Simpler version: takes 3 gradient components directly.
    SPD-projected: only rank-1 term (drop NSD bG term)."""
    bH_c = wp.max(bH, _ZERO)
    v0 = dt_sq * bH_c * dG_k0 * dG_k0
    v1 = dt_sq * bH_c * dG_k1 * dG_k1
    v2 = dt_sq * bH_c * dG_k2 * dG_k2
    max_val = v0
    if v1 > max_val:
        max_val = v1
    if v2 > max_val:
        max_val = v2
    wp.atomic_add(diag_scalar, vi, max_val)


@wp.kernel
def pe_barrier_diagonal_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    diag_scalar: wp.array(dtype=wp.float64),
):
    """Compute diagonal preconditioner contribution from PE barrier Hessian."""
    cid = wp.tid()
    if pe_active[cid] == 0:
        return
    kappa = kappas[cid]
    pair_tmp = pe_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF
    pair = pe_candidates[cid]
    vi = pair[0]
    edge = surf_edges[pair[1]]
    p = positions[vi]
    e0 = positions[edge[0]]
    e1 = positions[edge[1]]
    D = _pe_dist_sq(p, e0, e1)
    xi = thicknesses[vi] + thicknesses[edge[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return
    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _pe_dist_grad(p, e0, e1)
    t = _pe_compute_t(p, e0, e1)
    c0 = _ONE
    c1 = _ZERO - (_ONE - t)
    c2 = _ZERO - t
    _atomic_add_diag_contrib_simple(diag_scalar, vi, dt_sq, bH, bG, dG[0], dG[1], dG[2], c0)
    _atomic_add_diag_contrib_simple(diag_scalar, edge[0], dt_sq, bH, bG, dG[3], dG[4], dG[5], c1)
    _atomic_add_diag_contrib_simple(diag_scalar, edge[1], dt_sq, bH, bG, dG[6], dG[7], dG[8], c2)


@wp.kernel
def pp_barrier_diagonal_kernel(
    positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    diag_scalar: wp.array(dtype=wp.float64),
):
    """Compute diagonal preconditioner contribution from PP barrier Hessian."""
    cid = wp.tid()
    if pp_active[cid] == 0:
        return
    kappa = kappas[cid]
    pair_tmp = pp_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[pair_tmp[1]]) * _HALF
    pair = pp_candidates[cid]
    v0i = pair[0]
    v1i = pair[1]
    p0 = positions[v0i]
    p1 = positions[v1i]
    D = _pp_dist_sq(p0, p1)
    xi = thicknesses[pair[0]] + thicknesses[pair[1]]
    if _codim_is_active(D, xi, d_hat) == 0:
        return
    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _pp_dist_grad(p0, p1)
    _atomic_add_diag_contrib_simple(diag_scalar, v0i, dt_sq, bH, bG, dG[0], dG[1], dG[2], _ONE)
    _atomic_add_diag_contrib_simple(diag_scalar, v1i, dt_sq, bH, bG, dG[3], dG[4], dG[5], _NEG_ONE)


@wp.kernel
def add_contact_diag_to_precond_kernel(
    diag_scalar: wp.array(dtype=wp.float64),
    diag: wp.array(dtype=mat33d),
):
    """Add per-vertex contact diagonal to the preconditioner diagonal blocks."""
    vid = wp.tid()
    val = diag_scalar[vid]
    if val > _ZERO:
        old = diag[vid]
        new_val = mat33d()
        for i in range(3):
            for j in range(3):
                new_val[i, j] = old[i, j]
            new_val[i, i] = new_val[i, i] + val
        diag[vid] = new_val


# =====================================================================
# Active contact vertex labeling kernels (for CFL condition)
# Reference: libuipc trajectory_filter.cu do_label_active_vertices()
# =====================================================================

@wp.kernel
def label_pt_active_verts_kernel(
    surf_tris: wp.array(dtype=vec3i),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    vert_is_active: wp.array(dtype=wp.int32),
):
    """Label vertices from active PT contacts."""
    cid = wp.tid()
    if pt_active[cid] == 0:
        return
    pair = pt_candidates[cid]
    vi = pair[0]
    ti = pair[1]
    tri = surf_tris[ti]
    vert_is_active[vi] = 1
    vert_is_active[tri[0]] = 1
    vert_is_active[tri[1]] = 1
    vert_is_active[tri[2]] = 1


@wp.kernel
def label_ee_active_verts_kernel(
    surf_edges: wp.array(dtype=vec2i),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    vert_is_active: wp.array(dtype=wp.int32),
):
    """Label vertices from active EE contacts."""
    cid = wp.tid()
    if ee_active[cid] == 0:
        return
    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]
    vert_is_active[ea[0]] = 1
    vert_is_active[ea[1]] = 1
    vert_is_active[eb[0]] = 1
    vert_is_active[eb[1]] = 1


@wp.kernel
def label_pe_active_verts_kernel(
    surf_edges: wp.array(dtype=vec2i),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    vert_is_active: wp.array(dtype=wp.int32),
):
    """Label vertices from active PE contacts."""
    cid = wp.tid()
    if pe_active[cid] == 0:
        return
    pair = pe_candidates[cid]
    vi = pair[0]
    ei = pair[1]
    edge = surf_edges[ei]
    vert_is_active[vi] = 1
    vert_is_active[edge[0]] = 1
    vert_is_active[edge[1]] = 1


@wp.kernel
def label_pp_active_verts_kernel(
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    vert_is_active: wp.array(dtype=wp.int32),
):
    """Label vertices from active PP contacts."""
    cid = wp.tid()
    if pp_active[cid] == 0:
        return
    pair = pp_candidates[cid]
    vert_is_active[pair[0]] = 1
    vert_is_active[pair[1]] = 1


# =====================================================================
# Cached barrier Hessian: precompute once per Newton iter, use in PCG
# =====================================================================
# The scatter kernels compute full Hessian + SPD and write 3x3 blocks to BSR.
# For ABD scenes, we can't use BSR scatter (ABD mesh verts aren't DOFs).
# Instead, we precompute and cache the full SPD-projected Hessian per contact,
# then the cached matvec just reads H and does H*v (no recomputation per PCG iter).
# This gives full Hessian accuracy at BSR-scatter-like cost.

@wp.kernel
def pt_barrier_precompute_kernel(
    positions: wp.array(dtype=vec3d),
    surf_tris: wp.array(dtype=vec3i),
    thicknesses: wp.array(dtype=wp.float64),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    cached_H: wp.array(dtype=mat1212d),
):
    """Precompute full SPD-projected PT barrier Hessian."""
    cid = wp.tid()
    if pt_active[cid] == 0:
        cached_H[cid] = mat1212d()
        return
    # Per-pair d_hat (matching libuipc primitive_d_hat.h)
    pair_tmp = pt_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_tris[pair_tmp[1]][0]]) * _HALF
    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]
    p = positions[vi]
    t0 = positions[tri[0]]
    t1 = positions[tri[1]]
    t2 = positions[tri[2]]
    D = _pt_dist_sq(p, t0, t1, t2)
    xi = thicknesses[vi] + thicknesses[tri[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        cached_H[cid] = mat1212d()
        return
    kappa = kappas[cid]
    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _pt_dist_grad(p, t0, t1, t2)
    flag = _pt_flag(p, t0, t1, t2)
    H_dist = _pt_dist_hess(p, t0, t1, t2, flag)
    H_full = mat1212d()
    for i in range(12):
        for j in range(12):
            H_full[i, j] = dt_sq * (bH * dG[i] * dG[j] + bG * H_dist[i, j])
    cached_H[cid] = _make_spd_12x12(H_full)


@wp.kernel
def pt_barrier_cached_matvec_kernel(
    surf_tris: wp.array(dtype=vec3i),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat1212d),
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Cached PT barrier Hessian-vector product: reads precomputed H, does H*v."""
    cid = wp.tid()
    if pt_active[cid] == 0:
        return
    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]
    H = cached_H[cid]
    # Gather p values
    pv = vec12d()
    pp = p_vec[vi]; pt0 = p_vec[tri[0]]; pt1 = p_vec[tri[1]]; pt2 = p_vec[tri[2]]
    for i in range(3):
        pv[i] = pp[i]; pv[3+i] = pt0[i]; pv[6+i] = pt1[i]; pv[9+i] = pt2[i]
    # H * v
    result = vec12d()
    for i in range(12):
        s = _ZERO
        for j in range(12):
            s = s + H[i, j] * pv[j]
        result[i] = s
    # Scatter
    wp.atomic_add(Ap_vec, vi, vec3d(result[0], result[1], result[2]))
    wp.atomic_add(Ap_vec, tri[0], vec3d(result[3], result[4], result[5]))
    wp.atomic_add(Ap_vec, tri[1], vec3d(result[6], result[7], result[8]))
    wp.atomic_add(Ap_vec, tri[2], vec3d(result[9], result[10], result[11]))


@wp.kernel
def ee_barrier_precompute_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    rest_positions: wp.array(dtype=vec3d),
    cached_H: wp.array(dtype=mat1212d),
):
    """Precompute full SPD-projected mollified EE barrier Hessian."""
    cid = wp.tid()
    if ee_active[cid] == 0:
        cached_H[cid] = mat1212d()
        return
    pair_tmp = ee_candidates[cid]
    d_hat = (d_hats[surf_edges[pair_tmp[0]][0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF
    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]; eb = surf_edges[pair[1]]
    a0 = positions[ea[0]]; a1 = positions[ea[1]]
    b0 = positions[eb[0]]; b1 = positions[eb[1]]
    D = _ee_dist_sq(a0, a1, b0, b1)
    xi = thicknesses[ea[0]] + thicknesses[eb[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        cached_H[cid] = mat1212d()
        return
    kappa = kappas[cid]
    B = _barrier_fn(D, kappa, d_hat, xi)
    bG_scalar = _barrier_grad(D, kappa, d_hat, xi)
    bH_scalar = _barrier_hess(D, kappa, d_hat, xi)
    dG = _ee_dist_grad(a0, a1, b0, b1)
    ee_type = _ee_flag(a0, a1, b0, b1)
    H_dist = _ee_dist_hess(a0, a1, b0, b1)

    # Mollifier
    eps_x = ee_mollifier_threshold(rest_positions[ea[0]], rest_positions[ea[1]],
                                   rest_positions[eb[0]], rest_positions[eb[1]])
    ek = ee_mollifier(a0, a1, b0, b1, eps_x)
    grad_ek = ee_mollifier_gradient(a0, a1, b0, b1, eps_x)
    hess_ek = ee_mollifier_hessian(a0, a1, b0, b1, eps_x)

    GradB = vec12d()
    for i in range(12):
        GradB[i] = bG_scalar * dG[i]

    # Full mollified Hessian: ∇²ek*B + ∇ek*∇B^T + ∇B*∇ek^T + ek*∇²B
    H_full = mat1212d()
    for i in range(12):
        for j in range(12):
            HessB_ij = bH_scalar * dG[i] * dG[j] + bG_scalar * H_dist[i, j]
            H_full[i, j] = dt_sq * (hess_ek[i, j] * B
                                     + grad_ek[i] * GradB[j]
                                     + GradB[i] * grad_ek[j]
                                     + ek * HessB_ij)
    cached_H[cid] = _make_spd_12x12(H_full)


@wp.kernel
def ee_barrier_cached_matvec_kernel(
    surf_edges: wp.array(dtype=vec2i),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat1212d),
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Cached EE barrier Hessian-vector product."""
    cid = wp.tid()
    if ee_active[cid] == 0:
        return
    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]; eb = surf_edges[pair[1]]
    H = cached_H[cid]
    pv = vec12d()
    pa0 = p_vec[ea[0]]; pa1 = p_vec[ea[1]]; pb0 = p_vec[eb[0]]; pb1 = p_vec[eb[1]]
    for i in range(3):
        pv[i] = pa0[i]; pv[3+i] = pa1[i]; pv[6+i] = pb0[i]; pv[9+i] = pb1[i]
    result = vec12d()
    for i in range(12):
        s = _ZERO
        for j in range(12):
            s = s + H[i, j] * pv[j]
        result[i] = s
    wp.atomic_add(Ap_vec, ea[0], vec3d(result[0], result[1], result[2]))
    wp.atomic_add(Ap_vec, ea[1], vec3d(result[3], result[4], result[5]))
    wp.atomic_add(Ap_vec, eb[0], vec3d(result[6], result[7], result[8]))
    wp.atomic_add(Ap_vec, eb[1], vec3d(result[9], result[10], result[11]))


@wp.kernel
def pe_barrier_precompute_kernel(
    positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    cached_H: wp.array(dtype=mat99d),
):
    """Precompute full SPD-projected PE barrier Hessian."""
    cid = wp.tid()
    if pe_active[cid] == 0:
        cached_H[cid] = mat99d()
        return
    pair_tmp = pe_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[surf_edges[pair_tmp[1]][0]]) * _HALF
    pair = pe_candidates[cid]
    vi = pair[0]; edge = surf_edges[pair[1]]
    p = positions[vi]; e0 = positions[edge[0]]; e1 = positions[edge[1]]
    D = _pe_dist_sq(p, e0, e1)
    xi = thicknesses[vi] + thicknesses[edge[0]]
    if _codim_is_active(D, xi, d_hat) == 0:
        cached_H[cid] = mat99d()
        return
    kappa = kappas[cid]
    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _pe_dist_grad(p, e0, e1)
    H_dist = _pe_dist_hess(p, e0, e1)
    H_full = mat99d()
    for i in range(9):
        for j in range(9):
            H_full[i, j] = dt_sq * (bH * dG[i] * dG[j] + bG * H_dist[i, j])
    cached_H[cid] = _make_spd_9x9(H_full)


@wp.kernel
def pe_barrier_cached_matvec_kernel(
    surf_edges: wp.array(dtype=vec2i),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat99d),
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Cached PE barrier Hessian-vector product."""
    cid = wp.tid()
    if pe_active[cid] == 0:
        return
    pair = pe_candidates[cid]
    vi = pair[0]; edge = surf_edges[pair[1]]
    H = cached_H[cid]
    pv = vec9d()
    pp = p_vec[vi]; pe0 = p_vec[edge[0]]; pe1 = p_vec[edge[1]]
    for i in range(3):
        pv[i] = pp[i]; pv[3+i] = pe0[i]; pv[6+i] = pe1[i]
    result = vec9d()
    for i in range(9):
        s = _ZERO
        for j in range(9):
            s = s + H[i, j] * pv[j]
        result[i] = s
    wp.atomic_add(Ap_vec, vi, vec3d(result[0], result[1], result[2]))
    wp.atomic_add(Ap_vec, edge[0], vec3d(result[3], result[4], result[5]))
    wp.atomic_add(Ap_vec, edge[1], vec3d(result[6], result[7], result[8]))


@wp.kernel
def pp_barrier_precompute_kernel(
    positions: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    d_hats: wp.array(dtype=wp.float64),
    kappas: wp.array(dtype=wp.float64),
    dt_sq: wp.float64,
    cached_H: wp.array(dtype=mat66d),
):
    """Precompute full SPD-projected PP barrier Hessian."""
    cid = wp.tid()
    if pp_active[cid] == 0:
        cached_H[cid] = mat66d()
        return
    pair_tmp = pp_candidates[cid]
    d_hat = (d_hats[pair_tmp[0]] + d_hats[pair_tmp[1]]) * _HALF
    pair = pp_candidates[cid]
    p0 = positions[pair[0]]; p1 = positions[pair[1]]
    D = _pp_dist_sq(p0, p1)
    xi = thicknesses[pair[0]] + thicknesses[pair[1]]
    if _codim_is_active(D, xi, d_hat) == 0:
        cached_H[cid] = mat66d()
        return
    kappa = kappas[cid]
    bG = _barrier_grad(D, kappa, d_hat, xi)
    bH = _barrier_hess(D, kappa, d_hat, xi)
    dG = _pp_dist_grad(p0, p1)
    H_dist = _pp_dist_hess(p0, p1)
    H_full = mat66d()
    for i in range(6):
        for j in range(6):
            H_full[i, j] = dt_sq * (bH * dG[i] * dG[j] + bG * H_dist[i, j])
    cached_H[cid] = _make_spd_6x6(H_full)


@wp.kernel
def pp_barrier_cached_matvec_kernel(
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat66d),
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Cached PP barrier Hessian-vector product."""
    cid = wp.tid()
    if pp_active[cid] == 0:
        return
    pair = pp_candidates[cid]
    H = cached_H[cid]
    pv = vec6d()
    pp0 = p_vec[pair[0]]; pp1 = p_vec[pair[1]]
    for i in range(3):
        pv[i] = pp0[i]; pv[3+i] = pp1[i]
    result = vec6d()
    for i in range(6):
        s = _ZERO
        for j in range(6):
            s = s + H[i, j] * pv[j]
        result[i] = s
    wp.atomic_add(Ap_vec, pair[0], vec3d(result[0], result[1], result[2]))
    wp.atomic_add(Ap_vec, pair[1], vec3d(result[3], result[4], result[5]))


# ─────────────────────────────────────────────────────────────
# Fused ABD barrier matvec kernels
# ─────────────────────────────────────────────────────────────
# These kernels fuse J forward → H*v → J^T backward into a single kernel,
# eliminating 6+ kernel launches per PCG iteration compared to the
# copy + J_forward + zero + matvec + J_backward + DBC_zero + add chain.

@wp.func
def _abd_forward_vertex(
    p_vec: wp.array(dtype=vec3d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
    vid: int,
) -> vec3d:
    """Forward J mapping: proxy DOFs -> mesh vertex p-value."""
    bid = particle_affine[vid]
    if bid < 0:
        return p_vec[vid]
    proxies = abd_proxy_idx[bid]
    r = rest_pos[vid]
    return vec3d(
        wp.dot(p_vec[proxies[0]], r),
        wp.dot(p_vec[proxies[1]], r),
        wp.dot(p_vec[proxies[2]], r),
    ) + p_vec[proxies[3]]


@wp.func
def _abd_backward_vertex(
    Ap_vec: wp.array(dtype=vec3d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
    vid: int,
    update: vec3d,
):
    """Backward J^T mapping: scatter update to proxy DOFs."""
    bid = particle_affine[vid]
    if bid < 0:
        wp.atomic_add(Ap_vec, vid, update)
        return
    proxies = abd_proxy_idx[bid]
    r = rest_pos[vid]
    wp.atomic_add(Ap_vec, proxies[3], update)
    wp.atomic_add(Ap_vec, proxies[0], r * update[0])
    wp.atomic_add(Ap_vec, proxies[1], r * update[1])
    wp.atomic_add(Ap_vec, proxies[2], r * update[2])


@wp.kernel
def pt_barrier_abd_fused_matvec_kernel(
    surf_tris: wp.array(dtype=vec3i),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat1212d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Fused ABD PT barrier matvec: proxy p -> J*p -> H*(J*p) -> J^T*(...) -> proxy Ap."""
    cid = wp.tid()
    if pt_active[cid] == 0:
        return
    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]
    # Forward: gather mesh vertex p-values via J mapping
    pp = _abd_forward_vertex(p_vec, rest_pos, particle_affine, abd_proxy_idx, vi)
    pt0 = _abd_forward_vertex(p_vec, rest_pos, particle_affine, abd_proxy_idx, tri[0])
    pt1 = _abd_forward_vertex(p_vec, rest_pos, particle_affine, abd_proxy_idx, tri[1])
    pt2 = _abd_forward_vertex(p_vec, rest_pos, particle_affine, abd_proxy_idx, tri[2])
    # Pack into vec12d
    pv = vec12d()
    for i in range(3):
        pv[i] = pp[i]; pv[3 + i] = pt0[i]; pv[6 + i] = pt1[i]; pv[9 + i] = pt2[i]
    # H * v
    H = cached_H[cid]
    result = vec12d()
    for i in range(12):
        s = _ZERO
        for j in range(12):
            s = s + H[i, j] * pv[j]
        result[i] = s
    # Backward: scatter via J^T mapping directly to proxy DOFs
    _abd_backward_vertex(Ap_vec, rest_pos, particle_affine, abd_proxy_idx, vi,
                         vec3d(result[0], result[1], result[2]))
    _abd_backward_vertex(Ap_vec, rest_pos, particle_affine, abd_proxy_idx, tri[0],
                         vec3d(result[3], result[4], result[5]))
    _abd_backward_vertex(Ap_vec, rest_pos, particle_affine, abd_proxy_idx, tri[1],
                         vec3d(result[6], result[7], result[8]))
    _abd_backward_vertex(Ap_vec, rest_pos, particle_affine, abd_proxy_idx, tri[2],
                         vec3d(result[9], result[10], result[11]))


@wp.kernel
def ee_barrier_abd_fused_matvec_kernel(
    surf_edges: wp.array(dtype=vec2i),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat1212d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Fused ABD EE barrier matvec: proxy p -> J*p -> H*(J*p) -> J^T*(...) -> proxy Ap."""
    cid = wp.tid()
    if ee_active[cid] == 0:
        return
    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]; eb = surf_edges[pair[1]]
    # Forward: gather mesh vertex p-values via J mapping
    pa0 = _abd_forward_vertex(p_vec, rest_pos, particle_affine, abd_proxy_idx, ea[0])
    pa1 = _abd_forward_vertex(p_vec, rest_pos, particle_affine, abd_proxy_idx, ea[1])
    pb0 = _abd_forward_vertex(p_vec, rest_pos, particle_affine, abd_proxy_idx, eb[0])
    pb1 = _abd_forward_vertex(p_vec, rest_pos, particle_affine, abd_proxy_idx, eb[1])
    # Pack into vec12d
    pv = vec12d()
    for i in range(3):
        pv[i] = pa0[i]; pv[3 + i] = pa1[i]; pv[6 + i] = pb0[i]; pv[9 + i] = pb1[i]
    # H * v
    H = cached_H[cid]
    result = vec12d()
    for i in range(12):
        s = _ZERO
        for j in range(12):
            s = s + H[i, j] * pv[j]
        result[i] = s
    # Backward: scatter via J^T mapping directly to proxy DOFs
    _abd_backward_vertex(Ap_vec, rest_pos, particle_affine, abd_proxy_idx, ea[0],
                         vec3d(result[0], result[1], result[2]))
    _abd_backward_vertex(Ap_vec, rest_pos, particle_affine, abd_proxy_idx, ea[1],
                         vec3d(result[3], result[4], result[5]))
    _abd_backward_vertex(Ap_vec, rest_pos, particle_affine, abd_proxy_idx, eb[0],
                         vec3d(result[6], result[7], result[8]))
    _abd_backward_vertex(Ap_vec, rest_pos, particle_affine, abd_proxy_idx, eb[1],
                         vec3d(result[9], result[10], result[11]))


@wp.kernel
def pe_barrier_abd_fused_matvec_kernel(
    surf_edges: wp.array(dtype=vec2i),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat99d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Fused ABD PE barrier matvec: proxy p -> J*p -> H*(J*p) -> J^T*(...) -> proxy Ap."""
    cid = wp.tid()
    if pe_active[cid] == 0:
        return
    pair = pe_candidates[cid]
    vi = pair[0]; edge = surf_edges[pair[1]]
    # Forward
    pp = _abd_forward_vertex(p_vec, rest_pos, particle_affine, abd_proxy_idx, vi)
    pe0 = _abd_forward_vertex(p_vec, rest_pos, particle_affine, abd_proxy_idx, edge[0])
    pe1 = _abd_forward_vertex(p_vec, rest_pos, particle_affine, abd_proxy_idx, edge[1])
    pv = vec9d()
    for i in range(3):
        pv[i] = pp[i]; pv[3 + i] = pe0[i]; pv[6 + i] = pe1[i]
    H = cached_H[cid]
    result = vec9d()
    for i in range(9):
        s = _ZERO
        for j in range(9):
            s = s + H[i, j] * pv[j]
        result[i] = s
    # Backward
    _abd_backward_vertex(Ap_vec, rest_pos, particle_affine, abd_proxy_idx, vi,
                         vec3d(result[0], result[1], result[2]))
    _abd_backward_vertex(Ap_vec, rest_pos, particle_affine, abd_proxy_idx, edge[0],
                         vec3d(result[3], result[4], result[5]))
    _abd_backward_vertex(Ap_vec, rest_pos, particle_affine, abd_proxy_idx, edge[1],
                         vec3d(result[6], result[7], result[8]))


@wp.kernel
def pp_barrier_abd_fused_matvec_kernel(
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat66d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_proxy_idx: wp.array(dtype=vec4i),
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Fused ABD PP barrier matvec: proxy p -> J*p -> H*(J*p) -> J^T*(...) -> proxy Ap."""
    cid = wp.tid()
    if pp_active[cid] == 0:
        return
    pair = pp_candidates[cid]
    # Forward
    pp0 = _abd_forward_vertex(p_vec, rest_pos, particle_affine, abd_proxy_idx, pair[0])
    pp1 = _abd_forward_vertex(p_vec, rest_pos, particle_affine, abd_proxy_idx, pair[1])
    pv = vec6d()
    for i in range(3):
        pv[i] = pp0[i]; pv[3 + i] = pp1[i]
    H = cached_H[cid]
    result = vec6d()
    for i in range(6):
        s = _ZERO
        for j in range(6):
            s = s + H[i, j] * pv[j]
        result[i] = s
    # Backward
    _abd_backward_vertex(Ap_vec, rest_pos, particle_affine, abd_proxy_idx, pair[0],
                         vec3d(result[0], result[1], result[2]))
    _abd_backward_vertex(Ap_vec, rest_pos, particle_affine, abd_proxy_idx, pair[1],
                         vec3d(result[3], result[4], result[5]))


# ── Per-candidate kappa precompute kernels ──
# Matching libuipc: PT_kappa, EE_kappa, PE_kappa, PP_kappa from
# codim_ipc_simplex_normal_contact_function.h

@wp.kernel
def compute_pt_pair_kappa_kernel(
    surf_tris: wp.array(dtype=vec3i),
    pt_candidates: wp.array(dtype=vec2i),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_kappa: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    kappas_out: wp.array(dtype=wp.float64),
):
    """PT_kappa = avg(table[P,T0], table[P,T1], table[P,T2])."""
    cid = wp.tid()
    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]
    ep = contact_element_ids[vi]
    n = n_contact_elements
    k = (contact_table_kappa[ep * n + contact_element_ids[tri[0]]]
       + contact_table_kappa[ep * n + contact_element_ids[tri[1]]]
       + contact_table_kappa[ep * n + contact_element_ids[tri[2]]]) / _THREE
    kappas_out[cid] = k


@wp.kernel
def compute_ee_pair_kappa_kernel(
    surf_edges: wp.array(dtype=vec2i),
    ee_candidates: wp.array(dtype=vec2i),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_kappa: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    kappas_out: wp.array(dtype=wp.float64),
):
    """EE_kappa = avg(table[Ea0,Eb0], table[Ea0,Eb1], table[Ea1,Eb0], table[Ea1,Eb1])."""
    cid = wp.tid()
    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]
    n = n_contact_elements
    ea0 = contact_element_ids[ea[0]]
    ea1 = contact_element_ids[ea[1]]
    eb0 = contact_element_ids[eb[0]]
    eb1 = contact_element_ids[eb[1]]
    k = (contact_table_kappa[ea0 * n + eb0]
       + contact_table_kappa[ea0 * n + eb1]
       + contact_table_kappa[ea1 * n + eb0]
       + contact_table_kappa[ea1 * n + eb1]) / _FOUR
    kappas_out[cid] = k


@wp.kernel
def compute_pe_pair_kappa_kernel(
    surf_edges: wp.array(dtype=vec2i),
    pe_candidates: wp.array(dtype=vec2i),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_kappa: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    kappas_out: wp.array(dtype=wp.float64),
):
    """PE_kappa = avg(table[P,E0], table[P,E1])."""
    cid = wp.tid()
    pair = pe_candidates[cid]
    vi = pair[0]
    edge = surf_edges[pair[1]]
    ep = contact_element_ids[vi]
    n = n_contact_elements
    k = (contact_table_kappa[ep * n + contact_element_ids[edge[0]]]
       + contact_table_kappa[ep * n + contact_element_ids[edge[1]]]) / _TWO
    kappas_out[cid] = k


@wp.kernel
def compute_pp_pair_kappa_kernel(
    pp_candidates: wp.array(dtype=vec2i),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_kappa: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    kappas_out: wp.array(dtype=wp.float64),
):
    """PP_kappa = table[P0,P1]."""
    cid = wp.tid()
    pair = pp_candidates[cid]
    n = n_contact_elements
    kappas_out[cid] = contact_table_kappa[contact_element_ids[pair[0]] * n + contact_element_ids[pair[1]]]


# ─────────────────────────────────────────────────────────────
# ABD Barrier-to-BSR scatter kernels
# ─────────────────────────────────────────────────────────────
# Scatter J^T * cached_H * J directly into BSR at proxy vertex entries.
# For ABD, J_pi = w_pi * I where w = [r_x, r_y, r_z, 1.0],
# so the 3x3 block contribution is w_pi * w_pj * H_ij.

@wp.func
def _scatter_H_block_to_bsr(
    H_block: mat33d,
    vi_body: wp.int32, vj_body: wp.int32,
    rest_i: vec3d, rest_j: vec3d,
    proxy_idx: wp.array(dtype=vec4i),
    bsr_offsets: wp.array(dtype=wp.int32),
    bsr_columns: wp.array(dtype=wp.int32),
    bsr_values: wp.array(dtype=mat33d),
):
    """Scatter one 3x3 vertex-pair H block into 4x4 proxy-pair BSR entries."""
    bi = vi_body
    bj = vj_body
    if bi < 0 or bj < 0:
        return
    proxies_i = proxy_idx[bi]
    proxies_j = proxy_idx[bj]
    # w_i = [rest_i.x, rest_i.y, rest_i.z, 1.0]
    # w_j = [rest_j.x, rest_j.y, rest_j.z, 1.0]
    for pi in range(4):
        if pi == 0:
            wi = rest_i[0]
        elif pi == 1:
            wi = rest_i[1]
        elif pi == 2:
            wi = rest_i[2]
        else:
            wi = _ONE
        row_vi = proxies_i[pi]
        row_start = bsr_offsets[row_vi]
        row_end = bsr_offsets[row_vi + 1]
        for pj in range(4):
            if pj == 0:
                wj = rest_j[0]
            elif pj == 1:
                wj = rest_j[1]
            elif pj == 2:
                wj = rest_j[2]
            else:
                wj = _ONE
            col_vj = proxies_j[pj]
            scale = wi * wj
            # Find BSR entry and atomic-add
            for idx in range(row_start, row_end):
                if bsr_columns[idx] == col_vj:
                    blk = mat33d()
                    for r in range(3):
                        for c in range(3):
                            blk[r, c] = scale * H_block[r, c]
                    old = bsr_values[idx]
                    for r in range(3):
                        for c in range(3):
                            old[r, c] = old[r, c] + blk[r, c]
                    bsr_values[idx] = old
                    break


@wp.kernel
def pt_barrier_scatter_to_bsr_kernel(
    surf_tris: wp.array(dtype=vec3i),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat1212d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_rest_positions: wp.array(dtype=vec3d),
    proxy_idx: wp.array(dtype=vec4i),
    bsr_offsets: wp.array(dtype=wp.int32),
    bsr_columns: wp.array(dtype=wp.int32),
    bsr_values: wp.array(dtype=mat33d),
):
    """Scatter PT barrier cached_H into BSR via ABD J^T*H*J redirect."""
    cid = wp.tid()
    if pt_active[cid] == 0:
        return
    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]
    H = cached_H[cid]

    # Vertex indices: [vi, tri[0], tri[1], tri[2]]
    # Body IDs
    b0 = particle_affine[vi]
    b1 = particle_affine[tri[0]]
    b2 = particle_affine[tri[1]]
    b3 = particle_affine[tri[2]]
    r0 = abd_rest_positions[vi]
    r1 = abd_rest_positions[tri[0]]
    r2 = abd_rest_positions[tri[1]]
    r3 = abd_rest_positions[tri[2]]

    # Extract 3x3 blocks and scatter each (i,j) pair
    # verts = [0,1,2,3], bodies = [b0,b1,b2,b3], rests = [r0,r1,r2,r3]
    for i in range(4):
        if i == 0:
            bi = b0; ri = r0
        elif i == 1:
            bi = b1; ri = r1
        elif i == 2:
            bi = b2; ri = r2
        else:
            bi = b3; ri = r3
        for j in range(4):
            if j == 0:
                bj = b0; rj = r0
            elif j == 1:
                bj = b1; rj = r1
            elif j == 2:
                bj = b2; rj = r2
            else:
                bj = b3; rj = r3
            # Extract 3x3 block H[3i:3i+3, 3j:3j+3]
            blk = mat33d()
            for r in range(3):
                for c in range(3):
                    blk[r, c] = H[i * 3 + r, j * 3 + c]
            _scatter_H_block_to_bsr(
                blk, bi, bj, ri, rj,
                proxy_idx, bsr_offsets, bsr_columns, bsr_values)


@wp.kernel
def ee_barrier_scatter_to_bsr_kernel(
    surf_edges: wp.array(dtype=vec2i),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat1212d),
    particle_affine: wp.array(dtype=wp.int32),
    abd_rest_positions: wp.array(dtype=vec3d),
    proxy_idx: wp.array(dtype=vec4i),
    bsr_offsets: wp.array(dtype=wp.int32),
    bsr_columns: wp.array(dtype=wp.int32),
    bsr_values: wp.array(dtype=mat33d),
):
    """Scatter EE barrier cached_H into BSR via ABD J^T*H*J redirect."""
    cid = wp.tid()
    if ee_active[cid] == 0:
        return
    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]
    H = cached_H[cid]

    b0 = particle_affine[ea[0]]
    b1 = particle_affine[ea[1]]
    b2 = particle_affine[eb[0]]
    b3 = particle_affine[eb[1]]
    r0 = abd_rest_positions[ea[0]]
    r1 = abd_rest_positions[ea[1]]
    r2 = abd_rest_positions[eb[0]]
    r3 = abd_rest_positions[eb[1]]

    for i in range(4):
        if i == 0:
            bi = b0; ri = r0
        elif i == 1:
            bi = b1; ri = r1
        elif i == 2:
            bi = b2; ri = r2
        else:
            bi = b3; ri = r3
        for j in range(4):
            if j == 0:
                bj = b0; rj = r0
            elif j == 1:
                bj = b1; rj = r1
            elif j == 2:
                bj = b2; rj = r2
            else:
                bj = b3; rj = r3
            blk = mat33d()
            for r in range(3):
                for c in range(3):
                    blk[r, c] = H[i * 3 + r, j * 3 + c]
            _scatter_H_block_to_bsr(
                blk, bi, bj, ri, rj,
                proxy_idx, bsr_offsets, bsr_columns, bsr_values)


# ─────────────────────────────────────────────────────────────
# ABD reduced Hessian redirect kernels (J^T * H * J → flat H_reduced)
# ─────────────────────────────────────────────────────────────

@wp.func
def _abd_redirect_pair(
    ri: vec3d, rj: vec3d,
    h00: wp.float64, h01: wp.float64, h02: wp.float64,
    h10: wp.float64, h11: wp.float64, h12: wp.float64,
    h20: wp.float64, h21: wp.float64, h22: wp.float64,
    oi: wp.int32, oj: wp.int32, nd: wp.int32,
    H_flat: wp.array(dtype=wp.float64),
):
    """Accumulate J_i^T @ H_3x3 @ J_j into flat H_reduced via atomics.

    For ABD Jacobian J (3x12), result[p,q] = w_i * H[row,col] * w_j
    where w and row/col depend on the 4-block structure of J.
    """
    hh = mat33d(h00, h01, h02, h10, h11, h12, h20, h21, h22)
    for p in range(12):
        a = p // 3
        m = p - 3 * a
        if a < 3:
            wi = ri[m]
            hr = a
        else:
            wi = wp.float64(1.0)
            hr = m
        for q in range(12):
            b = q // 3
            n = q - 3 * b
            if b < 3:
                wj = rj[n]
                hc = b
            else:
                wj = wp.float64(1.0)
                hc = n
            val = wi * hh[hr, hc] * wj
            wp.atomic_add(H_flat, (oi + p) * nd + (oj + q), val)


@wp.kernel
def pt_barrier_redirect_kernel(
    surf_tris: wp.array(dtype=vec3i),
    candidates: wp.array(dtype=vec2i),
    active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat1212d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    body_dof_offset: wp.array(dtype=wp.int32),
    H_flat: wp.array(dtype=wp.float64),
    n_dofs: wp.int32,
):
    """Redirect PT barrier Hessian to reduced ABD system via J^T*H*J."""
    cid = wp.tid()
    if active[cid] == 0:
        return
    H = cached_H[cid]
    p_idx = candidates[cid][0]
    tri = surf_tris[candidates[cid][1]]
    nd = n_dofs

    for i in range(4):
        if i == 0:
            vi = p_idx
        elif i == 1:
            vi = tri[0]
        elif i == 2:
            vi = tri[1]
        else:
            vi = tri[2]
        oi = body_dof_offset[particle_affine[vi]]
        if oi < 0:
            continue
        ri = rest_pos[vi]
        for j in range(4):
            if j == 0:
                vj = p_idx
            elif j == 1:
                vj = tri[0]
            elif j == 2:
                vj = tri[1]
            else:
                vj = tri[2]
            oj = body_dof_offset[particle_affine[vj]]
            if oj < 0:
                continue
            rj = rest_pos[vj]
            r0 = 3 * i
            c0 = 3 * j
            _abd_redirect_pair(
                ri, rj,
                H[r0, c0], H[r0, c0 + 1], H[r0, c0 + 2],
                H[r0 + 1, c0], H[r0 + 1, c0 + 1], H[r0 + 1, c0 + 2],
                H[r0 + 2, c0], H[r0 + 2, c0 + 1], H[r0 + 2, c0 + 2],
                oi, oj, nd, H_flat,
            )


@wp.kernel
def ee_barrier_redirect_kernel(
    surf_edges: wp.array(dtype=vec2i),
    candidates: wp.array(dtype=vec2i),
    active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat1212d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    body_dof_offset: wp.array(dtype=wp.int32),
    H_flat: wp.array(dtype=wp.float64),
    n_dofs: wp.int32,
):
    """Redirect EE barrier Hessian to reduced ABD system via J^T*H*J."""
    cid = wp.tid()
    if active[cid] == 0:
        return
    H = cached_H[cid]
    ea = surf_edges[candidates[cid][0]]
    eb = surf_edges[candidates[cid][1]]
    nd = n_dofs

    for i in range(4):
        if i == 0:
            vi = ea[0]
        elif i == 1:
            vi = ea[1]
        elif i == 2:
            vi = eb[0]
        else:
            vi = eb[1]
        oi = body_dof_offset[particle_affine[vi]]
        if oi < 0:
            continue
        ri = rest_pos[vi]
        for j in range(4):
            if j == 0:
                vj = ea[0]
            elif j == 1:
                vj = ea[1]
            elif j == 2:
                vj = eb[0]
            else:
                vj = eb[1]
            oj = body_dof_offset[particle_affine[vj]]
            if oj < 0:
                continue
            rj = rest_pos[vj]
            r0 = 3 * i
            c0 = 3 * j
            _abd_redirect_pair(
                ri, rj,
                H[r0, c0], H[r0, c0 + 1], H[r0, c0 + 2],
                H[r0 + 1, c0], H[r0 + 1, c0 + 1], H[r0 + 1, c0 + 2],
                H[r0 + 2, c0], H[r0 + 2, c0 + 1], H[r0 + 2, c0 + 2],
                oi, oj, nd, H_flat,
            )


@wp.kernel
def pe_barrier_redirect_kernel(
    surf_edges: wp.array(dtype=vec2i),
    candidates: wp.array(dtype=vec2i),
    active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat99d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    body_dof_offset: wp.array(dtype=wp.int32),
    H_flat: wp.array(dtype=wp.float64),
    n_dofs: wp.int32,
):
    """Redirect PE barrier Hessian to reduced ABD system via J^T*H*J."""
    cid = wp.tid()
    if active[cid] == 0:
        return
    H = cached_H[cid]
    p_idx = candidates[cid][0]
    edge = surf_edges[candidates[cid][1]]
    nd = n_dofs

    for i in range(3):
        if i == 0:
            vi = p_idx
        elif i == 1:
            vi = edge[0]
        else:
            vi = edge[1]
        oi = body_dof_offset[particle_affine[vi]]
        if oi < 0:
            continue
        ri = rest_pos[vi]
        for j in range(3):
            if j == 0:
                vj = p_idx
            elif j == 1:
                vj = edge[0]
            else:
                vj = edge[1]
            oj = body_dof_offset[particle_affine[vj]]
            if oj < 0:
                continue
            rj = rest_pos[vj]
            r0 = 3 * i
            c0 = 3 * j
            _abd_redirect_pair(
                ri, rj,
                H[r0, c0], H[r0, c0 + 1], H[r0, c0 + 2],
                H[r0 + 1, c0], H[r0 + 1, c0 + 1], H[r0 + 1, c0 + 2],
                H[r0 + 2, c0], H[r0 + 2, c0 + 1], H[r0 + 2, c0 + 2],
                oi, oj, nd, H_flat,
            )


@wp.kernel
def pp_barrier_redirect_kernel(
    candidates: wp.array(dtype=vec2i),
    active: wp.array(dtype=wp.int32),
    cached_H: wp.array(dtype=mat66d),
    rest_pos: wp.array(dtype=vec3d),
    particle_affine: wp.array(dtype=wp.int32),
    body_dof_offset: wp.array(dtype=wp.int32),
    H_flat: wp.array(dtype=wp.float64),
    n_dofs: wp.int32,
):
    """Redirect PP barrier Hessian to reduced ABD system via J^T*H*J."""
    cid = wp.tid()
    if active[cid] == 0:
        return
    H = cached_H[cid]
    nd = n_dofs

    for i in range(2):
        if i == 0:
            vi = candidates[cid][0]
        else:
            vi = candidates[cid][1]
        oi = body_dof_offset[particle_affine[vi]]
        if oi < 0:
            continue
        ri = rest_pos[vi]
        for j in range(2):
            if j == 0:
                vj = candidates[cid][0]
            else:
                vj = candidates[cid][1]
            oj = body_dof_offset[particle_affine[vj]]
            if oj < 0:
                continue
            rj = rest_pos[vj]
            r0 = 3 * i
            c0 = 3 * j
            _abd_redirect_pair(
                ri, rj,
                H[r0, c0], H[r0, c0 + 1], H[r0, c0 + 2],
                H[r0 + 1, c0], H[r0 + 1, c0 + 1], H[r0 + 1, c0 + 2],
                H[r0 + 2, c0], H[r0 + 2, c0 + 1], H[r0 + 2, c0 + 2],
                oi, oj, nd, H_flat,
            )
