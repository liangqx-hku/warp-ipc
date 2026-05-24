"""
Mesh-mesh Continuous Collision Detection (CCD) GPU kernels with codim-IPC thickness.

Conservative advancement CCD for PT and EE pairs.
CCD prevents primitives from getting closer than their combined thickness (xi).

Reference: libuipc src/backends/cuda/utils/distance/details/ccd.inl
  tocLowerBound = (1 - eta) * (dist2_cur - xi^2) / ((dist_cur + xi) * maxDispMag)
"""

import warp as wp
from ..core.types import vec3d, vec2i, vec3i

_ETA = wp.constant(wp.float64(0.1))
_MAX_ITERS = wp.constant(1000)
_TOL = wp.constant(wp.float64(1e-6))
_LARGE = wp.constant(wp.float64(1.1))
_ZERO = wp.constant(wp.float64(0.0))
_ONE = wp.constant(wp.float64(1.0))
_TWO = wp.constant(wp.float64(2.0))
_HALF = wp.constant(wp.float64(0.5))
_QUARTER = wp.constant(wp.float64(0.25))


@wp.func
def _pt_ccd_broadphase(
    p: vec3d, dp: vec3d,
    t0: vec3d, dt0: vec3d,
    t1: vec3d, dt1: vec3d,
    t2: vec3d, dt2: vec3d,
    dist: wp.float64,
) -> wp.int32:
    """Inner CCD broadphase for PT: swept AABB overlap test.

    Reference: libuipc ccd.inl point_triangle_ccd_broadphase.
    Returns 1 if AABBs overlap (potential collision), 0 if faraway.
    """
    p_end = p + dp
    t0_end = t0 + dt0
    t1_end = t1 + dt1
    t2_end = t2 + dt2

    # Point swept AABB
    min_px = wp.min(p[0], p_end[0])
    min_py = wp.min(p[1], p_end[1])
    min_pz = wp.min(p[2], p_end[2])
    max_px = wp.max(p[0], p_end[0])
    max_py = wp.max(p[1], p_end[1])
    max_pz = wp.max(p[2], p_end[2])

    # Triangle swept AABB
    min_tx = wp.min(wp.min(wp.min(t0[0], t1[0]), wp.min(t2[0], t0_end[0])), wp.min(t1_end[0], t2_end[0]))
    min_ty = wp.min(wp.min(wp.min(t0[1], t1[1]), wp.min(t2[1], t0_end[1])), wp.min(t1_end[1], t2_end[1]))
    min_tz = wp.min(wp.min(wp.min(t0[2], t1[2]), wp.min(t2[2], t0_end[2])), wp.min(t1_end[2], t2_end[2]))
    max_tx = wp.max(wp.max(wp.max(t0[0], t1[0]), wp.max(t2[0], t0_end[0])), wp.max(t1_end[0], t2_end[0]))
    max_ty = wp.max(wp.max(wp.max(t0[1], t1[1]), wp.max(t2[1], t0_end[1])), wp.max(t1_end[1], t2_end[1]))
    max_tz = wp.max(wp.max(wp.max(t0[2], t1[2]), wp.max(t2[2], t0_end[2])), wp.max(t1_end[2], t2_end[2]))

    # Check separation along any axis
    if min_px - max_tx > dist:
        return 0
    if min_py - max_ty > dist:
        return 0
    if min_pz - max_tz > dist:
        return 0
    if min_tx - max_px > dist:
        return 0
    if min_ty - max_py > dist:
        return 0
    if min_tz - max_pz > dist:
        return 0
    return 1


@wp.func
def _ee_ccd_broadphase(
    ea0: vec3d, dea0: vec3d,
    ea1: vec3d, dea1: vec3d,
    eb0: vec3d, deb0: vec3d,
    eb1: vec3d, deb1: vec3d,
    dist: wp.float64,
) -> wp.int32:
    """Inner CCD broadphase for EE: swept AABB overlap test.

    Reference: libuipc ccd.inl edge_edge_ccd_broadphase.
    Returns 1 if AABBs overlap (potential collision), 0 if faraway.
    """
    ea0_end = ea0 + dea0
    ea1_end = ea1 + dea1
    eb0_end = eb0 + deb0
    eb1_end = eb1 + deb1

    # Edge A swept AABB
    min_ax = wp.min(wp.min(ea0[0], ea1[0]), wp.min(ea0_end[0], ea1_end[0]))
    min_ay = wp.min(wp.min(ea0[1], ea1[1]), wp.min(ea0_end[1], ea1_end[1]))
    min_az = wp.min(wp.min(ea0[2], ea1[2]), wp.min(ea0_end[2], ea1_end[2]))
    max_ax = wp.max(wp.max(ea0[0], ea1[0]), wp.max(ea0_end[0], ea1_end[0]))
    max_ay = wp.max(wp.max(ea0[1], ea1[1]), wp.max(ea0_end[1], ea1_end[1]))
    max_az = wp.max(wp.max(ea0[2], ea1[2]), wp.max(ea0_end[2], ea1_end[2]))

    # Edge B swept AABB
    min_bx = wp.min(wp.min(eb0[0], eb1[0]), wp.min(eb0_end[0], eb1_end[0]))
    min_by = wp.min(wp.min(eb0[1], eb1[1]), wp.min(eb0_end[1], eb1_end[1]))
    min_bz = wp.min(wp.min(eb0[2], eb1[2]), wp.min(eb0_end[2], eb1_end[2]))
    max_bx = wp.max(wp.max(eb0[0], eb1[0]), wp.max(eb0_end[0], eb1_end[0]))
    max_by = wp.max(wp.max(eb0[1], eb1[1]), wp.max(eb0_end[1], eb1_end[1]))
    max_bz = wp.max(wp.max(eb0[2], eb1[2]), wp.max(eb0_end[2], eb1_end[2]))

    # Check separation along any axis
    if min_ax - max_bx > dist:
        return 0
    if min_ay - max_by > dist:
        return 0
    if min_az - max_bz > dist:
        return 0
    if min_bx - max_ax > dist:
        return 0
    if min_by - max_ay > dist:
        return 0
    if min_bz - max_az > dist:
        return 0
    return 1


@wp.func
def _pe_ccd_broadphase(
    p: vec3d, dp: vec3d,
    e0: vec3d, de0: vec3d,
    e1: vec3d, de1: vec3d,
    dist: wp.float64,
) -> wp.int32:
    """Inner CCD broadphase for PE: swept AABB overlap test."""
    p_end = p + dp
    e0_end = e0 + de0
    e1_end = e1 + de1

    min_px = wp.min(p[0], p_end[0])
    min_py = wp.min(p[1], p_end[1])
    min_pz = wp.min(p[2], p_end[2])
    max_px = wp.max(p[0], p_end[0])
    max_py = wp.max(p[1], p_end[1])
    max_pz = wp.max(p[2], p_end[2])

    min_ex = wp.min(wp.min(e0[0], e1[0]), wp.min(e0_end[0], e1_end[0]))
    min_ey = wp.min(wp.min(e0[1], e1[1]), wp.min(e0_end[1], e1_end[1]))
    min_ez = wp.min(wp.min(e0[2], e1[2]), wp.min(e0_end[2], e1_end[2]))
    max_ex = wp.max(wp.max(e0[0], e1[0]), wp.max(e0_end[0], e1_end[0]))
    max_ey = wp.max(wp.max(e0[1], e1[1]), wp.max(e0_end[1], e1_end[1]))
    max_ez = wp.max(wp.max(e0[2], e1[2]), wp.max(e0_end[2], e1_end[2]))

    if min_px - max_ex > dist:
        return 0
    if min_py - max_ey > dist:
        return 0
    if min_pz - max_ez > dist:
        return 0
    if min_ex - max_px > dist:
        return 0
    if min_ey - max_py > dist:
        return 0
    if min_ez - max_pz > dist:
        return 0
    return 1


@wp.func
def _pp_ccd_broadphase(
    p0: vec3d, dp0: vec3d,
    p1: vec3d, dp1: vec3d,
    dist: wp.float64,
) -> wp.int32:
    """Inner CCD broadphase for PP: swept AABB overlap test."""
    p0_end = p0 + dp0
    p1_end = p1 + dp1

    min_0x = wp.min(p0[0], p0_end[0])
    min_0y = wp.min(p0[1], p0_end[1])
    min_0z = wp.min(p0[2], p0_end[2])
    max_0x = wp.max(p0[0], p0_end[0])
    max_0y = wp.max(p0[1], p0_end[1])
    max_0z = wp.max(p0[2], p0_end[2])

    min_1x = wp.min(p1[0], p1_end[0])
    min_1y = wp.min(p1[1], p1_end[1])
    min_1z = wp.min(p1[2], p1_end[2])
    max_1x = wp.max(p1[0], p1_end[0])
    max_1y = wp.max(p1[1], p1_end[1])
    max_1z = wp.max(p1[2], p1_end[2])

    if min_0x - max_1x > dist:
        return 0
    if min_0y - max_1y > dist:
        return 0
    if min_0z - max_1z > dist:
        return 0
    if min_1x - max_0x > dist:
        return 0
    if min_1y - max_0y > dist:
        return 0
    if min_1z - max_0z > dist:
        return 0
    return 1


@wp.func
def _pt_distance_at_t(
    p0: vec3d, p1: vec3d,
    t0_s: vec3d, t0_e: vec3d,
    t1_s: vec3d, t1_e: vec3d,
    t2_s: vec3d, t2_e: vec3d,
    t: wp.float64,
) -> wp.float64:
    """Compute PT squared distance at interpolated time t."""
    p = p0 + t * (p1 - p0)
    a = t0_s + t * (t0_e - t0_s)
    b = t1_s + t * (t1_e - t1_s)
    c = t2_s + t * (t2_e - t2_s)

    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        d = p - a
        return wp.dot(d, d)
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        d = p - b
        return wp.dot(d, d)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        closest = a + v * ab
        d = p - closest
        return wp.dot(d, d)
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        d = p - c
        return wp.dot(d, d)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        closest = a + w * ac
        d = p - closest
        return wp.dot(d, d)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        closest = b + w * (c - b)
        d = p - closest
        return wp.dot(d, d)
    denom = _ONE / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    closest = a + v * ab + w * ac
    d = p - closest
    return wp.dot(d, d)


@wp.func
def _ee_distance_at_t(
    a0_s: vec3d, a0_e: vec3d,
    a1_s: vec3d, a1_e: vec3d,
    b0_s: vec3d, b0_e: vec3d,
    b1_s: vec3d, b1_e: vec3d,
    t: wp.float64,
) -> wp.float64:
    """Compute EE squared distance at interpolated time t."""
    a0 = a0_s + t * (a0_e - a0_s)
    a1 = a1_s + t * (a1_e - a1_s)
    b0 = b0_s + t * (b0_e - b0_s)
    b1 = b1_s + t * (b1_e - b1_s)

    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    a = wp.dot(d1, d1)
    e = wp.dot(d2, d2)
    f = wp.dot(d2, r)
    s = _ZERO
    tt = _ZERO

    if a <= 1e-20 and e <= 1e-20:
        d = a0 - b0
        return wp.dot(d, d)

    if a <= 1e-20:
        s = _ZERO
        tt = wp.clamp(f / e, _ZERO, _ONE)
    elif e <= 1e-20:
        tt = _ZERO
        s = wp.clamp((_ZERO - wp.dot(d1, r)) / a, _ZERO, _ONE)
    else:
        b_val = wp.dot(d1, d2)
        c = wp.dot(d1, r)
        denom = a * e - b_val * b_val
        if denom < 1e-20:
            s = _ZERO
            tt = wp.clamp(f / e, _ZERO, _ONE)
        else:
            s = wp.clamp((b_val * f - c * e) / denom, _ZERO, _ONE)
            tt = (b_val * s + f) / e
            if tt < 0.0:
                tt = _ZERO
                s = wp.clamp((_ZERO - c) / a, _ZERO, _ONE)
            elif tt > 1.0:
                tt = _ONE
                s = wp.clamp((b_val - c) / a, _ZERO, _ONE)

    ca = a0 + s * (a1 - a0)
    cb = b0 + tt * (b1 - b0)
    d = ca - cb
    return wp.dot(d, d)


@wp.kernel
def ccd_pt_kernel(
    positions_start: wp.array(dtype=vec3d),
    positions_end: wp.array(dtype=vec3d),
    surf_tris: wp.array(dtype=vec3i),
    thicknesses: wp.array(dtype=wp.float64),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    toi_out: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
):
    """Conservative advancement CCD for PT pairs with codim-IPC thickness.

    Prevents distance from going below xi = thickness_P + thickness_T.
    tocLowerBound = (1 - eta) * (dist2_cur - xi^2) / ((dist_cur + xi) * max_rel_disp)
    """
    cid = wp.tid()

    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]

    # Per-pair d_hat (matching libuipc: average of vertex d_hats)
    d_hat = (d_hats[vi] + d_hats[tri[0]]) * _HALF

    # Combined thickness
    xi = thicknesses[vi] + thicknesses[tri[0]]
    xi_sq = xi * xi

    dp = positions_end[vi] - positions_start[vi]
    dt0 = positions_end[tri[0]] - positions_start[tri[0]]
    dt1 = positions_end[tri[1]] - positions_start[tri[1]]
    dt2 = positions_end[tri[2]] - positions_start[tri[2]]

    # Inner CCD broadphase: swept AABB overlap test (matching libuipc ccd.inl)
    if _pt_ccd_broadphase(
        positions_start[vi], dp,
        positions_start[tri[0]], dt0,
        positions_start[tri[1]], dt1,
        positions_start[tri[2]], dt2,
        d_hat + xi,
    ) == 0:
        toi_out[cid] = _LARGE
        return

    mov = (dp + dt0 + dt1 + dt2) * _QUARTER
    dp = dp - mov
    dt0 = dt0 - mov
    dt1 = dt1 - mov
    dt2 = dt2 - mov

    disp_p = wp.sqrt(wp.dot(dp, dp))
    d0_sq = wp.dot(dt0, dt0)
    d1_sq = wp.dot(dt1, dt1)
    d2_sq = wp.dot(dt2, dt2)
    max_tri_sq = d0_sq
    if d1_sq > max_tri_sq:
        max_tri_sq = d1_sq
    if d2_sq > max_tri_sq:
        max_tri_sq = d2_sq
    max_rel_disp = disp_p + wp.sqrt(max_tri_sq)

    if max_rel_disp <= _ZERO:
        toi_out[cid] = _LARGE
        return

    p = positions_start[vi]
    a = positions_start[tri[0]]
    b = positions_start[tri[1]]
    c = positions_start[tri[2]]

    D0 = _pt_distance_at_t(p, p + dp, a, a + dt0, b, b + dt1, c, c + dt2, _ZERO)
    dist_cur = wp.sqrt(D0)

    # Gap: distance should not go below xi
    gap = _ETA * (dist_cur - xi)
    if gap < _ZERO:
        gap = _ZERO

    toc = _ZERO
    toc_result = _LARGE
    for _iter in range(_MAX_ITERS):
        # Codim-IPC conservative step: prevents dist from reaching xi
        numerator = (_ONE - _ETA) * (D0 - xi_sq)
        denominator = (dist_cur + xi) * max_rel_disp
        if denominator <= _ZERO or numerator <= _ZERO:
            toc_result = toc
            break

        tocLowerBound = numerator / denominator

        p = p + tocLowerBound * dp
        a = a + tocLowerBound * dt0
        b = b + tocLowerBound * dt1
        c = c + tocLowerBound * dt2

        D0 = _pt_distance_at_t(p, p + dp, a, a + dt0, b, b + dt1, c, c + dt2, _ZERO)
        dist_cur = wp.sqrt(D0)

        if toc > _ZERO and dist_cur - xi < gap:
            toc_result = toc
            break

        toc = toc + tocLowerBound
        if toc > _ONE:
            break

    toi_out[cid] = toc_result


@wp.kernel
def ccd_ee_kernel(
    positions_start: wp.array(dtype=vec3d),
    positions_end: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    toi_out: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
):
    """Conservative advancement CCD for EE pairs with codim-IPC thickness."""
    cid = wp.tid()

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]

    # Per-pair d_hat (matching libuipc: average of vertex d_hats)
    d_hat = (d_hats[ea[0]] + d_hats[eb[0]]) * _HALF

    # Combined thickness
    xi = thicknesses[ea[0]] + thicknesses[eb[0]]
    xi_sq = xi * xi

    da0 = positions_end[ea[0]] - positions_start[ea[0]]
    da1 = positions_end[ea[1]] - positions_start[ea[1]]
    db0 = positions_end[eb[0]] - positions_start[eb[0]]
    db1 = positions_end[eb[1]] - positions_start[eb[1]]

    # Inner CCD broadphase: swept AABB overlap test (matching libuipc ccd.inl)
    if _ee_ccd_broadphase(
        positions_start[ea[0]], da0,
        positions_start[ea[1]], da1,
        positions_start[eb[0]], db0,
        positions_start[eb[1]], db1,
        d_hat + xi,
    ) == 0:
        toi_out[cid] = _LARGE
        return

    mov = (da0 + da1 + db0 + db1) * _QUARTER
    da0 = da0 - mov
    da1 = da1 - mov
    db0 = db0 - mov
    db1 = db1 - mov

    sq_a0 = wp.dot(da0, da0)
    sq_a1 = wp.dot(da1, da1)
    sq_b0 = wp.dot(db0, db0)
    sq_b1 = wp.dot(db1, db1)
    max_a_sq = sq_a0
    if sq_a1 > max_a_sq:
        max_a_sq = sq_a1
    max_b_sq = sq_b0
    if sq_b1 > max_b_sq:
        max_b_sq = sq_b1
    max_rel_disp = wp.sqrt(max_a_sq) + wp.sqrt(max_b_sq)

    if max_rel_disp <= _ZERO:
        toi_out[cid] = _LARGE
        return

    a0 = positions_start[ea[0]]
    a1 = positions_start[ea[1]]
    b0 = positions_start[eb[0]]
    b1 = positions_start[eb[1]]

    D0 = _ee_distance_at_t(a0, a0 + da0, a1, a1 + da1, b0, b0 + db0, b1, b1 + db1, _ZERO)

    if D0 <= _ZERO:
        d00 = wp.length_sq(a0 - b0)
        d01 = wp.length_sq(a0 - b1)
        d10 = wp.length_sq(a1 - b0)
        d11 = wp.length_sq(a1 - b1)
        D0 = d00
        if d01 < D0:
            D0 = d01
        if d10 < D0:
            D0 = d10
        if d11 < D0:
            D0 = d11

    dist_cur = wp.sqrt(D0)
    gap = _ETA * (dist_cur - xi)
    if gap < _ZERO:
        gap = _ZERO

    toc = _ZERO
    toc_result = _LARGE
    for _iter in range(_MAX_ITERS):
        numerator = (_ONE - _ETA) * (D0 - xi_sq)
        denominator = (dist_cur + xi) * max_rel_disp
        if denominator <= _ZERO or numerator <= _ZERO:
            toc_result = toc
            break

        tocLowerBound = numerator / denominator

        a0 = a0 + tocLowerBound * da0
        a1 = a1 + tocLowerBound * da1
        b0 = b0 + tocLowerBound * db0
        b1 = b1 + tocLowerBound * db1

        D0 = _ee_distance_at_t(a0, a0 + da0, a1, a1 + da1, b0, b0 + db0, b1, b1 + db1, _ZERO)
        if D0 <= _ZERO:
            d00 = wp.length_sq(a0 - b0)
            d01 = wp.length_sq(a0 - b1)
            d10 = wp.length_sq(a1 - b0)
            d11 = wp.length_sq(a1 - b1)
            D0 = d00
            if d01 < D0:
                D0 = d01
            if d10 < D0:
                D0 = d10
            if d11 < D0:
                D0 = d11
        dist_cur = wp.sqrt(D0)

        if toc > _ZERO and dist_cur - xi < gap:
            toc_result = toc
            break

        toc = toc + tocLowerBound
        if toc > _ONE:
            break

    toi_out[cid] = toc_result


# ─────────────────────────────────────────────────────────────
# PE distance at time t
# ─────────────────────────────────────────────────────────────

@wp.func
def _pe_distance_at_t(
    p0: vec3d, p1: vec3d,
    e0_s: vec3d, e0_e: vec3d,
    e1_s: vec3d, e1_e: vec3d,
    t: wp.float64,
) -> wp.float64:
    """Compute PE squared distance at interpolated time t."""
    p = p0 + t * (p1 - p0)
    a = e0_s + t * (e0_e - e0_s)
    b = e1_s + t * (e1_e - e1_s)

    ab = b - a
    ap = p - a
    t_param = wp.dot(ap, ab)
    denom = wp.dot(ab, ab)

    if denom <= 1e-20:
        d = p - a
        return wp.dot(d, d)

    t_param = t_param / denom
    if t_param < _ZERO:
        t_param = _ZERO
    if t_param > _ONE:
        t_param = _ONE

    closest = a + t_param * ab
    d = p - closest
    return wp.dot(d, d)


# ─────────────────────────────────────────────────────────────
# PP distance at time t
# ─────────────────────────────────────────────────────────────

@wp.func
def _pp_distance_at_t(
    p0_s: vec3d, p0_e: vec3d,
    p1_s: vec3d, p1_e: vec3d,
    t: wp.float64,
) -> wp.float64:
    """Compute PP squared distance at interpolated time t."""
    a = p0_s + t * (p0_e - p0_s)
    b = p1_s + t * (p1_e - p1_s)
    d = a - b
    return wp.dot(d, d)


# ─────────────────────────────────────────────────────────────
# PE CCD kernel
# ─────────────────────────────────────────────────────────────

@wp.kernel
def ccd_pe_kernel(
    positions_start: wp.array(dtype=vec3d),
    positions_end: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    thicknesses: wp.array(dtype=wp.float64),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    toi_out: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
):
    """Conservative advancement CCD for PE pairs with codim-IPC thickness.

    pe_candidates[cid] = (vertex_idx, edge_idx_in_surf_edges).
    """
    cid = wp.tid()

    pair = pe_candidates[cid]
    vi = pair[0]
    edge = surf_edges[pair[1]]
    e0i = edge[0]
    e1i = edge[1]

    # Per-pair d_hat (matching libuipc: average of vertex d_hats)
    d_hat = (d_hats[vi] + d_hats[e0i]) * _HALF

    xi = thicknesses[vi] + thicknesses[e0i]
    xi_sq = xi * xi

    dp = positions_end[vi] - positions_start[vi]
    de0 = positions_end[e0i] - positions_start[e0i]
    de1 = positions_end[e1i] - positions_start[e1i]

    # Inner CCD broadphase: swept AABB overlap test
    if _pe_ccd_broadphase(
        positions_start[vi], dp,
        positions_start[e0i], de0,
        positions_start[e1i], de1,
        d_hat + xi,
    ) == 0:
        toi_out[cid] = _LARGE
        return

    mov = (dp + de0 + de1) / wp.float64(3.0)
    dp = dp - mov
    de0 = de0 - mov
    de1 = de1 - mov

    disp_p = wp.sqrt(wp.dot(dp, dp))
    sq_e0 = wp.dot(de0, de0)
    sq_e1 = wp.dot(de1, de1)
    max_e_sq = sq_e0
    if sq_e1 > max_e_sq:
        max_e_sq = sq_e1
    max_rel_disp = disp_p + wp.sqrt(max_e_sq)

    if max_rel_disp <= _ZERO:
        toi_out[cid] = _LARGE
        return

    p = positions_start[vi]
    a = positions_start[e0i]
    b = positions_start[e1i]

    D0 = _pe_distance_at_t(p, p + dp, a, a + de0, b, b + de1, _ZERO)

    dist_cur = wp.sqrt(D0)

    gap = _ETA * (dist_cur - xi)
    if gap < _ZERO:
        gap = _ZERO

    toc = _ZERO
    toc_result = _LARGE
    for _iter in range(_MAX_ITERS):
        numerator = (_ONE - _ETA) * (D0 - xi_sq)
        denominator = (dist_cur + xi) * max_rel_disp
        if denominator <= _ZERO or numerator <= _ZERO:
            toc_result = toc
            break

        tocLowerBound = numerator / denominator

        p = p + tocLowerBound * dp
        a = a + tocLowerBound * de0
        b = b + tocLowerBound * de1

        D0 = _pe_distance_at_t(p, p + dp, a, a + de0, b, b + de1, _ZERO)
        dist_cur = wp.sqrt(D0)

        if toc > _ZERO and dist_cur - xi < gap:
            toc_result = toc
            break

        toc = toc + tocLowerBound
        if toc > _ONE:
            break

    toi_out[cid] = toc_result


# ─────────────────────────────────────────────────────────────
# PP CCD kernel
# ─────────────────────────────────────────────────────────────

@wp.kernel
def ccd_pp_kernel(
    positions_start: wp.array(dtype=vec3d),
    positions_end: wp.array(dtype=vec3d),
    thicknesses: wp.array(dtype=wp.float64),
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    toi_out: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
):
    """Conservative advancement CCD for PP pairs with codim-IPC thickness.

    pp_candidates[cid] = (v0, v1).
    """
    cid = wp.tid()

    pair = pp_candidates[cid]
    v0i = pair[0]
    v1i = pair[1]

    # Per-pair d_hat (matching libuipc: average of vertex d_hats)
    d_hat = (d_hats[v0i] + d_hats[v1i]) * _HALF

    xi = thicknesses[v0i] + thicknesses[v1i]
    xi_sq = xi * xi

    d0 = positions_end[v0i] - positions_start[v0i]
    d1 = positions_end[v1i] - positions_start[v1i]

    # Inner CCD broadphase: swept AABB overlap test
    if _pp_ccd_broadphase(
        positions_start[v0i], d0,
        positions_start[v1i], d1,
        d_hat + xi,
    ) == 0:
        toi_out[cid] = _LARGE
        return

    mov = (d0 + d1) / _TWO
    d0 = d0 - mov
    d1 = d1 - mov

    max_rel_disp = wp.sqrt(wp.dot(d0, d0)) + wp.sqrt(wp.dot(d1, d1))

    if max_rel_disp <= _ZERO:
        toi_out[cid] = _LARGE
        return

    p0 = positions_start[v0i]
    p1 = positions_start[v1i]

    D0 = _pp_distance_at_t(p0, p0 + d0, p1, p1 + d1, _ZERO)

    dist_cur = wp.sqrt(D0)

    gap = _ETA * (dist_cur - xi)
    if gap < _ZERO:
        gap = _ZERO

    toc = _ZERO
    toc_result = _LARGE
    for _iter in range(_MAX_ITERS):
        numerator = (_ONE - _ETA) * (D0 - xi_sq)
        denominator = (dist_cur + xi) * max_rel_disp
        if denominator <= _ZERO or numerator <= _ZERO:
            toc_result = toc
            break

        tocLowerBound = numerator / denominator

        p0 = p0 + tocLowerBound * d0
        p1 = p1 + tocLowerBound * d1

        D0 = _pp_distance_at_t(p0, p0 + d0, p1, p1 + d1, _ZERO)
        dist_cur = wp.sqrt(D0)

        if toc > _ZERO and dist_cur - xi < gap:
            toc_result = toc
            break

        toc = toc + tocLowerBound
        if toc > _ONE:
            break

    toi_out[cid] = toc_result
