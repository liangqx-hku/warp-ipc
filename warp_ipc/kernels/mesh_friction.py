"""
Mesh-mesh friction GPU kernels for PT/EE/PE/PP contacts.

The friction model uses lagged normal force from prev_positions with:
  E_f = mu * lambda_n * f0(||u_t||)
where u_t is the tangential relative displacement in a 2D tangent basis.

Each contact type has:
- Tangent basis computed at prev_positions
- Unclamped closest point parameters at prev_positions
- Friction Jacobian J (2 x 3*n_verts_per_contact)
- Energy, gradient, Hessian-vector product, and diagonal preconditioner kernels

Reference: LibUIPC
  - src/backends/cuda/utils/friction_utils.h
  - src/backends/cuda/contact_system/contact_models/
    codim_ipc_simplex_frictional_contact_function.h
"""

import warp as wp
from ..core.types import vec2d, vec3d, vec6d, vec9d, vec12d, vec2i, vec3i, mat22d, mat33d, mat66d, mat99d, mat1212d
from .ee_mollifier import ee_mollifier_threshold, _ee_cross_norm2

# Float64 constants (avoids float32 literal issues in warp kernels)
_ZERO = wp.constant(wp.float64(0.0))
_ONE = wp.constant(wp.float64(1.0))
_TWO = wp.constant(wp.float64(2.0))
_NEG_ONE = wp.constant(wp.float64(-1.0))
_HALF = wp.constant(wp.float64(0.5))
_EPS = wp.constant(wp.float64(1e-20))
_POINT_NINE = wp.constant(wp.float64(0.9))
_ONE_THIRD = wp.constant(wp.float64(1.0 / 3.0))


@wp.func
def _ee_need_mollify(
    rest_a0: vec3d, rest_a1: vec3d, rest_b0: vec3d, rest_b1: vec3d,
    prev_a0: vec3d, prev_a1: vec3d, prev_b0: vec3d, prev_b1: vec3d,
) -> wp.bool:
    """Check if EE pair needs mollification (near-parallel edges).

    If True, friction should be skipped (set to zero) for this pair.
    Matches libuipc: need_mollify() checks ||ea×eb||² < eps_x at prev_positions.
    """
    eps_x = ee_mollifier_threshold(rest_a0, rest_a1, rest_b0, rest_b1)
    x = _ee_cross_norm2(prev_a0, prev_a1, prev_b0, prev_b1)
    return x < eps_x


# =====================================================================
# Inline barrier gradient (for normal force computation)
# =====================================================================

@wp.func
def _barrier_grad_codim(D: wp.float64, kappa: wp.float64, d_hat: wp.float64, xi: wp.float64) -> wp.float64:
    """Codim-IPC barrier gradient dB/dD with thickness xi."""
    x0 = xi * xi
    x1 = D - x0
    x2 = d_hat * d_hat
    x3 = d_hat * xi
    x4 = x2 + _TWO * x3
    upper = x0 + x4
    if D >= upper:
        return _ZERO
    if x1 <= _EPS:
        return wp.float64(1e20) * kappa * (_ZERO - _ONE)
    diff = D - x0 - x4
    return kappa * (_TWO * diff * wp.log(x1 / x4) + diff * diff / x1) * (_ZERO - _ONE)


@wp.func
def _compute_normal_force(D: wp.float64, kappa_dt2: wp.float64, d_hat: wp.float64, xi: wp.float64) -> wp.float64:
    """Normal force from codim-IPC barrier gradient at prev positions: f = -dB/dd."""
    x0 = xi * xi
    x1 = d_hat * d_hat + _TWO * d_hat * xi
    upper = x0 + x1
    D_shifted = D - x0
    if D >= upper or D_shifted <= _EPS:
        return _ZERO
    d = wp.sqrt(D)
    dBdD = _barrier_grad_codim(D, kappa_dt2, d_hat, xi)
    dBdd = dBdD * _TWO * d
    return _ZERO - dBdd


# =====================================================================
# Inline 2D friction functions (replicating friction.py @wp.func)
# Warp does not support cross-module @wp.func imports reliably,
# so we inline them here as in mesh_contact.py.
# =====================================================================

@wp.func
def _smooth_f0(x2: wp.float64, eps_vh: wp.float64) -> wp.float64:
    eps2 = eps_vh * eps_vh
    if x2 >= eps2:
        return wp.sqrt(x2)
    sqx = wp.sqrt(x2)
    return x2 * (eps_vh - sqx * _ONE_THIRD) / eps2 + eps_vh * _ONE_THIRD


@wp.func
def _smooth_f1_div(x2: wp.float64, eps_vh: wp.float64) -> wp.float64:
    eps2 = eps_vh * eps_vh
    if x2 >= eps2:
        return _ONE / wp.sqrt(x2)
    sqx = wp.sqrt(x2)
    if sqx > _EPS:
        return (_TWO * eps_vh - sqx) / eps2
    return _TWO / eps_vh


@wp.func
def _smooth_f2_term(x2: wp.float64, eps_vh: wp.float64) -> wp.float64:
    return (_ZERO - _ONE) / (eps_vh * eps_vh)


@wp.func
def _friction_energy_2d(mu: wp.float64, fn: wp.float64, eps_vh: wp.float64, u: vec2d) -> wp.float64:
    x2 = wp.dot(u, u)
    return mu * fn * _smooth_f0(x2, eps_vh)


@wp.func
def _friction_gradient_2d(mu: wp.float64, fn: wp.float64, eps_vh: wp.float64, u: vec2d) -> vec2d:
    x2 = wp.dot(u, u)
    f1 = _smooth_f1_div(x2, eps_vh)
    return mu * fn * f1 * u


@wp.func
def _make_spd_2x2(M: mat22d) -> mat22d:
    a = M[0, 0]
    b = M[0, 1]
    c = M[1, 1]
    trace = a + c
    diff = a - c
    disc = wp.sqrt(diff * diff + _TWO * _TWO * b * b)
    lam0 = (trace + disc) / _TWO
    lam1 = (trace - disc) / _TWO
    if lam0 < _ZERO:
        lam0 = _ZERO
    if lam1 < _ZERO:
        lam1 = _ZERO
    if disc < _EPS:
        return mat22d(lam0, _ZERO, _ZERO, lam0)
    v0x = b
    v0y = lam0 - a
    v0_len = wp.sqrt(v0x * v0x + v0y * v0y)
    if v0_len < _EPS:
        v0x = _ONE
        v0y = _ZERO
    else:
        v0x = v0x / v0_len
        v0y = v0y / v0_len
    v1x = _ZERO - v0y
    v1y = v0x
    return mat22d(
        lam0 * v0x * v0x + lam1 * v1x * v1x,
        lam0 * v0x * v0y + lam1 * v1x * v1y,
        lam0 * v0y * v0x + lam1 * v1y * v1x,
        lam0 * v0y * v0y + lam1 * v1y * v1y,
    )


@wp.func
def _friction_hessian_2d(mu: wp.float64, fn: wp.float64, eps_vh: wp.float64, u: vec2d) -> mat22d:
    x2 = wp.dot(u, u)
    eps2 = eps_vh * eps_vh
    f1_val = _smooth_f1_div(x2, eps_vh)
    H = mat22d()
    if x2 >= eps2:
        ubar = vec2d(_ZERO - u[1], u[0])
        scale = mu * fn * f1_val / x2
        H = mat22d(
            scale * ubar[0] * ubar[0], scale * ubar[0] * ubar[1],
            scale * ubar[1] * ubar[0], scale * ubar[1] * ubar[1],
        )
    elif x2 < _EPS:
        scale = mu * fn * f1_val
        H = mat22d(scale, _ZERO, _ZERO, scale)
    else:
        f2_val = _smooth_f2_term(x2, eps_vh)
        rel_dx_norm = wp.sqrt(x2)
        outer_scale = f2_val / rel_dx_norm
        H = mat22d(
            outer_scale * u[0] * u[0] + f1_val,
            outer_scale * u[0] * u[1],
            outer_scale * u[1] * u[0],
            outer_scale * u[1] * u[1] + f1_val,
        )
        H = _make_spd_2x2(H)
        H = mat22d(
            mu * fn * H[0, 0], mu * fn * H[0, 1],
            mu * fn * H[1, 0], mu * fn * H[1, 1],
        )
    return H


# =====================================================================
# Helper: 2x2 inverse for unclamped closest point
# =====================================================================

@wp.func
def _inv2x2(a: wp.float64, b: wp.float64, c: wp.float64, d: wp.float64,
            r0: wp.float64, r1: wp.float64) -> vec2d:
    """Solve [[a,b],[c,d]] * x = [r0, r1] via direct 2x2 inverse."""
    det = a * d - b * c
    if wp.abs(det) < _EPS:
        return vec2d(_ZERO, _ZERO)
    inv_det = _ONE / det
    return vec2d(inv_det * (d * r0 - b * r1),
                 inv_det * (a * r1 - c * r0))


# =====================================================================
# PT (Point-Triangle) friction
# =====================================================================

@wp.func
def _pt_tangent_basis(T0: vec3d, T1: vec3d, T2: vec3d) -> mat33d:
    """Compute PT tangent basis: e1 = normalize(T1-T0), e2 = normalize(cross(cross(T1-T0,T2-T0), T1-T0)).

    Returns mat33d where col0 = e1, col1 = e2 (stored row-major, use [i,0] and [i,1]).
    """
    v12 = T1 - T0
    v12_len = wp.sqrt(wp.dot(v12, v12) + _EPS)
    e1 = v12 / v12_len

    v13 = T2 - T0
    c1 = wp.cross(v12, v13)
    e2_raw = wp.cross(c1, v12)
    e2_len = wp.sqrt(wp.dot(e2_raw, e2_raw) + _EPS)
    e2 = e2_raw / e2_len

    # Return as mat33d: columns are e1, e2 (third column unused)
    return mat33d(
        e1[0], e2[0], _ZERO,
        e1[1], e2[1], _ZERO,
        e1[2], e2[2], _ZERO,
    )


@wp.func
def _pt_closest_point_unclamped(P: vec3d, T0: vec3d, T1: vec3d, T2: vec3d) -> vec2d:
    """Unclamped barycentric closest point: beta = inv(BBT) * rhs.

    B = [T1-T0; T2-T0] (2x3 row vectors)
    BBT[0,0] = |T1-T0|^2, BBT[0,1]=BBT[1,0]=(T1-T0).(T2-T0), BBT[1,1]=|T2-T0|^2
    rhs = B*(P-T0) = [(T1-T0).(P-T0), (T2-T0).(P-T0)]
    """
    e10 = T1 - T0
    e20 = T2 - T0
    ep = P - T0
    a = wp.dot(e10, e10)
    b = wp.dot(e10, e20)
    d = wp.dot(e20, e20)
    r0 = wp.dot(e10, ep)
    r1 = wp.dot(e20, ep)
    return _inv2x2(a, b, b, d, r0, r1)


@wp.func
def _pt_rel_dx(dP: vec3d, dT0: vec3d, dT1: vec3d, dT2: vec3d, beta: vec2d) -> vec3d:
    """rel_dx = dP - (dT0 + beta0*(dT1-dT0) + beta1*(dT2-dT0))."""
    return dP - (dT0 + beta[0] * (dT1 - dT0) + beta[1] * (dT2 - dT0))


@wp.func
def _pt_friction_basis(
    prev_P: vec3d, prev_T0: vec3d, prev_T1: vec3d, prev_T2: vec3d,
    P: vec3d, T0: vec3d, T1: vec3d, T2: vec3d,
    d_hat: wp.float64, kappa_dt2: wp.float64,
) -> wp.float64:
    """Dummy return for extracting components. Not used directly; see inline in kernels."""
    return _ZERO


@wp.func
def _pt_dist_sq_clamped(p: vec3d, t0: vec3d, t1: vec3d, t2: vec3d) -> wp.float64:
    """Clamped PT distance squared (same as mesh_contact._pt_dist_sq)."""
    ab = t1 - t0
    ac = t2 - t0
    ap = p - t0
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    # Compute flag
    flag = 0
    if d1 <= _ZERO and d2 <= _ZERO:
        flag = 4
    bp = p - t1
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if flag == 0 and d3 >= _ZERO and d4 <= d3:
        flag = 5
    vc = d1 * d4 - d3 * d2
    if flag == 0 and vc <= _ZERO and d1 >= _ZERO and d3 <= _ZERO:
        flag = 1
    cp = p - t2
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if flag == 0 and d6 >= _ZERO and d5 <= d6:
        flag = 6
    vb = d5 * d2 - d1 * d6
    if flag == 0 and vb <= _ZERO and d2 >= _ZERO and d6 <= _ZERO:
        flag = 3
    va = d3 * d6 - d5 * d4
    if flag == 0 and va <= _ZERO and (d4 - d3) >= _ZERO and (d5 - d6) >= _ZERO:
        flag = 2
    # Compute barycentric
    bary = vec3d(_ZERO, _ZERO, _ZERO)
    if flag == 4:
        bary = vec3d(_ONE, _ZERO, _ZERO)
    elif flag == 5:
        bary = vec3d(_ZERO, _ONE, _ZERO)
    elif flag == 6:
        bary = vec3d(_ZERO, _ZERO, _ONE)
    elif flag == 1:
        v_val = d1 / (d1 - d3)
        bary = vec3d(_ONE - v_val, v_val, _ZERO)
    elif flag == 2:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        bary = vec3d(_ZERO, _ONE - w, w)
    elif flag == 3:
        w = d2 / (d2 - d6)
        bary = vec3d(_ONE - w, _ZERO, w)
    else:
        denom = _ONE / (va + vb + vc)
        v_val = vb * denom
        w = vc * denom
        bary = vec3d(_ONE - v_val - w, v_val, w)
    closest = bary[0] * t0 + bary[1] * t1 + bary[2] * t2
    diff = p - closest
    return wp.dot(diff, diff)


# ── PT Energy Kernel ──

@wp.kernel
def eval_pt_friction_energy_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_tris: wp.array(dtype=vec3i),
    pt_candidates: wp.array(dtype=vec2i),
    pt_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    energy: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if pt_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]
    t0i = tri[0]
    t1i = tri[1]
    t2i = tri[2]
    d_hat = (d_hats[vi] + d_hats[t0i]) * _HALF

    # Prev positions → tangent basis, closest point, normal force
    prev_P = prev_positions[vi]
    prev_T0 = prev_positions[t0i]
    prev_T1 = prev_positions[t1i]
    prev_T2 = prev_positions[t2i]

    prev_D = _pt_dist_sq_clamped(prev_P, prev_T0, prev_T1, prev_T2)
    xi = thicknesses[vi] + thicknesses[t0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        energy[cid] = _ZERO
        return

    # mu = average of point and 3 triangle vertices
    _ci = contact_element_ids[vi]
    _n = n_contact_elements
    mu = (contact_table_mu[_ci * _n + contact_element_ids[t0i]]
        + contact_table_mu[_ci * _n + contact_element_ids[t1i]]
        + contact_table_mu[_ci * _n + contact_element_ids[t2i]]) / wp.float64(3.0)

    basis = _pt_tangent_basis(prev_T0, prev_T1, prev_T2)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    beta = _pt_closest_point_unclamped(prev_P, prev_T0, prev_T1, prev_T2)

    # Current positions
    P = positions[vi]
    T0 = positions[t0i]
    T1 = positions[t1i]
    T2 = positions[t2i]

    dP = P - prev_P
    dT0 = T0 - prev_T0
    dT1 = T1 - prev_T1
    dT2 = T2 - prev_T2
    rel_dx = _pt_rel_dx(dP, dT0, dT1, dT2, beta)
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    energy[cid] = _friction_energy_2d(mu, fn, eps_vh, tan_u)


# ── PT Gradient Kernel ──

@wp.kernel
def eval_pt_friction_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_tris: wp.array(dtype=vec3i),
    pt_candidates: wp.array(dtype=vec2i),
    pt_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    gradient: wp.array(dtype=vec3d),
):
    cid = wp.tid()
    if pt_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]
    t0i = tri[0]
    t1i = tri[1]
    t2i = tri[2]
    d_hat = (d_hats[vi] + d_hats[t0i]) * _HALF

    prev_P = prev_positions[vi]
    prev_T0 = prev_positions[t0i]
    prev_T1 = prev_positions[t1i]
    prev_T2 = prev_positions[t2i]

    prev_D = _pt_dist_sq_clamped(prev_P, prev_T0, prev_T1, prev_T2)
    xi = thicknesses[vi] + thicknesses[t0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        return

    _ci = contact_element_ids[vi]
    _n = n_contact_elements
    mu = (contact_table_mu[_ci * _n + contact_element_ids[t0i]]
        + contact_table_mu[_ci * _n + contact_element_ids[t1i]]
        + contact_table_mu[_ci * _n + contact_element_ids[t2i]]) / wp.float64(3.0)

    basis = _pt_tangent_basis(prev_T0, prev_T1, prev_T2)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    beta = _pt_closest_point_unclamped(prev_P, prev_T0, prev_T1, prev_T2)

    P = positions[vi]
    T0 = positions[t0i]
    T1 = positions[t1i]
    T2 = positions[t2i]

    dP = P - prev_P
    dT0 = T0 - prev_T0
    dT1 = T1 - prev_T1
    dT2 = T2 - prev_T2
    rel_dx = _pt_rel_dx(dP, dT0, dT1, dT2, beta)
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    G2 = _friction_gradient_2d(mu, fn, eps_vh, tan_u)

    # G = J^T * G2, where J[0:2, 0:3] = basis^T (coefficients: [1, b0+b1-1, -b0, -b1])
    G3 = G2[0] * e1 + G2[1] * e2

    c0 = _ONE
    c1 = beta[0] + beta[1] - _ONE
    c2 = _ZERO - beta[0]
    c3 = _ZERO - beta[1]

    wp.atomic_add(gradient, vi,  c0 * G3)
    wp.atomic_add(gradient, t0i, c1 * G3)
    wp.atomic_add(gradient, t1i, c2 * G3)
    wp.atomic_add(gradient, t2i, c3 * G3)


# ── PT Hessian-vector product kernel ──

@wp.kernel
def pt_friction_hessian_matvec_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_tris: wp.array(dtype=vec3i),
    pt_candidates: wp.array(dtype=vec2i),
    pt_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    """Hessian-vector product: Ap += J^T * H2 * J * v, efficiently computed as J^T * (H2 * (J * v))."""
    cid = wp.tid()
    if pt_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]
    t0i = tri[0]
    t1i = tri[1]
    t2i = tri[2]
    d_hat = (d_hats[vi] + d_hats[t0i]) * _HALF

    prev_P = prev_positions[vi]
    prev_T0 = prev_positions[t0i]
    prev_T1 = prev_positions[t1i]
    prev_T2 = prev_positions[t2i]

    prev_D = _pt_dist_sq_clamped(prev_P, prev_T0, prev_T1, prev_T2)
    xi = thicknesses[vi] + thicknesses[t0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        return

    _ci = contact_element_ids[vi]
    _n = n_contact_elements
    mu = (contact_table_mu[_ci * _n + contact_element_ids[t0i]]
        + contact_table_mu[_ci * _n + contact_element_ids[t1i]]
        + contact_table_mu[_ci * _n + contact_element_ids[t2i]]) / wp.float64(3.0)

    basis = _pt_tangent_basis(prev_T0, prev_T1, prev_T2)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    beta = _pt_closest_point_unclamped(prev_P, prev_T0, prev_T1, prev_T2)

    P = positions[vi]
    T0 = positions[t0i]
    T1 = positions[t1i]
    T2 = positions[t2i]

    dP = P - prev_P
    dT0 = T0 - prev_T0
    dT1 = T1 - prev_T1
    dT2 = T2 - prev_T2
    rel_dx = _pt_rel_dx(dP, dT0, dT1, dT2, beta)
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    H2 = _friction_hessian_2d(mu, fn, eps_vh, tan_u)

    # Jacobian coefficients
    c0 = _ONE
    c1 = beta[0] + beta[1] - _ONE
    c2 = _ZERO - beta[0]
    c3 = _ZERO - beta[1]

    # J * v: compute tangent-space product
    pv0 = p_vec[vi]
    pv1 = p_vec[t0i]
    pv2 = p_vec[t1i]
    pv3 = p_vec[t2i]

    # rel_v = c0*pv0 + c1*pv1 + c2*pv2 + c3*pv3
    rel_v = c0 * pv0 + c1 * pv1 + c2 * pv2 + c3 * pv3
    # Jv = basis^T * rel_v  (2d)
    Jv = vec2d(wp.dot(e1, rel_v), wp.dot(e2, rel_v))

    # H2 * Jv
    H2Jv = vec2d(
        H2[0, 0] * Jv[0] + H2[0, 1] * Jv[1],
        H2[1, 0] * Jv[0] + H2[1, 1] * Jv[1],
    )

    # J^T * H2Jv: map back to 3D and scatter
    G3 = H2Jv[0] * e1 + H2Jv[1] * e2

    wp.atomic_add(Ap_vec, vi,  c0 * G3)
    wp.atomic_add(Ap_vec, t0i, c1 * G3)
    wp.atomic_add(Ap_vec, t1i, c2 * G3)
    wp.atomic_add(Ap_vec, t2i, c3 * G3)


# ── PT Diagonal preconditioner kernel ──

@wp.kernel
def pt_friction_diagonal_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_tris: wp.array(dtype=vec3i),
    pt_candidates: wp.array(dtype=vec2i),
    pt_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    diag_scalar: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if pt_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]
    t0i = tri[0]
    t1i = tri[1]
    t2i = tri[2]
    d_hat = (d_hats[vi] + d_hats[t0i]) * _HALF

    prev_P = prev_positions[vi]
    prev_T0 = prev_positions[t0i]
    prev_T1 = prev_positions[t1i]
    prev_T2 = prev_positions[t2i]

    prev_D = _pt_dist_sq_clamped(prev_P, prev_T0, prev_T1, prev_T2)
    xi = thicknesses[vi] + thicknesses[t0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        return

    _ci = contact_element_ids[vi]
    _n = n_contact_elements
    mu = (contact_table_mu[_ci * _n + contact_element_ids[t0i]]
        + contact_table_mu[_ci * _n + contact_element_ids[t1i]]
        + contact_table_mu[_ci * _n + contact_element_ids[t2i]]) / wp.float64(3.0)

    basis = _pt_tangent_basis(prev_T0, prev_T1, prev_T2)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    beta = _pt_closest_point_unclamped(prev_P, prev_T0, prev_T1, prev_T2)

    P = positions[vi]
    T0 = positions[t0i]
    T1 = positions[t1i]
    T2 = positions[t2i]

    dP = P - prev_P
    dT0 = T0 - prev_T0
    dT1 = T1 - prev_T1
    dT2 = T2 - prev_T2
    rel_dx = _pt_rel_dx(dP, dT0, dT1, dT2, beta)
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    H2 = _friction_hessian_2d(mu, fn, eps_vh, tan_u)

    # H3 = basis * H2 * basis^T  (3x3)
    # Diagonal contribution for vertex i: c_i^2 * max_k(H3[k,k])
    H3_00 = H2[0, 0] * e1[0] * e1[0] + H2[0, 1] * e1[0] * e2[0] + H2[1, 0] * e2[0] * e1[0] + H2[1, 1] * e2[0] * e2[0]
    H3_11 = H2[0, 0] * e1[1] * e1[1] + H2[0, 1] * e1[1] * e2[1] + H2[1, 0] * e2[1] * e1[1] + H2[1, 1] * e2[1] * e2[1]
    H3_22 = H2[0, 0] * e1[2] * e1[2] + H2[0, 1] * e1[2] * e2[2] + H2[1, 0] * e2[2] * e1[2] + H2[1, 1] * e2[2] * e2[2]

    max_diag = H3_00
    if H3_11 > max_diag:
        max_diag = H3_11
    if H3_22 > max_diag:
        max_diag = H3_22

    c0 = _ONE
    c1 = beta[0] + beta[1] - _ONE
    c2 = _ZERO - beta[0]
    c3 = _ZERO - beta[1]

    wp.atomic_add(diag_scalar, vi,  c0 * c0 * max_diag)
    wp.atomic_add(diag_scalar, t0i, c1 * c1 * max_diag)
    wp.atomic_add(diag_scalar, t1i, c2 * c2 * max_diag)
    wp.atomic_add(diag_scalar, t2i, c3 * c3 * max_diag)


# =====================================================================
# EE (Edge-Edge) friction
# =====================================================================

@wp.func
def _ee_tangent_basis(Ea0: vec3d, Ea1: vec3d, Eb0: vec3d, Eb1: vec3d) -> mat33d:
    """EE tangent basis: e1=normalize(Ea1-Ea0), e2=normalize(cross(cross(Ea1-Ea0,Eb1-Eb0),Ea1-Ea0))."""
    v01 = Ea1 - Ea0
    v01_len = wp.sqrt(wp.dot(v01, v01) + _EPS)
    e1 = v01 / v01_len

    vb = Eb1 - Eb0
    c1 = wp.cross(v01, vb)
    e2_raw = wp.cross(c1, v01)
    e2_len = wp.sqrt(wp.dot(e2_raw, e2_raw) + _EPS)
    e2 = e2_raw / e2_len

    return mat33d(
        e1[0], e2[0], _ZERO,
        e1[1], e2[1], _ZERO,
        e1[2], e2[2], _ZERO,
    )


@wp.func
def _ee_closest_point_unclamped(Ea0: vec3d, Ea1: vec3d, Eb0: vec3d, Eb1: vec3d) -> vec2d:
    """Unclamped EE closest point parameters (gamma0, gamma1).

    e01 = Ea1-Ea0, e23 = Eb1-Eb0, e20 = Ea0-Eb0
    [[|e01|^2, -e23.e01], [-e23.e01, |e23|^2]] * gamma = [-e20.e01, e20.e23]
    """
    e20 = Ea0 - Eb0
    e01 = Ea1 - Ea0
    e23 = Eb1 - Eb0

    a = wp.dot(e01, e01)
    b = _ZERO - wp.dot(e23, e01)
    d = wp.dot(e23, e23)
    r0 = _ZERO - wp.dot(e20, e01)
    r1 = wp.dot(e20, e23)

    return _inv2x2(a, b, b, d, r0, r1)


@wp.func
def _ee_rel_dx(dEa0: vec3d, dEa1: vec3d, dEb0: vec3d, dEb1: vec3d, gamma: vec2d) -> vec3d:
    """rel_dx = dEa0 + gamma0*(dEa1-dEa0) - (dEb0 + gamma1*(dEb1-dEb0))."""
    return dEa0 + gamma[0] * (dEa1 - dEa0) - (dEb0 + gamma[1] * (dEb1 - dEb0))


@wp.func
def _ee_dist_sq_clamped(a0: vec3d, a1: vec3d, b0: vec3d, b1: vec3d) -> wp.float64:
    """Clamped EE distance squared."""
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    a = wp.dot(d1, d1)
    e = wp.dot(d2, d2)
    f = wp.dot(d2, r)
    s = _ZERO
    t = _ZERO
    if a <= _EPS and e <= _EPS:
        diff = a0 - b0
        return wp.dot(diff, diff)
    if a <= _EPS:
        s = _ZERO
        t = wp.clamp(f / e, _ZERO, _ONE)
    elif e <= _EPS:
        t = _ZERO
        s = wp.clamp((_ZERO - wp.dot(d1, r)) / a, _ZERO, _ONE)
    else:
        b_val = wp.dot(d1, d2)
        c = wp.dot(d1, r)
        denom = a * e - b_val * b_val
        if denom < _EPS:
            s = _ZERO
            t = wp.clamp(f / e, _ZERO, _ONE)
        else:
            s = wp.clamp((b_val * f - c * e) / denom, _ZERO, _ONE)
            t = (b_val * s + f) / e
            if t < _ZERO:
                t = _ZERO
                s = wp.clamp((_ZERO - c) / a, _ZERO, _ONE)
            elif t > _ONE:
                t = _ONE
                s = wp.clamp((b_val - c) / a, _ZERO, _ONE)
    ca = a0 + s * (a1 - a0)
    cb = b0 + t * (b1 - b0)
    diff = ca - cb
    return wp.dot(diff, diff)


# ── EE Energy Kernel ──

@wp.kernel
def eval_ee_friction_energy_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    ee_candidates: wp.array(dtype=vec2i),
    ee_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    rest_positions: wp.array(dtype=vec3d),
    energy: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if ee_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]
    a0i = ea[0]; a1i = ea[1]
    b0i = eb[0]; b1i = eb[1]
    d_hat = (d_hats[a0i] + d_hats[b0i]) * _HALF

    prev_a0 = prev_positions[a0i]; prev_a1 = prev_positions[a1i]
    prev_b0 = prev_positions[b0i]; prev_b1 = prev_positions[b1i]

    # EE mollifier: skip friction for near-parallel edges (libuipc: need_mollify)
    if _ee_need_mollify(rest_positions[a0i], rest_positions[a1i],
                        rest_positions[b0i], rest_positions[b1i],
                        prev_a0, prev_a1, prev_b0, prev_b1):
        energy[cid] = _ZERO
        return

    prev_D = _ee_dist_sq_clamped(prev_a0, prev_a1, prev_b0, prev_b1)
    xi = thicknesses[a0i] + thicknesses[b0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        energy[cid] = _ZERO
        return

    _n = n_contact_elements
    mu = (contact_table_mu[contact_element_ids[a0i] * _n + contact_element_ids[b0i]]
        + contact_table_mu[contact_element_ids[a0i] * _n + contact_element_ids[b1i]]
        + contact_table_mu[contact_element_ids[a1i] * _n + contact_element_ids[b0i]]
        + contact_table_mu[contact_element_ids[a1i] * _n + contact_element_ids[b1i]]) / wp.float64(4.0)

    basis = _ee_tangent_basis(prev_a0, prev_a1, prev_b0, prev_b1)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    gamma = _ee_closest_point_unclamped(prev_a0, prev_a1, prev_b0, prev_b1)

    a0 = positions[a0i]; a1 = positions[a1i]
    b0 = positions[b0i]; b1 = positions[b1i]

    da0 = a0 - prev_a0; da1 = a1 - prev_a1
    db0 = b0 - prev_b0; db1 = b1 - prev_b1
    rel_dx = _ee_rel_dx(da0, da1, db0, db1, gamma)
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    energy[cid] = _friction_energy_2d(mu, fn, eps_vh, tan_u)


# ── EE Gradient Kernel ──

@wp.kernel
def eval_ee_friction_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    ee_candidates: wp.array(dtype=vec2i),
    ee_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    rest_positions: wp.array(dtype=vec3d),
    gradient: wp.array(dtype=vec3d),
):
    cid = wp.tid()
    if ee_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]
    a0i = ea[0]; a1i = ea[1]
    b0i = eb[0]; b1i = eb[1]
    d_hat = (d_hats[a0i] + d_hats[b0i]) * _HALF

    prev_a0 = prev_positions[a0i]; prev_a1 = prev_positions[a1i]
    prev_b0 = prev_positions[b0i]; prev_b1 = prev_positions[b1i]

    # EE mollifier: skip friction for near-parallel edges
    if _ee_need_mollify(rest_positions[a0i], rest_positions[a1i],
                        rest_positions[b0i], rest_positions[b1i],
                        prev_a0, prev_a1, prev_b0, prev_b1):
        return

    prev_D = _ee_dist_sq_clamped(prev_a0, prev_a1, prev_b0, prev_b1)
    xi = thicknesses[a0i] + thicknesses[b0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        return

    _n = n_contact_elements
    mu = (contact_table_mu[contact_element_ids[a0i] * _n + contact_element_ids[b0i]]
        + contact_table_mu[contact_element_ids[a0i] * _n + contact_element_ids[b1i]]
        + contact_table_mu[contact_element_ids[a1i] * _n + contact_element_ids[b0i]]
        + contact_table_mu[contact_element_ids[a1i] * _n + contact_element_ids[b1i]]) / wp.float64(4.0)

    basis = _ee_tangent_basis(prev_a0, prev_a1, prev_b0, prev_b1)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    gamma = _ee_closest_point_unclamped(prev_a0, prev_a1, prev_b0, prev_b1)

    a0 = positions[a0i]; a1 = positions[a1i]
    b0 = positions[b0i]; b1 = positions[b1i]

    da0 = a0 - prev_a0; da1 = a1 - prev_a1
    db0 = b0 - prev_b0; db1 = b1 - prev_b1
    rel_dx = _ee_rel_dx(da0, da1, db0, db1, gamma)
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    G2 = _friction_gradient_2d(mu, fn, eps_vh, tan_u)
    G3 = G2[0] * e1 + G2[1] * e2

    # EE Jacobian coefficients: [1-gamma0, gamma0, gamma1-1, -gamma1]
    c0 = _ONE - gamma[0]
    c1 = gamma[0]
    c2 = gamma[1] - _ONE
    c3 = _ZERO - gamma[1]

    wp.atomic_add(gradient, a0i, c0 * G3)
    wp.atomic_add(gradient, a1i, c1 * G3)
    wp.atomic_add(gradient, b0i, c2 * G3)
    wp.atomic_add(gradient, b1i, c3 * G3)


# ── EE Hessian-vector product kernel ──

@wp.kernel
def ee_friction_hessian_matvec_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    ee_candidates: wp.array(dtype=vec2i),
    ee_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    rest_positions: wp.array(dtype=vec3d),
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    cid = wp.tid()
    if ee_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]
    a0i = ea[0]; a1i = ea[1]
    b0i = eb[0]; b1i = eb[1]
    d_hat = (d_hats[a0i] + d_hats[b0i]) * _HALF

    prev_a0 = prev_positions[a0i]; prev_a1 = prev_positions[a1i]
    prev_b0 = prev_positions[b0i]; prev_b1 = prev_positions[b1i]

    # EE mollifier: skip friction for near-parallel edges
    if _ee_need_mollify(rest_positions[a0i], rest_positions[a1i],
                        rest_positions[b0i], rest_positions[b1i],
                        prev_a0, prev_a1, prev_b0, prev_b1):
        return

    prev_D = _ee_dist_sq_clamped(prev_a0, prev_a1, prev_b0, prev_b1)
    xi = thicknesses[a0i] + thicknesses[b0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        return

    _n = n_contact_elements
    mu = (contact_table_mu[contact_element_ids[a0i] * _n + contact_element_ids[b0i]]
        + contact_table_mu[contact_element_ids[a0i] * _n + contact_element_ids[b1i]]
        + contact_table_mu[contact_element_ids[a1i] * _n + contact_element_ids[b0i]]
        + contact_table_mu[contact_element_ids[a1i] * _n + contact_element_ids[b1i]]) / wp.float64(4.0)

    basis = _ee_tangent_basis(prev_a0, prev_a1, prev_b0, prev_b1)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    gamma = _ee_closest_point_unclamped(prev_a0, prev_a1, prev_b0, prev_b1)

    a0 = positions[a0i]; a1 = positions[a1i]
    b0 = positions[b0i]; b1 = positions[b1i]

    da0 = a0 - prev_a0; da1 = a1 - prev_a1
    db0 = b0 - prev_b0; db1 = b1 - prev_b1
    rel_dx = _ee_rel_dx(da0, da1, db0, db1, gamma)
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    H2 = _friction_hessian_2d(mu, fn, eps_vh, tan_u)

    c0 = _ONE - gamma[0]
    c1 = gamma[0]
    c2 = gamma[1] - _ONE
    c3 = _ZERO - gamma[1]

    rel_v = c0 * p_vec[a0i] + c1 * p_vec[a1i] + c2 * p_vec[b0i] + c3 * p_vec[b1i]
    Jv = vec2d(wp.dot(e1, rel_v), wp.dot(e2, rel_v))

    H2Jv = vec2d(
        H2[0, 0] * Jv[0] + H2[0, 1] * Jv[1],
        H2[1, 0] * Jv[0] + H2[1, 1] * Jv[1],
    )

    G3 = H2Jv[0] * e1 + H2Jv[1] * e2

    wp.atomic_add(Ap_vec, a0i, c0 * G3)
    wp.atomic_add(Ap_vec, a1i, c1 * G3)
    wp.atomic_add(Ap_vec, b0i, c2 * G3)
    wp.atomic_add(Ap_vec, b1i, c3 * G3)


# ── EE Diagonal preconditioner kernel ──

@wp.kernel
def ee_friction_diagonal_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    ee_candidates: wp.array(dtype=vec2i),
    ee_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    rest_positions: wp.array(dtype=vec3d),
    diag_scalar: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if ee_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]
    eb = surf_edges[pair[1]]
    a0i = ea[0]; a1i = ea[1]
    b0i = eb[0]; b1i = eb[1]
    d_hat = (d_hats[a0i] + d_hats[b0i]) * _HALF

    prev_a0 = prev_positions[a0i]; prev_a1 = prev_positions[a1i]
    prev_b0 = prev_positions[b0i]; prev_b1 = prev_positions[b1i]

    # EE mollifier: skip friction for near-parallel edges
    if _ee_need_mollify(rest_positions[a0i], rest_positions[a1i],
                        rest_positions[b0i], rest_positions[b1i],
                        prev_a0, prev_a1, prev_b0, prev_b1):
        return

    prev_D = _ee_dist_sq_clamped(prev_a0, prev_a1, prev_b0, prev_b1)
    xi = thicknesses[a0i] + thicknesses[b0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        return

    _n = n_contact_elements
    mu = (contact_table_mu[contact_element_ids[a0i] * _n + contact_element_ids[b0i]]
        + contact_table_mu[contact_element_ids[a0i] * _n + contact_element_ids[b1i]]
        + contact_table_mu[contact_element_ids[a1i] * _n + contact_element_ids[b0i]]
        + contact_table_mu[contact_element_ids[a1i] * _n + contact_element_ids[b1i]]) / wp.float64(4.0)

    basis = _ee_tangent_basis(prev_a0, prev_a1, prev_b0, prev_b1)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    gamma = _ee_closest_point_unclamped(prev_a0, prev_a1, prev_b0, prev_b1)

    a0 = positions[a0i]; a1 = positions[a1i]
    b0 = positions[b0i]; b1 = positions[b1i]

    da0 = a0 - prev_a0; da1 = a1 - prev_a1
    db0 = b0 - prev_b0; db1 = b1 - prev_b1
    rel_dx = _ee_rel_dx(da0, da1, db0, db1, gamma)
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    H2 = _friction_hessian_2d(mu, fn, eps_vh, tan_u)

    H3_00 = H2[0, 0] * e1[0] * e1[0] + H2[0, 1] * e1[0] * e2[0] + H2[1, 0] * e2[0] * e1[0] + H2[1, 1] * e2[0] * e2[0]
    H3_11 = H2[0, 0] * e1[1] * e1[1] + H2[0, 1] * e1[1] * e2[1] + H2[1, 0] * e2[1] * e1[1] + H2[1, 1] * e2[1] * e2[1]
    H3_22 = H2[0, 0] * e1[2] * e1[2] + H2[0, 1] * e1[2] * e2[2] + H2[1, 0] * e2[2] * e1[2] + H2[1, 1] * e2[2] * e2[2]

    max_diag = H3_00
    if H3_11 > max_diag:
        max_diag = H3_11
    if H3_22 > max_diag:
        max_diag = H3_22

    c0 = _ONE - gamma[0]
    c1 = gamma[0]
    c2 = gamma[1] - _ONE
    c3 = _ZERO - gamma[1]

    wp.atomic_add(diag_scalar, a0i, c0 * c0 * max_diag)
    wp.atomic_add(diag_scalar, a1i, c1 * c1 * max_diag)
    wp.atomic_add(diag_scalar, b0i, c2 * c2 * max_diag)
    wp.atomic_add(diag_scalar, b1i, c3 * c3 * max_diag)


# =====================================================================
# PE (Point-Edge) friction
# =====================================================================

@wp.func
def _pe_tangent_basis(P: vec3d, E0: vec3d, E1: vec3d) -> mat33d:
    """PE tangent basis: e1=normalize(E1-E0), e2=normalize(cross(E1-E0, P-E0))."""
    v12 = E1 - E0
    v12_len = wp.sqrt(wp.dot(v12, v12) + _EPS)
    e1 = v12 / v12_len

    e2_raw = wp.cross(v12, P - E0)
    e2_len = wp.sqrt(wp.dot(e2_raw, e2_raw) + _EPS)
    e2 = e2_raw / e2_len

    return mat33d(
        e1[0], e2[0], _ZERO,
        e1[1], e2[1], _ZERO,
        e1[2], e2[2], _ZERO,
    )


@wp.func
def _pe_closest_point_unclamped(P: vec3d, E0: vec3d, E1: vec3d) -> wp.float64:
    """Unclamped eta = (P-E0).(E1-E0) / |E1-E0|^2."""
    e12 = E1 - E0
    esq = wp.dot(e12, e12)
    if esq < _EPS:
        return _ZERO
    return wp.dot(P - E0, e12) / esq


@wp.func
def _pe_rel_dx(dP: vec3d, dE0: vec3d, dE1: vec3d, eta: wp.float64) -> vec3d:
    """rel_dx = dP - (dE0 + eta*(dE1-dE0))."""
    return dP - (dE0 + eta * (dE1 - dE0))


@wp.func
def _pe_dist_sq_clamped(p: vec3d, e0: vec3d, e1: vec3d) -> wp.float64:
    """Clamped PE distance squared."""
    edge = e1 - e0
    edge_len_sq = wp.dot(edge, edge)
    t = _ZERO
    if edge_len_sq >= _EPS:
        t = wp.clamp(wp.dot(p - e0, edge) / edge_len_sq, _ZERO, _ONE)
    closest = e0 + t * (e1 - e0)
    d = p - closest
    return wp.dot(d, d)


# ── PE Energy Kernel ──

@wp.kernel
def eval_pe_friction_energy_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    pe_candidates: wp.array(dtype=vec2i),
    pe_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    energy: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if pe_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pe_candidates[cid]
    vi = pair[0]
    edge = surf_edges[pair[1]]
    e0i = edge[0]; e1i = edge[1]
    d_hat = (d_hats[vi] + d_hats[e0i]) * _HALF

    prev_P = prev_positions[vi]
    prev_E0 = prev_positions[e0i]
    prev_E1 = prev_positions[e1i]

    prev_D = _pe_dist_sq_clamped(prev_P, prev_E0, prev_E1)
    xi = thicknesses[vi] + thicknesses[e0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        energy[cid] = _ZERO
        return

    _ci = contact_element_ids[vi]
    _n = n_contact_elements
    mu = (contact_table_mu[_ci * _n + contact_element_ids[e0i]]
        + contact_table_mu[_ci * _n + contact_element_ids[e1i]]) / wp.float64(2.0)

    basis = _pe_tangent_basis(prev_P, prev_E0, prev_E1)
    e1_v = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2_v = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    eta = _pe_closest_point_unclamped(prev_P, prev_E0, prev_E1)

    P = positions[vi]
    E0 = positions[e0i]
    E1 = positions[e1i]

    dP = P - prev_P
    dE0 = E0 - prev_E0
    dE1 = E1 - prev_E1
    rel_dx = _pe_rel_dx(dP, dE0, dE1, eta)
    tan_u = vec2d(wp.dot(e1_v, rel_dx), wp.dot(e2_v, rel_dx))

    energy[cid] = _friction_energy_2d(mu, fn, eps_vh, tan_u)


# ── PE Gradient Kernel ──

@wp.kernel
def eval_pe_friction_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    pe_candidates: wp.array(dtype=vec2i),
    pe_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    gradient: wp.array(dtype=vec3d),
):
    cid = wp.tid()
    if pe_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pe_candidates[cid]
    vi = pair[0]
    edge = surf_edges[pair[1]]
    e0i = edge[0]; e1i = edge[1]
    d_hat = (d_hats[vi] + d_hats[e0i]) * _HALF

    prev_P = prev_positions[vi]
    prev_E0 = prev_positions[e0i]
    prev_E1 = prev_positions[e1i]

    prev_D = _pe_dist_sq_clamped(prev_P, prev_E0, prev_E1)
    xi = thicknesses[vi] + thicknesses[e0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        return

    _ci = contact_element_ids[vi]
    _n = n_contact_elements
    mu = (contact_table_mu[_ci * _n + contact_element_ids[e0i]]
        + contact_table_mu[_ci * _n + contact_element_ids[e1i]]) / wp.float64(2.0)

    basis = _pe_tangent_basis(prev_P, prev_E0, prev_E1)
    e1_v = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2_v = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    eta = _pe_closest_point_unclamped(prev_P, prev_E0, prev_E1)

    P = positions[vi]
    E0 = positions[e0i]
    E1 = positions[e1i]

    dP = P - prev_P
    dE0 = E0 - prev_E0
    dE1 = E1 - prev_E1
    rel_dx = _pe_rel_dx(dP, dE0, dE1, eta)
    tan_u = vec2d(wp.dot(e1_v, rel_dx), wp.dot(e2_v, rel_dx))

    G2 = _friction_gradient_2d(mu, fn, eps_vh, tan_u)
    G3 = G2[0] * e1_v + G2[1] * e2_v

    # PE Jacobian coefficients: [1, eta-1, -eta]
    c0 = _ONE
    c1 = eta - _ONE
    c2 = _ZERO - eta

    wp.atomic_add(gradient, vi,  c0 * G3)
    wp.atomic_add(gradient, e0i, c1 * G3)
    wp.atomic_add(gradient, e1i, c2 * G3)


# ── PE Hessian-vector product kernel ──

@wp.kernel
def pe_friction_hessian_matvec_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    pe_candidates: wp.array(dtype=vec2i),
    pe_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    cid = wp.tid()
    if pe_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pe_candidates[cid]
    vi = pair[0]
    edge = surf_edges[pair[1]]
    e0i = edge[0]; e1i = edge[1]
    d_hat = (d_hats[vi] + d_hats[e0i]) * _HALF

    prev_P = prev_positions[vi]
    prev_E0 = prev_positions[e0i]
    prev_E1 = prev_positions[e1i]

    prev_D = _pe_dist_sq_clamped(prev_P, prev_E0, prev_E1)
    xi = thicknesses[vi] + thicknesses[e0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        return

    _ci = contact_element_ids[vi]
    _n = n_contact_elements
    mu = (contact_table_mu[_ci * _n + contact_element_ids[e0i]]
        + contact_table_mu[_ci * _n + contact_element_ids[e1i]]) / wp.float64(2.0)

    basis = _pe_tangent_basis(prev_P, prev_E0, prev_E1)
    e1_v = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2_v = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    eta = _pe_closest_point_unclamped(prev_P, prev_E0, prev_E1)

    P = positions[vi]
    E0 = positions[e0i]
    E1 = positions[e1i]

    dP = P - prev_P
    dE0 = E0 - prev_E0
    dE1 = E1 - prev_E1
    rel_dx = _pe_rel_dx(dP, dE0, dE1, eta)
    tan_u = vec2d(wp.dot(e1_v, rel_dx), wp.dot(e2_v, rel_dx))

    H2 = _friction_hessian_2d(mu, fn, eps_vh, tan_u)

    c0 = _ONE
    c1 = eta - _ONE
    c2 = _ZERO - eta

    rel_v = c0 * p_vec[vi] + c1 * p_vec[e0i] + c2 * p_vec[e1i]
    Jv = vec2d(wp.dot(e1_v, rel_v), wp.dot(e2_v, rel_v))

    H2Jv = vec2d(
        H2[0, 0] * Jv[0] + H2[0, 1] * Jv[1],
        H2[1, 0] * Jv[0] + H2[1, 1] * Jv[1],
    )

    G3 = H2Jv[0] * e1_v + H2Jv[1] * e2_v

    wp.atomic_add(Ap_vec, vi,  c0 * G3)
    wp.atomic_add(Ap_vec, e0i, c1 * G3)
    wp.atomic_add(Ap_vec, e1i, c2 * G3)


# ── PE Diagonal preconditioner kernel ──

@wp.kernel
def pe_friction_diagonal_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    pe_candidates: wp.array(dtype=vec2i),
    pe_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    diag_scalar: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if pe_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pe_candidates[cid]
    vi = pair[0]
    edge = surf_edges[pair[1]]
    e0i = edge[0]; e1i = edge[1]
    d_hat = (d_hats[vi] + d_hats[e0i]) * _HALF

    prev_P = prev_positions[vi]
    prev_E0 = prev_positions[e0i]
    prev_E1 = prev_positions[e1i]

    prev_D = _pe_dist_sq_clamped(prev_P, prev_E0, prev_E1)
    xi = thicknesses[vi] + thicknesses[e0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        return

    _ci = contact_element_ids[vi]
    _n = n_contact_elements
    mu = (contact_table_mu[_ci * _n + contact_element_ids[e0i]]
        + contact_table_mu[_ci * _n + contact_element_ids[e1i]]) / wp.float64(2.0)

    basis = _pe_tangent_basis(prev_P, prev_E0, prev_E1)
    e1_v = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2_v = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    eta = _pe_closest_point_unclamped(prev_P, prev_E0, prev_E1)

    P = positions[vi]
    E0 = positions[e0i]
    E1 = positions[e1i]

    dP = P - prev_P
    dE0 = E0 - prev_E0
    dE1 = E1 - prev_E1
    rel_dx = _pe_rel_dx(dP, dE0, dE1, eta)
    tan_u = vec2d(wp.dot(e1_v, rel_dx), wp.dot(e2_v, rel_dx))

    H2 = _friction_hessian_2d(mu, fn, eps_vh, tan_u)

    H3_00 = H2[0, 0] * e1_v[0] * e1_v[0] + H2[0, 1] * e1_v[0] * e2_v[0] + H2[1, 0] * e2_v[0] * e1_v[0] + H2[1, 1] * e2_v[0] * e2_v[0]
    H3_11 = H2[0, 0] * e1_v[1] * e1_v[1] + H2[0, 1] * e1_v[1] * e2_v[1] + H2[1, 0] * e2_v[1] * e1_v[1] + H2[1, 1] * e2_v[1] * e2_v[1]
    H3_22 = H2[0, 0] * e1_v[2] * e1_v[2] + H2[0, 1] * e1_v[2] * e2_v[2] + H2[1, 0] * e2_v[2] * e1_v[2] + H2[1, 1] * e2_v[2] * e2_v[2]

    max_diag = H3_00
    if H3_11 > max_diag:
        max_diag = H3_11
    if H3_22 > max_diag:
        max_diag = H3_22

    c0 = _ONE
    c1 = eta - _ONE
    c2 = _ZERO - eta

    wp.atomic_add(diag_scalar, vi,  c0 * c0 * max_diag)
    wp.atomic_add(diag_scalar, e0i, c1 * c1 * max_diag)
    wp.atomic_add(diag_scalar, e1i, c2 * c2 * max_diag)


# =====================================================================
# PP (Point-Point) friction
# =====================================================================

@wp.func
def _pp_tangent_basis(P0: vec3d, P1: vec3d) -> mat33d:
    """PP tangent basis: perpendicular to P1-P0.

    Uses cross with UnitX or UnitY depending on which gives larger cross product.
    """
    v01 = P1 - P0
    # UnitX cross v01
    xc = vec3d(_ZERO * v01[2] - _ZERO * v01[1],
               _ZERO * v01[0] - _ONE * v01[2],
               _ONE * v01[1] - _ZERO * v01[0])
    # UnitY cross v01
    yc = vec3d(_ONE * v01[2] - _ZERO * v01[1],
               _ZERO * v01[0] - _ZERO * v01[2],
               _ZERO * v01[1] - _ONE * v01[0])

    xc_sq = wp.dot(xc, xc)
    yc_sq = wp.dot(yc, yc)

    e1 = vec3d()
    e2 = vec3d()
    if xc_sq > yc_sq:
        e1_len = wp.sqrt(xc_sq + _EPS)
        e1 = xc / e1_len
        e2_raw = wp.cross(v01, xc)
        e2_len = wp.sqrt(wp.dot(e2_raw, e2_raw) + _EPS)
        e2 = e2_raw / e2_len
    else:
        e1_len = wp.sqrt(yc_sq + _EPS)
        e1 = yc / e1_len
        e2_raw = wp.cross(v01, yc)
        e2_len = wp.sqrt(wp.dot(e2_raw, e2_raw) + _EPS)
        e2 = e2_raw / e2_len

    return mat33d(
        e1[0], e2[0], _ZERO,
        e1[1], e2[1], _ZERO,
        e1[2], e2[2], _ZERO,
    )


@wp.func
def _pp_dist_sq(p0: vec3d, p1: vec3d) -> wp.float64:
    d = p0 - p1
    return wp.dot(d, d)


# ── PP Energy Kernel ──

@wp.kernel
def eval_pp_friction_energy_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    pp_candidates: wp.array(dtype=vec2i),
    pp_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    energy: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if pp_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pp_candidates[cid]
    v0i = pair[0]; v1i = pair[1]
    d_hat = (d_hats[v0i] + d_hats[v1i]) * _HALF

    prev_P0 = prev_positions[v0i]
    prev_P1 = prev_positions[v1i]

    prev_D = _pp_dist_sq(prev_P0, prev_P1)
    xi = thicknesses[v0i] + thicknesses[v1i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        energy[cid] = _ZERO
        return

    mu = contact_table_mu[contact_element_ids[v0i] * n_contact_elements + contact_element_ids[v1i]]

    basis = _pp_tangent_basis(prev_P0, prev_P1)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    P0 = positions[v0i]; P1 = positions[v1i]
    dP0 = P0 - prev_P0; dP1 = P1 - prev_P1
    rel_dx = dP0 - dP1
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    energy[cid] = _friction_energy_2d(mu, fn, eps_vh, tan_u)


# ── PP Gradient Kernel ──

@wp.kernel
def eval_pp_friction_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    pp_candidates: wp.array(dtype=vec2i),
    pp_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    gradient: wp.array(dtype=vec3d),
):
    cid = wp.tid()
    if pp_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pp_candidates[cid]
    v0i = pair[0]; v1i = pair[1]
    d_hat = (d_hats[v0i] + d_hats[v1i]) * _HALF

    prev_P0 = prev_positions[v0i]
    prev_P1 = prev_positions[v1i]

    prev_D = _pp_dist_sq(prev_P0, prev_P1)
    xi = thicknesses[v0i] + thicknesses[v1i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        return

    mu = contact_table_mu[contact_element_ids[v0i] * n_contact_elements + contact_element_ids[v1i]]

    basis = _pp_tangent_basis(prev_P0, prev_P1)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    P0 = positions[v0i]; P1 = positions[v1i]
    dP0 = P0 - prev_P0; dP1 = P1 - prev_P1
    rel_dx = dP0 - dP1
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    G2 = _friction_gradient_2d(mu, fn, eps_vh, tan_u)
    G3 = G2[0] * e1 + G2[1] * e2

    # PP Jacobian coefficients: [1, -1]
    wp.atomic_add(gradient, v0i, G3)
    wp.atomic_add(gradient, v1i, (_ZERO - _ONE) * G3)


# ── PP Hessian-vector product kernel ──

@wp.kernel
def pp_friction_hessian_matvec_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    pp_candidates: wp.array(dtype=vec2i),
    pp_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    p_vec: wp.array(dtype=vec3d),
    Ap_vec: wp.array(dtype=vec3d),
):
    cid = wp.tid()
    if pp_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pp_candidates[cid]
    v0i = pair[0]; v1i = pair[1]
    d_hat = (d_hats[v0i] + d_hats[v1i]) * _HALF

    prev_P0 = prev_positions[v0i]
    prev_P1 = prev_positions[v1i]

    prev_D = _pp_dist_sq(prev_P0, prev_P1)
    xi = thicknesses[v0i] + thicknesses[v1i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        return

    mu = contact_table_mu[contact_element_ids[v0i] * n_contact_elements + contact_element_ids[v1i]]

    basis = _pp_tangent_basis(prev_P0, prev_P1)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    P0 = positions[v0i]; P1 = positions[v1i]
    dP0 = P0 - prev_P0; dP1 = P1 - prev_P1
    rel_dx = dP0 - dP1
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    H2 = _friction_hessian_2d(mu, fn, eps_vh, tan_u)

    # J*v: c0=1, c1=-1
    rel_v = p_vec[v0i] - p_vec[v1i]
    Jv = vec2d(wp.dot(e1, rel_v), wp.dot(e2, rel_v))

    H2Jv = vec2d(
        H2[0, 0] * Jv[0] + H2[0, 1] * Jv[1],
        H2[1, 0] * Jv[0] + H2[1, 1] * Jv[1],
    )

    G3 = H2Jv[0] * e1 + H2Jv[1] * e2

    wp.atomic_add(Ap_vec, v0i, G3)
    wp.atomic_add(Ap_vec, v1i, (_ZERO - _ONE) * G3)


# ── PP Diagonal preconditioner kernel ──

@wp.kernel
def pp_friction_diagonal_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    pp_candidates: wp.array(dtype=vec2i),
    pp_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    diag_scalar: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if pp_friction_active[cid] == 0:
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pp_candidates[cid]
    v0i = pair[0]; v1i = pair[1]
    d_hat = (d_hats[v0i] + d_hats[v1i]) * _HALF

    prev_P0 = prev_positions[v0i]
    prev_P1 = prev_positions[v1i]

    prev_D = _pp_dist_sq(prev_P0, prev_P1)
    xi = thicknesses[v0i] + thicknesses[v1i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        return

    mu = contact_table_mu[contact_element_ids[v0i] * n_contact_elements + contact_element_ids[v1i]]

    basis = _pp_tangent_basis(prev_P0, prev_P1)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    P0 = positions[v0i]; P1 = positions[v1i]
    dP0 = P0 - prev_P0; dP1 = P1 - prev_P1
    rel_dx = dP0 - dP1
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    H2 = _friction_hessian_2d(mu, fn, eps_vh, tan_u)

    H3_00 = H2[0, 0] * e1[0] * e1[0] + H2[0, 1] * e1[0] * e2[0] + H2[1, 0] * e2[0] * e1[0] + H2[1, 1] * e2[0] * e2[0]
    H3_11 = H2[0, 0] * e1[1] * e1[1] + H2[0, 1] * e1[1] * e2[1] + H2[1, 0] * e2[1] * e1[1] + H2[1, 1] * e2[1] * e2[1]
    H3_22 = H2[0, 0] * e1[2] * e1[2] + H2[0, 1] * e1[2] * e2[2] + H2[1, 0] * e2[2] * e1[2] + H2[1, 1] * e2[2] * e2[2]

    max_diag = H3_00
    if H3_11 > max_diag:
        max_diag = H3_11
    if H3_22 > max_diag:
        max_diag = H3_22

    # c0=1, c1=-1 => c^2 = 1 for both
    wp.atomic_add(diag_scalar, v0i, max_diag)
    wp.atomic_add(diag_scalar, v1i, max_diag)


# =====================================================================
# Friction Hessian precompute kernels (for CPU-side ABD redirect)
# =====================================================================
# These precompute the full friction Hessian per contact into a matrix,
# enabling J^T*H*J redirect to ABD proxy DOFs on CPU without GPU probing.
# The friction Hessian has a structured form:
#   H[3i:3i+3, 3j:3j+3] = c_i * c_j * K3
# where K3 = T @ H2 @ T^T (3x3), T = [e1, e2], H2 is the 2x2 friction hessian.

@wp.func
def _build_friction_12x12(K3: mat33d, c0: wp.float64, c1: wp.float64,
                          c2: wp.float64, c3: wp.float64) -> mat1212d:
    """Build 12x12 friction Hessian from 3x3 kernel and 4 coefficients."""
    H = mat1212d()
    cs = vec12d(c0, c0, c0, c1, c1, c1, c2, c2, c2, c3, c3, c3)
    for i in range(4):
        for j in range(4):
            for a in range(3):
                for b in range(3):
                    H[i*3+a, j*3+b] = cs[i*3] * cs[j*3] * K3[a, b]
    return H


@wp.func
def _build_friction_9x9(K3: mat33d, c0: wp.float64, c1: wp.float64,
                         c2: wp.float64) -> mat99d:
    """Build 9x9 friction Hessian from 3x3 kernel and 3 coefficients."""
    H = mat99d()
    cs = vec9d(c0, c0, c0, c1, c1, c1, c2, c2, c2)
    for i in range(3):
        for j in range(3):
            for a in range(3):
                for b in range(3):
                    H[i*3+a, j*3+b] = cs[i*3] * cs[j*3] * K3[a, b]
    return H


@wp.func
def _build_friction_6x6(K3: mat33d, c0: wp.float64, c1: wp.float64) -> mat66d:
    """Build 6x6 friction Hessian from 3x3 kernel and 2 coefficients."""
    H = mat66d()
    cs = vec6d(c0, c0, c0, c1, c1, c1)
    for i in range(2):
        for j in range(2):
            for a in range(3):
                for b in range(3):
                    H[i*3+a, j*3+b] = cs[i*3] * cs[j*3] * K3[a, b]
    return H


@wp.func
def _tangent_kernel_3x3(e1: vec3d, e2: vec3d, H2: mat22d) -> mat33d:
    """Compute K3 = T @ H2 @ T^T where T = [e1, e2] (3x2)."""
    K = mat33d()
    for a in range(3):
        for b in range(3):
            K[a, b] = (H2[0, 0] * e1[a] * e1[b] + H2[0, 1] * e1[a] * e2[b]
                      + H2[1, 0] * e2[a] * e1[b] + H2[1, 1] * e2[a] * e2[b])
    return K


@wp.kernel
def pt_friction_precompute_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_tris: wp.array(dtype=vec3i),
    pt_candidates: wp.array(dtype=vec2i),
    pt_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    cached_H: wp.array(dtype=mat1212d),
):
    """Precompute full 12x12 PT friction Hessian."""
    cid = wp.tid()
    if pt_friction_active[cid] == 0:
        cached_H[cid] = mat1212d()
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pt_candidates[cid]
    vi = pair[0]
    tri = surf_tris[pair[1]]
    t0i = tri[0]; t1i = tri[1]; t2i = tri[2]
    d_hat = (d_hats[vi] + d_hats[t0i]) * _HALF

    prev_P = prev_positions[vi]
    prev_T0 = prev_positions[t0i]
    prev_T1 = prev_positions[t1i]
    prev_T2 = prev_positions[t2i]

    prev_D = _pt_dist_sq_clamped(prev_P, prev_T0, prev_T1, prev_T2)
    xi = thicknesses[vi] + thicknesses[t0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        cached_H[cid] = mat1212d()
        return

    _ci = contact_element_ids[vi]
    _n = n_contact_elements
    mu = (contact_table_mu[_ci * _n + contact_element_ids[t0i]]
        + contact_table_mu[_ci * _n + contact_element_ids[t1i]]
        + contact_table_mu[_ci * _n + contact_element_ids[t2i]]) / wp.float64(3.0)

    basis = _pt_tangent_basis(prev_T0, prev_T1, prev_T2)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])
    beta = _pt_closest_point_unclamped(prev_P, prev_T0, prev_T1, prev_T2)

    P = positions[vi]; T0 = positions[t0i]; T1 = positions[t1i]; T2 = positions[t2i]
    dP = P - prev_P; dT0 = T0 - prev_T0; dT1 = T1 - prev_T1; dT2 = T2 - prev_T2
    rel_dx = _pt_rel_dx(dP, dT0, dT1, dT2, beta)
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    H2 = _friction_hessian_2d(mu, fn, eps_vh, tan_u)
    K3 = _tangent_kernel_3x3(e1, e2, H2)

    c0 = _ONE
    c1 = beta[0] + beta[1] - _ONE
    c2 = _ZERO - beta[0]
    c3 = _ZERO - beta[1]
    cached_H[cid] = _build_friction_12x12(K3, c0, c1, c2, c3)


@wp.kernel
def ee_friction_precompute_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    ee_candidates: wp.array(dtype=vec2i),
    ee_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    rest_positions: wp.array(dtype=vec3d),
    cached_H: wp.array(dtype=mat1212d),
):
    """Precompute full 12x12 EE friction Hessian."""
    cid = wp.tid()
    if ee_friction_active[cid] == 0:
        cached_H[cid] = mat1212d()
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]; eb = surf_edges[pair[1]]
    a0i = ea[0]; a1i = ea[1]; b0i = eb[0]; b1i = eb[1]
    d_hat = (d_hats[a0i] + d_hats[b0i]) * _HALF

    prev_a0 = prev_positions[a0i]; prev_a1 = prev_positions[a1i]
    prev_b0 = prev_positions[b0i]; prev_b1 = prev_positions[b1i]

    # EE mollifier: skip friction for near-parallel edges
    if _ee_need_mollify(rest_positions[a0i], rest_positions[a1i],
                        rest_positions[b0i], rest_positions[b1i],
                        prev_a0, prev_a1, prev_b0, prev_b1):
        cached_H[cid] = mat1212d()
        return

    prev_D = _ee_dist_sq_clamped(prev_a0, prev_a1, prev_b0, prev_b1)
    xi = thicknesses[a0i] + thicknesses[b0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        cached_H[cid] = mat1212d()
        return

    _n = n_contact_elements
    mu = (contact_table_mu[contact_element_ids[a0i] * _n + contact_element_ids[b0i]]
        + contact_table_mu[contact_element_ids[a0i] * _n + contact_element_ids[b1i]]
        + contact_table_mu[contact_element_ids[a1i] * _n + contact_element_ids[b0i]]
        + contact_table_mu[contact_element_ids[a1i] * _n + contact_element_ids[b1i]]) / wp.float64(4.0)

    basis = _ee_tangent_basis(prev_a0, prev_a1, prev_b0, prev_b1)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])
    gamma = _ee_closest_point_unclamped(prev_a0, prev_a1, prev_b0, prev_b1)

    a0 = positions[a0i]; a1 = positions[a1i]; b0 = positions[b0i]; b1 = positions[b1i]
    da0 = a0 - prev_a0; da1 = a1 - prev_a1; db0 = b0 - prev_b0; db1 = b1 - prev_b1
    rel_dx = _ee_rel_dx(da0, da1, db0, db1, gamma)
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    H2 = _friction_hessian_2d(mu, fn, eps_vh, tan_u)
    K3 = _tangent_kernel_3x3(e1, e2, H2)

    c0 = _ONE - gamma[0]
    c1 = gamma[0]
    c2 = gamma[1] - _ONE
    c3 = _ZERO - gamma[1]
    cached_H[cid] = _build_friction_12x12(K3, c0, c1, c2, c3)


@wp.kernel
def pe_friction_precompute_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    surf_edges: wp.array(dtype=vec2i),
    pe_candidates: wp.array(dtype=vec2i),
    pe_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    cached_H: wp.array(dtype=mat99d),
):
    """Precompute full 9x9 PE friction Hessian."""
    cid = wp.tid()
    if pe_friction_active[cid] == 0:
        cached_H[cid] = mat99d()
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pe_candidates[cid]
    vi = pair[0]
    e = surf_edges[pair[1]]
    e0i = e[0]; e1i = e[1]
    d_hat = (d_hats[vi] + d_hats[e0i]) * _HALF

    prev_P = prev_positions[vi]
    prev_E0 = prev_positions[e0i]; prev_E1 = prev_positions[e1i]

    prev_D = _pe_dist_sq_clamped(prev_P, prev_E0, prev_E1)
    xi = thicknesses[vi] + thicknesses[e0i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        cached_H[cid] = mat99d()
        return

    _n = n_contact_elements
    mu = (contact_table_mu[contact_element_ids[vi] * _n + contact_element_ids[e0i]]
        + contact_table_mu[contact_element_ids[vi] * _n + contact_element_ids[e1i]]) / wp.float64(2.0)

    basis = _pe_tangent_basis(prev_P, prev_E0, prev_E1)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])
    alpha_pe = _pe_closest_point_unclamped(prev_P, prev_E0, prev_E1)

    P = positions[vi]; E0 = positions[e0i]; E1 = positions[e1i]
    dP = P - prev_P; dE0 = E0 - prev_E0; dE1 = E1 - prev_E1
    rel_dx = _pe_rel_dx(dP, dE0, dE1, alpha_pe)
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    H2 = _friction_hessian_2d(mu, fn, eps_vh, tan_u)
    K3 = _tangent_kernel_3x3(e1, e2, H2)

    c0 = _ONE
    c1 = alpha_pe - _ONE
    c2 = _ZERO - alpha_pe
    cached_H[cid] = _build_friction_9x9(K3, c0, c1, c2)


@wp.kernel
def pp_friction_precompute_kernel(
    positions: wp.array(dtype=vec3d),
    prev_positions: wp.array(dtype=vec3d),
    pp_candidates: wp.array(dtype=vec2i),
    pp_friction_active: wp.array(dtype=wp.int32),
    thicknesses: wp.array(dtype=wp.float64),
    d_hats: wp.array(dtype=wp.float64),
    kappas_dt2: wp.array(dtype=wp.float64),
    contact_element_ids: wp.array(dtype=wp.int32),
    contact_table_mu: wp.array(dtype=wp.float64),
    n_contact_elements: wp.int32,
    eps_vh: wp.float64,
    cached_H: wp.array(dtype=mat66d),
):
    """Precompute full 6x6 PP friction Hessian."""
    cid = wp.tid()
    if pp_friction_active[cid] == 0:
        cached_H[cid] = mat66d()
        return
    kappa_dt2 = kappas_dt2[cid]

    pair = pp_candidates[cid]
    v0i = pair[0]; v1i = pair[1]
    d_hat = (d_hats[v0i] + d_hats[v1i]) * _HALF

    prev_P0 = prev_positions[v0i]; prev_P1 = prev_positions[v1i]

    prev_D = _pp_dist_sq(prev_P0, prev_P1)
    xi = thicknesses[v0i] + thicknesses[v1i]
    fn = _compute_normal_force(prev_D, kappa_dt2, d_hat, xi)
    if fn <= _EPS:
        cached_H[cid] = mat66d()
        return

    mu = contact_table_mu[contact_element_ids[v0i] * n_contact_elements + contact_element_ids[v1i]]

    basis = _pp_tangent_basis(prev_P0, prev_P1)
    e1 = vec3d(basis[0, 0], basis[1, 0], basis[2, 0])
    e2 = vec3d(basis[0, 1], basis[1, 1], basis[2, 1])

    P0 = positions[v0i]; P1 = positions[v1i]
    dP0 = P0 - prev_P0; dP1 = P1 - prev_P1
    rel_dx = dP0 - dP1
    tan_u = vec2d(wp.dot(e1, rel_dx), wp.dot(e2, rel_dx))

    H2 = _friction_hessian_2d(mu, fn, eps_vh, tan_u)
    K3 = _tangent_kernel_3x3(e1, e2, H2)
    cached_H[cid] = _build_friction_6x6(K3, _ONE, _NEG_ONE)
