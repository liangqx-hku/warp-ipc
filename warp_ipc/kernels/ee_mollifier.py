"""
Edge-Edge mollifier for near-parallel edge pairs.

When two edges are nearly parallel, ||ea × eb||² → 0 and the EE distance
gradient/Hessian become singular. The mollifier ek(x) smoothly scales the
barrier to zero as x = ||ea × eb||² → 0, preventing singularity.

Reference: libuipc src/backends/cuda/utils/distance/edge_edge_mollifier.h
           and details/edge_edge_mollifier.inl

Mollifier:
    eps_x = coeff * ||ea_rest||² * ||eb_rest||²        (threshold from rest config)
    x     = ||ea × eb||²                                (cross product squared norm)
    ek    = (-x/eps_x + 2) * x/eps_x   if x < eps_x    (quadratic blend)
    ek    = 1.0                         otherwise        (no modification)

Gradient/Hessian use chain rule through the cross-norm-squared function,
whose derivatives are MATLAB Symbolic Math Toolbox codegen (matching libuipc).
"""

import warp as wp
from ..core.types import vec3d, vec12d, mat1212d

_ZERO = wp.constant(wp.float64(0.0))
_ONE = wp.constant(wp.float64(1.0))
_TWO = wp.constant(wp.float64(2.0))
_MOLLIFIER_COEFF = wp.constant(wp.float64(1e-3))


# =====================================================================
# Cross-norm-squared: x = ||ea × eb||²
# =====================================================================

@wp.func
def _ee_cross_norm2(ea0: vec3d, ea1: vec3d, eb0: vec3d, eb1: vec3d) -> wp.float64:
    """Compute ||ea × eb||² where ea = ea1 - ea0, eb = eb1 - eb0."""
    ea = ea1 - ea0
    eb = eb1 - eb0
    c = wp.cross(ea, eb)
    return wp.dot(c, c)


@wp.func
def _ee_cross_norm2_gradient(ea0: vec3d, ea1: vec3d, eb0: vec3d, eb1: vec3d) -> vec12d:
    """Gradient of ||ea × eb||² w.r.t. [ea0, ea1, eb0, eb1] (12-vector).

    MATLAB Symbolic Math Toolbox codegen (g_EECN2), matching libuipc.
    """
    v01 = ea0[0]; v02 = ea0[1]; v03 = ea0[2]
    v11 = ea1[0]; v12 = ea1[1]; v13 = ea1[2]
    v21 = eb0[0]; v22 = eb0[1]; v23 = eb0[2]
    v31 = eb1[0]; v32 = eb1[1]; v33 = eb1[2]

    t8  = -v11 + v01
    t9  = -v12 + v02
    t10 = -v13 + v03
    t11 = -v31 + v21
    t12 = -v32 + v22
    t13 = -v33 + v23

    t23 = t8 * t12 - t9 * t11
    t24 = t8 * t13 - t10 * t11
    t25 = t9 * t13 - t10 * t12

    t26 = t8  * t23 * _TWO
    t27 = t9  * t23 * _TWO
    t28 = t8  * t24 * _TWO
    t29 = t10 * t24 * _TWO
    t30 = t9  * t25 * _TWO
    t31 = t10 * t25 * _TWO
    t32 = t11 * t23 * _TWO
    t33 = t12 * t23 * _TWO

    t23_v = t11 * t24 * _TWO   # reuse name t23
    t10_v = t13 * t24 * _TWO   # reuse name t10
    t9_v  = t12 * t25 * _TWO   # reuse name t9
    t8_v  = t13 * t25 * _TWO   # reuse name t8

    g = vec12d()
    g[0]  =  t33 + t10_v
    g[1]  = -t32 + t8_v
    g[2]  = -t23_v - t9_v
    g[3]  = -t33 - t10_v
    g[4]  =  t32 - t8_v
    g[5]  =  t23_v + t9_v
    g[6]  = -t27 - t29
    g[7]  =  t26 - t31
    g[8]  =  t28 + t30
    g[9]  =  t27 + t29
    g[10] = -t26 + t31
    g[11] = -t28 - t30
    return g


@wp.func
def _ee_cross_norm2_hessian(ea0: vec3d, ea1: vec3d, eb0: vec3d, eb1: vec3d) -> mat1212d:
    """Hessian of ||ea × eb||² w.r.t. [ea0, ea1, eb0, eb1] (12×12 matrix).

    MATLAB Symbolic Math Toolbox codegen (H_EECN2), matching libuipc.
    Column-major H[144] mapped to row-major mat1212d.
    """
    v01 = ea0[0]; v02 = ea0[1]; v03 = ea0[2]
    v11 = ea1[0]; v12 = ea1[1]; v13 = ea1[2]
    v21 = eb0[0]; v22 = eb0[1]; v23 = eb0[2]
    v31 = eb1[0]; v32 = eb1[1]; v33 = eb1[2]

    t8  = -v11 + v01
    t9  = -v12 + v02
    t10 = -v13 + v03
    t11 = -v31 + v21
    t12 = -v32 + v22
    t13 = -v33 + v23

    t32 = t8  * t9  * _TWO
    t33 = t8  * t10 * _TWO
    t34 = t9  * t10 * _TWO
    t35 = t8  * t11 * _TWO
    t48a = t8  * t12
    t36 = t48a * _TWO
    t49a = t9  * t11
    t37 = t49a * _TWO
    t38 = t48a * wp.float64(4.0)
    t48b = t8  * t13
    t39 = t48b * _TWO
    t40 = t49a * wp.float64(4.0)
    t41 = t9  * t12 * _TWO
    t49b = t10 * t11
    t42 = t49b * _TWO
    t43 = t48b * wp.float64(4.0)
    t48c = t9  * t13
    t44 = t48c * _TWO
    t45 = t49b * wp.float64(4.0)
    t49c = t10 * t12
    t46 = t49c * _TWO
    t47 = t48c * wp.float64(4.0)
    t48 = t49c * wp.float64(4.0)
    t49 = t10 * t13 * _TWO
    t50 = t11 * t12 * _TWO
    t51 = t11 * t13 * _TWO
    t52 = t12 * t13 * _TWO

    t20 = t8  * t8  * _TWO
    sq9 = t9  * t9  * _TWO
    sq8 = t10 * t10 * _TWO
    t23 = t11 * t11 * _TWO
    t24 = t12 * t12 * _TWO
    t25 = t13 * t13 * _TWO

    t86 = t35 + t41
    t87 = t35 + t49
    t88 = t41 + t49
    t74 = t20 + sq9
    t75 = t20 + sq8
    t76 = sq9 + sq8
    t77 = t23 + t24
    t78 = t23 + t25
    t79 = t24 + t25

    t89 = t40 - t36
    t90 = t36 - t40
    t91 = t37 - t38
    t92 = t38 - t37
    t93 = t45 - t39
    t94 = t39 - t45
    t95 = t42 - t43
    t37v = t43 - t42   # reuse
    t39v = t48 - t44
    t45v = t44 - t48
    t38v = t46 - t47
    t40v = t47 - t46

    t36v = -t35 - t41
    t13v = -t35 - t49
    t11v = -t41 - t49
    t12v = -t20 - sq9
    t10v = -t20 - sq8
    sq8v = -sq9 - sq8
    sq9v = -t23 - t24
    t49v = -t23 - t25
    t48v = -t24 - t25

    # Build H in row-major order.
    # libuipc stores H[144] in column-major (Eigen default).
    # H_cm[col*12 + row] = value  →  H_rm[row, col] = H_cm[col*12 + row]
    # So H_rm[row, col] = H_cm[col*12 + row].
    # The C++ code writes H[i] where i is column-major index.
    # Column-major index i → row = i % 12, col = i / 12.
    H = mat1212d()
    # Column 0: H_cm[0..11] → H[row, 0]
    H[0,0] = t79;   H[1,0] = -t50;  H[2,0] = -t51
    H[3,0] = t48v;  H[4,0] = t50;   H[5,0] = t51
    H[6,0] = t11v;  H[7,0] = t92;   H[8,0] = t37v
    H[9,0] = t88;   H[10,0] = t91;  H[11,0] = t95

    # Column 1: H_cm[12..23] → H[row, 1]
    H[0,1] = -t50;  H[1,1] = t78;   H[2,1] = -t52
    H[3,1] = t50;   H[4,1] = t49v;  H[5,1] = t52
    H[6,1] = t89;   H[7,1] = t13v;  H[8,1] = t40v
    H[9,1] = t90;   H[10,1] = t87;  H[11,1] = t38v

    # Column 2: H_cm[24..35] → H[row, 2]
    H[0,2] = -t51;  H[1,2] = -t52;  H[2,2] = t77
    H[3,2] = t51;   H[4,2] = t52;   H[5,2] = sq9v
    H[6,2] = t93;   H[7,2] = t39v;  H[8,2] = t36v
    H[9,2] = t94;   H[10,2] = t45v; H[11,2] = t86

    # Column 3: H_cm[36..47] → H[row, 3]
    H[0,3] = t48v;  H[1,3] = t50;   H[2,3] = t51
    H[3,3] = t79;   H[4,3] = -t50;  H[5,3] = -t51
    H[6,3] = t88;   H[7,3] = t91;   H[8,3] = t95
    H[9,3] = t11v;  H[10,3] = t92;  H[11,3] = t37v

    # Column 4: H_cm[48..59] → H[row, 4]
    H[0,4] = t50;   H[1,4] = t49v;  H[2,4] = t52
    H[3,4] = -t50;  H[4,4] = t78;   H[5,4] = -t52
    H[6,4] = t90;   H[7,4] = t87;   H[8,4] = t38v
    H[9,4] = t89;   H[10,4] = t13v; H[11,4] = t40v

    # Column 5: H_cm[60..71] → H[row, 5]
    H[0,5] = t51;   H[1,5] = t52;   H[2,5] = sq9v
    H[3,5] = -t51;  H[4,5] = -t52;  H[5,5] = t77
    H[6,5] = t94;   H[7,5] = t45v;  H[8,5] = t86
    H[9,5] = t93;   H[10,5] = t39v; H[11,5] = t36v

    # Column 6: H_cm[72..83] → H[row, 6]
    H[0,6] = t11v;  H[1,6] = t89;   H[2,6] = t93
    H[3,6] = t88;   H[4,6] = t90;   H[5,6] = t94
    H[6,6] = t76;   H[7,6] = -t32;  H[8,6] = -t33
    H[9,6] = sq8v;  H[10,6] = t32;  H[11,6] = t33

    # Column 7: H_cm[84..95] → H[row, 7]
    H[0,7] = t92;   H[1,7] = t13v;  H[2,7] = t39v
    H[3,7] = t91;   H[4,7] = t87;   H[5,7] = t45v
    H[6,7] = -t32;  H[7,7] = t75;   H[8,7] = -t34
    H[9,7] = t32;   H[10,7] = t10v; H[11,7] = t34

    # Column 8: H_cm[96..107] → H[row, 8]
    H[0,8] = t37v;  H[1,8] = t40v;  H[2,8] = t36v
    H[3,8] = t95;   H[4,8] = t38v;  H[5,8] = t86
    H[6,8] = -t33;  H[7,8] = -t34;  H[8,8] = t74
    H[9,8] = t33;   H[10,8] = t34;  H[11,8] = t12v

    # Column 9: H_cm[108..119] → H[row, 9]
    H[0,9] = t88;   H[1,9] = t90;   H[2,9] = t94
    H[3,9] = t11v;  H[4,9] = t89;   H[5,9] = t93
    H[6,9] = sq8v;  H[7,9] = t32;   H[8,9] = t33
    H[9,9] = t76;   H[10,9] = -t32; H[11,9] = -t33

    # Column 10: H_cm[120..131] → H[row, 10]
    H[0,10] = t91;   H[1,10] = t87;   H[2,10] = t45v
    H[3,10] = t92;   H[4,10] = t13v;  H[5,10] = t39v
    H[6,10] = t32;   H[7,10] = t10v;  H[8,10] = t34
    H[9,10] = -t32;  H[10,10] = t75;  H[11,10] = -t34

    # Column 11: H_cm[132..143] → H[row, 11]
    H[0,11] = t95;   H[1,11] = t38v;  H[2,11] = t86
    H[3,11] = t37v;  H[4,11] = t40v;  H[5,11] = t36v
    H[6,11] = t33;   H[7,11] = t34;   H[8,11] = t12v
    H[9,11] = -t33;  H[10,11] = -t34; H[11,11] = t74

    return H


# =====================================================================
# Mollifier threshold, value, gradient, Hessian
# =====================================================================

@wp.func
def ee_mollifier_threshold(
    ea0_rest: vec3d, ea1_rest: vec3d,
    eb0_rest: vec3d, eb1_rest: vec3d,
) -> wp.float64:
    """Compute eps_x from rest positions: eps_x = 1e-3 * ||ea||² * ||eb||²."""
    ea = ea0_rest - ea1_rest
    eb = eb0_rest - eb1_rest
    return _MOLLIFIER_COEFF * wp.dot(ea, ea) * wp.dot(eb, eb)


@wp.func
def ee_mollifier(
    ea0: vec3d, ea1: vec3d, eb0: vec3d, eb1: vec3d, eps_x: wp.float64
) -> wp.float64:
    """Compute mollifier value ek. Returns 1.0 if no mollification needed."""
    x = _ee_cross_norm2(ea0, ea1, eb0, eb1)
    if x < eps_x:
        r = x / eps_x
        return (-r + _TWO) * r
    return _ONE


@wp.func
def ee_mollifier_gradient(
    ea0: vec3d, ea1: vec3d, eb0: vec3d, eb1: vec3d, eps_x: wp.float64
) -> vec12d:
    """Gradient of mollifier ek w.r.t. [ea0, ea1, eb0, eb1]."""
    x = _ee_cross_norm2(ea0, ea1, eb0, eb1)
    g = vec12d()
    if x < eps_x:
        inv_eps = _ONE / eps_x
        # d_ek/dx = 2/eps_x * (1 - x/eps_x)
        dek_dx = _TWO * inv_eps * (_ONE - x * inv_eps)
        gx = _ee_cross_norm2_gradient(ea0, ea1, eb0, eb1)
        for i in range(12):
            g[i] = dek_dx * gx[i]
    # else: g = 0 (already initialized)
    return g


@wp.func
def ee_mollifier_hessian(
    ea0: vec3d, ea1: vec3d, eb0: vec3d, eb1: vec3d, eps_x: wp.float64
) -> mat1212d:
    """Hessian of mollifier ek w.r.t. [ea0, ea1, eb0, eb1]."""
    x = _ee_cross_norm2(ea0, ea1, eb0, eb1)
    H = mat1212d()
    if x < eps_x:
        inv_eps = _ONE / eps_x
        # d_ek/dx = 2/eps_x * (1 - x/eps_x)
        dek_dx = _TWO * inv_eps * (_ONE - x * inv_eps)
        # d²_ek/dx² = -2/eps_x²
        ddek_ddx = (_ZERO - _TWO) * inv_eps * inv_eps

        gx = _ee_cross_norm2_gradient(ea0, ea1, eb0, eb1)
        Hx = _ee_cross_norm2_hessian(ea0, ea1, eb0, eb1)

        # ∇²ek = d²ek/dx² * ∇x ⊗ ∇x + dek/dx * ∇²x
        for i in range(12):
            for j in range(12):
                H[i, j] = ddek_ddx * gx[i] * gx[j] + dek_dx * Hx[i, j]
    # else: H = 0 (already initialized)
    return H
