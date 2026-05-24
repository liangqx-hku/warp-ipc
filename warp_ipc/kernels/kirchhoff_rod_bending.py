"""
Kirchhoff Rod Bending GPU kernels via Warp.

Bending energy for rod/wire simulation using the Kirchhoff rod model.
Uses a 3-node stencil: two consecutive edges sharing a middle vertex.

Curvature binormal:
    kb = 2 * (e0 x e1) / (|e0||e1| + e0.e1)

Energy:
    E = (pi/4) * kappa_eff * r^4 * ||kb||^2 / L0

where kappa_eff = k * dt^2 (precomputed).

Gradient and Hessian use analytic symbolic expressions from SymEigen.py,
matching libuipc's kirchhoff_rod_bending.inl exactly.

Reference: LibUIPC src/backends/cuda/finite_element/constitutions/kirchhoff_rod_bending.cu
"""

import warp as wp
from ..core.types import vec3d, vec3i, vec9d, mat33d, mat99d
from .distance_hessian import _make_spd_9x9 as _evd_make_spd_9x9

_ZERO = wp.constant(wp.float64(0.0))
_ONE = wp.constant(wp.float64(1.0))
_TWO = wp.constant(wp.float64(2.0))
_FOUR = wp.constant(wp.float64(4.0))
_PI = wp.constant(wp.float64(3.141592653589793))
_PI_OVER_4 = wp.constant(wp.float64(0.7853981633974483))  # pi/4
_EPS = wp.constant(wp.float64(1e-20))
_FD_EPS = wp.constant(wp.float64(1e-7))


@wp.func
def _krb_energy_from_9(X: vec9d, L0: wp.float64, kappa_eff: wp.float64, r: wp.float64) -> wp.float64:
    """Compute Kirchhoff rod bending energy from 9 packed DOFs [x0, x1, x2].

    E = (pi/4) * kappa_eff * r^4 * ||kb||^2 / L0
    """
    # e0 = x1 - x0
    e0x = X[3] - X[0]
    e0y = X[4] - X[1]
    e0z = X[5] - X[2]
    # e1 = x2 - x1
    e1x = X[6] - X[3]
    e1y = X[7] - X[4]
    e1z = X[8] - X[5]
    # cross = e0 x e1
    cx = e0y * e1z - e0z * e1y
    cy = e0z * e1x - e0x * e1z
    cz = e0x * e1y - e0y * e1x
    # |e0|, |e1|
    len_e0_sq = e0x * e0x + e0y * e0y + e0z * e0z
    len_e1_sq = e1x * e1x + e1y * e1y + e1z * e1z
    len_e0 = wp.sqrt(len_e0_sq)
    len_e1 = wp.sqrt(len_e1_sq)
    # dot = e0 . e1
    dot_e0e1 = e0x * e1x + e0y * e1y + e0z * e1z
    # denom = |e0|*|e1| + e0.e1
    denom = len_e0 * len_e1 + dot_e0e1
    if denom * denom < _EPS:
        return _ZERO
    # ||kb||^2 = 4 * ||cross||^2 / denom^2
    cross_sq = cx * cx + cy * cy + cz * cz
    kb_sq = _FOUR * cross_sq / (denom * denom)
    # E = (pi/4) * kappa_eff * r^4 * kb_sq / L0
    r4 = r * r * r * r
    return _PI_OVER_4 * kappa_eff * r4 * kb_sq / L0


@wp.func
def _krb_gradient_fd(X: vec9d, L0: wp.float64, kappa_eff: wp.float64, r: wp.float64) -> vec9d:
    """Compute gradient of KRB energy via forward finite differences (legacy)."""
    E0 = _krb_energy_from_9(X, L0, kappa_eff, r)
    G = vec9d()
    for i in range(9):
        Xp = vec9d()
        for j in range(9):
            Xp[j] = X[j]
        Xp[i] = Xp[i] + _FD_EPS
        Ep = _krb_energy_from_9(Xp, L0, kappa_eff, r)
        G[i] = (Ep - E0) / _FD_EPS
    return G


@wp.func
def _krb_hessian_fd(X: vec9d, L0: wp.float64, kappa_eff: wp.float64, r: wp.float64) -> mat99d:
    """Compute Hessian of KRB energy via finite differences of gradient (legacy)."""
    G0 = _krb_gradient_fd(X, L0, kappa_eff, r)
    H = mat99d()
    for i in range(9):
        Xp = vec9d()
        for j in range(9):
            Xp[j] = X[j]
        Xp[i] = Xp[i] + _FD_EPS
        Gp = _krb_gradient_fd(Xp, L0, kappa_eff, r)
        for j in range(9):
            H[j, i] = (Gp[j] - G0[j]) / _FD_EPS
    # Symmetrize
    Hs = mat99d()
    for i in range(9):
        for j in range(9):
            Hs[i, j] = (H[i, j] + H[j, i]) * wp.float64(0.5)
    return Hs


@wp.func
def _krb_gradient_analytic(X: vec9d, L0: wp.float64, kappa_eff: wp.float64, r: wp.float64) -> vec9d:
    """Analytic gradient of KRB energy from SymEigen.py symbolic expressions.

    Matches libuipc's kirchhoff_rod_bending.inl dEdX exactly.
    Parameters: k=kappa_eff, X=9-vector, L0=rest length, r=thickness, pi=pi.
    """
    k = kappa_eff
    pi = _PI
    R = vec9d()
    x0 = wp.float64(4.0)*X[4]
    x1 = wp.float64(-4.0)*X[7]
    x2 = x0 + x1
    x3 = -X[0] + X[3]
    x4 = -X[3] + X[6]
    x5 = -X[1] + X[4]
    x6 = -X[4] + X[7]
    x7 = -X[2] + X[5]
    x8 = -X[5] + X[8]
    x9 = ((x3) * (x3)) + ((x5) * (x5)) + ((x7) * (x7))
    x10 = ((x4) * (x4)) + ((x6) * (x6)) + ((x8) * (x8))
    x11 = wp.sqrt(x10*x9)
    x12 = x11 + x3*x4 + x5*x6 + x7*x8
    x13 = (wp.float64(1.0) / ((x12) * (x12)))
    x14 = wp.float64(2.0)*x3
    x15 = x14*x6 - wp.float64(2.0)*x4*x5
    x16 = x13*x15
    x17 = wp.float64(4.0)*X[5]
    x18 = wp.float64(-4.0)*X[8]
    x19 = x17 + x18
    x20 = -x14*x8 + wp.float64(2.0)*x4*x7
    x21 = x13*x20
    x22 = ((x15) * (x15))
    x23 = (wp.float64(1.0) / ((x12) * (x12) * (x12)))
    x24 = wp.float64(2.0)*X[0]
    x25 = wp.float64(2.0)*X[3]
    x26 = x24 - x25
    x27 = x11/x9
    x28 = wp.float64(2.0)*X[6]
    x29 = x25 - x28
    x30 = x23*(-x26*x27 - x29)
    x31 = ((x20) * (x20))
    x32 = wp.float64(2.0)*x5*x8 - wp.float64(2.0)*x6*x7
    x33 = ((x32) * (x32))
    x34 = (wp.float64(0.25))*k*pi*((r) * (r) * (r) * (r))/L0
    x35 = wp.float64(4.0)*X[3]
    x36 = wp.float64(-4.0)*X[6]
    x37 = x35 + x36
    x38 = x13*x32
    x39 = wp.float64(2.0)*X[1]
    x40 = wp.float64(2.0)*X[4]
    x41 = x39 - x40
    x42 = wp.float64(2.0)*X[7]
    x43 = x40 - x42
    x44 = x23*(-x27*x41 - x43)
    x45 = wp.float64(2.0)*X[2]
    x46 = wp.float64(2.0)*X[5]
    x47 = x45 - x46
    x48 = wp.float64(2.0)*X[8]
    x49 = x46 - x48
    x50 = x23*(-x27*x47 - x49)
    x51 = wp.float64(4.0)*X[1]
    x52 = x1 + x51
    x53 = wp.float64(4.0)*X[2]
    x54 = x18 + x53
    x55 = -x35
    x56 = (wp.float64(0.5))*x10
    x57 = (wp.float64(0.5))*x9
    x58 = (wp.float64(1.0) / (x10))
    x59 = wp.float64(2.0)*x27*x58
    x60 = x23*(-x24 - x28 - x55 - x59*(-x26*x56 + x29*x57))
    x61 = wp.float64(4.0)*X[0]
    x62 = x36 + x61
    x63 = -x0
    x64 = x23*(-x39 - x42 - x59*(-x41*x56 + x43*x57) - x63)
    x65 = -x17
    x66 = x23*(-x45 - x48 - x59*(-x47*x56 + x49*x57) - x65)
    x67 = x51 + x63
    x68 = x53 + x65
    x69 = x11*x58
    x70 = x23*(x24 - x25 + x29*x69)
    x71 = x55 + x61
    x72 = x23*(x39 - x40 + x43*x69)
    x73 = x23*(x45 - x46 + x49*x69)
    R[0] = x34*(x16*x2 - x19*x21 + x22*x30 + x30*x31 + x30*x33)
    R[1] = x34*(-x16*x37 + x19*x38 + x22*x44 + x31*x44 + x33*x44)
    R[2] = x34*(-x2*x38 + x21*x37 + x22*x50 + x31*x50 + x33*x50)
    R[3] = x34*(-x16*x52 + x21*x54 + x22*x60 + x31*x60 + x33*x60)
    R[4] = x34*(x16*x62 + x22*x64 + x31*x64 + x33*x64 - x38*x54)
    R[5] = x34*(-x21*x62 + x22*x66 + x31*x66 + x33*x66 + x38*x52)
    R[6] = x34*(x16*x67 - x21*x68 + x22*x70 + x31*x70 + x33*x70)
    R[7] = x34*(-x16*x71 + x22*x72 + x31*x72 + x33*x72 + x38*x68)
    R[8] = x34*(x21*x71 + x22*x73 + x31*x73 + x33*x73 - x38*x67)
    return R


@wp.func
def _krb_hessian_analytic(X: vec9d, L0: wp.float64, kappa_eff: wp.float64, r: wp.float64) -> mat99d:
    """Analytic Hessian of KRB energy from SymEigen.py symbolic expressions.

    Matches libuipc's kirchhoff_rod_bending.inl ddEddX exactly.
    Parameters: k=kappa_eff, X=9-vector, L0=rest length, r=thickness, pi=pi.
    """
    k = kappa_eff
    pi = _PI
    R = mat99d()
    x0 = wp.float64(2.0)*X[4]
    x1 = wp.float64(2.0)*X[7]
    x2 = -x1
    x3 = x0 + x2
    x4 = -X[0] + X[3]
    x5 = -X[3] + X[6]
    x6 = -X[1] + X[4]
    x7 = -X[4] + X[7]
    x8 = -X[2] + X[5]
    x9 = -X[5] + X[8]
    x10 = ((x4) * (x4)) + ((x6) * (x6)) + ((x8) * (x8))
    x11 = ((x5) * (x5)) + ((x7) * (x7)) + ((x9) * (x9))
    x12 = wp.sqrt(x10*x11)
    x13 = x12 + x4*x5 + x6*x7 + x8*x9
    x14 = (wp.float64(1.0) / ((x13) * (x13)))
    x15 = wp.float64(4.0)*X[4]
    x16 = wp.float64(-4.0)*X[7]
    x17 = x15 + x16
    x18 = x14*x17
    x19 = wp.float64(2.0)*X[5]
    x20 = wp.float64(2.0)*X[8]
    x21 = -x20
    x22 = x19 + x21
    x23 = -x22
    x24 = wp.float64(4.0)*X[5]
    x25 = wp.float64(-4.0)*X[8]
    x26 = x24 + x25
    x27 = -x26
    x28 = x14*x27
    x29 = wp.float64(2.0)*X[0]
    x30 = wp.float64(2.0)*X[3]
    x31 = x29 - x30
    x32 = x12/x10
    x33 = x31*x32
    x34 = wp.float64(2.0)*X[6]
    x35 = -x34
    x36 = x30 + x35
    x37 = -x33 - x36
    x38 = (wp.float64(1.0) / ((x13) * (x13) * (x13)))
    x39 = wp.float64(2.0)*x4
    x40 = x39*x7 - wp.float64(2.0)*x5*x6
    x41 = x38*x40
    x42 = x37*x41
    x43 = -x39*x9 + wp.float64(2.0)*x5*x8
    x44 = x38*x43
    x45 = x27*x44
    x46 = ((x40) * (x40))
    x47 = wp.float64(3.0)*X[3]
    x48 = wp.float64(3.0)*X[6]
    x49 = -wp.float64(1.5)*x33 - x47 + x48
    x50 = (wp.float64(1.0) / ((x13) * (x13) * (x13) * (x13)))
    x51 = x37*x50
    x52 = x49*x51
    x53 = ((x43) * (x43))
    x54 = wp.float64(2.0)*x6*x9 - wp.float64(2.0)*x7*x8
    x55 = ((x54) * (x54))
    x56 = wp.float64(2.0)*x32
    x57 = x12/((x10) * (x10))
    x58 = ((x31) * (x31))*x57
    x59 = -x31
    x60 = x31*x57
    x61 = x38*(-x56 - wp.float64(0.5)*x58 - x59*x60)
    x62 = (wp.float64(0.25))*k*pi*((r) * (r) * (r) * (r))/L0
    x63 = wp.float64(2.0)*X[1]
    x64 = -x0 + x63
    x65 = -x64
    x66 = x60*x64
    x67 = (wp.float64(0.5))*x66
    x68 = x38*(-x60*x65 - x67)
    x69 = -x36
    x70 = wp.float64(3.0)*X[4]
    x71 = wp.float64(3.0)*X[7]
    x72 = x32*x64
    x73 = -x70 + x71 - wp.float64(1.5)*x72
    x74 = x51*x73
    x75 = wp.float64(4.0)*X[3]
    x76 = wp.float64(-4.0)*X[6]
    x77 = x75 + x76
    x78 = -x77
    x79 = -x3 - x72
    x80 = x17*x41
    x81 = x38*x54
    x82 = x37*x81
    x83 = x26*x82 + x42*x78 + x45*x79 + x79*x80
    x84 = wp.float64(2.0)*X[2]
    x85 = -x19 + x84
    x86 = -x85
    x87 = (wp.float64(0.5))*x85
    x88 = x60*x87
    x89 = x38*(-x60*x86 - x88)
    x90 = wp.float64(3.0)*X[5]
    x91 = wp.float64(3.0)*X[8]
    x92 = x32*x85
    x93 = -x90 + x91 - wp.float64(1.5)*x92
    x94 = x51*x93
    x95 = -x17
    x96 = -x22 - x92
    x97 = x37*x44
    x98 = x45*x96 + x77*x97 + x80*x96 + x82*x95
    x99 = (wp.float64(1.0) / (x11))
    x100 = (wp.float64(0.5))*x11
    x101 = (wp.float64(0.5))*x10
    x102 = x100*x59 + x101*x36
    x103 = x102*x99
    x104 = x103*x60
    x105 = wp.float64(2.0) - x56
    x106 = x38*(-x104 - x105 - x58)
    x107 = x21 + x84
    x108 = x2 + x63
    x109 = -x108
    x110 = wp.float64(3.0)*X[0]
    x111 = wp.float64(3.0)*x32
    x112 = wp.float64(6.0)*X[3] - x103*x111 - x110 - x48
    x113 = x112*x51
    x114 = wp.float64(4.0)*X[1]
    x115 = x114 + x16
    x116 = -x115
    x117 = -x75
    x118 = -x103*x56 - x117 - x29 - x34
    x119 = wp.float64(4.0)*X[2]
    x120 = x119 + x25
    x121 = x116*x42 + x118*x45 + x118*x80 + x120*x97
    x122 = x100*x65 + x101*x3
    x123 = x122*x99
    x124 = x123*x60
    x125 = x38*(-x124 - x66)
    x126 = x29 + x35
    x127 = wp.float64(3.0)*X[1]
    x128 = wp.float64(6.0)*X[4] - x111*x123 - x127 - x71
    x129 = x128*x51
    x130 = wp.float64(4.0)*x14
    x131 = x130*x40
    x132 = -x120
    x133 = -x15
    x134 = -x1 - x123*x56 - x133 - x63
    x135 = wp.float64(4.0)*X[0]
    x136 = x135 + x76
    x137 = x131 + x132*x82 + x134*x45 + x134*x80 + x136*x42
    x138 = x60*x85
    x139 = x100*x86 + x101*x22
    x140 = x139*x99
    x141 = x140*x60
    x142 = x38*(-x138 - x141)
    x143 = -x126
    x144 = wp.float64(3.0)*X[2]
    x145 = wp.float64(6.0)*X[5] - x111*x140 - x144 - x91
    x146 = x145*x51
    x147 = x130*x43
    x148 = -x147
    x149 = -x136
    x150 = -x24
    x151 = -x140*x56 - x150 - x20 - x84
    x152 = x115*x82 + x148 + x149*x97 + x151*x45 + x151*x80
    x153 = x12*x99
    x154 = x153*x69
    x155 = x110 - wp.float64(1.5)*x154 - x47
    x156 = x155*x51
    x157 = (wp.float64(0.5))*x99
    x158 = x157*x33
    x159 = x38*(-x158*x69 + wp.float64(2.0))
    x160 = x119 + x150
    x161 = -x160
    x162 = x114 + x133
    x163 = -x154 + x29 - x30
    x164 = x159*x46 + x159*x53 + x159*x55 + x161*x97 + x162*x42 + x163*x45 + x163*x80
    x165 = -x3
    x166 = x153*x165
    x167 = x127 - wp.float64(1.5)*x166 - x70
    x168 = x167*x51
    x169 = -x131
    x170 = x117 + x135
    x171 = -x170
    x172 = -x0 - x166 + x63
    x173 = x38*x53
    x174 = x158*x165
    x175 = x174*x38
    x176 = x160*x82 + x169 + x171*x42 + x172*x45 + x172*x80 - x173*x174 - x175*x46 - x175*x55
    x177 = x153*x23
    x178 = x144 - wp.float64(1.5)*x177 - x90
    x179 = x178*x51
    x180 = -x162
    x181 = -x177 - x19 + x84
    x182 = (wp.float64(0.5))*x23
    x183 = x182*x99
    x184 = x183*x33
    x185 = x184*x38
    x186 = x147 + x170*x97 - x173*x184 + x180*x82 + x181*x45 + x181*x80 - x185*x46 - x185*x55
    x187 = x57*x64
    x188 = x38*(-x187*x59 - x67)
    x189 = x14*x78
    x190 = x50*x79
    x191 = x190*x49
    x192 = x14*x26
    x193 = x41*x78
    x194 = x79*x81
    x195 = x190*x73
    x196 = x57*((x64) * (x64))
    x197 = x38*(-x187*x65 - wp.float64(0.5)*x196 - x56)
    x198 = x187*x87
    x199 = x38*(-x187*x86 - x198)
    x200 = x190*x93
    x201 = x44*x79
    x202 = x26*x81
    x203 = x193*x96 + x194*x95 + x201*x77 + x202*x96
    x204 = x103*x187
    x205 = x38*(-x204 - x66)
    x206 = x112*x190
    x207 = x41*x79
    x208 = x116*x207 + x118*x193 + x118*x202 + x120*x201 + x169
    x209 = x123*x187
    x210 = x38*(-x105 - x196 - x209)
    x211 = -x107
    x212 = x128*x190
    x213 = x132*x194 + x134*x193 + x134*x202 + x136*x207
    x214 = x187*x85
    x215 = x140*x187
    x216 = x38*(-x214 - x215)
    x217 = x145*x190
    x218 = x130*x54
    x219 = x115*x194 + x149*x201 + x151*x193 + x151*x202 + x218
    x220 = x155*x190
    x221 = x157*x72
    x222 = x221*x69
    x223 = x222*x38
    x224 = x131 + x161*x201 + x162*x207 + x163*x193 + x163*x202 - x173*x222 - x223*x46 - x223*x55
    x225 = x167*x190
    x226 = x38*(-x165*x221 + wp.float64(2.0))
    x227 = x160*x194 + x171*x207 + x172*x193 + x172*x202 + x226*x46 + x226*x53 + x226*x55
    x228 = x178*x190
    x229 = -x218
    x230 = x183*x72
    x231 = x230*x38
    x232 = x170*x201 - x173*x230 + x180*x194 + x181*x193 + x181*x202 + x229 - x231*x46 - x231*x55
    x233 = x57*x85
    x234 = x38*(-x233*x59 - x88)
    x235 = x14*x77
    x236 = x50*x96
    x237 = x236*x49
    x238 = x38*(-x198 - x233*x65)
    x239 = x14*x95
    x240 = x236*x73
    x241 = x44*x77
    x242 = wp.float64(2.0)*x96
    x243 = x81*x95
    x244 = x236*x93
    x245 = x57*((x85) * (x85))
    x246 = x38*(-x233*x86 - wp.float64(0.5)*x245 - x56)
    x247 = x103*x233
    x248 = x38*(-x138 - x247)
    x249 = x112*x236
    x250 = x41*x96
    x251 = x44*x96
    x252 = x116*x250 + x118*x241 + x118*x243 + x120*x251 + x147
    x253 = x123*x233
    x254 = x38*(-x214 - x253)
    x255 = x128*x236
    x256 = x81*x96
    x257 = x132*x256 + x134*x241 + x134*x243 + x136*x250 + x229
    x258 = x140*x233
    x259 = x38*(-x105 - x245 - x258)
    x260 = x145*x236
    x261 = x115*x256 + x149*x251 + x151*x241 + x151*x243
    x262 = x155*x236
    x263 = x157*x92
    x264 = x263*x69
    x265 = x264*x38
    x266 = x148 + x161*x251 + x162*x250 + x163*x241 + x163*x243 - x173*x264 - x265*x46 - x265*x55
    x267 = x167*x236
    x268 = x165*x263
    x269 = x268*x38
    x270 = x160*x256 + x171*x250 + x172*x241 + x172*x243 - x173*x268 + x218 - x269*x46 - x269*x55
    x271 = x178*x236
    x272 = x38*(-x183*x92 + wp.float64(2.0))
    x273 = x170*x251 + x180*x256 + x181*x241 + x181*x243 + x272*x46 + x272*x53 + x272*x55
    x274 = x56*x99
    x275 = wp.float64(2.0)*x57
    x276 = x103*x275
    x277 = x38*(-x104 - x274*(-x11 + (wp.float64(0.5))*x31*x36) - x276*x59 - wp.float64(2.0))
    x278 = x116*x14
    x279 = x120*x14
    x280 = x118*x50
    x281 = x280*x49
    x282 = x36*x99
    x283 = x38*(-x204 - x276*x65 - x282*x72)
    x284 = x280*x73
    x285 = x38*(-x247 - x276*x86 - x282*x92)
    x286 = x280*x93
    x287 = x116*x41
    x288 = wp.float64(2.0)*x118
    x289 = x120*x44
    x290 = x112*x280
    x291 = x10 + x11
    x292 = (wp.float64(1.0) / ((x11) * (x11)))
    x293 = x275*x292
    x294 = x102*x292
    x295 = x294*x56
    x296 = x38*(-((x102) * (x102))*x293 - wp.float64(2.0)*x104 - x274*(x291 + x36*x59) - x295*x69 + wp.float64(4.0))
    x297 = (wp.float64(0.5))*x59
    x298 = (wp.float64(0.5))*x36
    x299 = x102*x293
    x300 = x122*x299 + x274*(x297*x3 + x298*x65)
    x301 = x38*(-x165*x295 - wp.float64(2.0)*x204 - x300)
    x302 = x128*x280
    x303 = x118*x81
    x304 = x118*x41
    x305 = x132*x303 + x134*x287 + x134*x289 + x136*x304
    x306 = x139*x299 + x274*(x22*x297 + x298*x86)
    x307 = x38*(-x23*x295 - wp.float64(2.0)*x247 - x306)
    x308 = x145*x280
    x309 = x118*x44
    x310 = x115*x303 + x149*x309 + x151*x287 + x151*x289
    x311 = x32*x69
    x312 = x294*x311 + wp.float64(2.0)
    x313 = x38*(-x274*(-x10 + (wp.float64(0.5))*x59*x69) - x295*x36 - x312)
    x314 = x155*x280
    x315 = x161*x309 + x162*x304 + x163*x287 + x163*x289
    x316 = x165*x32
    x317 = x59*x99
    x318 = x294*x316
    x319 = x38*(-x295*x3 - x316*x317 - x318)
    x320 = x167*x280
    x321 = x131 + x160*x303 + x171*x304 + x172*x287 + x172*x289
    x322 = x23*x32
    x323 = x294*x322
    x324 = x38*(-x22*x295 - x317*x322 - x323)
    x325 = x178*x280
    x326 = x148 + x170*x309 + x180*x303 + x181*x287 + x181*x289
    x327 = x3*x99
    x328 = x123*x275
    x329 = x38*(-x124 - x327*x33 - x328*x59)
    x330 = x136*x14
    x331 = x134*x50
    x332 = x331*x49
    x333 = x38*(-x209 - x274*(-x11 + (wp.float64(0.5))*x3*x64) - x328*x65 - wp.float64(2.0))
    x334 = x132*x14
    x335 = x331*x73
    x336 = x38*(-x253 - x327*x92 - x328*x86)
    x337 = x331*x93
    x338 = x122*x292
    x339 = x338*x56
    x340 = x38*(wp.float64(-2.0)*x124 - x300 - x339*x69)
    x341 = x112*x331
    x342 = x136*x41
    x343 = wp.float64(2.0)*x134
    x344 = x132*x81
    x345 = x128*x331
    x346 = x38*(-((x122) * (x122))*x293 - x165*x339 - wp.float64(2.0)*x209 - x274*(x291 + x3*x65) + wp.float64(4.0))
    x347 = x122*x139*x293 + x274*((wp.float64(0.5))*x22*x65 + (wp.float64(0.5))*x3*x86)
    x348 = x38*(-x23*x339 - wp.float64(2.0)*x253 - x347)
    x349 = x145*x331
    x350 = x134*x44
    x351 = x134*x81
    x352 = x115*x351 + x149*x350 + x151*x342 + x151*x344
    x353 = x65*x99
    x354 = x311*x338
    x355 = x38*(-x311*x353 - x339*x36 - x354)
    x356 = x155*x331
    x357 = x134*x41
    x358 = x161*x350 + x162*x357 + x163*x342 + x163*x344 + x169
    x359 = x316*x338 + wp.float64(2.0)
    x360 = x38*(-x274*(-x10 + (wp.float64(0.5))*x165*x65) - x3*x339 - x359)
    x361 = x167*x331
    x362 = x160*x351 + x171*x357 + x172*x342 + x172*x344
    x363 = x322*x338
    x364 = x38*(-x22*x339 - x322*x353 - x363)
    x365 = x178*x331
    x366 = x170*x350 + x180*x351 + x181*x342 + x181*x344 + x218
    x367 = x22*x99
    x368 = x140*x275
    x369 = x38*(-x141 - x33*x367 - x368*x59)
    x370 = x14*x149
    x371 = x151*x50
    x372 = x371*x49
    x373 = x38*(-x215 - x367*x72 - x368*x65)
    x374 = x115*x14
    x375 = x371*x73
    x376 = x38*(-x258 - x274*(-x11 + (wp.float64(0.5))*x22*x85) - x368*x86 - wp.float64(2.0))
    x377 = x371*x93
    x378 = x139*x292
    x379 = x378*x56
    x380 = x38*(wp.float64(-2.0)*x141 - x306 - x379*x69)
    x381 = x112*x371
    x382 = x38*(-x165*x379 - wp.float64(2.0)*x215 - x347)
    x383 = x128*x371
    x384 = x149*x44
    x385 = wp.float64(2.0)*x151
    x386 = x115*x81
    x387 = x145*x371
    x388 = x38*(-((x139) * (x139))*x293 - x23*x379 - wp.float64(2.0)*x258 - x274*(x22*x86 + x291) + wp.float64(4.0))
    x389 = x86*x99
    x390 = x311*x378
    x391 = x38*(-x311*x389 - x36*x379 - x390)
    x392 = x155*x371
    x393 = x151*x44
    x394 = x151*x41
    x395 = x147 + x161*x393 + x162*x394 + x163*x384 + x163*x386
    x396 = x316*x378
    x397 = x38*(-x3*x379 - x316*x389 - x396)
    x398 = x167*x371
    x399 = x151*x81
    x400 = x160*x399 + x171*x394 + x172*x384 + x172*x386 + x229
    x401 = x322*x378 + wp.float64(2.0)
    x402 = x38*(-x22*x379 - x274*(-x10 + (wp.float64(0.5))*x23*x86) - x401)
    x403 = x178*x371
    x404 = x170*x393 + x180*x399 + x181*x384 + x181*x386
    x405 = x14*x161
    x406 = x14*x162
    x407 = x163*x50
    x408 = x407*x49
    x409 = x407*x73
    x410 = x407*x93
    x411 = wp.float64(2.0)*x153
    x412 = -x411
    x413 = x12*x292
    x414 = x413*((x69) * (x69))
    x415 = x38*(-x312 - x412 - x414)
    x416 = x112*x407
    x417 = x413*x69
    x418 = x165*x417
    x419 = x38*(-x354 - x418)
    x420 = x128*x407
    x421 = x23*x417
    x422 = x38*(-x390 - x421)
    x423 = x145*x407
    x424 = x162*x41
    x425 = wp.float64(2.0)*x163
    x426 = x161*x44
    x427 = x155*x407
    x428 = x38*(-x36*x417 - x411 - wp.float64(0.5)*x414)
    x429 = (wp.float64(0.5))*x418
    x430 = x38*(-x3*x417 - x429)
    x431 = x167*x407
    x432 = x171*x41
    x433 = x163*x81
    x434 = x160*x433 + x163*x432 + x172*x424 + x172*x426
    x435 = x182*x417
    x436 = x38*(-x22*x417 - x435)
    x437 = x178*x407
    x438 = x170*x44
    x439 = x163*x438 + x180*x433 + x181*x424 + x181*x426
    x440 = x14*x171
    x441 = x172*x50
    x442 = x441*x49
    x443 = x14*x160
    x444 = x441*x73
    x445 = x441*x93
    x446 = x38*(-x318 - x418)
    x447 = x112*x441
    x448 = ((x165) * (x165))*x413
    x449 = x38*(-x359 - x412 - x448)
    x450 = x128*x441
    x451 = x165*x413
    x452 = x23*x451
    x453 = x38*(-x396 - x452)
    x454 = x145*x441
    x455 = x38*(-x36*x451 - x429)
    x456 = x155*x441
    x457 = x172*x81
    x458 = x167*x441
    x459 = x38*(-x3*x451 - x411 - wp.float64(0.5)*x448)
    x460 = x182*x451
    x461 = x38*(-x22*x451 - x460)
    x462 = x178*x441
    x463 = x181*x81
    x464 = x160*x463 + x172*x438 + x180*x457 + x181*x432
    x465 = x14*x170
    x466 = x181*x50
    x467 = x466*x49
    x468 = x14*x180
    x469 = x466*x73
    x470 = x466*x93
    x471 = x38*(-x323 - x421)
    x472 = x112*x466
    x473 = x38*(-x363 - x452)
    x474 = x128*x466
    x475 = ((x23) * (x23))*x413
    x476 = x38*(-x401 - x412 - x475)
    x477 = x145*x466
    x478 = x23*x413
    x479 = x38*(-x36*x478 - x435)
    x480 = x155*x466
    x481 = x38*(-x3*x478 - x460)
    x482 = x167*x466
    x483 = x178*x466
    x484 = x38*(-x22*x478 - x411 - wp.float64(0.5)*x475)
    R[0, 0] = x62*(wp.float64(2.0)*x17*x42 + x18*x3 + x23*x28 + wp.float64(2.0)*x37*x45 + x46*x52 + x46*x61 + x52*x53 + x52*x55 + x53*x61 + x55*x61)
    R[0, 1] = x62*(x18*x69 + x46*x68 + x46*x74 + x53*x68 + x53*x74 + x55*x68 + x55*x74 + x83)
    R[0, 2] = x62*(x28*x36 + x46*x89 + x46*x94 + x53*x89 + x53*x94 + x55*x89 + x55*x94 + x98)
    R[0, 3] = x62*(x106*x46 + x106*x53 + x106*x55 + x107*x28 + x109*x18 + x113*x46 + x113*x53 + x113*x55 + x121)
    R[0, 4] = x62*(x125*x46 + x125*x53 + x125*x55 + x126*x18 + x129*x46 + x129*x53 + x129*x55 + x137)
    R[0, 5] = x62*(x142*x46 + x142*x53 + x142*x55 + x143*x28 + x146*x46 + x146*x53 + x146*x55 + x152)
    R[0, 6] = x62*(x156*x46 + x156*x53 + x156*x55 + x164 + x18*x64 + x28*x86)
    R[0, 7] = x62*(x168*x46 + x168*x53 + x168*x55 + x176 + x18*x59)
    R[0, 8] = x62*(x179*x46 + x179*x53 + x179*x55 + x186 + x28*x31)
    R[1, 0] = x62*(x188*x46 + x188*x53 + x188*x55 + x189*x3 + x191*x46 + x191*x53 + x191*x55 + x83)
    R[1, 1] = x62*(x189*x69 + x192*x22 + wp.float64(2.0)*x193*x79 + wp.float64(2.0)*x194*x26 + x195*x46 + x195*x53 + x195*x55 + x197*x46 + x197*x53 + x197*x55)
    R[1, 2] = x62*(x165*x192 + x199*x46 + x199*x53 + x199*x55 + x200*x46 + x200*x53 + x200*x55 + x203)
    R[1, 3] = x62*(x109*x189 + x205*x46 + x205*x53 + x205*x55 + x206*x46 + x206*x53 + x206*x55 + x208)
    R[1, 4] = x62*(x126*x189 + x192*x211 + x210*x46 + x210*x53 + x210*x55 + x212*x46 + x212*x53 + x212*x55 + x213)
    R[1, 5] = x62*(x108*x192 + x216*x46 + x216*x53 + x216*x55 + x217*x46 + x217*x53 + x217*x55 + x219)
    R[1, 6] = x62*(x189*x64 + x220*x46 + x220*x53 + x220*x55 + x224)
    R[1, 7] = x62*(x189*x59 + x192*x85 + x225*x46 + x225*x53 + x225*x55 + x227)
    R[1, 8] = x62*(x192*x65 + x228*x46 + x228*x53 + x228*x55 + x232)
    R[2, 0] = x62*(x23*x235 + x234*x46 + x234*x53 + x234*x55 + x237*x46 + x237*x53 + x237*x55 + x98)
    R[2, 1] = x62*(x203 + x22*x239 + x238*x46 + x238*x53 + x238*x55 + x240*x46 + x240*x53 + x240*x55)
    R[2, 2] = x62*(x165*x239 + x235*x36 + x241*x242 + x242*x243 + x244*x46 + x244*x53 + x244*x55 + x246*x46 + x246*x53 + x246*x55)
    R[2, 3] = x62*(x107*x235 + x248*x46 + x248*x53 + x248*x55 + x249*x46 + x249*x53 + x249*x55 + x252)
    R[2, 4] = x62*(x211*x239 + x254*x46 + x254*x53 + x254*x55 + x255*x46 + x255*x53 + x255*x55 + x257)
    R[2, 5] = x62*(x108*x239 + x143*x235 + x259*x46 + x259*x53 + x259*x55 + x260*x46 + x260*x53 + x260*x55 + x261)
    R[2, 6] = x62*(x235*x86 + x262*x46 + x262*x53 + x262*x55 + x266)
    R[2, 7] = x62*(x239*x85 + x267*x46 + x267*x53 + x267*x55 + x270)
    R[2, 8] = x62*(x235*x31 + x239*x65 + x271*x46 + x271*x53 + x271*x55 + x273)
    R[3, 0] = x62*(x121 + x23*x279 + x277*x46 + x277*x53 + x277*x55 + x278*x3 + x281*x46 + x281*x53 + x281*x55)
    R[3, 1] = x62*(x208 + x278*x69 + x283*x46 + x283*x53 + x283*x55 + x284*x46 + x284*x53 + x284*x55)
    R[3, 2] = x62*(x252 + x279*x36 + x285*x46 + x285*x53 + x285*x55 + x286*x46 + x286*x53 + x286*x55)
    R[3, 3] = x62*(x107*x279 + x109*x278 + x287*x288 + x288*x289 + x290*x46 + x290*x53 + x290*x55 + x296*x46 + x296*x53 + x296*x55)
    R[3, 4] = x62*(x126*x278 + x301*x46 + x301*x53 + x301*x55 + x302*x46 + x302*x53 + x302*x55 + x305)
    R[3, 5] = x62*(x143*x279 + x307*x46 + x307*x53 + x307*x55 + x308*x46 + x308*x53 + x308*x55 + x310)
    R[3, 6] = x62*(x278*x64 + x279*x86 + x313*x46 + x313*x53 + x313*x55 + x314*x46 + x314*x53 + x314*x55 + x315)
    R[3, 7] = x62*(x278*x59 + x319*x46 + x319*x53 + x319*x55 + x320*x46 + x320*x53 + x320*x55 + x321)
    R[3, 8] = x62*(x279*x31 + x324*x46 + x324*x53 + x324*x55 + x325*x46 + x325*x53 + x325*x55 + x326)
    R[4, 0] = x62*(x137 + x3*x330 + x329*x46 + x329*x53 + x329*x55 + x332*x46 + x332*x53 + x332*x55)
    R[4, 1] = x62*(x213 + x22*x334 + x330*x69 + x333*x46 + x333*x53 + x333*x55 + x335*x46 + x335*x53 + x335*x55)
    R[4, 2] = x62*(x165*x334 + x257 + x336*x46 + x336*x53 + x336*x55 + x337*x46 + x337*x53 + x337*x55)
    R[4, 3] = x62*(x109*x330 + x305 + x340*x46 + x340*x53 + x340*x55 + x341*x46 + x341*x53 + x341*x55)
    R[4, 4] = x62*(x126*x330 + x211*x334 + x342*x343 + x343*x344 + x345*x46 + x345*x53 + x345*x55 + x346*x46 + x346*x53 + x346*x55)
    R[4, 5] = x62*(x108*x334 + x348*x46 + x348*x53 + x348*x55 + x349*x46 + x349*x53 + x349*x55 + x352)
    R[4, 6] = x62*(x330*x64 + x355*x46 + x355*x53 + x355*x55 + x356*x46 + x356*x53 + x356*x55 + x358)
    R[4, 7] = x62*(x330*x59 + x334*x85 + x360*x46 + x360*x53 + x360*x55 + x361*x46 + x361*x53 + x361*x55 + x362)
    R[4, 8] = x62*(x334*x65 + x364*x46 + x364*x53 + x364*x55 + x365*x46 + x365*x53 + x365*x55 + x366)
    R[5, 0] = x62*(x152 + x23*x370 + x369*x46 + x369*x53 + x369*x55 + x372*x46 + x372*x53 + x372*x55)
    R[5, 1] = x62*(x219 + x22*x374 + x373*x46 + x373*x53 + x373*x55 + x375*x46 + x375*x53 + x375*x55)
    R[5, 2] = x62*(x165*x374 + x261 + x36*x370 + x376*x46 + x376*x53 + x376*x55 + x377*x46 + x377*x53 + x377*x55)
    R[5, 3] = x62*(x107*x370 + x310 + x380*x46 + x380*x53 + x380*x55 + x381*x46 + x381*x53 + x381*x55)
    R[5, 4] = x62*(x211*x374 + x352 + x382*x46 + x382*x53 + x382*x55 + x383*x46 + x383*x53 + x383*x55)
    R[5, 5] = x62*(x108*x374 + x143*x370 + x384*x385 + x385*x386 + x387*x46 + x387*x53 + x387*x55 + x388*x46 + x388*x53 + x388*x55)
    R[5, 6] = x62*(x370*x86 + x391*x46 + x391*x53 + x391*x55 + x392*x46 + x392*x53 + x392*x55 + x395)
    R[5, 7] = x62*(x374*x85 + x397*x46 + x397*x53 + x397*x55 + x398*x46 + x398*x53 + x398*x55 + x400)
    R[5, 8] = x62*(x31*x370 + x374*x65 + x402*x46 + x402*x53 + x402*x55 + x403*x46 + x403*x53 + x403*x55 + x404)
    R[6, 0] = x62*(x164 + x23*x405 + x3*x406 + x408*x46 + x408*x53 + x408*x55)
    R[6, 1] = x62*(x224 + x406*x69 + x409*x46 + x409*x53 + x409*x55)
    R[6, 2] = x62*(x266 + x36*x405 + x410*x46 + x410*x53 + x410*x55)
    R[6, 3] = x62*(x107*x405 + x109*x406 + x315 + x415*x46 + x415*x53 + x415*x55 + x416*x46 + x416*x53 + x416*x55)
    R[6, 4] = x62*(x126*x406 + x358 + x419*x46 + x419*x53 + x419*x55 + x420*x46 + x420*x53 + x420*x55)
    R[6, 5] = x62*(x143*x405 + x395 + x422*x46 + x422*x53 + x422*x55 + x423*x46 + x423*x53 + x423*x55)
    R[6, 6] = x62*(x405*x86 + x406*x64 + x424*x425 + x425*x426 + x427*x46 + x427*x53 + x427*x55 + x428*x46 + x428*x53 + x428*x55)
    R[6, 7] = x62*(x406*x59 + x430*x46 + x430*x53 + x430*x55 + x431*x46 + x431*x53 + x431*x55 + x434)
    R[6, 8] = x62*(x31*x405 + x436*x46 + x436*x53 + x436*x55 + x437*x46 + x437*x53 + x437*x55 + x439)
    R[7, 0] = x62*(x176 + x3*x440 + x442*x46 + x442*x53 + x442*x55)
    R[7, 1] = x62*(x22*x443 + x227 + x440*x69 + x444*x46 + x444*x53 + x444*x55)
    R[7, 2] = x62*(x165*x443 + x270 + x445*x46 + x445*x53 + x445*x55)
    R[7, 3] = x62*(x109*x440 + x321 + x446*x46 + x446*x53 + x446*x55 + x447*x46 + x447*x53 + x447*x55)
    R[7, 4] = x62*(x126*x440 + x211*x443 + x362 + x449*x46 + x449*x53 + x449*x55 + x450*x46 + x450*x53 + x450*x55)
    R[7, 5] = x62*(x108*x443 + x400 + x453*x46 + x453*x53 + x453*x55 + x454*x46 + x454*x53 + x454*x55)
    R[7, 6] = x62*(x434 + x440*x64 + x455*x46 + x455*x53 + x455*x55 + x456*x46 + x456*x53 + x456*x55)
    R[7, 7] = x62*(wp.float64(2.0)*x160*x457 + wp.float64(2.0)*x172*x432 + x440*x59 + x443*x85 + x458*x46 + x458*x53 + x458*x55 + x459*x46 + x459*x53 + x459*x55)
    R[7, 8] = x62*(x443*x65 + x46*x461 + x46*x462 + x461*x53 + x461*x55 + x462*x53 + x462*x55 + x464)
    R[8, 0] = x62*(x186 + x23*x465 + x46*x467 + x467*x53 + x467*x55)
    R[8, 1] = x62*(x22*x468 + x232 + x46*x469 + x469*x53 + x469*x55)
    R[8, 2] = x62*(x165*x468 + x273 + x36*x465 + x46*x470 + x470*x53 + x470*x55)
    R[8, 3] = x62*(x107*x465 + x326 + x46*x471 + x46*x472 + x471*x53 + x471*x55 + x472*x53 + x472*x55)
    R[8, 4] = x62*(x211*x468 + x366 + x46*x473 + x46*x474 + x473*x53 + x473*x55 + x474*x53 + x474*x55)
    R[8, 5] = x62*(x108*x468 + x143*x465 + x404 + x46*x476 + x46*x477 + x476*x53 + x476*x55 + x477*x53 + x477*x55)
    R[8, 6] = x62*(x439 + x46*x479 + x46*x480 + x465*x86 + x479*x53 + x479*x55 + x480*x53 + x480*x55)
    R[8, 7] = x62*(x46*x481 + x46*x482 + x464 + x468*x85 + x481*x53 + x481*x55 + x482*x53 + x482*x55)
    R[8, 8] = x62*(wp.float64(2.0)*x180*x463 + wp.float64(2.0)*x181*x438 + x31*x465 + x46*x483 + x46*x484 + x468*x65 + x483*x53 + x483*x55 + x484*x53 + x484*x55)
    return R


@wp.func
def _make_spd_9x9(H: mat99d) -> mat99d:
    """SPD projection via Jacobi EVD (matches libuipc make_spd.h)."""
    return _evd_make_spd_9x9(H)


@wp.kernel
def eval_krb_energy_kernel(
    positions: wp.array(dtype=vec3d),
    hinges: wp.array(dtype=vec3i),
    rest_lengths: wp.array(dtype=wp.float64),
    kappa_effs: wp.array(dtype=wp.float64),
    thicknesses: wp.array(dtype=wp.float64),
    energy: wp.array(dtype=wp.float64),
):
    """Compute per-hinge bending energy."""
    hid = wp.tid()
    h = hinges[hid]
    v0 = h[0]
    v1 = h[1]
    v2 = h[2]
    x0 = positions[v0]
    x1 = positions[v1]
    x2 = positions[v2]
    L0 = rest_lengths[hid]
    k = kappa_effs[hid]
    r = thicknesses[hid]

    X = vec9d(x0[0], x0[1], x0[2], x1[0], x1[1], x1[2], x2[0], x2[1], x2[2])
    energy[hid] = _krb_energy_from_9(X, L0, k, r)


@wp.kernel
def eval_krb_gradient_kernel(
    positions: wp.array(dtype=vec3d),
    hinges: wp.array(dtype=vec3i),
    rest_lengths: wp.array(dtype=wp.float64),
    kappa_effs: wp.array(dtype=wp.float64),
    thicknesses: wp.array(dtype=wp.float64),
    gradient: wp.array(dtype=vec3d),
):
    """Compute bending gradient (analytic) and scatter to global gradient."""
    hid = wp.tid()
    h = hinges[hid]
    v0 = h[0]
    v1 = h[1]
    v2 = h[2]
    x0 = positions[v0]
    x1 = positions[v1]
    x2 = positions[v2]
    L0 = rest_lengths[hid]
    k = kappa_effs[hid]
    r = thicknesses[hid]

    X = vec9d(x0[0], x0[1], x0[2], x1[0], x1[1], x1[2], x2[0], x2[1], x2[2])
    G = _krb_gradient_analytic(X, L0, k, r)

    g0 = vec3d(G[0], G[1], G[2])
    g1 = vec3d(G[3], G[4], G[5])
    g2 = vec3d(G[6], G[7], G[8])

    wp.atomic_add(gradient, v0, g0)
    wp.atomic_add(gradient, v1, g1)
    wp.atomic_add(gradient, v2, g2)


@wp.kernel
def add_krb_hessian_to_bsr_kernel(
    positions: wp.array(dtype=vec3d),
    hinges: wp.array(dtype=vec3i),
    rest_lengths: wp.array(dtype=wp.float64),
    kappa_effs: wp.array(dtype=wp.float64),
    thicknesses: wp.array(dtype=wp.float64),
    bsr_offsets: wp.array(dtype=wp.int32),
    bsr_columns: wp.array(dtype=wp.int32),
    bsr_values: wp.array(dtype=mat33d),
):
    """Compute bending Hessian (analytic) and add to BSR."""
    hid = wp.tid()
    h = hinges[hid]
    v0 = h[0]
    v1 = h[1]
    v2 = h[2]
    x0 = positions[v0]
    x1 = positions[v1]
    x2 = positions[v2]
    L0 = rest_lengths[hid]
    k = kappa_effs[hid]
    r = thicknesses[hid]

    X = vec9d(x0[0], x0[1], x0[2], x1[0], x1[1], x1[2], x2[0], x2[1], x2[2])
    H9 = _krb_hessian_analytic(X, L0, k, r)
    H9 = _make_spd_9x9(H9)

    # Extract 3x3 blocks and add to BSR
    # H9 has block structure:
    #   [H00(0:3,0:3)  H01(0:3,3:6)  H02(0:3,6:9)]
    #   [H10(3:6,0:3)  H11(3:6,3:6)  H12(3:6,6:9)]
    #   [H20(6:9,0:3)  H21(6:9,3:6)  H22(6:9,6:9)]
    verts = vec3i(v0, v1, v2)
    for bi in range(3):
        for bj in range(3):
            block = mat33d()
            for ii in range(3):
                for jj in range(3):
                    block[ii, jj] = H9[bi * 3 + ii, bj * 3 + jj]
            _add_block_to_bsr(bsr_offsets, bsr_columns, bsr_values,
                              verts[bi], verts[bj], block)


@wp.func
def _add_block_to_bsr(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat33d),
    row: wp.int32,
    col: wp.int32,
    block: mat33d,
):
    """Find BSR block (row, col) and add block to it."""
    row_start = offsets[row]
    row_end = offsets[row + 1]
    for idx in range(row_start, row_end):
        if columns[idx] == col:
            old_val = values[idx]
            new_val = mat33d()
            for i in range(3):
                for j in range(3):
                    new_val[i, j] = old_val[i, j] + block[i, j]
            values[idx] = new_val
            return
