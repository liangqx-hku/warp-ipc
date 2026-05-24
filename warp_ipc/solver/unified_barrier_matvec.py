"""
DOF-space barrier/friction matvec kernels for the unified operator.

These kernels operate directly on the unified DOF vector. Sub-block policy:

**Barrier kernels** (barrier_dof_matvec_*_kernel):
  - soft-soft (bid<0, bid<0): skip — handled by BSR via fill_contact_hessians
  - ABD-ABD (bid>=0, bid>=0): skip — handled by block-CSR (J^T*H*J redirect)
  - ABD-soft or soft-ABD: J^T redirect on ABD side, direct on soft side

**Friction kernels** (friction_dof_matvec_*_kernel):
  - soft-soft (bid<0, bid<0): INCLUDED — NOT in BSR (no friction scatter to BSR)
  - ABD-ABD (bid>=0, bid>=0): skip — handled by block-CSR redirect
  - ABD-soft or soft-ABD: J^T redirect on ABD side, direct on soft side

The Jacobian J for ABD proxy vertex with rest position r=[rx,ry,rz]:
  J = [[rx,ry,rz, 0,0,0, 0,0,0, 1,0,0],
       [0,0,0, rx,ry,rz, 0,0,0, 0,1,0],
       [0,0,0, 0,0,0, rx,ry,rz, 0,0,1]]

Reference: libuipc GlobalLinearSystem — barrier triplets directly in BCOO
"""

import warp as wp
from ..core.types import vec3d, vec2i, vec3i, vec4i

mat1212d = wp.types.matrix(shape=(12, 12), dtype=wp.float64)
mat99d = wp.types.matrix(shape=(9, 9), dtype=wp.float64)
mat66d = wp.types.matrix(shape=(6, 6), dtype=wp.float64)

_ZERO = wp.float64(0.0)


# ─── Helper functions ───

@wp.func
def _dof_read_x(
    x: wp.array(dtype=wp.float64),
    vid: wp.int32,
    bid: wp.int32,
    body_to_free: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    rest_pos: wp.array(dtype=vec3d),
):
    """Read effective 3D displacement for vertex vid from unified DOF vector."""
    if bid >= 0:
        fi = body_to_free[bid]
        if fi < 0:
            return vec3d(_ZERO, _ZERO, _ZERO)
        r = rest_pos[vid]
        base = fi * 12
        return vec3d(
            r[0] * x[base] + r[1] * x[base + 1] + r[2] * x[base + 2] + x[base + 9],
            r[0] * x[base + 3] + r[1] * x[base + 4] + r[2] * x[base + 5] + x[base + 10],
            r[0] * x[base + 6] + r[1] * x[base + 7] + r[2] * x[base + 8] + x[base + 11],
        )
    else:
        dof_off = vert_to_dof[vid]
        if dof_off < 0:
            return vec3d(_ZERO, _ZERO, _ZERO)
        return vec3d(x[dof_off], x[dof_off + 1], x[dof_off + 2])


@wp.func
def _dof_accum_y(
    y: wp.array(dtype=wp.float64),
    Dx: vec3d,
    vid: wp.int32,
    bid: wp.int32,
    body_to_free: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    rest_pos: wp.array(dtype=vec3d),
):
    """Accumulate 3D force Dx to unified DOF vector for vertex vid (J^T redirect for ABD)."""
    if bid >= 0:
        fi = body_to_free[bid]
        if fi < 0:
            return
        r = rest_pos[vid]
        base = fi * 12
        # J^T * Dx: rows 0-8 are r[k] * Dx[a], rows 9-11 are Dx[a]
        for a in range(3):
            da = Dx[a]
            for k in range(3):
                wp.atomic_add(y, base + a * 3 + k, r[k] * da)
            wp.atomic_add(y, base + 9 + a, da)
    else:
        dof_off = vert_to_dof[vid]
        if dof_off < 0:
            return
        wp.atomic_add(y, dof_off, Dx[0])
        wp.atomic_add(y, dof_off + 1, Dx[1])
        wp.atomic_add(y, dof_off + 2, Dx[2])


@wp.func
def _compute_Dx_4x4(
    H: mat1212d,
    si: wp.int32,
    sj: wp.int32,
    x_sj: vec3d,
):
    """Compute H[si,sj] block * x_sj for 4-vert contact (PT/EE)."""
    Dx = vec3d(_ZERO, _ZERO, _ZERO)
    for r in range(3):
        val = _ZERO
        for c in range(3):
            val = val + H[si * 3 + r, sj * 3 + c] * x_sj[c]
        if r == 0:
            Dx = vec3d(val, Dx[1], Dx[2])
        elif r == 1:
            Dx = vec3d(Dx[0], val, Dx[2])
        else:
            Dx = vec3d(Dx[0], Dx[1], val)
    return Dx


@wp.func
def _compute_Dx_3x3(
    H: mat99d,
    si: wp.int32,
    sj: wp.int32,
    x_sj: vec3d,
):
    """Compute H[si,sj] block * x_sj for 3-vert contact (PE)."""
    Dx = vec3d(_ZERO, _ZERO, _ZERO)
    for r in range(3):
        val = _ZERO
        for c in range(3):
            val = val + H[si * 3 + r, sj * 3 + c] * x_sj[c]
        if r == 0:
            Dx = vec3d(val, Dx[1], Dx[2])
        elif r == 1:
            Dx = vec3d(Dx[0], val, Dx[2])
        else:
            Dx = vec3d(Dx[0], Dx[1], val)
    return Dx


@wp.func
def _compute_Dx_2x2(
    H: mat66d,
    si: wp.int32,
    sj: wp.int32,
    x_sj: vec3d,
):
    """Compute H[si,sj] block * x_sj for 2-vert contact (PP)."""
    Dx = vec3d(_ZERO, _ZERO, _ZERO)
    for r in range(3):
        val = _ZERO
        for c in range(3):
            val = val + H[si * 3 + r, sj * 3 + c] * x_sj[c]
        if r == 0:
            Dx = vec3d(val, Dx[1], Dx[2])
        elif r == 1:
            Dx = vec3d(Dx[0], val, Dx[2])
        else:
            Dx = vec3d(Dx[0], Dx[1], val)
    return Dx


# ═══════════════════════════════════════════════════════════════════════════
# BARRIER kernels: skip soft-soft (in BSR) and ABD-ABD (in CSR)
# ═══════════════════════════════════════════════════════════════════════════


@wp.kernel
def barrier_dof_matvec_pt_kernel(
    cached_H: wp.array(dtype=mat1212d),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    surf_tris: wp.array(dtype=vec3i),
    particle_affine: wp.array(dtype=wp.int32),
    rest_pos: wp.array(dtype=vec3d),
    body_to_free: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if pt_active[cid] == 0:
        return

    H = cached_H[cid]
    pair = pt_candidates[cid]
    tri = surf_tris[pair[1]]
    sv0 = pair[0]; sv1 = tri[0]; sv2 = tri[1]; sv3 = tri[2]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]
    bid2 = particle_affine[sv2]; bid3 = particle_affine[sv3]

    # All soft → handled entirely by BSR
    if bid0 < 0 and bid1 < 0 and bid2 < 0 and bid3 < 0:
        return

    for si in range(4):
        vi = sv0; bid_i = bid0
        if si == 1: vi = sv1; bid_i = bid1
        elif si == 2: vi = sv2; bid_i = bid2
        elif si == 3: vi = sv3; bid_i = bid3

        for sj in range(4):
            vj = sv0; bid_j = bid0
            if sj == 1: vj = sv1; bid_j = bid1
            elif sj == 2: vj = sv2; bid_j = bid2
            elif sj == 3: vj = sv3; bid_j = bid3

            # Skip soft-soft (BSR) and ABD-ABD (CSR)
            if bid_i < 0 and bid_j < 0:
                continue
            if bid_i >= 0 and bid_j >= 0:
                continue

            x_sj = _dof_read_x(x, vj, bid_j, body_to_free, vert_to_dof, rest_pos)
            Dx = _compute_Dx_4x4(H, si, sj, x_sj)
            _dof_accum_y(y, Dx, vi, bid_i, body_to_free, vert_to_dof, rest_pos)


@wp.kernel
def barrier_dof_matvec_ee_kernel(
    cached_H: wp.array(dtype=mat1212d),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    particle_affine: wp.array(dtype=wp.int32),
    rest_pos: wp.array(dtype=vec3d),
    body_to_free: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if ee_active[cid] == 0:
        return

    H = cached_H[cid]
    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]; eb = surf_edges[pair[1]]
    sv0 = ea[0]; sv1 = ea[1]; sv2 = eb[0]; sv3 = eb[1]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]
    bid2 = particle_affine[sv2]; bid3 = particle_affine[sv3]

    if bid0 < 0 and bid1 < 0 and bid2 < 0 and bid3 < 0:
        return

    for si in range(4):
        vi = sv0; bid_i = bid0
        if si == 1: vi = sv1; bid_i = bid1
        elif si == 2: vi = sv2; bid_i = bid2
        elif si == 3: vi = sv3; bid_i = bid3

        for sj in range(4):
            vj = sv0; bid_j = bid0
            if sj == 1: vj = sv1; bid_j = bid1
            elif sj == 2: vj = sv2; bid_j = bid2
            elif sj == 3: vj = sv3; bid_j = bid3

            if bid_i < 0 and bid_j < 0:
                continue
            if bid_i >= 0 and bid_j >= 0:
                continue

            x_sj = _dof_read_x(x, vj, bid_j, body_to_free, vert_to_dof, rest_pos)
            Dx = _compute_Dx_4x4(H, si, sj, x_sj)
            _dof_accum_y(y, Dx, vi, bid_i, body_to_free, vert_to_dof, rest_pos)


@wp.kernel
def barrier_dof_matvec_pe_kernel(
    cached_H: wp.array(dtype=mat99d),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    particle_affine: wp.array(dtype=wp.int32),
    rest_pos: wp.array(dtype=vec3d),
    body_to_free: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if pe_active[cid] == 0:
        return

    H = cached_H[cid]
    pair = pe_candidates[cid]
    edge = surf_edges[pair[1]]
    sv0 = pair[0]; sv1 = edge[0]; sv2 = edge[1]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]; bid2 = particle_affine[sv2]

    if bid0 < 0 and bid1 < 0 and bid2 < 0:
        return

    for si in range(3):
        vi = sv0; bid_i = bid0
        if si == 1: vi = sv1; bid_i = bid1
        elif si == 2: vi = sv2; bid_i = bid2

        for sj in range(3):
            vj = sv0; bid_j = bid0
            if sj == 1: vj = sv1; bid_j = bid1
            elif sj == 2: vj = sv2; bid_j = bid2

            if bid_i < 0 and bid_j < 0:
                continue
            if bid_i >= 0 and bid_j >= 0:
                continue

            x_sj = _dof_read_x(x, vj, bid_j, body_to_free, vert_to_dof, rest_pos)
            Dx = _compute_Dx_3x3(H, si, sj, x_sj)
            _dof_accum_y(y, Dx, vi, bid_i, body_to_free, vert_to_dof, rest_pos)


@wp.kernel
def barrier_dof_matvec_pp_kernel(
    cached_H: wp.array(dtype=mat66d),
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    particle_affine: wp.array(dtype=wp.int32),
    rest_pos: wp.array(dtype=vec3d),
    body_to_free: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if pp_active[cid] == 0:
        return

    H = cached_H[cid]
    pair = pp_candidates[cid]
    sv0 = pair[0]; sv1 = pair[1]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]

    if bid0 < 0 and bid1 < 0:
        return

    for si in range(2):
        vi = sv0; bid_i = bid0
        if si == 1: vi = sv1; bid_i = bid1

        for sj in range(2):
            vj = sv0; bid_j = bid0
            if sj == 1: vj = sv1; bid_j = bid1

            if bid_i < 0 and bid_j < 0:
                continue
            if bid_i >= 0 and bid_j >= 0:
                continue

            x_sj = _dof_read_x(x, vj, bid_j, body_to_free, vert_to_dof, rest_pos)
            Dx = _compute_Dx_2x2(H, si, sj, x_sj)
            _dof_accum_y(y, Dx, vi, bid_i, body_to_free, vert_to_dof, rest_pos)


# ═══════════════════════════════════════════════════════════════════════════
# FRICTION kernels: soft-soft is NOT skipped (not in BSR), only ABD-ABD skipped
# ═══════════════════════════════════════════════════════════════════════════


@wp.kernel
def friction_dof_matvec_pt_kernel(
    cached_H: wp.array(dtype=mat1212d),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    surf_tris: wp.array(dtype=vec3i),
    particle_affine: wp.array(dtype=wp.int32),
    rest_pos: wp.array(dtype=vec3d),
    body_to_free: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if pt_active[cid] == 0:
        return

    H = cached_H[cid]
    pair = pt_candidates[cid]
    tri = surf_tris[pair[1]]
    sv0 = pair[0]; sv1 = tri[0]; sv2 = tri[1]; sv3 = tri[2]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]
    bid2 = particle_affine[sv2]; bid3 = particle_affine[sv3]

    for si in range(4):
        vi = sv0; bid_i = bid0
        if si == 1: vi = sv1; bid_i = bid1
        elif si == 2: vi = sv2; bid_i = bid2
        elif si == 3: vi = sv3; bid_i = bid3

        for sj in range(4):
            vj = sv0; bid_j = bid0
            if sj == 1: vj = sv1; bid_j = bid1
            elif sj == 2: vj = sv2; bid_j = bid2
            elif sj == 3: vj = sv3; bid_j = bid3

            # Skip ABD-ABD only (handled by CSR redirect)
            if bid_i >= 0 and bid_j >= 0:
                continue

            x_sj = _dof_read_x(x, vj, bid_j, body_to_free, vert_to_dof, rest_pos)
            Dx = _compute_Dx_4x4(H, si, sj, x_sj)
            _dof_accum_y(y, Dx, vi, bid_i, body_to_free, vert_to_dof, rest_pos)


@wp.kernel
def friction_dof_matvec_ee_kernel(
    cached_H: wp.array(dtype=mat1212d),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    particle_affine: wp.array(dtype=wp.int32),
    rest_pos: wp.array(dtype=vec3d),
    body_to_free: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if ee_active[cid] == 0:
        return

    H = cached_H[cid]
    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]; eb = surf_edges[pair[1]]
    sv0 = ea[0]; sv1 = ea[1]; sv2 = eb[0]; sv3 = eb[1]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]
    bid2 = particle_affine[sv2]; bid3 = particle_affine[sv3]

    for si in range(4):
        vi = sv0; bid_i = bid0
        if si == 1: vi = sv1; bid_i = bid1
        elif si == 2: vi = sv2; bid_i = bid2
        elif si == 3: vi = sv3; bid_i = bid3

        for sj in range(4):
            vj = sv0; bid_j = bid0
            if sj == 1: vj = sv1; bid_j = bid1
            elif sj == 2: vj = sv2; bid_j = bid2
            elif sj == 3: vj = sv3; bid_j = bid3

            # Skip ABD-ABD only (handled by CSR redirect)
            if bid_i >= 0 and bid_j >= 0:
                continue

            x_sj = _dof_read_x(x, vj, bid_j, body_to_free, vert_to_dof, rest_pos)
            Dx = _compute_Dx_4x4(H, si, sj, x_sj)
            _dof_accum_y(y, Dx, vi, bid_i, body_to_free, vert_to_dof, rest_pos)


@wp.kernel
def friction_dof_matvec_pe_kernel(
    cached_H: wp.array(dtype=mat99d),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    particle_affine: wp.array(dtype=wp.int32),
    rest_pos: wp.array(dtype=vec3d),
    body_to_free: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if pe_active[cid] == 0:
        return

    H = cached_H[cid]
    pair = pe_candidates[cid]
    edge = surf_edges[pair[1]]
    sv0 = pair[0]; sv1 = edge[0]; sv2 = edge[1]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]; bid2 = particle_affine[sv2]

    for si in range(3):
        vi = sv0; bid_i = bid0
        if si == 1: vi = sv1; bid_i = bid1
        elif si == 2: vi = sv2; bid_i = bid2

        for sj in range(3):
            vj = sv0; bid_j = bid0
            if sj == 1: vj = sv1; bid_j = bid1
            elif sj == 2: vj = sv2; bid_j = bid2

            # Skip ABD-ABD only (handled by CSR redirect)
            if bid_i >= 0 and bid_j >= 0:
                continue

            x_sj = _dof_read_x(x, vj, bid_j, body_to_free, vert_to_dof, rest_pos)
            Dx = _compute_Dx_3x3(H, si, sj, x_sj)
            _dof_accum_y(y, Dx, vi, bid_i, body_to_free, vert_to_dof, rest_pos)


@wp.kernel
def friction_dof_matvec_pp_kernel(
    cached_H: wp.array(dtype=mat66d),
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    particle_affine: wp.array(dtype=wp.int32),
    rest_pos: wp.array(dtype=vec3d),
    body_to_free: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
):
    cid = wp.tid()
    if pp_active[cid] == 0:
        return

    H = cached_H[cid]
    pair = pp_candidates[cid]
    sv0 = pair[0]; sv1 = pair[1]
    bid0 = particle_affine[sv0]; bid1 = particle_affine[sv1]

    for si in range(2):
        vi = sv0; bid_i = bid0
        if si == 1: vi = sv1; bid_i = bid1

        for sj in range(2):
            vj = sv0; bid_j = bid0
            if sj == 1: vj = sv1; bid_j = bid1

            # Skip ABD-ABD only (handled by CSR redirect)
            if bid_i >= 0 and bid_j >= 0:
                continue

            x_sj = _dof_read_x(x, vj, bid_j, body_to_free, vert_to_dof, rest_pos)
            Dx = _compute_Dx_2x2(H, si, sj, x_sj)
            _dof_accum_y(y, Dx, vi, bid_i, body_to_free, vert_to_dof, rest_pos)


# ═══════════════════════════════════════════════════════════════════════════
# Friction diagonal accumulation kernels (for preconditioner)
# Extract diagonal 3x3 blocks from friction cached_H per soft vertex.
# diag_buf is flat float64[n_free_verts * 9], row-major 3x3 per free vert.
# ═══════════════════════════════════════════════════════════════════════════


@wp.func
def _accum_diag_block_12(
    diag_buf: wp.array(dtype=wp.float64),
    vid: wp.int32,
    bid: wp.int32,
    vert_to_dof: wp.array(dtype=wp.int32),
    si: wp.int32,
    H: mat1212d,
    abd_dofs: wp.int32,
):
    """Accumulate diagonal 3x3 block from 12x12 cached_H for a soft vertex."""
    if bid >= 0:
        return
    dof_off = vert_to_dof[vid]
    if dof_off < 0:
        return
    fi = (dof_off - abd_dofs) / 3
    base = fi * 9
    off = si * 3
    for r in range(3):
        for c in range(3):
            wp.atomic_add(diag_buf, base + r * 3 + c,
                          H[off + r, off + c])


@wp.func
def _accum_diag_block_9(
    diag_buf: wp.array(dtype=wp.float64),
    vid: wp.int32,
    bid: wp.int32,
    vert_to_dof: wp.array(dtype=wp.int32),
    si: wp.int32,
    H: mat99d,
    abd_dofs: wp.int32,
):
    if bid >= 0:
        return
    dof_off = vert_to_dof[vid]
    if dof_off < 0:
        return
    fi = (dof_off - abd_dofs) / 3
    base = fi * 9
    off = si * 3
    for r in range(3):
        for c in range(3):
            wp.atomic_add(diag_buf, base + r * 3 + c,
                          H[off + r, off + c])


@wp.func
def _accum_diag_block_6(
    diag_buf: wp.array(dtype=wp.float64),
    vid: wp.int32,
    bid: wp.int32,
    vert_to_dof: wp.array(dtype=wp.int32),
    si: wp.int32,
    H: mat66d,
    abd_dofs: wp.int32,
):
    if bid >= 0:
        return
    dof_off = vert_to_dof[vid]
    if dof_off < 0:
        return
    fi = (dof_off - abd_dofs) / 3
    base = fi * 9
    off = si * 3
    for r in range(3):
        for c in range(3):
            wp.atomic_add(diag_buf, base + r * 3 + c,
                          H[off + r, off + c])


@wp.kernel
def friction_diag_pt_kernel(
    cached_H: wp.array(dtype=mat1212d),
    pt_candidates: wp.array(dtype=vec2i),
    pt_active: wp.array(dtype=wp.int32),
    surf_tris: wp.array(dtype=vec3i),
    particle_affine: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    diag_buf: wp.array(dtype=wp.float64),
    abd_dofs: wp.int32,
):
    cid = wp.tid()
    if pt_active[cid] == 0:
        return
    H = cached_H[cid]
    pair = pt_candidates[cid]
    tri = surf_tris[pair[1]]

    _accum_diag_block_12(diag_buf, pair[0], particle_affine[pair[0]], vert_to_dof, 0, H, abd_dofs)
    _accum_diag_block_12(diag_buf, tri[0], particle_affine[tri[0]], vert_to_dof, 1, H, abd_dofs)
    _accum_diag_block_12(diag_buf, tri[1], particle_affine[tri[1]], vert_to_dof, 2, H, abd_dofs)
    _accum_diag_block_12(diag_buf, tri[2], particle_affine[tri[2]], vert_to_dof, 3, H, abd_dofs)


@wp.kernel
def friction_diag_ee_kernel(
    cached_H: wp.array(dtype=mat1212d),
    ee_candidates: wp.array(dtype=vec2i),
    ee_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    particle_affine: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    diag_buf: wp.array(dtype=wp.float64),
    abd_dofs: wp.int32,
):
    cid = wp.tid()
    if ee_active[cid] == 0:
        return
    H = cached_H[cid]
    pair = ee_candidates[cid]
    ea = surf_edges[pair[0]]; eb = surf_edges[pair[1]]

    _accum_diag_block_12(diag_buf, ea[0], particle_affine[ea[0]], vert_to_dof, 0, H, abd_dofs)
    _accum_diag_block_12(diag_buf, ea[1], particle_affine[ea[1]], vert_to_dof, 1, H, abd_dofs)
    _accum_diag_block_12(diag_buf, eb[0], particle_affine[eb[0]], vert_to_dof, 2, H, abd_dofs)
    _accum_diag_block_12(diag_buf, eb[1], particle_affine[eb[1]], vert_to_dof, 3, H, abd_dofs)


@wp.kernel
def friction_diag_pe_kernel(
    cached_H: wp.array(dtype=mat99d),
    pe_candidates: wp.array(dtype=vec2i),
    pe_active: wp.array(dtype=wp.int32),
    surf_edges: wp.array(dtype=vec2i),
    particle_affine: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    diag_buf: wp.array(dtype=wp.float64),
    abd_dofs: wp.int32,
):
    cid = wp.tid()
    if pe_active[cid] == 0:
        return
    H = cached_H[cid]
    pair = pe_candidates[cid]
    edge = surf_edges[pair[1]]

    _accum_diag_block_9(diag_buf, pair[0], particle_affine[pair[0]], vert_to_dof, 0, H, abd_dofs)
    _accum_diag_block_9(diag_buf, edge[0], particle_affine[edge[0]], vert_to_dof, 1, H, abd_dofs)
    _accum_diag_block_9(diag_buf, edge[1], particle_affine[edge[1]], vert_to_dof, 2, H, abd_dofs)


@wp.kernel
def friction_diag_pp_kernel(
    cached_H: wp.array(dtype=mat66d),
    pp_candidates: wp.array(dtype=vec2i),
    pp_active: wp.array(dtype=wp.int32),
    particle_affine: wp.array(dtype=wp.int32),
    vert_to_dof: wp.array(dtype=wp.int32),
    diag_buf: wp.array(dtype=wp.float64),
    abd_dofs: wp.int32,
):
    cid = wp.tid()
    if pp_active[cid] == 0:
        return
    H = cached_H[cid]
    pair = pp_candidates[cid]

    _accum_diag_block_6(diag_buf, pair[0], particle_affine[pair[0]], vert_to_dof, 0, H, abd_dofs)
    _accum_diag_block_6(diag_buf, pair[1], particle_affine[pair[1]], vert_to_dof, 1, H, abd_dofs)
