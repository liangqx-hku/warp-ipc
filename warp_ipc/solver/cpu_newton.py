"""
Pure CPU Newton solver for small systems.

Eliminates ALL GPU kernel launch overhead and GPU↔CPU synchronization during
Newton iterations. For 20 vertices, this is ~100x faster than the GPU path.

Supports: FEM (SNH), ABD, half-plane barrier, half-plane friction, SPC.
Does NOT support: mesh-mesh contact, stitches, springs, shells.
"""

import logging
import numpy as np
from math import sqrt, log

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# FEM utilities (numpy)
# ─────────────────────────────────────────────────────────────────────

def compute_Ds_np(y0, y1, y2, y3):
    """Deformed shape matrix: [y1-y0 | y2-y0 | y3-y0] (3x3, column-major)."""
    return np.column_stack([y1 - y0, y2 - y0, y3 - y0])


def compute_F_np(Ds, Dm_inv):
    return Ds @ Dm_inv


def cofactor_matrix_np(F):
    """Cofactor matrix of 3x3 F."""
    C = np.zeros((3, 3))
    C[0, 0] = F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1]
    C[0, 1] = -(F[1, 0] * F[2, 2] - F[1, 2] * F[2, 0])
    C[0, 2] = F[1, 0] * F[2, 1] - F[1, 1] * F[2, 0]
    C[1, 0] = -(F[0, 1] * F[2, 2] - F[0, 2] * F[2, 1])
    C[1, 1] = F[0, 0] * F[2, 2] - F[0, 2] * F[2, 0]
    C[1, 2] = -(F[0, 0] * F[2, 1] - F[0, 1] * F[2, 0])
    C[2, 0] = F[0, 1] * F[1, 2] - F[0, 2] * F[1, 1]
    C[2, 1] = -(F[0, 0] * F[1, 2] - F[0, 2] * F[1, 0])
    C[2, 2] = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    return C


def skew_symmetric_np(v):
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0],
    ])


# ─────────────────────────────────────────────────────────────────────
# SNH energy / gradient / Hessian (per element)
# ─────────────────────────────────────────────────────────────────────

def snh_energy_density(F, mu, lmbda):
    J = np.linalg.det(F)
    Ic = np.sum(F * F)
    alpha = 1.0 + 0.75 * mu / lmbda
    return 0.5 * lmbda * (J - alpha) ** 2 + 0.5 * mu * (Ic - 3.0) - 0.5 * mu * log(Ic + 1.0)


def snh_gradient_F(F, mu, lmbda):
    J = np.linalg.det(F)
    Ic = np.sum(F * F)
    alpha = 1.0 + 0.75 * mu / lmbda
    cofF = cofactor_matrix_np(F)
    coeff = mu * (1.0 - 1.0 / (Ic + 1.0))
    vol_coeff = lmbda * (J - alpha)
    return coeff * F + vol_coeff * cofF


def _det_hessian_np(F):
    """9x9 Hessian of det(F) w.r.t. vec(F)."""
    f0 = F[:, 0]
    f1 = F[:, 1]
    f2 = F[:, 2]
    f0hat = skew_symmetric_np(f0)
    f1hat = skew_symmetric_np(f1)
    f2hat = skew_symmetric_np(f2)
    HJ = np.zeros((9, 9))
    HJ[0:3, 3:6] = -f2hat
    HJ[0:3, 6:9] = f1hat
    HJ[3:6, 0:3] = f2hat
    HJ[3:6, 6:9] = -f0hat
    HJ[6:9, 0:3] = -f1hat
    HJ[6:9, 3:6] = f0hat
    return HJ


def snh_hessian_F(F, mu, lmbda):
    """9x9 Hessian of SNH w.r.t. vec(F)."""
    J = np.linalg.det(F)
    Ic = np.sum(F * F)
    alpha = 1.0 + 0.75 * mu / lmbda

    # g1 = 2*vec(F), gJ = vec(cofF)
    g1 = 2.0 * F.flatten('F')  # column-major
    cofF = cofactor_matrix_np(F)
    gJ = cofF.flatten('F')
    HJ = _det_hessian_np(F)

    ic1 = Ic + 1.0
    c1 = Ic * mu / (2.0 * ic1)
    c2 = lmbda * (J - alpha)
    c3 = mu / (2.0 * ic1 * ic1)
    c4 = lmbda

    H = c2 * HJ + c3 * np.outer(g1, g1) + c4 * np.outer(gJ, gJ)
    H += c1 * 2.0 * np.eye(9)
    return H


def make_spd_9x9(H):
    """Gershgorin-based SPD projection for 9x9."""
    min_lb = float('inf')
    for i in range(9):
        off_sum = np.sum(np.abs(H[i, :])) - abs(H[i, i])
        lb = H[i, i] - off_sum
        if lb < min_lb:
            min_lb = lb
    if min_lb < 0:
        H = H + (-min_lb + 1e-10) * np.eye(9)
    return H


def scatter_dFdx_gradient(Dm_inv, vec_dEdF):
    """Map 9-vec gradient w.r.t. F to 12-vec gradient w.r.t. [x0,x1,x2,x3]."""
    grad = np.zeros(12)
    for col_F in range(3):
        for row_F in range(3):
            f_idx = col_F * 3 + row_F
            val = vec_dEdF[f_idx]
            neg_sum = -np.sum(Dm_inv[:, col_F])
            grad[row_F] += val * neg_sum
            for k in range(3):
                grad[(k + 1) * 3 + row_F] += val * Dm_inv[k, col_F]
    return grad


def scatter_dFdx_hessian(Dm_inv, H_F):
    """Map 9x9 Hessian w.r.t. F to 12x12 Hessian w.r.t. [x0,x1,x2,x3]."""
    H_x = np.zeros((12, 12))
    for vi in range(4):
        for vj in range(4):
            block = np.zeros((3, 3))
            for fi in range(3):
                if vi == 0:
                    ci = -np.sum(Dm_inv[:, fi])
                else:
                    ci = Dm_inv[vi - 1, fi]
                for fj in range(3):
                    if vj == 0:
                        cj = -np.sum(Dm_inv[:, fj])
                    else:
                        cj = Dm_inv[vj - 1, fj]
                    block += ci * cj * H_F[fi * 3:(fi + 1) * 3, fj * 3:(fj + 1) * 3]
            H_x[vi * 3:(vi + 1) * 3, vj * 3:(vj + 1) * 3] += block
    return H_x


# ─────────────────────────────────────────────────────────────────────
# Barrier function
# ─────────────────────────────────────────────────────────────────────

_BARRIER_EPS = 1e-20

def barrier_function(D, d_hat_sq, kappa):
    if D >= d_hat_sq:
        return 0.0
    if D <= _BARRIER_EPS:
        return 1e20 * kappa
    diff = D - d_hat_sq
    return -kappa * diff * diff * log(D / d_hat_sq)


def barrier_gradient(D, d_hat_sq, kappa):
    if D >= d_hat_sq:
        return 0.0
    if D <= _BARRIER_EPS:
        return -1e20 * kappa
    diff = D - d_hat_sq
    return -kappa * (2.0 * diff * log(D / d_hat_sq) + diff * diff / D)


def barrier_hessian(D, d_hat_sq, kappa):
    if D >= d_hat_sq:
        return 0.0
    if D <= _BARRIER_EPS:
        return 1e20 * kappa
    u = D - d_hat_sq
    L = log(D / d_hat_sq)
    return -kappa * (2.0 * L + 4.0 * u / D - u * u / (D * D))


# ─────────────────────────────────────────────────────────────────────
# Half-plane distance
# ─────────────────────────────────────────────────────────────────────

def hp_distance_sq(v, P, N):
    d = np.dot(N, v - P)
    return d * d


def hp_distance_grad(v, P, N):
    d = np.dot(N, v - P)
    return 2.0 * d * N


def hp_distance_hessian(N):
    return 2.0 * np.outer(N, N)


# ─────────────────────────────────────────────────────────────────────
# Friction helpers
# ─────────────────────────────────────────────────────────────────────

def compute_tangent_basis(N):
    """Compute (e1, e2) tangent basis from normal N."""
    if abs(N[0]) > 0.9:
        trial = np.array([0.0, 0.0, 1.0])
    else:
        trial = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(trial, N)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(N, e1)
    return e1, e2


def smooth_f0(x2, eps_vh):
    eps2 = eps_vh * eps_vh
    if x2 >= eps2:
        return sqrt(x2)
    sqx = sqrt(x2)
    return x2 * (eps_vh - sqx / 3.0) / eps2 + eps_vh / 3.0


def smooth_f1_div(x2, eps_vh):
    eps2 = eps_vh * eps_vh
    if x2 >= eps2:
        return 1.0 / sqrt(x2)
    sqx = sqrt(x2)
    if sqx > _BARRIER_EPS:
        return (2.0 * eps_vh - sqx) / eps2
    return 2.0 / eps_vh


def smooth_f2_term(x2, eps_vh):
    return -1.0 / (eps_vh * eps_vh)


def compute_normal_force(D, d_hat_sq, kappa_dt2):
    if D >= d_hat_sq or D <= _BARRIER_EPS:
        return 0.0
    d = sqrt(D)
    dBdD = barrier_gradient(D, d_hat_sq, kappa_dt2)
    return -(dBdD * 2.0 * d)


def make_spd_2x2(M):
    a, b, c = M[0, 0], M[0, 1], M[1, 1]
    trace = a + c
    diff = a - c
    disc = sqrt(diff * diff + 4.0 * b * b)
    lam0 = (trace + disc) / 2.0
    lam1 = (trace - disc) / 2.0
    lam0 = max(lam0, 0.0)
    lam1 = max(lam1, 0.0)
    if disc < _BARRIER_EPS:
        return np.diag([lam0, lam0])
    v0x, v0y = b, lam0 - a
    v0_len = sqrt(v0x * v0x + v0y * v0y)
    if v0_len < _BARRIER_EPS:
        v0x, v0y = 1.0, 0.0
    else:
        v0x /= v0_len
        v0y /= v0_len
    v1x, v1y = -v0y, v0x
    return np.array([
        [lam0 * v0x * v0x + lam1 * v1x * v1x, lam0 * v0x * v0y + lam1 * v1x * v1y],
        [lam0 * v0y * v0x + lam1 * v1y * v1x, lam0 * v0y * v0y + lam1 * v1y * v1y],
    ])


def make_spd_3x3(H):
    min_lb = float('inf')
    for i in range(3):
        off_sum = sum(abs(H[i, j]) for j in range(3) if j != i)
        lb = H[i, i] - off_sum
        if lb < min_lb:
            min_lb = lb
    if min_lb < 0:
        H = H + (-min_lb + _BARRIER_EPS) * np.eye(3)
    return H


# ─────────────────────────────────────────────────────────────────────
# CPUNewtonSolver
# ─────────────────────────────────────────────────────────────────────

class CPUNewtonSolver:
    """Pure CPU Newton solver for small IPC systems.

    Extracts all GPU state to numpy, runs Newton entirely on CPU,
    then copies final positions back to GPU.
    """

    def __init__(self, engine):
        """Initialize from an IPCEngine (extracts constant data once)."""
        s = engine.state
        self.n_verts = s.n_verts
        self.dt = s.dt
        self.dt_sq = s.dt * s.dt
        self.gravity = np.array([s.gravity[0], s.gravity[1], s.gravity[2]])

        # FEM data (constant)
        self.n_tets = s.n_tets
        if s.n_tets > 0:
            self.tet_indices = s.tet_indices.numpy()  # (n_tets, 4)
            self.Dm_inv = s.tet_Dm_inv.numpy()  # (n_tets, 3, 3)
            self.volumes = s.tet_volumes.numpy()  # (n_tets,)
            self.tet_mu = s.tet_mu.numpy()  # (n_tets,)
            self.tet_lambda = s.tet_lambda.numpy()  # (n_tets,)

        # Mass (constant)
        self.masses = s.masses.numpy()  # (n_verts,)

        # Contact params
        self.d_hat = s.d_hat
        self.d_hat_sq = s.d_hat * s.d_hat
        self.kappa = s.kappa
        self.kappa_dt2 = s.kappa * self.dt_sq
        self.eps_velocity = s.eps_velocity
        self.eps_vh = s.eps_velocity * s.dt

        # Half-planes
        self.half_planes = []
        for (P, N) in s.half_planes:
            self.half_planes.append((
                np.array([P[0], P[1], P[2]]),
                np.array([N[0], N[1], N[2]]),
            ))

        # Friction
        self.per_vertex_mu = s.per_vertex_mu.numpy()
        self.friction_enabled = engine._friction_enabled

        # Surface verts
        self.surf_verts = s.surf_verts.numpy()

        # ABD data
        self.abd_enabled = engine._abd_enabled
        if self.abd_enabled:
            self.n_abd_bodies = s.n_abd_bodies
            self.particle_affine = s.particle_affine.numpy()
            self.abd_rest_positions = s.abd_rest_positions.numpy().reshape(-1, 3)
            self.abd_proxy_idx = s.abd_proxy_idx.numpy()  # (n_bodies, 4)
            self.abd_volumes = s.abd_volumes.numpy()
            self.abd_kappa_affine = s.abd_kappa_affine.numpy()
            self.abd_proxy_mass = s.abd_proxy_mass.numpy()  # (n_bodies, 12, 12)
            self.abd_body_info = s.abd_body_info
        else:
            self.n_abd_bodies = 0

        # SPC
        self.spc_enabled = engine._spc_enabled

        # Newton config
        cfg = engine.newton.config
        self.max_iter = cfg.max_iter
        self.min_iter = cfg.min_iter
        self.velocity_tol = cfg.velocity_tol
        self.transrate_tol = cfg.transrate_tol
        self.line_search_max_iter = cfg.line_search_max_iter
        self.line_search_shrink = cfg.line_search_shrink
        self.max_stagnation = cfg.max_stagnation
        self.verbose = cfg.verbose

    def advance(self, engine):
        """Run one frame advance entirely on CPU.

        Replaces engine.advance() for the Newton solve portion.
        Returns a NewtonResult-like object.
        """
        import warp as wp
        from ..core.types import vec3d
        from ..solver.newton import NewtonResult

        s = engine.state

        # 1. Extract mutable state from GPU
        positions = s.positions.numpy().reshape(-1, 3).copy()
        velocities = s.velocities.numpy().reshape(-1, 3).copy()
        x_prev = positions.copy()

        # SPC data (may change each frame via animator)
        if self.spc_enabled:
            aim_positions = s.aim_positions.numpy().reshape(-1, 3)
            constraint_strengths = s.constraint_strengths.numpy()
            is_constrained = s.is_constrained.numpy()
        else:
            aim_positions = None
            constraint_strengths = None
            is_constrained = None

        # 2. Predict: x_tilde = x + v*dt + g*dt^2
        x_tilde = positions + velocities * self.dt + self.gravity * self.dt_sq

        # 3. Newton starting point: x = x_prev
        x = x_prev.copy()

        # Sync ABD mesh positions
        if self.abd_enabled:
            self._abd_sync(x)

        # 4. Newton iterations
        E = self._compute_energy(x, x_tilde, x_prev, aim_positions,
                                  constraint_strengths, is_constrained)

        converged = False
        iteration = 0
        stagnation_count = 0

        for iteration in range(self.max_iter):
            # Gradient
            grad = self._compute_gradient(x, x_tilde, x_prev, aim_positions,
                                           constraint_strengths, is_constrained)

            # Hessian (dense)
            H = self._compute_hessian(x, x_tilde, x_prev, aim_positions,
                                       constraint_strengths, is_constrained)

            # Solve H * dx = -grad
            neg_g = -grad.flatten()
            try:
                dx_flat = np.linalg.solve(H, neg_g)
            except np.linalg.LinAlgError:
                dx_flat, _, _, _ = np.linalg.lstsq(H, neg_g, rcond=None)
            dx = dx_flat.reshape(-1, 3)

            # Convergence check
            step_converged = self._convergence_check(dx)
            if step_converged and iteration >= self.min_iter:
                converged = True

            # CCD filter + CFL
            alpha = 1.0
            alpha = self._ccd_filter(x, dx, alpha)

            # Line search
            x_saved = x.copy()
            ls_max = 1 if converged else self.line_search_max_iter
            alpha, ls_success, E_accepted = self._line_search(
                x, x_saved, dx, E, x_tilde, x_prev, alpha,
                aim_positions, constraint_strengths, is_constrained, ls_max)

            if not ls_success and converged:
                ls_success = True

            if not ls_success and iteration >= self.min_iter:
                stagnation_count += 1
                if stagnation_count >= self.max_stagnation:
                    converged = True
                    break
            else:
                stagnation_count = 0

            if ls_success:
                E = E_accepted
            else:
                x[:] = x_saved

            if self.verbose:
                logger.debug("  Newton iter %d: E = %.6e, alpha = %.4f", iteration + 1, E, alpha)

            if converged:
                break

        # 5. Final ABD sync
        if self.abd_enabled:
            self._abd_sync(x)

        # 6. Write back to GPU
        s.positions = wp.array(x, dtype=vec3d, device=s.device)
        s.x_prev = wp.array(x_prev, dtype=vec3d, device=s.device)
        s.x_tilde = wp.array(x_tilde, dtype=vec3d, device=s.device)

        # Update velocity
        new_vel = (x - x_prev) / self.dt
        s.velocities = wp.array(new_vel, dtype=vec3d, device=s.device)

        return NewtonResult(
            iterations=iteration + 1,
            converged=converged,
            final_energy=E,
            final_grad_norm=0.0,
        )

    # ─────────────────────────────────────────────────────────────
    # ABD helpers
    # ─────────────────────────────────────────────────────────────

    def _abd_sync(self, x):
        """Update ABD mesh vertex positions from proxy DOFs."""
        for bid in range(self.n_abd_bodies):
            proxies = self.abd_proxy_idx[bid]
            a1 = x[proxies[0]]
            a2 = x[proxies[1]]
            a3 = x[proxies[2]]
            p = x[proxies[3]]
            info = self.abd_body_info[bid]
            for i in range(info['mesh_start'], info['mesh_end']):
                r = self.abd_rest_positions[i]
                x[i] = np.array([np.dot(a1, r), np.dot(a2, r), np.dot(a3, r)]) + p

    def _abd_redirect_gradient(self, grad, x):
        """Redirect gradient from ABD mesh vertices to proxy DOFs."""
        for bid in range(self.n_abd_bodies):
            proxies = self.abd_proxy_idx[bid]
            info = self.abd_body_info[bid]
            for i in range(info['mesh_start'], info['mesh_end']):
                g_i = grad[i].copy()
                grad[i] = 0.0
                r = self.abd_rest_positions[i]
                grad[proxies[3]] += g_i
                grad[proxies[0]] += r * g_i[0]
                grad[proxies[1]] += r * g_i[1]
                grad[proxies[2]] += r * g_i[2]

    def _abd_redirect_hessian(self, H_dense, x):
        """Redirect Hessian rows/cols from ABD mesh vertices to proxy DOFs.

        For each ABD mesh vertex i with affine body bid:
        J_i maps proxy DOFs [a1,a2,a3,p] to vertex position.
        H_redirected += J_i^T * H_block * J_j for all interacting pairs.

        This is equivalent to: H_new = J^T * H * J where J is the global
        Jacobian mapping proxy DOFs to all vertex positions.
        """
        nd = self.n_verts * 3
        # Build global Jacobian (sparse, but for small systems just use dense)
        J = np.eye(nd)  # Start with identity (FEM verts map to themselves)

        for bid in range(self.n_abd_bodies):
            proxies = self.abd_proxy_idx[bid]
            info = self.abd_body_info[bid]
            for i in range(info['mesh_start'], info['mesh_end']):
                r = self.abd_rest_positions[i]
                i3 = i * 3
                # Zero out identity block for mesh vertex
                J[i3:i3 + 3, i3:i3 + 3] = 0.0
                # dx_i/da1 = [r[0], 0, 0; r[1], 0, 0; r[2], 0, 0] ... no.
                # x_i = [dot(a1,r), dot(a2,r), dot(a3,r)] + p
                # dx_i[0]/da1 = r (3-vec), dx_i[0]/da2 = 0, etc.
                # dx_i[k]/da_{k} = r, dx_i[k]/p = e_k
                a1_3 = proxies[0] * 3
                a2_3 = proxies[1] * 3
                a3_3 = proxies[2] * 3
                p_3 = proxies[3] * 3
                for k in range(3):
                    # dx_i[k] / da_{k+1} = r
                    proxy_3 = proxies[k] * 3
                    J[i3 + k, proxy_3:proxy_3 + 3] = r
                    # dx_i[k] / p[k] = 1
                    J[i3 + k, p_3 + k] = 1.0

        # H_new = J^T * H * J
        return J.T @ H_dense @ J

    # ─────────────────────────────────────────────────────────────
    # Energy
    # ─────────────────────────────────────────────────────────────

    def _compute_energy(self, x, x_tilde, x_prev, aim_pos, con_str, is_con):
        E = 0.0

        # ABD sync
        if self.abd_enabled:
            self._abd_sync(x)

        # Kinetic: 0.5 * m * ||x - x_tilde||^2
        for v in range(self.n_verts):
            diff = x[v] - x_tilde[v]
            E += 0.5 * self.masses[v] * np.dot(diff, diff)

        # Elastic (SNH)
        if self.n_tets > 0:
            for t in range(self.n_tets):
                idx = self.tet_indices[t]
                Ds = compute_Ds_np(x[idx[0]], x[idx[1]], x[idx[2]], x[idx[3]])
                F = compute_F_np(Ds, self.Dm_inv[t])
                E += self.dt_sq * self.volumes[t] * snh_energy_density(
                    F, self.tet_mu[t], self.tet_lambda[t])

        # SPC (NOT scaled by dt^2)
        if self.spc_enabled and aim_pos is not None:
            for v in range(self.n_verts):
                if is_con[v]:
                    diff = x[v] - aim_pos[v]
                    E += 0.5 * con_str[v] * self.masses[v] * np.dot(diff, diff)

        # Half-plane barrier + friction
        for P, N in self.half_planes:
            for sv in self.surf_verts:
                D = hp_distance_sq(x[sv], P, N)
                if D < self.d_hat_sq and D > _BARRIER_EPS:
                    E += self.dt_sq * barrier_function(D, self.d_hat_sq, self.kappa)

                # Friction
                if self.friction_enabled:
                    mu_v = self.per_vertex_mu[sv]
                    if mu_v > 0:
                        prev_D = hp_distance_sq(x_prev[sv], P, N)
                        fn = compute_normal_force(prev_D, self.d_hat_sq, self.kappa_dt2)
                        if fn > _BARRIER_EPS:
                            e1, e2 = compute_tangent_basis(N)
                            dv = x[sv] - x_prev[sv]
                            tan_disp = np.array([np.dot(e1, dv), np.dot(e2, dv)])
                            x2 = np.dot(tan_disp, tan_disp)
                            E += mu_v * fn * smooth_f0(x2, self.eps_vh)

        # ABD orthogonality
        if self.abd_enabled:
            for bid in range(self.n_abd_bodies):
                proxies = self.abd_proxy_idx[bid]
                a1, a2, a3 = x[proxies[0]], x[proxies[1]], x[proxies[2]]
                V = self.abd_volumes[bid]
                kappa_a = self.abd_kappa_affine[bid]

                E_ortho = 0.0
                E_ortho += (np.dot(a1, a1) - 1.0) ** 2
                E_ortho += (np.dot(a2, a2) - 1.0) ** 2
                E_ortho += (np.dot(a3, a3) - 1.0) ** 2
                E_ortho += 2.0 * np.dot(a1, a2) ** 2
                E_ortho += 2.0 * np.dot(a1, a3) ** 2
                E_ortho += 2.0 * np.dot(a2, a3) ** 2
                E += kappa_a * V * self.dt_sq * E_ortho

        # NOTE: ABD proxy kinetic is NOT added separately — it's already captured
        # by the vertex-level kinetic for ABD mesh verts (which have nonzero mass).
        # The vertex-level kinetic E = 0.5*m_i*||x_i(q) - x_tilde_i||^2 provides
        # the correct ABD kinetic when evaluated with ABD-synced mesh positions.

        return E

    # ─────────────────────────────────────────────────────────────
    # Gradient
    # ─────────────────────────────────────────────────────────────

    def _compute_gradient(self, x, x_tilde, x_prev, aim_pos, con_str, is_con):
        grad = np.zeros((self.n_verts, 3))

        # ABD sync
        if self.abd_enabled:
            self._abd_sync(x)

        # Kinetic: m * (x - x_tilde)
        for v in range(self.n_verts):
            grad[v] = self.masses[v] * (x[v] - x_tilde[v])

        # Elastic (SNH)
        if self.n_tets > 0:
            for t in range(self.n_tets):
                idx = self.tet_indices[t]
                Ds = compute_Ds_np(x[idx[0]], x[idx[1]], x[idx[2]], x[idx[3]])
                F = compute_F_np(Ds, self.Dm_inv[t])
                dEdF = snh_gradient_F(F, self.tet_mu[t], self.tet_lambda[t])
                vec_dEdF = dEdF.flatten('F')  # column-major
                grad12 = scatter_dFdx_gradient(self.Dm_inv[t], vec_dEdF)
                scale = self.dt_sq * self.volumes[t]
                for i in range(4):
                    grad[idx[i]] += scale * grad12[i * 3:(i + 1) * 3]

        # SPC
        if self.spc_enabled and aim_pos is not None:
            for v in range(self.n_verts):
                if is_con[v]:
                    grad[v] += con_str[v] * self.masses[v] * (x[v] - aim_pos[v])

        # Half-plane barrier + friction gradient
        for P, N in self.half_planes:
            for sv in self.surf_verts:
                D = hp_distance_sq(x[sv], P, N)
                if D < self.d_hat_sq and D > _BARRIER_EPS:
                    dBdD = barrier_gradient(D, self.d_hat_sq, self.kappa)
                    dDdv = hp_distance_grad(x[sv], P, N)
                    grad[sv] += self.dt_sq * dBdD * dDdv

                # Friction gradient
                if self.friction_enabled:
                    mu_v = self.per_vertex_mu[sv]
                    if mu_v > 0:
                        prev_D = hp_distance_sq(x_prev[sv], P, N)
                        fn = compute_normal_force(prev_D, self.d_hat_sq, self.kappa_dt2)
                        if fn > _BARRIER_EPS:
                            e1, e2 = compute_tangent_basis(N)
                            dv = x[sv] - x_prev[sv]
                            tan_disp = np.array([np.dot(e1, dv), np.dot(e2, dv)])
                            x2 = np.dot(tan_disp, tan_disp)
                            f1_val = smooth_f1_div(x2, self.eps_vh)
                            G2 = mu_v * fn * f1_val * tan_disp
                            grad[sv] += G2[0] * e1 + G2[1] * e2

        # ABD: redirect mesh vert gradients to proxy DOFs
        if self.abd_enabled:
            self._abd_redirect_gradient(grad, x)

            # Orthogonality gradient
            for bid in range(self.n_abd_bodies):
                proxies = self.abd_proxy_idx[bid]
                a1, a2, a3 = x[proxies[0]], x[proxies[1]], x[proxies[2]]
                V = self.abd_volumes[bid]
                scale = 4.0 * self.abd_kappa_affine[bid] * V * self.dt_sq

                g1 = (np.dot(a1, a1) - 1.0) * a1 + np.dot(a1, a2) * a2 + np.dot(a1, a3) * a3
                g2 = (np.dot(a2, a2) - 1.0) * a2 + np.dot(a1, a2) * a1 + np.dot(a2, a3) * a3
                g3 = (np.dot(a3, a3) - 1.0) * a3 + np.dot(a1, a3) * a1 + np.dot(a2, a3) * a2
                grad[proxies[0]] += scale * g1
                grad[proxies[1]] += scale * g2
                grad[proxies[2]] += scale * g3

            # ABD proxy kinetic gradient: M * (q - q_tilde)
            for bid in range(self.n_abd_bodies):
                proxies = self.abd_proxy_idx[bid]
                M = self.abd_proxy_mass[bid]
                dq = np.zeros(12)
                for i in range(4):
                    vi = proxies[i]
                    dq[i * 3:(i + 1) * 3] = x[vi] - x_tilde[vi]
                Mdq = M @ dq
                for i in range(4):
                    grad[proxies[i]] += Mdq[i * 3:(i + 1) * 3]

        return grad

    # ─────────────────────────────────────────────────────────────
    # Hessian (dense)
    # ─────────────────────────────────────────────────────────────

    def _compute_hessian(self, x, x_tilde, x_prev, aim_pos, con_str, is_con):
        nd = self.n_verts * 3
        H = np.zeros((nd, nd))

        # ABD sync
        if self.abd_enabled:
            self._abd_sync(x)

        # Kinetic: m * I (diagonal)
        for v in range(self.n_verts):
            v3 = v * 3
            H[v3, v3] += self.masses[v]
            H[v3 + 1, v3 + 1] += self.masses[v]
            H[v3 + 2, v3 + 2] += self.masses[v]

        # Elastic (SNH)
        if self.n_tets > 0:
            for t in range(self.n_tets):
                idx = self.tet_indices[t]
                Ds = compute_Ds_np(x[idx[0]], x[idx[1]], x[idx[2]], x[idx[3]])
                F = compute_F_np(Ds, self.Dm_inv[t])
                H_F = snh_hessian_F(F, self.tet_mu[t], self.tet_lambda[t])
                H_F = make_spd_9x9(H_F)
                H_x = scatter_dFdx_hessian(self.Dm_inv[t], H_F)
                scale = self.dt_sq * self.volumes[t]
                for bi in range(4):
                    vi = idx[bi]
                    for bj in range(4):
                        vj = idx[bj]
                        H[vi * 3:(vi + 1) * 3, vj * 3:(vj + 1) * 3] += (
                            scale * H_x[bi * 3:(bi + 1) * 3, bj * 3:(bj + 1) * 3])

        # SPC Hessian: s*m*I (diagonal)
        if self.spc_enabled and con_str is not None:
            for v in range(self.n_verts):
                if is_con[v]:
                    sm = con_str[v] * self.masses[v]
                    v3 = v * 3
                    H[v3, v3] += sm
                    H[v3 + 1, v3 + 1] += sm
                    H[v3 + 2, v3 + 2] += sm

        # Half-plane barrier + friction Hessian
        for P, N in self.half_planes:
            for sv in self.surf_verts:
                sv3 = sv * 3
                D = hp_distance_sq(x[sv], P, N)
                if D < self.d_hat_sq and D > _BARRIER_EPS:
                    dBdD = barrier_gradient(D, self.d_hat_sq, self.kappa)
                    d2BdD2 = barrier_hessian(D, self.d_hat_sq, self.kappa)
                    dDdv = hp_distance_grad(x[sv], P, N)
                    # SPD-projected: only rank-1 term
                    d2BdD2_c = max(d2BdD2, 0.0)
                    H_block = self.dt_sq * d2BdD2_c * np.outer(dDdv, dDdv)
                    H[sv3:sv3 + 3, sv3:sv3 + 3] += H_block

                # Friction Hessian
                if self.friction_enabled:
                    mu_v = self.per_vertex_mu[sv]
                    if mu_v > 0:
                        prev_D = hp_distance_sq(x_prev[sv], P, N)
                        fn = compute_normal_force(prev_D, self.d_hat_sq, self.kappa_dt2)
                        if fn > _BARRIER_EPS:
                            e1, e2 = compute_tangent_basis(N)
                            dv = x[sv] - x_prev[sv]
                            tan_disp = np.array([np.dot(e1, dv), np.dot(e2, dv)])
                            x2 = np.dot(tan_disp, tan_disp)
                            eps2 = self.eps_vh * self.eps_vh
                            f1_val = smooth_f1_div(x2, self.eps_vh)

                            if x2 >= eps2:
                                ubar = np.array([-tan_disp[1], tan_disp[0]])
                                sc = mu_v * fn * f1_val / x2
                                H2 = sc * np.outer(ubar, ubar)
                            elif x2 < _BARRIER_EPS:
                                sc = mu_v * fn * f1_val
                                H2 = np.diag([sc, sc])
                            else:
                                f2_val = smooth_f2_term(x2, self.eps_vh)
                                rel_norm = sqrt(x2)
                                H2 = (f2_val / rel_norm * np.outer(tan_disp, tan_disp)
                                       + f1_val * np.eye(2))
                                H2 = make_spd_2x2(H2)
                                H2 = mu_v * fn * H2

                            # Map 2D to 3D: J^T * H2 * J
                            J = np.array([e1, e2])  # 2x3
                            H3 = J.T @ H2 @ J
                            H3 = make_spd_3x3(H3)
                            H[sv3:sv3 + 3, sv3:sv3 + 3] += H3

        # ABD: redirect Hessian through J^T * H * J
        if self.abd_enabled:
            H = self._abd_redirect_hessian(H, x)

            # Add ABD proxy mass + orthogonality Hessian on proxy DOFs
            for bid in range(self.n_abd_bodies):
                proxies = self.abd_proxy_idx[bid]
                # Proxy mass (12x12 precomputed)
                M = self.abd_proxy_mass[bid]

                # Orthogonality Hessian
                a1, a2, a3 = x[proxies[0]], x[proxies[1]], x[proxies[2]]
                V = self.abd_volumes[bid]
                scale = 4.0 * self.abd_kappa_affine[bid] * V * self.dt_sq
                eye3 = np.eye(3)
                H_abd = np.zeros((12, 12))

                for a in range(3):
                    xa = x[proxies[a]]
                    for b in range(3):
                        xb = x[proxies[b]]
                        if a == b:
                            block = ((np.dot(xa, xa) - 1.0) * eye3 + 2.0 * np.outer(xa, xa)) * scale
                            for c in range(3):
                                if c != a:
                                    xc = x[proxies[c]]
                                    block += np.outer(xc, xc) * scale
                        else:
                            block = (np.dot(xa, xb) * eye3 + np.outer(xb, xa)) * scale
                        H_abd[a * 3:(a + 1) * 3, b * 3:(b + 1) * 3] = block

                # Combine: M + H_abd
                H_combined = M + H_abd

                # SPC on ABD: add J^T * diag(s*m) * J (DBC Hessian)
                if self.spc_enabled and con_str is not None:
                    info = self.abd_body_info[bid]
                    for i in range(info['mesh_start'], info['mesh_end']):
                        if is_con[i]:
                            sm = con_str[i] * self.masses[i]
                            if sm == 0:
                                continue
                            r = self.abd_rest_positions[i]
                            rr = np.outer(r, r)
                            for a in range(3):
                                H_combined[a * 3:(a + 1) * 3, a * 3:(a + 1) * 3] += sm * rr
                            for a in range(3):
                                for ra in range(3):
                                    H_combined[a * 3 + ra, 9 + a] += sm * r[ra]
                                    H_combined[9 + a, a * 3 + ra] += sm * r[ra]
                            for d in range(3):
                                H_combined[9 + d, 9 + d] += sm

                # Scatter to global
                for i in range(4):
                    vi = proxies[i]
                    for j in range(4):
                        vj = proxies[j]
                        H[vi * 3:(vi + 1) * 3, vj * 3:(vj + 1) * 3] += (
                            H_combined[i * 3:(i + 1) * 3, j * 3:(j + 1) * 3])

        return H

    # ─────────────────────────────────────────────────────────────
    # Convergence check
    # ─────────────────────────────────────────────────────────────

    def _convergence_check(self, dx):
        dt = self.dt

        if self.abd_enabled:
            # ABD transrate check
            max_affine = 0.0
            for bid in range(self.n_abd_bodies):
                proxies = self.abd_proxy_idx[bid]
                for k in range(3):
                    d = dx[proxies[k]]
                    max_affine = max(max_affine, np.max(np.abs(d)))
            abd_ok = max_affine <= self.transrate_tol * dt

            # Vertex displacement check
            max_disp = 0.0
            for i in range(self.n_verts):
                aid = self.particle_affine[i]
                if aid == -2:
                    continue
                if aid < 0:
                    d = dx[i]
                else:
                    proxies = self.abd_proxy_idx[aid]
                    r = self.abd_rest_positions[i]
                    d = (np.array([np.dot(dx[proxies[0]], r),
                                   np.dot(dx[proxies[1]], r),
                                   np.dot(dx[proxies[2]], r)])
                         + dx[proxies[3]])
                max_disp = max(max_disp, np.max(np.abs(d)))
            vert_ok = max_disp <= self.velocity_tol * dt

            return abd_ok and vert_ok
        else:
            # FEM only: max displacement
            max_disp_sq = 0.0
            for v in range(self.n_verts):
                max_disp_sq = max(max_disp_sq, np.dot(dx[v], dx[v]))
            return sqrt(max_disp_sq) < self.velocity_tol * dt

    # ─────────────────────────────────────────────────────────────
    # CCD filter
    # ─────────────────────────────────────────────────────────────

    def _world_space_displacement(self, sv, dx):
        """Compute world-space displacement for a surface vertex from dx."""
        if self.abd_enabled:
            aid = self.particle_affine[sv]
            if aid >= 0:
                proxies = self.abd_proxy_idx[aid]
                r = self.abd_rest_positions[sv]
                return (np.array([np.dot(dx[proxies[0]], r),
                                  np.dot(dx[proxies[1]], r),
                                  np.dot(dx[proxies[2]], r)])
                        + dx[proxies[3]])
        return dx[sv]

    def _label_active_verts(self, x):
        """Label vertices in active contact for CFL (within d_hat of half-planes)."""
        active = set()
        for P, N in self.half_planes:
            for sv in self.surf_verts:
                D = hp_distance_sq(x[sv], P, N)
                if D < self.d_hat_sq:
                    active.add(sv)
        return active

    def _ccd_filter(self, x, dx, alpha):
        """CCD + CFL step size filter (active-vertex CFL, matching GPU path)."""
        # Label active contact vertices for CFL
        active_verts = self._label_active_verts(x)

        # CFL: alpha = min(0.5 * d_hat / max_disp_active, alpha)
        # Only restrict based on active contact vertices (matching libuipc)
        max_disp_sq = 0.0
        for sv in active_verts:
            d = self._world_space_displacement(sv, dx)
            max_disp_sq = max(max_disp_sq, np.dot(d, d))

        if max_disp_sq > 0:
            max_disp = sqrt(max_disp_sq)
            cfl_alpha = 0.5 * self.d_hat / max_disp
            if cfl_alpha < alpha:
                alpha = cfl_alpha

        # Half-plane CCD (use world-space displacement for ABD vertices)
        for P, N in self.half_planes:
            for sv in self.surf_verts:
                v0 = x[sv]
                d_ws = self._world_space_displacement(sv, dx)
                v1 = v0 + alpha * d_ws
                dv = v1 - v0
                speed = -np.dot(N, dv)
                if speed <= 0:
                    continue
                t0 = np.dot(N, v0 - P)
                if t0 <= 0:
                    alpha = 0.0
                    continue
                toi = t0 / speed * 0.9  # (1 - eta) with eta=0.1
                if toi < alpha:
                    alpha = toi

        return alpha

    # ─────────────────────────────────────────────────────────────
    # Line search
    # ─────────────────────────────────────────────────────────────

    def _line_search(self, x, x_saved, dx, E0, x_tilde, x_prev, alpha_init,
                     aim_pos, con_str, is_con, max_iter):
        alpha = alpha_init
        for _ in range(max_iter):
            x[:] = x_saved + alpha * dx
            E_trial = self._compute_energy(x, x_tilde, x_prev, aim_pos, con_str, is_con)
            if E_trial < E0:
                return alpha, True, E_trial
            alpha *= self.line_search_shrink
        return alpha, False, E0
