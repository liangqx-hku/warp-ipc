"""
Unified PCG solver for mixed ABD + FEM/cloth/rod systems.

Operates on flat float64 DOF vectors:
  [body0(12), ..., body_{n-1}(12), v0(3), ..., v_{m-1}(3)]

Uses UnifiedOperator for matvec and UnifiedPreconditioner for preconditioning.
All PCG scalar arithmetic stays on GPU (zero CPU syncs during iteration),
matching libuipc's LinearPCG implementation.

Optimizations:
- Fused x/r update kernel (one launch instead of two)
- Fused beta+p update kernel (one launch instead of two)

Reference: libuipc src/backends/cuda/linear_system/linear_pcg.cu
"""

import warp as wp
from warp._src.context import runtime as _wp_runtime


def _native_dot_to_buf(a: wp.array, b: wp.array, out: wp.array):
    """Native Warp C++ double-precision inner product on GPU.

    Writes result to out[0]. No zero_() needed — overwrites the value.
    """
    _wp_runtime.core.wp_array_inner_double_device(
        a.ptr, b.ptr, out.ptr,
        len(a),
        wp.types.type_size_in_bytes(a.dtype),
        wp.types.type_size_in_bytes(b.dtype),
        wp.types.type_size(a.dtype),
    )


class UnifiedPCGSolver:
    """PCG solver for the unified DOF system.

    Interface:
        solver = UnifiedPCGSolver(n_total_dofs, device)
        x = solver.solve(operator, precond, b, tol, max_iter)

    operator: UnifiedOperator — provides matvec(x, y)
    precond: UnifiedPreconditioner — provides apply(r, z)
    b: wp.array(float64) — right-hand side in unified DOF space
    """

    def __init__(self, n_dofs: int, device: str = "cuda:0"):
        self.n_dofs = n_dofs
        self.device = device

        # Work arrays (flat float64)
        self.r = wp.zeros(n_dofs, dtype=wp.float64, device=device)
        self.z = wp.zeros(n_dofs, dtype=wp.float64, device=device)
        self.p = wp.zeros(n_dofs, dtype=wp.float64, device=device)
        self.Ap = wp.zeros(n_dofs, dtype=wp.float64, device=device)
        self.x = wp.zeros(n_dofs, dtype=wp.float64, device=device)

        # GPU-side scalar buffers (zero CPU sync during iteration)
        self._rz_old = wp.zeros(1, dtype=wp.float64, device=device)
        self._rz_new = wp.zeros(1, dtype=wp.float64, device=device)
        self._pAp = wp.zeros(1, dtype=wp.float64, device=device)
        self._alpha = wp.zeros(1, dtype=wp.float64, device=device)
        self._beta = wp.zeros(1, dtype=wp.float64, device=device)

        # Diagnostic
        self.last_iterations = 0

    def solve(
        self,
        operator,
        precond,
        b: wp.array,
        tol: float = 1e-4,
        max_iter: int = 1000,
        check_interval: int = 1,
    ) -> wp.array:
        """Solve A*x = b using PCG with GPU-side scalar arithmetic.

        Convergence criterion (matching libuipc LinearPCG):
            |r^T z| <= tol * |r0^T z0|

        Returns:
            x: solution vector (flat float64 DOF vector)
        """
        n = self.n_dofs

        # x = 0
        self.x.zero_()

        # r = b (since x0 = 0)
        wp.copy(self.r, b)

        # Check if b is near-zero (absolute tolerance)
        _native_dot_to_buf(b, b, self._pAp)
        b_norm_sq = float(self._pAp.numpy()[0])
        if b_norm_sq < 1e-20:
            self.last_iterations = 0
            return self.x

        # z = M^{-1} r
        precond.apply(self.r, self.z)

        # p = z
        wp.copy(self.p, self.z)

        # rz_old = r^T z
        _native_dot_to_buf(self.r, self.z, self._rz_old)
        abs_rz0 = abs(float(self._rz_old.numpy()[0]))
        if abs_rz0 < 1e-20:
            self.last_iterations = 0
            return self.x

        for k in range(max_iter):
            # Ap = A * p
            operator.matvec(self.p, self.Ap)

            # pAp = p^T Ap
            _native_dot_to_buf(self.p, self.Ap, self._pAp)

            # alpha = rz_old / pAp (on GPU)
            wp.launch(_div_scalar_kernel, dim=1,
                      inputs=[self._rz_old, self._pAp, self._alpha],
                      device=self.device)

            # FUSED: x += alpha * p, r -= alpha * Ap
            wp.launch(_fused_update_xr_kernel, dim=n,
                      inputs=[self.x, self.r, self.p, self.Ap, self._alpha],
                      device=self.device)

            # z = M^{-1} r
            precond.apply(self.r, self.z)

            # rz_new = r^T z
            _native_dot_to_buf(self.r, self.z, self._rz_new)

            # Check convergence: |rz_new| <= tol * |rz0| or |rz_new| < abs_tol
            if (k + 1) % check_interval == 0:
                rz_new_val = float(self._rz_new.numpy()[0])
                if abs(rz_new_val) <= tol * abs_rz0 or abs(rz_new_val) < 1e-20:
                    self.last_iterations = k + 1
                    return self.x

            # FUSED: beta = rz_new / rz_old; p = z + beta * p; rz_old = rz_new
            wp.launch(_fused_beta_p_kernel, dim=n,
                      inputs=[self.z, self.p, self._rz_new, self._rz_old],
                      device=self.device)
            # Swap rz_old = rz_new (single thread, after p-update reads rz_old)
            wp.launch(_swap_rz_kernel, dim=1,
                      inputs=[self._rz_new, self._rz_old],
                      device=self.device)

        self.last_iterations = max_iter
        return self.x


# ─── Warp Kernels ───

@wp.kernel
def _fused_update_xr_kernel(
    x: wp.array(dtype=wp.float64),
    r: wp.array(dtype=wp.float64),
    p: wp.array(dtype=wp.float64),
    Ap: wp.array(dtype=wp.float64),
    alpha: wp.array(dtype=wp.float64),
):
    """Fused: x += alpha * p, r -= alpha * Ap."""
    i = wp.tid()
    a = alpha[0]
    x[i] = x[i] + a * p[i]
    r[i] = r[i] - a * Ap[i]


@wp.kernel
def _fused_beta_p_kernel(
    z: wp.array(dtype=wp.float64),
    p: wp.array(dtype=wp.float64),
    rz_new: wp.array(dtype=wp.float64),
    rz_old: wp.array(dtype=wp.float64),
):
    """Fused: beta = rz_new/rz_old, p = z + beta * p."""
    i = wp.tid()
    denom = rz_old[0]
    if wp.abs(denom) < wp.float64(1.0e-30):
        p[i] = z[i]
    else:
        beta = rz_new[0] / denom
        p[i] = z[i] + beta * p[i]


@wp.kernel
def _swap_rz_kernel(
    rz_new: wp.array(dtype=wp.float64),
    rz_old: wp.array(dtype=wp.float64),
):
    """rz_old = rz_new."""
    rz_old[0] = rz_new[0]


@wp.kernel
def _div_scalar_kernel(
    a: wp.array(dtype=wp.float64),
    b: wp.array(dtype=wp.float64),
    result: wp.array(dtype=wp.float64),
):
    """result[0] = a[0] / b[0]."""
    denom = b[0]
    if wp.abs(denom) < wp.float64(1.0e-30):
        result[0] = wp.float64(0.0)
    else:
        result[0] = a[0] / denom
