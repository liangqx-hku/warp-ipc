"""
Preconditioned Conjugate Gradient (PCG) solver using Warp.

Uses a custom BSR matvec kernel specialized for 3x3 blocks
(replaces warp.sparse.bsr_mv for better performance).

GPU-only PCG with all scalar arithmetic on device (zero syncs during iteration).
Uses Warp's native C++ reduction for dot products (~3.6x faster than atomic_add).

Reference: LibUIPC src/backends/cuda/linear_system/linear_pcg.cu
"""

import warp as wp
from warp.sparse import BsrMatrix
from warp._src.context import runtime as _wp_runtime
from ..core.types import WP_FLOAT, vec3d, mat33d


def _native_dot_to_buf(a: wp.array, b: wp.array, out: wp.array):
    """Native Warp C++ double-precision inner product on GPU.

    Writes result to out[0]. No zero_() needed — overwrites the value.
    ~3.6x faster than atomic_add kernel for vec3d arrays.
    """
    _wp_runtime.core.wp_array_inner_double_device(
        a.ptr, b.ptr, out.ptr,
        len(a),
        wp.types.type_size_in_bytes(a.dtype),
        wp.types.type_size_in_bytes(b.dtype),
        wp.types.type_size(a.dtype),
    )


class PCGSolver:
    """PCG solver with block-diagonal Jacobi preconditioner."""

    def __init__(self, n_verts: int, device: str = "cuda:0"):
        self.n_verts = n_verts
        self.device = device

        # Work arrays
        self.r = wp.zeros(n_verts, dtype=vec3d, device=device)
        self.z = wp.zeros(n_verts, dtype=vec3d, device=device)
        self.p = wp.zeros(n_verts, dtype=vec3d, device=device)
        self.Ap = wp.zeros(n_verts, dtype=vec3d, device=device)
        self.x = wp.zeros(n_verts, dtype=vec3d, device=device)

        # Scalar reduction buffers
        self._dot_buf = wp.zeros(1, dtype=wp.float64, device=device)
        self._dot_buf2 = wp.zeros(1, dtype=wp.float64, device=device)

        # GPU-side scalar buffers for solve_fast (zero CPU readback)
        self._rz_old = wp.zeros(1, dtype=wp.float64, device=device)
        self._rz_new = wp.zeros(1, dtype=wp.float64, device=device)
        self._pAp = wp.zeros(1, dtype=wp.float64, device=device)
        self._alpha = wp.zeros(1, dtype=wp.float64, device=device)
        self._beta = wp.zeros(1, dtype=wp.float64, device=device)

    def solve(
        self,
        A: BsrMatrix,
        b: wp.array,
        x0: wp.array = None,
        precond_diag: wp.array = None,
        tol: float = 1e-6,
        max_iter: int = 1000,
        extra_matvec: "Callable[[wp.array, wp.array], None] | None" = None,
    ) -> wp.array:
        """Solve A*x = b using PCG (standard version with per-iter convergence checks)."""
        n = self.n_verts

        # Initialize x
        if x0 is not None:
            wp.copy(self.x, x0)
        else:
            self.x.zero_()

        # r = b - (A + extra)*x
        self._custom_matvec(A, self.x, self.Ap)
        if extra_matvec is not None:
            extra_matvec(self.x, self.Ap)
        # r = b - Ap
        wp.launch(_axpy_kernel, dim=n, inputs=[b, self.Ap, -1.0, self.r], device=self.device)

        # Compute initial residual norm
        b_norm_sq = self._dot(b, b)
        if b_norm_sq < 1e-30:
            return self.x

        r_norm_sq = self._dot(self.r, self.r)
        if r_norm_sq / b_norm_sq < tol * tol:
            return self.x

        # z = M^{-1} r
        self._apply_precond(self.r, self.z, precond_diag)

        # p = z
        wp.copy(self.p, self.z)

        # rz = r^T z
        rz_old = self._dot(self.r, self.z)

        for k in range(max_iter):
            # Ap = A * p + extra contributions
            self._custom_matvec(A, self.p, self.Ap)
            if extra_matvec is not None:
                extra_matvec(self.p, self.Ap)

            # alpha = rz_old / (p^T Ap)
            pAp = self._dot(self.p, self.Ap)
            if abs(pAp) < 1e-30:
                break
            alpha = rz_old / pAp

            # x = x + alpha * p
            wp.launch(_axpy_kernel, dim=n, inputs=[self.x, self.p, alpha, self.x], device=self.device)

            # r = r - alpha * Ap
            wp.launch(_axpy_kernel, dim=n, inputs=[self.r, self.Ap, -alpha, self.r], device=self.device)

            # Check convergence
            r_norm_sq = self._dot(self.r, self.r)
            if r_norm_sq / b_norm_sq < tol * tol:
                break

            # z = M^{-1} r
            self._apply_precond(self.r, self.z, precond_diag)

            # beta = (r^T z) / rz_old
            rz_new = self._dot(self.r, self.z)
            if abs(rz_old) < 1e-30:
                break
            beta = rz_new / rz_old

            # p = z + beta * p
            wp.launch(_axpy_kernel, dim=n, inputs=[self.z, self.p, beta, self.p], device=self.device)

            rz_old = rz_new

        return self.x

    def solve_fast(
        self,
        A: BsrMatrix,
        b: wp.array,
        precond_diag: wp.array = None,
        tol: float = 1e-4,
        max_iter: int = 1000,
        check_interval: int = 1,
        extra_matvec: "Callable[[wp.array, wp.array], None] | None" = None,
        precond_fn: "Callable[[wp.array, wp.array], None] | None" = None,
    ) -> wp.array:
        """Solve A*x = b using PCG with GPU-side scalar arithmetic.

        Convergence criterion matches libuipc LinearPCG (linear_pcg.cu line 227):
            |r^T z| <= tol * |r0^T z0|
        where tol defaults to 1e-4 (libuipc linear_pcg.h: global_tol_rate=1e-4).

        Checked every `check_interval` iterations (1 GPU->CPU sync per check).
        All PCG scalar operations (alpha, beta, rz) stay on device.

        If precond_fn is provided, it overrides precond_diag for preconditioning.
        precond_fn(r, z) should compute z = M^{-1} r.
        """
        n = self.n_verts

        # Select preconditioner
        if precond_fn is not None:
            apply_precond = precond_fn
        else:
            apply_precond = lambda r, z: self._apply_precond(r, z, precond_diag)

        # x = 0
        self.x.zero_()

        # r = b (since x0 = 0, skip initial A*x)
        wp.copy(self.r, b)

        # Compute b_norm_sq for early exit check
        b_norm_sq = self._dot(b, b)
        if b_norm_sq < 1e-30:
            return self.x

        # z = M^{-1} r
        apply_precond(self.r, self.z)

        # p = z
        wp.copy(self.p, self.z)

        # rz_old = r^T z (on GPU, native reduction)
        _native_dot_to_buf(self.r, self.z, self._rz_old)

        # Read rz0 for convergence check (ONE sync, matching libuipc)
        abs_rz0 = abs(float(self._rz_old.numpy()[0]))
        if abs_rz0 == 0.0:
            return self.x

        # Check if using fixed-iteration mode (no convergence checks, no GPU syncs)
        fixed_iters = getattr(self, 'fixed_iters', 0)
        if fixed_iters > 0:
            for k in range(fixed_iters):
                self._custom_matvec(A, self.p, self.Ap)
                if extra_matvec is not None:
                    extra_matvec(self.p, self.Ap)
                _native_dot_to_buf(self.p, self.Ap, self._pAp)
                wp.launch(_div_scalar_kernel, dim=1,
                          inputs=[self._rz_old, self._pAp, self._alpha], device=self.device)
                wp.launch(_axpy_arr_kernel, dim=n,
                          inputs=[self.x, self.p, self._alpha, self.x], device=self.device)
                wp.launch(_axpy_neg_arr_kernel, dim=n,
                          inputs=[self.r, self.Ap, self._alpha, self.r], device=self.device)
                apply_precond(self.r, self.z)
                _native_dot_to_buf(self.r, self.z, self._rz_new)
                wp.launch(_div_and_swap_kernel, dim=1,
                          inputs=[self._rz_new, self._rz_old, self._beta], device=self.device)
                wp.launch(_axpy_arr_kernel, dim=n,
                          inputs=[self.z, self.p, self._beta, self.p], device=self.device)
            self.last_iterations = fixed_iters
            return self.x

        for k in range(max_iter):
            # Ap = A*p + extra (custom matvec)
            self._custom_matvec(A, self.p, self.Ap)
            if extra_matvec is not None:
                extra_matvec(self.p, self.Ap)

            # pAp = p^T Ap (on GPU, native reduction)
            _native_dot_to_buf(self.p, self.Ap, self._pAp)

            # alpha = rz_old / pAp (on GPU)
            wp.launch(_div_scalar_kernel, dim=1,
                      inputs=[self._rz_old, self._pAp, self._alpha], device=self.device)

            # x += alpha * p (alpha from GPU array)
            wp.launch(_axpy_arr_kernel, dim=n,
                      inputs=[self.x, self.p, self._alpha, self.x], device=self.device)

            # r -= alpha * Ap
            wp.launch(_axpy_neg_arr_kernel, dim=n,
                      inputs=[self.r, self.Ap, self._alpha, self.r], device=self.device)

            # z = M^{-1} r
            apply_precond(self.r, self.z)

            # rz_new = r^T z (on GPU, native reduction)
            _native_dot_to_buf(self.r, self.z, self._rz_new)

            # Check convergence periodically: |rz_new| <= tol * |rz0|
            # Matches libuipc LinearPCG (linear_pcg.cu line 227)
            if (k + 1) % check_interval == 0:
                rz_new = float(self._rz_new.numpy()[0])
                if abs(rz_new) <= tol * abs_rz0:
                    break

            # beta = rz_new / rz_old; rz_old = rz_new (on GPU)
            wp.launch(_div_and_swap_kernel, dim=1,
                      inputs=[self._rz_new, self._rz_old, self._beta], device=self.device)

            # p = z + beta * p (beta from GPU array)
            wp.launch(_axpy_arr_kernel, dim=n,
                      inputs=[self.z, self.p, self._beta, self.p], device=self.device)

        self.last_iterations = k + 1
        return self.x

    def _custom_matvec(self, A: BsrMatrix, x: wp.array, y: wp.array):
        """Custom BSR matvec: y = A * x. Specialized for 3x3 blocks."""
        wp.launch(
            _bsr_matvec_3x3_kernel, dim=self.n_verts,
            inputs=[A.offsets, A.columns, A.values, x, y],
            device=self.device,
        )

    def _dot(self, a: wp.array, b: wp.array) -> float:
        """Compute dot product of two vec3d arrays (GPU->CPU sync).

        Uses Warp's native C++ reduction (~3.6x faster than atomic_add).
        """
        _native_dot_to_buf(a, b, self._dot_buf)
        return self._dot_buf.numpy()[0]

    def _apply_precond(self, r: wp.array, z: wp.array, precond_diag: wp.array):
        """Apply block-diagonal preconditioner: z = M^{-1} r."""
        if precond_diag is not None:
            wp.launch(
                _apply_block_jacobi_kernel, dim=self.n_verts,
                inputs=[r, precond_diag, z],
                device=self.device,
            )
        else:
            wp.copy(z, r)


# ─────────────────────────────────────────────────────────────
# Kernels
# ─────────────────────────────────────────────────────────────

@wp.kernel
def _bsr_matvec_3x3_kernel(
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat33d),
    x: wp.array(dtype=vec3d),
    y: wp.array(dtype=vec3d),
):
    """Custom BSR matvec: y = A*x. Specialized for mat33d blocks.

    Each thread handles one row. Overwrites y (does not accumulate).
    """
    row = wp.tid()
    result = vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    start = offsets[row]
    end = offsets[row + 1]
    for idx in range(start, end):
        col = columns[idx]
        M = values[idx]
        v = x[col]
        # Manual 3x3 * 3x1 for clarity (warp may optimize M * v anyway)
        result = result + vec3d(
            M[0, 0] * v[0] + M[0, 1] * v[1] + M[0, 2] * v[2],
            M[1, 0] * v[0] + M[1, 1] * v[1] + M[1, 2] * v[2],
            M[2, 0] * v[0] + M[2, 1] * v[1] + M[2, 2] * v[2],
        )
    y[row] = result


@wp.kernel
def _dot_kernel(
    a: wp.array(dtype=vec3d),
    b: wp.array(dtype=vec3d),
    result: wp.array(dtype=wp.float64),
):
    vid = wp.tid()
    wp.atomic_add(result, 0, wp.dot(a[vid], b[vid]))


@wp.kernel
def _axpy_kernel(
    x: wp.array(dtype=vec3d),
    y: wp.array(dtype=vec3d),
    alpha: wp.float64,
    out: wp.array(dtype=vec3d),
):
    """out = x + alpha * y."""
    vid = wp.tid()
    out[vid] = x[vid] + alpha * y[vid]


@wp.kernel
def _axpy_arr_kernel(
    x: wp.array(dtype=vec3d),
    y: wp.array(dtype=vec3d),
    alpha_arr: wp.array(dtype=wp.float64),
    out: wp.array(dtype=vec3d),
):
    """out = x + alpha_arr[0] * y. Scalar read from GPU array (no CPU sync)."""
    vid = wp.tid()
    out[vid] = x[vid] + alpha_arr[0] * y[vid]


@wp.kernel
def _axpy_neg_arr_kernel(
    x: wp.array(dtype=vec3d),
    y: wp.array(dtype=vec3d),
    alpha_arr: wp.array(dtype=wp.float64),
    out: wp.array(dtype=vec3d),
):
    """out = x - alpha_arr[0] * y. Scalar read from GPU array (no CPU sync)."""
    vid = wp.tid()
    out[vid] = x[vid] - alpha_arr[0] * y[vid]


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


@wp.kernel
def _div_and_swap_kernel(
    rz_new: wp.array(dtype=wp.float64),
    rz_old: wp.array(dtype=wp.float64),
    beta: wp.array(dtype=wp.float64),
):
    """beta[0] = rz_new[0] / rz_old[0]; rz_old[0] = rz_new[0]."""
    denom = rz_old[0]
    if wp.abs(denom) < wp.float64(1.0e-30):
        beta[0] = wp.float64(0.0)
    else:
        beta[0] = rz_new[0] / denom
    rz_old[0] = rz_new[0]


@wp.kernel
def _apply_block_jacobi_kernel(
    r: wp.array(dtype=vec3d),
    diag: wp.array(dtype=mat33d),
    z: wp.array(dtype=vec3d),
):
    """z = diag^{-1} * r (block-diagonal Jacobi preconditioner)."""
    vid = wp.tid()
    D = diag[vid]
    rv = r[vid]
    # Safety: skip zero diagonal blocks (e.g. ABD mesh verts with no DOF)
    det = wp.determinant(D)
    if wp.abs(det) < wp.float64(1.0e-30):
        z[vid] = vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        return
    D_inv = wp.inverse(D)
    z[vid] = D_inv * rv

