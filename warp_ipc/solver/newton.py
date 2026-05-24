"""
Newton's method for the incremental potential minimization.

Host-side loop calling GPU kernels for energy, gradient, Hessian.
Reference: LibUIPC src/backends/cuda/engine/sim_engine_do_advance.cu
"""

import logging
import numpy as np
import warp as wp
from typing import Callable, Optional
from dataclasses import dataclass
from ..core.types import WP_FLOAT, vec3d
from ..kernels.kinetic import axpy_kernel, copy_positions_kernel

logger = logging.getLogger(__name__)


@dataclass
class NewtonConfig:
    max_iter: int = 100
    min_iter: int = 1
    tol_grad: float = 1e-6
    tol_dx: float = 1e-8
    velocity_tol: float = 0.05      # libuipc default: max vertex displacement / dt
    transrate_tol: float = 0.1      # libuipc default: max ABD proxy affine DOF change / dt
    line_search_max_iter: int = 8
    line_search_shrink: float = 0.5
    ccd_tol: float = 1.0             # libuipc default: Newton won't converge if ccd_alpha < this
    max_stagnation: int = 8           # consecutive stagnation iters before giving up
    skip_line_search: bool = False    # skip backtracking, just apply CCD-filtered step
    skip_cfl: bool = False            # skip CFL (rely on CCD + line search for safety)
    verbose: bool = False


@dataclass
class NewtonResult:
    iterations: int
    converged: bool
    final_energy: float
    final_grad_norm: float


class NewtonSolver:
    """Newton solver with PCG linear solve and backtracking line search."""

    def __init__(self, n_verts: int, config: NewtonConfig = None, device: str = "cuda:0"):
        self.n_verts = n_verts
        self.config = config or NewtonConfig()
        self.device = device

        # Work buffers
        self._x_trial = wp.zeros(n_verts, dtype=vec3d, device=device)
        self._dx = wp.zeros(n_verts, dtype=vec3d, device=device)
        self._neg_grad = wp.zeros(n_verts, dtype=vec3d, device=device)
        self._dot_buf = wp.zeros(1, dtype=wp.float64, device=device)
        # Saved positions for line search restore
        self._x_saved = wp.zeros(n_verts, dtype=vec3d, device=device)
        # Saved positions for stagnation detection (separate from line search)
        self._x_prev_iter = wp.zeros(n_verts, dtype=vec3d, device=device)

    def solve(
        self,
        x_start: wp.array,
        positions: wp.array,
        energy_fn: Callable,
        gradient_fn: Callable,
        hessian_solve_fn: Callable,
        filter_fn: Optional[Callable] = None,
        convergence_check_fn: Optional[Callable] = None,
        dt: float = 0.01,
        candidates_rebuild: bool = True,
    ) -> NewtonResult:
        """Run Newton iterations.

        Args:
            x_start: Starting positions (libuipc uses x_prev, not x_tilde)
            positions: Current positions array (will be modified in place)
            energy_fn: () -> float, computes total energy at current positions
            gradient_fn: () -> wp.array(vec3d), computes gradient
            hessian_solve_fn: (neg_g) -> wp.array(vec3d), solves H*dx = neg_g
            filter_fn: Optional (positions, dx, alpha) -> alpha, CCD filter
            convergence_check_fn: Optional (dx) -> bool, custom convergence check.
                Matches libuipc's dual-tolerance: ABDToleranceChecker (transrate_tol)
                + MaxTranslationChecker (velocity_tol). Returns True if converged.
            dt: Time step size

        Returns:
            NewtonResult
        """
        cfg = self.config
        n = self.n_verts

        # Initialize from x_start (libuipc starts Newton from x_prev)
        wp.copy(positions, x_start)

        E = energy_fn()
        if cfg.verbose:
            logger.debug("  Newton iter 0: E = %.6e", E)

        converged = False
        iteration = 0
        grad_norm = 0.0
        ccd_alpha = 1.0  # Track CCD alpha for convergence check
        # Track actual position change for stagnation detection.
        # libuipc's PCG converges well so displacement check works.
        # Our matrix-free PCG gives noisy dx, so displacement check may
        # never pass. We detect stagnation via actual position change.
        no_progress_count = 0

        for iteration in range(cfg.max_iter):
            # Save positions BEFORE this iteration to measure actual change
            wp.copy(self._x_prev_iter, positions)

            # Compute gradient (may rebuild contact candidates)
            grad = gradient_fn()

            # Negate gradient for RHS
            wp.launch(
                _negate_kernel, dim=n,
                inputs=[grad, self._neg_grad],
                device=self.device,
            )

            # Solve H * dx = -g
            dx = hessian_solve_fn(self._neg_grad)

            # Check step convergence (libuipc line 352: check BEFORE line search)
            # libuipc convergence_check() uses ccd_alpha from the PREVIOUS iteration
            # (because filter_toi runs AFTER convergence_check in the same Newton iter).
            # So we check ccd_alpha here BEFORE updating it with current CCD.
            if convergence_check_fn is not None:
                step_converged = convergence_check_fn(dx)
            else:
                dx_max = self._compute_max_displacement(dx)
                step_converged = dx_max < cfg.velocity_tol * dt
                if cfg.verbose and iteration >= 1:
                    logger.debug("    dx_max=%.6e, tol=%.6e", dx_max, cfg.velocity_tol * dt)
            # CCD check uses PREVIOUS iteration's ccd_alpha (matching libuipc)
            if cfg.verbose and step_converged:
                logger.debug("    step_converged=True, prev_ccd_alpha=%.6e, ccd_tol=%.6e",
                             ccd_alpha, cfg.ccd_tol)
            if step_converged and ccd_alpha < cfg.ccd_tol:
                step_converged = False
                if cfg.verbose:
                    logger.debug("    prev CCD alpha %.4f < ccd_tol %.6e, overriding convergence",
                                 ccd_alpha, cfg.ccd_tol)
            if step_converged and iteration >= cfg.min_iter:
                converged = True
                if cfg.verbose:
                    logger.debug("  Newton converged: step check passed")
                # Don't break yet — run line search to finalize position
                # (matching libuipc lines 352-416)

            # CCD filter (updates ccd_alpha for NEXT iteration's convergence check)
            alpha = 1.0
            if filter_fn is not None:
                alpha = filter_fn(positions, dx, alpha)
            ccd_alpha = alpha  # Track for NEXT iteration's convergence check
            if cfg.verbose:
                logger.debug("    CCD filter alpha=%.6e", alpha)

            if cfg.skip_line_search:
                # Apply CCD-filtered step directly (no energy evaluation needed)
                wp.launch(
                    axpy_kernel, dim=n,
                    inputs=[positions, dx, alpha, positions],
                    device=self.device,
                )
                E = 0.0  # Energy not tracked in skip mode
            else:
                # Recompute E0 fresh before line search when gradient_fn may have
                # rebuilt contact candidates (changing the energy landscape).
                if candidates_rebuild:
                    E = energy_fn()

                # _x_saved was set above for stagnation check; line search needs
                # its own copy. Re-save here since gradient_fn may have changed
                # positions (ABD sync etc).
                wp.copy(self._x_saved, positions)

                # When already converged, limit line search to 1 trial
                # (libuipc line 390: "if(converged) break;" after first eval)
                ls_max = 1 if converged else cfg.line_search_max_iter

                alpha, ls_success, E_accepted = self._backtracking_line_search(
                    positions, dx, E, energy_fn, alpha, cfg.line_search_shrink,
                    ls_max,
                )

                # libuipc line 390: when converged, accept step regardless
                if not ls_success and converged:
                    ls_success = True

                if ls_success:
                    E = E_accepted
                else:
                    # Line search failed: positions are at x_saved + last_alpha * dx
                    # (set by the last trial in _backtracking_line_search).
                    # libuipc does the same: leaves x at the last trial position.
                    E = energy_fn()
                    if cfg.verbose:
                        logger.debug("    LS failed: alpha=%.6e", alpha)

            # Stagnation detection: measure actual position change this iteration.
            # Two tiers:
            # Tier 1: positions stagnant AND no CCD activity → converge quickly
            # Tier 2: positions stagnant for 3x longer → converge regardless of CCD
            #   This handles GPU non-determinism where CCD alpha stays < 1.0
            #   even though bodies have reached equilibrium.
            # NOTE: libuipc has NO stagnation detection — it runs to max_iter.
            if not cfg.skip_line_search and iteration >= cfg.min_iter:
                actual_disp = self._compute_max_pos_change(positions, self._x_prev_iter)
                if actual_disp < cfg.velocity_tol * dt * 0.1:
                    no_progress_count += 1
                else:
                    no_progress_count = 0
                # Tier 1: CCD-gated (quick exit when not in contact)
                if no_progress_count >= cfg.max_stagnation and ccd_alpha >= cfg.ccd_tol:
                    converged = True
                    if cfg.verbose:
                        logger.debug("  Newton converged: position stagnation (%dx, disp=%.6e)",
                                     no_progress_count, actual_disp)
                # Tier 2: unconditional (prevent infinite loop during contact)
                elif no_progress_count >= cfg.max_stagnation * 3:
                    converged = True
                    if cfg.verbose:
                        logger.debug("  Newton converged: prolonged stagnation (%dx, disp=%.6e, ccd_alpha=%.4f)",
                                     no_progress_count, actual_disp, ccd_alpha)

            if cfg.verbose:
                logger.debug("  Newton iter %d: E = %.6e, alpha = %.4f", iteration + 1, E, alpha)

            # libuipc line 414: break AFTER line search + position update
            if converged:
                break

        return NewtonResult(
            iterations=iteration + 1,
            converged=converged,
            final_energy=E,
            final_grad_norm=grad_norm,
        )

    def _backtracking_line_search(
        self,
        x: wp.array,
        dx: wp.array,
        E0: float,
        energy_fn: Callable,
        alpha_init: float,
        shrink: float,
        max_iter: int,
    ) -> tuple:
        """Backtracking line search: find alpha s.t. E(x + alpha*dx) < E0.

        Modifies x in place to trial positions for energy evaluation.
        Caller is responsible for saving/restoring x.

        Returns (alpha, success, E_trial) where success indicates energy decreased.
        """
        alpha = alpha_init
        n = self.n_verts

        for _ in range(max_iter):
            # x = x_saved + alpha * dx (x was saved by caller)
            wp.launch(
                axpy_kernel, dim=n,
                inputs=[self._x_saved, dx, alpha, x],
                device=self.device,
            )

            E_trial = energy_fn()

            if E_trial <= E0:
                return alpha, True, E_trial
            alpha *= shrink

        # Backtracking failed to find energy decrease.
        return alpha, False, E0

    def _compute_norm(self, v: wp.array) -> float:
        """Compute ||v||_2 for vec3d array."""
        self._dot_buf.zero_()
        wp.launch(
            _dot_self_kernel, dim=self.n_verts,
            inputs=[v, self._dot_buf],
            device=self.device,
        )
        return float(np.sqrt(self._dot_buf.numpy()[0]))

    def _compute_max_pos_change(self, x_new: wp.array, x_old: wp.array) -> float:
        """Compute max absolute per-component position change (L-inf).

        Matches libuipc compute_axis_max_displacement().
        """
        self._dot_buf.zero_()
        wp.launch(
            _max_pos_change_kernel, dim=self.n_verts,
            inputs=[x_new, x_old, self._dot_buf],
            device=self.device,
        )
        return float(self._dot_buf.numpy()[0])

    def _compute_max_displacement(self, dx: wp.array) -> float:
        """Compute max absolute per-component displacement (L-inf).

        Matches libuipc compute_axis_max_displacement().
        """
        self._dot_buf.zero_()
        wp.launch(
            _max_displacement_kernel, dim=self.n_verts,
            inputs=[dx, self._dot_buf],
            device=self.device,
        )
        return float(self._dot_buf.numpy()[0])


@wp.kernel
def _negate_kernel(
    src: wp.array(dtype=vec3d),
    dst: wp.array(dtype=vec3d),
):
    vid = wp.tid()
    dst[vid] = -src[vid]


@wp.kernel
def _dot_self_kernel(
    v: wp.array(dtype=vec3d),
    result: wp.array(dtype=wp.float64),
):
    vid = wp.tid()
    wp.atomic_add(result, 0, wp.dot(v[vid], v[vid]))


@wp.kernel
def _max_pos_change_kernel(
    x_new: wp.array(dtype=vec3d),
    x_old: wp.array(dtype=vec3d),
    result: wp.array(dtype=wp.float64),
):
    """Max absolute per-component position change (L-inf norm).

    Matches libuipc compute_axis_max_displacement(): reduces over all
    scalar x/y/z components across all vertices.
    """
    vid = wp.tid()
    diff = x_new[vid] - x_old[vid]
    ax = wp.abs(diff[0])
    ay = wp.abs(diff[1])
    az = wp.abs(diff[2])
    m = wp.max(ax, wp.max(ay, az))
    wp.atomic_max(result, 0, m)


@wp.kernel
def _max_displacement_kernel(
    dx: wp.array(dtype=vec3d),
    result: wp.array(dtype=wp.float64),
):
    """Max absolute per-component displacement (L-inf norm).

    Matches libuipc compute_axis_max_displacement(): reduces over all
    scalar x/y/z components across all vertices.
    """
    vid = wp.tid()
    v = dx[vid]
    ax = wp.abs(v[0])
    ay = wp.abs(v[1])
    az = wp.abs(v[2])
    m = wp.max(ax, wp.max(ay, az))
    wp.atomic_max(result, 0, m)
