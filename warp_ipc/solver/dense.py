"""
Dense direct solver for small systems.

For systems with < ~500 DOFs, assembling the Hessian as a dense numpy matrix
and solving via numpy.linalg.solve is dramatically faster than BSR + PCG:
- No BSR assembly overhead (bsr_set_from_triplets is expensive)
- Exact Newton directions (no iterative approximation error)
- CPU dense solve for 60x60 matrix takes ~0.01ms
"""

import logging
import os
import numpy as np
import warp as wp
from warp.sparse import BsrMatrix
from ..core.types import vec3d, mat33d

logger = logging.getLogger(__name__)


class DenseDirectSolver:
    """Dense direct solver: extract BSR to numpy, solve, copy back."""

    def __init__(self, n_verts: int, device: str = "cuda:0"):
        self.n_verts = n_verts
        self.n_dofs = n_verts * 3
        self.device = device

        # Pre-allocated buffers
        self._dx = wp.zeros(n_verts, dtype=vec3d, device=device)
        self._H_dense = np.zeros((self.n_dofs, self.n_dofs), dtype=np.float64)

        # Cached BSR structure (offsets/columns don't change)
        self._offsets_np = None
        self._columns_np = None

        # Probe buffers for extra_matvec
        self._probe_in = wp.zeros(n_verts, dtype=vec3d, device=device)
        self._probe_out = wp.zeros(n_verts, dtype=vec3d, device=device)

    def solve(
        self,
        A: BsrMatrix,
        b: wp.array,
        extra_matvec=None,
    ) -> wp.array:
        """Solve A*x = b using dense direct solve."""
        nd = self.n_dofs

        # Extract BSR to dense numpy matrix
        self._bsr_to_dense(A)
        H_dense = self._H_dense

        # Add extra_matvec contributions by probing
        if extra_matvec is not None:
            H_dense = H_dense + self._probe_matvec(extra_matvec)

        # Extract RHS
        b_np = b.numpy().reshape(nd)

        # DEBUG: print Hessian condition and eigenvalues
        if os.environ.get('WARP_IPC_DEBUG_DENSE'):
            evals = np.linalg.eigvalsh(H_dense)
            logger.debug("  [DenseSolver] H shape=%s, evals: min=%.4e, max=%.4e, cond=%.4e",
                         H_dense.shape, evals[0], evals[-1], evals[-1] / (abs(evals[0]) + 1e-30))
            logger.debug("  [DenseSolver] b norm=%.4e", np.linalg.norm(b_np))
            zero_evals = np.sum(np.abs(evals) < 1e-10)
            neg_evals = np.sum(evals < -1e-10)
            logger.debug("  [DenseSolver] zero_evals=%d, neg_evals=%d", zero_evals, neg_evals)

        # Solve H * dx = b using numpy (LAPACK)
        # Use lstsq for robustness against near-singular systems
        # (e.g. external_kinetic bodies have null modes in rotation DOFs)
        dx_np, _, _, _ = np.linalg.lstsq(H_dense, b_np, rcond=None)

        if os.environ.get('WARP_IPC_DEBUG_DENSE'):
            logger.debug("  [DenseSolver] dx norm=%.4e, max=%.4e",
                         np.linalg.norm(dx_np), np.max(np.abs(dx_np)))

        # Copy result to GPU
        self._dx = wp.array(dx_np.reshape(self.n_verts, 3), dtype=vec3d, device=self.device)
        return self._dx

    def _bsr_to_dense(self, A: BsrMatrix):
        """Extract BSR matrix to dense numpy array (in-place)."""
        H = self._H_dense
        H[:] = 0.0

        # Cache BSR structure
        if self._offsets_np is None:
            self._offsets_np = A.offsets.numpy()
            self._columns_np = A.columns.numpy()

        values = A.values.numpy()  # (nnz, 3, 3)
        offsets = self._offsets_np
        columns = self._columns_np

        for row in range(self.n_verts):
            r3 = row * 3
            for idx in range(offsets[row], offsets[row + 1]):
                c3 = columns[idx] * 3
                H[r3:r3 + 3, c3:c3 + 3] = values[idx]

    def _probe_matvec(self, extra_matvec) -> np.ndarray:
        """Build dense matrix from extra_matvec by probing with unit vectors."""
        n = self.n_verts
        nd = self.n_dofs
        H_extra = np.zeros((nd, nd), dtype=np.float64)

        for dof in range(nd):
            probe_np = np.zeros((n, 3), dtype=np.float64)
            probe_np[dof // 3, dof % 3] = 1.0
            self._probe_in = wp.array(probe_np, dtype=vec3d, device=self.device)
            self._probe_out.zero_()
            extra_matvec(self._probe_in, self._probe_out)
            H_extra[:, dof] = self._probe_out.numpy().reshape(nd)

        return H_extra
