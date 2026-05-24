"""
Unified DOF layout for mixed ABD + FEM/cloth/rod systems.

Maps the global DOF vector to per-subsystem DOFs:
  - Free (non-fixed) ABD body i: 12 DOFs (3×4 proxy DOFs = affine + translation)
  - FEM/cloth/rod vertex j: 3 DOFs (xyz displacement)

Layout:  [free_body0(12), ..., free_body_{k-1}(12), v0(3), v1(3), ..., v_{m-1}(3)]
         |<---------- n_abd_dofs ------------>|  |<------- n_vert_dofs -------->|

Fixed ABD bodies are EXCLUDED from the DOF vector — they have no DOFs to solve.
This matches libuipc's reduced active DOF approach.

Reference: libuipc GlobalLinearSystem — DiagLinearSubsystem DOF ordering
"""

import logging
import numpy as np
import warp as wp

logger = logging.getLogger(__name__)


class UnifiedDofLayout:
    """Manages mapping between unified DOF vector and per-vertex/per-body DOFs."""

    def __init__(self, state, device: str = "cuda:0"):
        self.device = device

        # Extract from state
        n_verts = state.n_verts
        n_abd_bodies = getattr(state, 'n_abd_bodies', 0)
        particle_affine_np = state.particle_affine.numpy() if n_abd_bodies > 0 else np.full(n_verts, -1, dtype=np.int32)
        abd_proxy_idx_np = state.abd_proxy_idx.numpy() if n_abd_bodies > 0 else np.zeros((0, 4), dtype=np.int32)
        abd_is_fixed_np = state.abd_is_fixed.numpy() if n_abd_bodies > 0 else np.zeros(0, dtype=np.int32)

        self.n_abd_bodies_total = n_abd_bodies  # includes fixed
        self.n_verts = n_verts

        # --- Identify free (non-fixed) ABD bodies ---
        self.free_body_indices = np.where(abd_is_fixed_np == 0)[0].astype(np.int32) if n_abd_bodies > 0 else np.zeros(0, dtype=np.int32)
        self.n_abd_bodies = len(self.free_body_indices)  # only free bodies have DOFs

        # --- Identify free (non-ABD) vertices ---
        is_free_vert = (particle_affine_np == -1)
        self.free_vert_indices = np.where(is_free_vert)[0].astype(np.int32)
        self.n_free_verts = len(self.free_vert_indices)

        # --- DOF counts ---
        self.n_abd_dofs = self.n_abd_bodies * 12
        self.n_vert_dofs = self.n_free_verts * 3
        self.n_total_dofs = self.n_abd_dofs + self.n_vert_dofs

        # --- Build mappings ---
        # body_to_free_idx[b] = index into free_body_indices (-1 if fixed)
        self.body_to_free_idx = np.full(n_abd_bodies, -1, dtype=np.int32)
        for fi, bi in enumerate(self.free_body_indices):
            self.body_to_free_idx[bi] = fi

        # body_to_dof_offset[b] = offset into unified DOF vector for body b (-1 if fixed)
        self.body_to_dof_offset = np.full(n_abd_bodies, -1, dtype=np.int32)
        for fi, bi in enumerate(self.free_body_indices):
            self.body_to_dof_offset[bi] = fi * 12

        # vert_to_dof_offset[v] = offset into unified DOF vector for vertex v
        self.vert_to_dof_offset = np.full(n_verts, -1, dtype=np.int32)
        for i, vi in enumerate(self.free_vert_indices):
            self.vert_to_dof_offset[vi] = self.n_abd_dofs + i * 3

        # --- Fixed body mask (for all bodies) ---
        self.abd_is_fixed = abd_is_fixed_np.copy()

        # --- Upload GPU arrays ---
        self.free_body_indices_gpu = wp.array(self.free_body_indices, dtype=wp.int32, device=device)
        self.free_vert_indices_gpu = wp.array(self.free_vert_indices, dtype=wp.int32, device=device)
        self.vert_to_dof_offset_gpu = wp.array(self.vert_to_dof_offset, dtype=wp.int32, device=device)
        self.body_to_dof_offset_gpu = wp.array(self.body_to_dof_offset, dtype=wp.int32, device=device)
        self.body_to_free_idx_gpu = wp.array(self.body_to_free_idx, dtype=wp.int32, device=device)
        self.abd_is_fixed_gpu = wp.array(self.abd_is_fixed, dtype=wp.int32, device=device)

        # ABD proxy index (n_bodies_total, 4) — reuse from state
        if n_abd_bodies > 0:
            self.abd_proxy_idx_np = abd_proxy_idx_np
            self.abd_rest_positions_np = state.abd_rest_positions.numpy() if hasattr(state, 'abd_rest_positions') else None
        else:
            self.abd_proxy_idx_np = np.zeros((0, 4), dtype=np.int32)
            self.abd_rest_positions_np = None

    def describe(self):
        """Log DOF layout summary."""
        n_fixed = int(self.abd_is_fixed.sum()) if len(self.abd_is_fixed) > 0 else 0
        logger.info("Unified DOF Layout:")
        logger.info("  ABD bodies: %d free / %d total (%d DOFs)",
                    self.n_abd_bodies, self.n_abd_bodies_total, self.n_abd_dofs)
        logger.info("  Free vertices: %d (%d DOFs)", self.n_free_verts, self.n_vert_dofs)
        logger.info("  Total DOFs: %d", self.n_total_dofs)
        if n_fixed > 0:
            logger.info("  Fixed ABD bodies excluded: %d", n_fixed)
