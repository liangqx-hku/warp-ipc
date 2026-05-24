"""
Mesh-mesh contact and friction mixin.
"""

import warp as wp
import numpy as np
from ..core.types import vec3d, vec3i, vec4i, mat33d
from ..kernels.kinetic import axpy_kernel
from ..kernels.abd import abd_zero_non_abd_kernel
from ..kernels.mesh_contact import (
    eval_pt_distances_kernel, eval_ee_distances_kernel,
    eval_pe_distances_kernel, eval_pp_distances_kernel,
    eval_pt_barrier_energy_kernel, eval_pt_barrier_gradient_kernel,
    pt_barrier_hessian_matvec_kernel,
    eval_ee_barrier_energy_kernel, eval_ee_barrier_gradient_kernel,
    ee_barrier_hessian_matvec_kernel,
    eval_pe_barrier_energy_kernel, eval_pe_barrier_gradient_kernel,
    pe_barrier_hessian_matvec_kernel,
    eval_pp_barrier_energy_kernel, eval_pp_barrier_gradient_kernel,
    pp_barrier_hessian_matvec_kernel,
    pt_barrier_precompute_kernel, pt_barrier_cached_matvec_kernel,
    ee_barrier_precompute_kernel, ee_barrier_cached_matvec_kernel,
    pe_barrier_precompute_kernel, pe_barrier_cached_matvec_kernel,
    pp_barrier_precompute_kernel, pp_barrier_cached_matvec_kernel,
    pt_barrier_abd_fused_matvec_kernel, ee_barrier_abd_fused_matvec_kernel,
    pe_barrier_abd_fused_matvec_kernel, pp_barrier_abd_fused_matvec_kernel,
)
from ..kernels.mesh_friction import (
    eval_pt_friction_energy_kernel, eval_pt_friction_gradient_kernel,
    pt_friction_hessian_matvec_kernel,
    eval_ee_friction_energy_kernel, eval_ee_friction_gradient_kernel,
    ee_friction_hessian_matvec_kernel,
    eval_pe_friction_energy_kernel, eval_pe_friction_gradient_kernel,
    pe_friction_hessian_matvec_kernel,
    eval_pp_friction_energy_kernel, eval_pp_friction_gradient_kernel,
    pp_friction_hessian_matvec_kernel,
    pt_friction_precompute_kernel, ee_friction_precompute_kernel,
    pe_friction_precompute_kernel, pp_friction_precompute_kernel,
)
from ..kernels.abd import (
    abd_update_all_mesh_positions_kernel,
    abd_redirect_all_gradient_kernel,
    abd_zero_fixed_gradient_kernel,
)
from ._kernels import _sum_to_accum_kernel

class MeshContactMixin:
    """Mixin: Mesh-mesh contact and friction mixin."""

    def _update_mesh_contact_active_set(self):
        """Re-evaluate distances for all PT/EE/PE/PP candidates; flag active ones."""
        s = self.state
        if self._n_pt_candidates > 0:
            self._pt_active.zero_()
            wp.launch(
                eval_pt_distances_kernel, dim=self._n_pt_candidates,
                inputs=[s.positions, s.surf_tris, s.thicknesses, self._pt_candidates,
                        self._pt_distances, self._pt_active, s.d_hats],
                device=self.device,
            )
        if self._n_ee_candidates > 0:
            self._ee_active.zero_()
            wp.launch(
                eval_ee_distances_kernel, dim=self._n_ee_candidates,
                inputs=[s.positions, s.surf_edges, s.thicknesses, self._ee_candidates,
                        self._ee_distances, self._ee_active, s.d_hats],
                device=self.device,
            )
        if self._n_pe_candidates > 0:
            self._pe_active.zero_()
            wp.launch(
                eval_pe_distances_kernel, dim=self._n_pe_candidates,
                inputs=[s.positions, s.surf_edges, s.thicknesses, self._pe_candidates,
                        self._pe_distances, self._pe_active, s.d_hats],
                device=self.device,
            )
        if self._n_pp_candidates > 0:
            self._pp_active.zero_()
            wp.launch(
                eval_pp_distances_kernel, dim=self._n_pp_candidates,
                inputs=[s.positions, s.thicknesses, self._pp_candidates,
                        self._pp_distances, self._pp_active, s.d_hats],
                device=self.device,
            )

        # Mark active count as stale (will be computed lazily in _hessian_solve).
        self._active_count_stale = True

    def _compute_mesh_contact_energy_accum(self):
        """Accumulate mesh-mesh barrier energy into self._energy_accum (no CPU sync)."""
        s = self.state
        self._update_mesh_contact_active_set()

        if self._n_pt_candidates > 0:
            self._pt_energy_buf.zero_()
            wp.launch(
                eval_pt_barrier_energy_kernel, dim=self._n_pt_candidates,
                inputs=[s.positions, s.surf_tris, s.thicknesses, self._pt_candidates,
                        self._pt_active, s.d_hats, self._pt_kappas, s.dt_sq,
                        self._pt_energy_buf],
                device=self.device,
            )
            self._accum_sum(self._pt_energy_buf)

        if self._n_ee_candidates > 0:
            self._ee_energy_buf.zero_()
            wp.launch(
                eval_ee_barrier_energy_kernel, dim=self._n_ee_candidates,
                inputs=[s.positions, s.surf_edges, s.thicknesses, self._ee_candidates,
                        self._ee_active, s.d_hats, self._ee_kappas, s.dt_sq,
                        s.rest_positions, self._ee_energy_buf],
                device=self.device,
            )
            self._accum_sum(self._ee_energy_buf)

        if self._n_pe_candidates > 0:
            self._pe_energy_buf.zero_()
            wp.launch(
                eval_pe_barrier_energy_kernel, dim=self._n_pe_candidates,
                inputs=[s.positions, s.surf_edges, s.thicknesses, self._pe_candidates,
                        self._pe_active, s.d_hats, self._pe_kappas, s.dt_sq,
                        self._pe_energy_buf],
                device=self.device,
            )
            self._accum_sum(self._pe_energy_buf)

        if self._n_pp_candidates > 0:
            self._pp_energy_buf.zero_()
            wp.launch(
                eval_pp_barrier_energy_kernel, dim=self._n_pp_candidates,
                inputs=[s.positions, s.thicknesses, self._pp_candidates,
                        self._pp_active, s.d_hats, self._pp_kappas, s.dt_sq,
                        self._pp_energy_buf],
                device=self.device,
            )
            self._accum_sum(self._pp_energy_buf)

    def _compute_mesh_contact_gradient(self):
        """Add mesh-mesh barrier gradient to self._gradient (atomic_add)."""
        s = self.state
        self._update_mesh_contact_active_set()

        if self._n_pt_candidates > 0:
            wp.launch(
                eval_pt_barrier_gradient_kernel, dim=self._n_pt_candidates,
                inputs=[s.positions, s.surf_tris, s.thicknesses, self._pt_candidates,
                        self._pt_active, s.d_hats, self._pt_kappas, s.dt_sq,
                        self._gradient],
                device=self.device,
            )

        if self._n_ee_candidates > 0:
            wp.launch(
                eval_ee_barrier_gradient_kernel, dim=self._n_ee_candidates,
                inputs=[s.positions, s.surf_edges, s.thicknesses, self._ee_candidates,
                        self._ee_active, s.d_hats, self._ee_kappas, s.dt_sq,
                        s.rest_positions, self._gradient],
                device=self.device,
            )

        if self._n_pe_candidates > 0:
            wp.launch(
                eval_pe_barrier_gradient_kernel, dim=self._n_pe_candidates,
                inputs=[s.positions, s.surf_edges, s.thicknesses, self._pe_candidates,
                        self._pe_active, s.d_hats, self._pe_kappas, s.dt_sq,
                        self._gradient],
                device=self.device,
            )

        if self._n_pp_candidates > 0:
            wp.launch(
                eval_pp_barrier_gradient_kernel, dim=self._n_pp_candidates,
                inputs=[s.positions, s.thicknesses, self._pp_candidates,
                        self._pp_active, s.d_hats, self._pp_kappas, s.dt_sq,
                        self._gradient],
                device=self.device,
            )

    def _save_friction_candidates(self):
        """Save friction candidates and active flags so they survive Newton candidate rebuilds.

        During Newton, _rebuild_mesh_candidates() replaces the contact candidate arrays.
        Friction must use its own fixed set from x_prev throughout the entire Newton solve.

        Fast path: When using GPU candidates, copy into pre-allocated buffers (no alloc).
        Slow path: wp.clone + allocate (original behavior).
        """
        device = self.device
        self._friction_candidates_saved = True

        self._n_pt_friction_candidates = self._n_pt_candidates
        self._n_ee_friction_candidates = self._n_ee_candidates
        self._n_pe_friction_candidates = self._n_pe_candidates
        self._n_pp_friction_candidates = self._n_pp_candidates

        if getattr(self, '_use_gpu_candidates', False):
            # Fast path: copy into pre-allocated buffers (zero alloc)
            # Active flags are in _pt_active etc. (set by _compute_mesh_friction_active_set)
            if self._n_pt_candidates > 0:
                wp.copy(self._pt_friction_candidates_buf, self._pt_candidates, count=self._n_pt_candidates)
                wp.copy(self._pt_friction_active_buf, self._pt_active, count=self._n_pt_candidates)
                self._pt_friction_candidates = self._pt_friction_candidates_buf
                self._pt_friction_active_saved = self._pt_friction_active_buf
            if self._n_ee_candidates > 0:
                wp.copy(self._ee_friction_candidates_buf, self._ee_candidates, count=self._n_ee_candidates)
                wp.copy(self._ee_friction_active_buf, self._ee_active, count=self._n_ee_candidates)
                self._ee_friction_candidates = self._ee_friction_candidates_buf
                self._ee_friction_active_saved = self._ee_friction_active_buf
            if self._n_pe_candidates > 0:
                wp.copy(self._pe_friction_candidates_buf, self._pe_candidates, count=self._n_pe_candidates)
                wp.copy(self._pe_friction_active_buf, self._pe_active, count=self._n_pe_candidates)
                self._pe_friction_candidates = self._pe_friction_candidates_buf
                self._pe_friction_active_saved = self._pe_friction_active_buf
            if self._n_pp_candidates > 0:
                wp.copy(self._pp_friction_candidates_buf, self._pp_candidates, count=self._n_pp_candidates)
                wp.copy(self._pp_friction_active_buf, self._pp_active, count=self._n_pp_candidates)
                self._pp_friction_candidates = self._pp_friction_candidates_buf
                self._pp_friction_active_saved = self._pp_friction_active_buf
            # Energy buffers: reuse pre-allocated (already at max capacity)
        else:
            # Slow path: wp.clone (allocates new arrays)
            if self._n_pt_candidates > 0:
                self._pt_friction_candidates = wp.clone(self._pt_candidates)
                self._pt_friction_active_saved = wp.clone(self._pt_active)
            if self._n_ee_candidates > 0:
                self._ee_friction_candidates = wp.clone(self._ee_candidates)
                self._ee_friction_active_saved = wp.clone(self._ee_active)
            if self._n_pe_candidates > 0:
                self._pe_friction_candidates = wp.clone(self._pe_candidates)
                self._pe_friction_active_saved = wp.clone(self._pe_active)
            if self._n_pp_candidates > 0:
                self._pp_friction_candidates = wp.clone(self._pp_candidates)
                self._pp_friction_active_saved = wp.clone(self._pp_active)
            # Allocate energy buffers
            if self._n_pt_candidates > 0:
                self._pt_friction_energy_buf = wp.zeros(self._n_pt_candidates, dtype=wp.float64, device=device)
            if self._n_ee_candidates > 0:
                self._ee_friction_energy_buf = wp.zeros(self._n_ee_candidates, dtype=wp.float64, device=device)
            if self._n_pe_candidates > 0:
                self._pe_friction_energy_buf = wp.zeros(self._n_pe_candidates, dtype=wp.float64, device=device)
            if self._n_pp_candidates > 0:
                self._pp_friction_energy_buf = wp.zeros(self._n_pp_candidates, dtype=wp.float64, device=device)

    def _compute_mesh_friction_active_set(self):
        """Compute friction active set at prev_positions (lagged, fixed during Newton).

        Re-uses the barrier distance evaluation kernels but with x_prev.
        Active contacts at prev_positions define the friction active set.
        """
        s = self.state
        # Reuse barrier active/distance buffers to evaluate friction active set at x_prev.
        # Results are then deep-copied into _*_friction_active_saved by _save_friction_candidates.
        if self._n_pt_candidates > 0:
            self._pt_active.zero_()
            wp.launch(
                eval_pt_distances_kernel, dim=self._n_pt_candidates,
                inputs=[s.x_prev, s.surf_tris, s.thicknesses, self._pt_candidates,
                        self._pt_distances, self._pt_active, s.d_hats],
                device=self.device,
            )
        if self._n_ee_candidates > 0:
            self._ee_active.zero_()
            wp.launch(
                eval_ee_distances_kernel, dim=self._n_ee_candidates,
                inputs=[s.x_prev, s.surf_edges, s.thicknesses, self._ee_candidates,
                        self._ee_distances, self._ee_active, s.d_hats],
                device=self.device,
            )
        if self._n_pe_candidates > 0:
            self._pe_active.zero_()
            wp.launch(
                eval_pe_distances_kernel, dim=self._n_pe_candidates,
                inputs=[s.x_prev, s.surf_edges, s.thicknesses, self._pe_candidates,
                        self._pe_distances, self._pe_active, s.d_hats],
                device=self.device,
            )
        if self._n_pp_candidates > 0:
            self._pp_active.zero_()
            wp.launch(
                eval_pp_distances_kernel, dim=self._n_pp_candidates,
                inputs=[s.x_prev, s.thicknesses, self._pp_candidates,
                        self._pp_distances, self._pp_active, s.d_hats],
                device=self.device,
            )

    def _compute_mesh_friction_energy_accum(self):
        """Accumulate mesh-mesh friction energy into self._energy_accum (no CPU sync).

        Uses SAVED friction candidates/active flags (fixed for entire Newton solve).
        """
        s = self.state
        kappa_dt2 = s.kappa * s.dt_sq
        eps_vh = s.eps_velocity * s.dt

        if self._n_pt_friction_candidates > 0:
            self._pt_friction_energy_buf.zero_()
            wp.launch(
                eval_pt_friction_energy_kernel, dim=self._n_pt_friction_candidates,
                inputs=[s.positions, s.x_prev, s.surf_tris,
                        self._pt_friction_candidates, self._pt_friction_active_saved,
                        s.thicknesses, s.d_hats, self._pt_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                        self._pt_friction_energy_buf],
                device=self.device,
            )
            self._accum_sum(self._pt_friction_energy_buf)

        if self._n_ee_friction_candidates > 0:
            self._ee_friction_energy_buf.zero_()
            wp.launch(
                eval_ee_friction_energy_kernel, dim=self._n_ee_friction_candidates,
                inputs=[s.positions, s.x_prev, s.surf_edges,
                        self._ee_friction_candidates, self._ee_friction_active_saved,
                        s.thicknesses, s.d_hats, self._ee_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                        s.rest_positions, self._ee_friction_energy_buf],
                device=self.device,
            )
            self._accum_sum(self._ee_friction_energy_buf)

        if self._n_pe_friction_candidates > 0:
            self._pe_friction_energy_buf.zero_()
            wp.launch(
                eval_pe_friction_energy_kernel, dim=self._n_pe_friction_candidates,
                inputs=[s.positions, s.x_prev, s.surf_edges,
                        self._pe_friction_candidates, self._pe_friction_active_saved,
                        s.thicknesses, s.d_hats, self._pe_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                        self._pe_friction_energy_buf],
                device=self.device,
            )
            self._accum_sum(self._pe_friction_energy_buf)

        if self._n_pp_friction_candidates > 0:
            self._pp_friction_energy_buf.zero_()
            wp.launch(
                eval_pp_friction_energy_kernel, dim=self._n_pp_friction_candidates,
                inputs=[s.positions, s.x_prev,
                        self._pp_friction_candidates, self._pp_friction_active_saved,
                        s.thicknesses, s.d_hats, self._pp_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                        self._pp_friction_energy_buf],
                device=self.device,
            )
            self._accum_sum(self._pp_friction_energy_buf)

    def _compute_mesh_friction_gradient(self):
        """Add mesh-mesh friction gradient to self._gradient (atomic_add).

        Uses SAVED friction candidates/active flags (fixed for entire Newton solve).
        """
        s = self.state
        kappa_dt2 = s.kappa * s.dt_sq
        eps_vh = s.eps_velocity * s.dt

        if self._n_pt_friction_candidates > 0:
            wp.launch(
                eval_pt_friction_gradient_kernel, dim=self._n_pt_friction_candidates,
                inputs=[s.positions, s.x_prev, s.surf_tris,
                        self._pt_friction_candidates, self._pt_friction_active_saved,
                        s.thicknesses, s.d_hats, self._pt_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                        self._gradient],
                device=self.device,
            )

        if self._n_ee_friction_candidates > 0:
            wp.launch(
                eval_ee_friction_gradient_kernel, dim=self._n_ee_friction_candidates,
                inputs=[s.positions, s.x_prev, s.surf_edges,
                        self._ee_friction_candidates, self._ee_friction_active_saved,
                        s.thicknesses, s.d_hats, self._ee_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                        s.rest_positions, self._gradient],
                device=self.device,
            )

        if self._n_pe_friction_candidates > 0:
            wp.launch(
                eval_pe_friction_gradient_kernel, dim=self._n_pe_friction_candidates,
                inputs=[s.positions, s.x_prev, s.surf_edges,
                        self._pe_friction_candidates, self._pe_friction_active_saved,
                        s.thicknesses, s.d_hats, self._pe_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                        self._gradient],
                device=self.device,
            )

        if self._n_pp_friction_candidates > 0:
            wp.launch(
                eval_pp_friction_gradient_kernel, dim=self._n_pp_friction_candidates,
                inputs=[s.positions, s.x_prev,
                        self._pp_friction_candidates, self._pp_friction_active_saved,
                        s.thicknesses, s.d_hats, self._pp_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                        self._gradient],
                device=self.device,
            )

    def _mesh_contact_and_friction_matvec(self, p_vec: wp.array, Ap_vec: wp.array):
        """Apply mesh-mesh contact + friction Hessian-vector product (atomic_add to Ap_vec)."""
        s = self.state

        # Barrier matvec
        if self._n_pt_candidates > 0:
            wp.launch(
                pt_barrier_hessian_matvec_kernel, dim=self._n_pt_candidates,
                inputs=[s.positions, s.surf_tris, s.thicknesses, self._pt_candidates,
                        self._pt_active, s.d_hats, self._pt_kappas, s.dt_sq,
                        p_vec, Ap_vec],
                device=self.device,
            )

        if self._n_ee_candidates > 0:
            wp.launch(
                ee_barrier_hessian_matvec_kernel, dim=self._n_ee_candidates,
                inputs=[s.positions, s.surf_edges, s.thicknesses, self._ee_candidates,
                        self._ee_active, s.d_hats, self._ee_kappas, s.dt_sq,
                        s.rest_positions, p_vec, Ap_vec],
                device=self.device,
            )

        if self._n_pe_candidates > 0:
            wp.launch(
                pe_barrier_hessian_matvec_kernel, dim=self._n_pe_candidates,
                inputs=[s.positions, s.surf_edges, s.thicknesses, self._pe_candidates,
                        self._pe_active, s.d_hats, self._pe_kappas, s.dt_sq,
                        p_vec, Ap_vec],
                device=self.device,
            )

        if self._n_pp_candidates > 0:
            wp.launch(
                pp_barrier_hessian_matvec_kernel, dim=self._n_pp_candidates,
                inputs=[s.positions, s.thicknesses, self._pp_candidates,
                        self._pp_active, s.d_hats, self._pp_kappas, s.dt_sq,
                        p_vec, Ap_vec],
                device=self.device,
            )

        # Friction matvec (uses SAVED friction candidates/active flags)
        if self._mesh_friction_enabled and self._friction_candidates_saved:
            kappa_dt2 = s.kappa * s.dt_sq
            eps_vh = s.eps_velocity * s.dt

            if self._n_pt_friction_candidates > 0:
                wp.launch(
                    pt_friction_hessian_matvec_kernel, dim=self._n_pt_friction_candidates,
                    inputs=[s.positions, s.x_prev, s.surf_tris,
                            self._pt_friction_candidates, self._pt_friction_active_saved,
                            s.thicknesses, s.d_hats, self._pt_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                            p_vec, Ap_vec],
                    device=self.device,
                )

            if self._n_ee_friction_candidates > 0:
                wp.launch(
                    ee_friction_hessian_matvec_kernel, dim=self._n_ee_friction_candidates,
                    inputs=[s.positions, s.x_prev, s.surf_edges,
                            self._ee_friction_candidates, self._ee_friction_active_saved,
                            s.thicknesses, s.d_hats, self._ee_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                            s.rest_positions, p_vec, Ap_vec],
                    device=self.device,
                )

            if self._n_pe_friction_candidates > 0:
                wp.launch(
                    pe_friction_hessian_matvec_kernel, dim=self._n_pe_friction_candidates,
                    inputs=[s.positions, s.x_prev, s.surf_edges,
                            self._pe_friction_candidates, self._pe_friction_active_saved,
                            s.thicknesses, s.d_hats, self._pe_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                            p_vec, Ap_vec],
                    device=self.device,
                )

            if self._n_pp_friction_candidates > 0:
                wp.launch(
                    pp_friction_hessian_matvec_kernel, dim=self._n_pp_friction_candidates,
                    inputs=[s.positions, s.x_prev,
                            self._pp_friction_candidates, self._pp_friction_active_saved,
                            s.thicknesses, s.d_hats, self._pp_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                            p_vec, Ap_vec],
                    device=self.device,
                )

    def _mesh_friction_only_matvec(self, p_vec: wp.array, Ap_vec: wp.array):
        """Apply friction-only Hessian-vector product (barrier is now in BSR)."""
        s = self.state
        if not self._mesh_friction_enabled or not self._friction_candidates_saved:
            return

        kappa_dt2 = s.kappa * s.dt_sq
        eps_vh = s.eps_velocity * s.dt

        if self._n_pt_friction_candidates > 0:
            wp.launch(
                pt_friction_hessian_matvec_kernel, dim=self._n_pt_friction_candidates,
                inputs=[s.positions, s.x_prev, s.surf_tris,
                        self._pt_friction_candidates, self._pt_friction_active_saved,
                        s.thicknesses, s.d_hats, self._pt_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                        p_vec, Ap_vec],
                device=self.device,
            )
        if self._n_ee_friction_candidates > 0:
            wp.launch(
                ee_friction_hessian_matvec_kernel, dim=self._n_ee_friction_candidates,
                inputs=[s.positions, s.x_prev, s.surf_edges,
                        self._ee_friction_candidates, self._ee_friction_active_saved,
                        s.thicknesses, s.d_hats, self._ee_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                        s.rest_positions, p_vec, Ap_vec],
                device=self.device,
            )
        if self._n_pe_friction_candidates > 0:
            wp.launch(
                pe_friction_hessian_matvec_kernel, dim=self._n_pe_friction_candidates,
                inputs=[s.positions, s.x_prev, s.surf_edges,
                        self._pe_friction_candidates, self._pe_friction_active_saved,
                        s.thicknesses, s.d_hats, self._pe_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                        p_vec, Ap_vec],
                device=self.device,
            )
        if self._n_pp_friction_candidates > 0:
            wp.launch(
                pp_friction_hessian_matvec_kernel, dim=self._n_pp_friction_candidates,
                inputs=[s.positions, s.x_prev,
                        self._pp_friction_candidates, self._pp_friction_active_saved,
                        s.thicknesses, s.d_hats, self._pp_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                        p_vec, Ap_vec],
                device=self.device,
            )

    def _abd_friction_matvec_wrapper(self, p_vec: wp.array, Ap_vec: wp.array):
        """Friction-only matvec with ABD forward/backward mapping."""
        s = self.state
        wp.copy(self._abd_p_temp, p_vec)
        wp.launch(
            abd_update_all_mesh_positions_kernel,
            dim=s.n_verts,
            inputs=[self._abd_p_temp, s.abd_rest_positions,
                    s.particle_affine, s.abd_proxy_idx],
            device=self.device,
        )
        self._mesh_friction_only_matvec(self._abd_p_temp, Ap_vec)
        wp.launch(
            abd_redirect_all_gradient_kernel,
            dim=s.n_verts,
            inputs=[Ap_vec, s.abd_rest_positions,
                    s.particle_affine, s.abd_proxy_idx],
            device=self.device,
        )
        # DBC: zero Ap at fixed body proxy DOFs
        if self._abd_has_fixed:
            wp.launch(
                abd_zero_fixed_gradient_kernel, dim=s.n_abd_bodies,
                inputs=[Ap_vec, s.abd_proxy_idx, s.abd_is_fixed,
                        s.n_abd_bodies],
                device=self.device,
            )

    def _mesh_barrier_only_matvec(self, p_vec: wp.array, Ap_vec: wp.array):
        """Apply barrier-only Hessian-vector product (atomic_add to Ap_vec).

        Uses cached full Hessian when available (precomputed once per Newton iter).
        Falls back to rank-1 approximation otherwise (non-ABD path, barrier in BSR).
        """
        s = self.state
        if not self._mesh_contact_enabled:
            return

        use_cached = self._abd_enabled

        if self._n_pt_candidates > 0:
            if use_cached:
                wp.launch(
                    pt_barrier_cached_matvec_kernel, dim=self._n_pt_candidates,
                    inputs=[s.surf_tris, self._pt_candidates, self._pt_active,
                            self._pt_cached_H, p_vec, Ap_vec],
                    device=self.device,
                )
            else:
                wp.launch(
                    pt_barrier_hessian_matvec_kernel, dim=self._n_pt_candidates,
                    inputs=[s.positions, s.surf_tris, s.thicknesses,
                            self._pt_candidates, self._pt_active,
                            s.d_hats, self._pt_kappas, s.dt_sq,
                            p_vec, Ap_vec],
                    device=self.device,
                )
        if self._n_ee_candidates > 0:
            if use_cached:
                wp.launch(
                    ee_barrier_cached_matvec_kernel, dim=self._n_ee_candidates,
                    inputs=[s.surf_edges, self._ee_candidates, self._ee_active,
                            self._ee_cached_H, p_vec, Ap_vec],
                    device=self.device,
                )
            else:
                wp.launch(
                    ee_barrier_hessian_matvec_kernel, dim=self._n_ee_candidates,
                    inputs=[s.positions, s.surf_edges, s.thicknesses,
                            self._ee_candidates, self._ee_active,
                            s.d_hats, self._ee_kappas, s.dt_sq,
                            s.rest_positions, p_vec, Ap_vec],
                    device=self.device,
                )
        if self._n_pe_candidates > 0:
            if use_cached:
                wp.launch(
                    pe_barrier_cached_matvec_kernel, dim=self._n_pe_candidates,
                    inputs=[s.surf_edges, self._pe_candidates, self._pe_active,
                            self._pe_cached_H, p_vec, Ap_vec],
                    device=self.device,
                )
            else:
                wp.launch(
                    pe_barrier_hessian_matvec_kernel, dim=self._n_pe_candidates,
                    inputs=[s.positions, s.surf_edges, s.thicknesses,
                            self._pe_candidates, self._pe_active,
                            s.d_hats, self._pe_kappas, s.dt_sq,
                            p_vec, Ap_vec],
                    device=self.device,
                )
        if self._n_pp_candidates > 0:
            if use_cached:
                wp.launch(
                    pp_barrier_cached_matvec_kernel, dim=self._n_pp_candidates,
                    inputs=[self._pp_candidates, self._pp_active,
                            self._pp_cached_H, p_vec, Ap_vec],
                    device=self.device,
                )
            else:
                wp.launch(
                    pp_barrier_hessian_matvec_kernel, dim=self._n_pp_candidates,
                    inputs=[s.positions, s.thicknesses,
                            self._pp_candidates, self._pp_active,
                            s.d_hats, self._pp_kappas, s.dt_sq,
                            p_vec, Ap_vec],
                    device=self.device,
                )

    def _abd_barrier_friction_matvec_wrapper(self, p_vec: wp.array, Ap_vec: wp.array):
        """Combined barrier+friction matvec with ABD forward/backward J mapping.

        ABD mesh vertex positions are derived from proxy DOFs via affine J.
        The forward pass maps proxy p-values to mesh vertex p-values (J*p).
        Barrier/friction forces are computed in mesh vertex space into a
        SEPARATE temp buffer, then J^T-redirected to proxy DOFs and added
        to Ap_vec. This preserves existing BSR contributions in Ap_vec.
        FEM vertices pass through unchanged.
        """
        s = self.state
        # Forward: map proxy DOF p-values to mesh vertex positions
        wp.copy(self._abd_p_temp, p_vec)
        wp.launch(
            abd_update_all_mesh_positions_kernel,
            dim=s.n_verts,
            inputs=[self._abd_p_temp, s.abd_rest_positions,
                    s.particle_affine, s.abd_proxy_idx],
            device=self.device,
        )
        # Apply barrier + friction matvec into SEPARATE temp buffer
        self._abd_Ap_temp.zero_()
        self._mesh_barrier_only_matvec(self._abd_p_temp, self._abd_Ap_temp)
        if self._mesh_friction_enabled and self._friction_candidates_saved:
            self._mesh_friction_only_matvec(self._abd_p_temp, self._abd_Ap_temp)
        # Backward: J^T redirect on temp buffer (zeros mesh verts, accumulates to proxies)
        wp.launch(
            abd_redirect_all_gradient_kernel,
            dim=s.n_verts,
            inputs=[self._abd_Ap_temp, s.abd_rest_positions,
                    s.particle_affine, s.abd_proxy_idx],
            device=self.device,
        )
        # When barrier is in BSR for non-ABD scenes, cloth vertices already have
        # barrier from BSR*p. Zero cloth entries to prevent double counting.
        # For mixed ABD scenes: cloth-only cached_H is zeroed, so cloth entries
        # in temp buffer are only from mixed pairs (correct, no double counting).
        if self._barrier_in_bsr and not self._abd_enabled:
            wp.launch(
                abd_zero_non_abd_kernel, dim=s.n_verts,
                inputs=[self._abd_Ap_temp, s.particle_affine],
                device=self.device,
            )
        # DBC: zero at fixed body proxy DOFs
        if self._abd_has_fixed:
            wp.launch(
                abd_zero_fixed_gradient_kernel, dim=s.n_abd_bodies,
                inputs=[self._abd_Ap_temp, s.abd_proxy_idx, s.abd_is_fixed,
                        s.n_abd_bodies],
                device=self.device,
            )
        # Add redirected barrier/friction forces to Ap_vec (preserving BSR contributions)
        wp.launch(
            axpy_kernel, dim=s.n_verts,
            inputs=[Ap_vec, self._abd_Ap_temp, 1.0, Ap_vec],
            device=self.device,
        )

