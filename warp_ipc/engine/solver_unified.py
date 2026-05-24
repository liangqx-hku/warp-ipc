"""
Unified PCG solver mixin: all scene types in one DOF space.
"""

import logging
import numpy as np
import warp as wp
from ..core.types import vec3d, mat66d, mat99d, mat1212d

logger = logging.getLogger(__name__)
from ..kernels.constitution import eval_snh_hessian_kernel
from ..kernels.neo_hookean import eval_nh_hessian_kernel
from ..kernels.half_plane import eval_half_plane_barrier_hessian_kernel
from ..kernels.friction import eval_hp_friction_hessian_kernel
from ..kernels.soft_position_constraint import add_spc_to_bsr_diagonal_kernel
from ..kernels.soft_vertex_stitch import add_stitch_to_bsr_kernel
from ..kernels.hookean_spring import add_spring_hessian_to_bsr_kernel
from ..kernels.kirchhoff_rod_bending import add_krb_hessian_to_bsr_kernel
from ..kernels.abd import (
    abd_build_combined_hessian_kernel, abd_dbc_override_kernel,
    add_abd_hessians_to_bsr_kernel, abd_redirect_hp_hessian_kernel,
    abd_add_flat_to_combined_kernel,
    abd_pt_csr_redirect_kernel, abd_ee_csr_redirect_kernel,
    abd_pe_csr_redirect_kernel, abd_pp_csr_redirect_kernel,
    abd_add_csr_flat_to_values_kernel, abd_symmetrize_csr_kernel,
    abd_scan_pt_pairs_kernel, abd_scan_ee_pairs_kernel,
    abd_scan_pe_pairs_kernel, abd_scan_pp_pairs_kernel,
)
from ..kernels.mesh_contact import (
    pt_barrier_precompute_kernel, ee_barrier_precompute_kernel,
    pe_barrier_precompute_kernel, pp_barrier_precompute_kernel,
)
from ..kernels.mesh_friction import (
    pt_friction_precompute_kernel, ee_friction_precompute_kernel,
    pe_friction_precompute_kernel, pp_friction_precompute_kernel,
)
from ._kernels import (
    _add_mat1212_kernel, _add_to_bsr_diagonal_kernel,
    _add_to_bsr_diagonal_skip_abd_kernel,
)

class UnifiedSolverMixin:
    """Mixin: Unified PCG solver — all scene types in one DOF space."""

    def _hessian_solve_unified(self, neg_g: wp.array) -> wp.array:
        """Build Hessian and solve using unified PCG on mixed DOF space.

        Full implementation covering all phases:
        - Phase 1: BSR (elastic + kinetic + shell + bending) + ABD diagonal
        - Phase 2: cloth-cloth mesh barrier → BSR
        - Phase 3: ABD-cloth contact via extra_matvec wrapper
        - Phase 4: ABD-ABD cross-body via extra_matvec + HP redirect to diagonal
        - Phase 5: joints (revolute/prismatic/articulation) + friction
        """
        from ..solver.unified_assembly import (
            assemble_unified_system, build_unified_rhs, scatter_unified_solution,
        )
        import time as _time

        s = self.state
        t0 = _time.perf_counter()
        _verbose = getattr(self.newton.config, 'verbose', False)

        # ══════════════════════════════════════════════════════════════
        # Phase 1: BSR assembly (elastic + kinetic + shell + bending)
        # ══════════════════════════════════════════════════════════════

        if s.n_tets > 0:
            elas_hess_kernel = eval_nh_hessian_kernel if self._use_nh else eval_snh_hessian_kernel
            wp.launch(
                elas_hess_kernel, dim=s.n_tets,
                inputs=[
                    s.positions, s.tet_indices, s.tet_Dm_inv,
                    s.tet_volumes, s.tet_mu, s.tet_lambda, s.dt_sq,
                    self._elem_hessians,
                ],
                device=self.device,
            )

        # Detect pure-ABD early: skip all BSR barrier work (dense matrix handles it).
        # For pure ABD, BSR is never used (n_free_verts=0), so building BSR with
        # barrier contacts is pure waste: CPU roundtrip for sparsity rebuild,
        # barrier Hessian eval + scatter, triplet sort, BSR assembly — all every
        # Newton iteration. This matches legacy path which skips BSR entirely
        # for pure ABD (goes to _abd_hessian_solve_pcg).
        _n_free_bodies = self._unified_dof.n_abd_bodies
        _is_pure_abd = (self._abd_enabled and self._unified_dof.n_free_verts == 0
                        and _n_free_bodies > 0)

        # Only put barrier into BSR for mixed cloth+ABD or cloth-only scenes.
        # Pure ABD uses dense GEMV on the full reduced matrix instead.
        _barrier_in_bsr = self._mesh_contact_enabled and not _is_pure_abd
        self._barrier_in_bsr = _barrier_in_bsr

        # Update BSR sparsity BEFORE begin_assembly, because
        # set_contact_candidates() recreates _triplet_values (zeroed).
        # Must happen before fill_kinetic/fill_shell writes to triplets.
        if _barrier_in_bsr:
            if getattr(self, '_contact_bsr_dirty', True):
                self._update_contact_bsr_sparsity()
                self._contact_bsr_dirty = False

        self.assembler.begin_assembly()
        self.assembler.fill_tet_hessians(self._elem_hessians, s.tet_indices)
        bsr_kin_masses = s.abd_hessian_mass if self._abd_enabled else s.masses
        self.assembler.fill_kinetic(bsr_kin_masses)
        if self._shell_enabled:
            self.assembler.fill_shell_hessians(
                s.positions, s.shell_tris, s.shell_IB,
                s.shell_rest_area, s.shell_thickness,
                s.shell_stretchS, s.shell_shearS, s.dt_sq,
            )
        if self._dsb_enabled:
            self.assembler.fill_hinge_hessians(
                s.positions, s.hinge_indices, s.hinge_rest_length,
                s.hinge_h_bar, s.hinge_theta_bar, s.hinge_V_bar,
                s.hinge_kappa, s.dt_sq,
            )

        # ══════════════════════════════════════════════════════════════
        # Phase 2: Scatter cloth-cloth barrier into BSR
        # ══════════════════════════════════════════════════════════════

        if _barrier_in_bsr:
            self.assembler.fill_contact_hessians(
                s.positions, s.surf_tris, s.surf_edges,
                getattr(self, '_pt_candidates', None), getattr(self, '_pt_active', None),
                getattr(self, '_ee_candidates', None), getattr(self, '_ee_active', None),
                getattr(self, '_pe_candidates', None), getattr(self, '_pe_active', None),
                getattr(self, '_pp_candidates', None), getattr(self, '_pp_active', None),
                s.thicknesses, s.d_hats, self._pt_kappas, self._ee_kappas,
                self._pe_kappas, self._pp_kappas, s.dt_sq,
                rest_positions=s.rest_positions,
            )
            # No cloth-only masking needed: ABD proxy verts have x=0 in scatter,
            # so BSR blocks involving ABD verts produce zero contribution.
            # ABD-related sub-blocks are handled by DOF-space barrier kernels.

        H_bsr = self.assembler.finalize()

        # SPC, stitch, spring, KRB to BSR
        if self._spc_enabled:
            wp.launch(add_spc_to_bsr_diagonal_kernel, dim=s.n_verts,
                      inputs=[H_bsr.offsets, H_bsr.columns, H_bsr.values,
                              s.masses, s.constraint_strengths, s.is_constrained],
                      device=self.device)
        if self._stitch_enabled:
            wp.launch(add_stitch_to_bsr_kernel, dim=s.n_stitches,
                      inputs=[H_bsr.offsets, H_bsr.columns, H_bsr.values,
                              s.stitch_pairs, s.stitch_kappas],
                      device=self.device)
        if self._spring_enabled:
            wp.launch(add_spring_hessian_to_bsr_kernel, dim=s.n_springs,
                      inputs=[s.positions, s.spring_edges, s.spring_rest_lengths,
                              s.spring_kappa_effs,
                              H_bsr.offsets, H_bsr.columns, H_bsr.values],
                      device=self.device)
        if self._krb_enabled:
            wp.launch(add_krb_hessian_to_bsr_kernel, dim=s.n_krb_hinges,
                      inputs=[s.positions, s.krb_hinges, s.krb_rest_lengths,
                              s.krb_kappa_effs, s.krb_thicknesses,
                              H_bsr.offsets, H_bsr.columns, H_bsr.values],
                      device=self.device)

        # ══════════════════════════════════════════════════════════════
        # Phase 4 + 5: ABD combined hessian (diagonal + HP redirect + joints)
        # ══════════════════════════════════════════════════════════════

        abd_combined = None
        abd_combined_flat = None
        if self._abd_enabled:
            has_stc = 1 if self._stc_enabled else 0
            stc_arr = s.abd_stc_mass if self._stc_enabled else s.abd_proxy_mass

            wp.launch(
                abd_build_combined_hessian_kernel, dim=s.n_abd_bodies,
                inputs=[s.positions, s.abd_proxy_idx, s.abd_volumes,
                        s.abd_kappa_affine, s.dt_sq, s.abd_proxy_mass,
                        stc_arr, has_stc, s.n_abd_bodies,
                        self._abd_combined_hessian],
                device=self.device,
            )
            if self._spc_enabled:
                self._abd_compute_dbc_hessian()
                wp.launch(_add_mat1212_kernel, dim=s.n_abd_bodies,
                          inputs=[self._abd_combined_hessian, self._abd_dbc_hessian,
                                  s.n_abd_bodies],
                          device=self.device)

            # HP barrier/friction redirect to combined hessian flat (per-body diagonal)
            self._abd_combined_hessian_flat.zero_()
            if self._hp_contact_enabled:
                for hp_idx, (plane_P, plane_N) in enumerate(s.half_planes):
                    n_c = self._hp_n_contacts.get(hp_idx, 0)
                    if n_c == 0:
                        continue
                    wp.launch(eval_half_plane_barrier_hessian_kernel, dim=n_c,
                              inputs=[self._hp_contact_verts[hp_idx], s.positions, s.thicknesses,
                                      plane_P, plane_N, s.d_hats, s.kappa, s.dt_sq,
                                      self._hp_hessian_rows[hp_idx],
                                      self._hp_hessian_cols[hp_idx],
                                      self._hp_hessian_vals[hp_idx]],
                              device=self.device)
                    wp.launch(abd_redirect_hp_hessian_kernel, dim=n_c,
                              inputs=[self._hp_contact_verts[hp_idx],
                                      self._hp_hessian_vals[hp_idx],
                                      s.abd_rest_positions, s.particle_affine,
                                      s.abd_proxy_idx, self._abd_combined_hessian_flat,
                                      s.n_abd_bodies],
                              device=self.device)
                    # HP barrier to BSR for non-ABD verts
                    wp.launch(_add_to_bsr_diagonal_skip_abd_kernel, dim=n_c,
                              inputs=[H_bsr.offsets, H_bsr.columns, H_bsr.values,
                                      self._hp_contact_verts[hp_idx],
                                      self._hp_hessian_vals[hp_idx], s.particle_affine],
                              device=self.device)
                    # HP friction
                    if self._friction_enabled:
                        hp_elem_id = s.hp_contact_element_ids[hp_idx]
                        kappa_dt2 = s.kappa * s.dt_sq
                        eps_vh = s.eps_velocity * s.dt
                        wp.launch(eval_hp_friction_hessian_kernel, dim=n_c,
                                  inputs=[self._hp_contact_verts[hp_idx], s.positions,
                                          s.x_prev, s.thicknesses, plane_P, plane_N,
                                          s.d_hats, kappa_dt2, s.contact_element_ids,
                                          s.contact_table_mu, s.n_contact_elements,
                                          hp_elem_id, eps_vh,
                                          self._hp_friction_hessian_rows[hp_idx],
                                          self._hp_friction_hessian_cols[hp_idx],
                                          self._hp_friction_hessian_vals[hp_idx]],
                                  device=self.device)
                        wp.launch(abd_redirect_hp_hessian_kernel, dim=n_c,
                                  inputs=[self._hp_contact_verts[hp_idx],
                                          self._hp_friction_hessian_vals[hp_idx],
                                          s.abd_rest_positions, s.particle_affine,
                                          s.abd_proxy_idx, self._abd_combined_hessian_flat,
                                          s.n_abd_bodies],
                                  device=self.device)
                        wp.launch(_add_to_bsr_diagonal_skip_abd_kernel, dim=n_c,
                                  inputs=[H_bsr.offsets, H_bsr.columns, H_bsr.values,
                                          self._hp_contact_verts[hp_idx],
                                          self._hp_friction_hessian_vals[hp_idx],
                                          s.particle_affine],
                                  device=self.device)

            # Add flat HP redirect to mat combined
            wp.launch(abd_add_flat_to_combined_kernel, dim=s.n_abd_bodies,
                      inputs=[self._abd_combined_hessian_flat, self._abd_combined_hessian,
                              s.n_abd_bodies],
                      device=self.device)

            # Phase 5: Joint hessians (CPU — small, constant per frame)
            _needs_cpu = (self._rj_enabled or self._pj_enabled or
                          self._art_enabled or self._ext_kinetic_bodies)
            if _needs_cpu:
                combined_np = self._abd_combined_hessian.numpy()
                cross_blocks = []
                if self._rj_enabled:
                    self._rj_add_hessian(combined_np)
                    cross_blocks.extend(self._rj_cross_hessians)
                if self._pj_enabled:
                    self._pj_add_hessian(combined_np)
                    cross_blocks.extend(self._pj_cross_hessians)
                if self._art_enabled:
                    self._art_add_hessian(combined_np, cross_blocks)
                if self._ext_kinetic_bodies:
                    for bid in self._ext_kinetic_bodies:
                        combined_np[bid] += 1.0 * np.eye(12)
                if self._abd_has_fixed:
                    is_fixed_np = self._cached_is_fixed_np if hasattr(self, '_cached_is_fixed_np') else s.abd_is_fixed.numpy()
                    for bid in range(s.n_abd_bodies):
                        if is_fixed_np[bid]:
                            combined_np[bid] = np.eye(12)
                self._abd_combined_hessian = wp.array(
                    combined_np, dtype=mat1212d, device=self.device)
                # Joint cross-body blocks → _abd_abd off-diagonal (NOT BSR).
                # In the unified solver, BSR only handles vert-vert. ABD-ABD
                # coupling (diagonal + cross-body) goes through _abd_abd dense.
                _unified_cross_blocks = cross_blocks if cross_blocks else []
            elif self._abd_has_fixed:
                wp.launch(abd_dbc_override_kernel, dim=s.n_abd_bodies,
                          inputs=[self._abd_combined_hessian, s.abd_is_fixed,
                                  s.n_abd_bodies],
                          device=self.device)
                _unified_cross_blocks = []
            else:
                _unified_cross_blocks = []

            # NOTE: Do NOT call add_abd_hessians_to_bsr_kernel here.
            # In the unified solver, ABD diagonal goes through _abd_abd dense
            # storage, not BSR. Putting it in both would double-count.

            abd_combined = self._abd_combined_hessian
            abd_combined_flat = None  # Already folded into abd_combined above

        # HP barrier/friction → BSR for non-ABD (pure FEM/cloth) scenes.
        # When ABD is enabled, this is handled inside the ABD block above
        # via _add_to_bsr_diagonal_skip_abd_kernel. For pure FEM, we need
        # to add HP contributions to BSR directly here.
        if not self._abd_enabled and self._hp_contact_enabled:
            for hp_idx, (plane_P, plane_N) in enumerate(s.half_planes):
                n_c = self._hp_n_contacts.get(hp_idx, 0)
                if n_c == 0:
                    continue
                wp.launch(eval_half_plane_barrier_hessian_kernel, dim=n_c,
                          inputs=[self._hp_contact_verts[hp_idx], s.positions, s.thicknesses,
                                  plane_P, plane_N, s.d_hats, s.kappa, s.dt_sq,
                                  self._hp_hessian_rows[hp_idx],
                                  self._hp_hessian_cols[hp_idx],
                                  self._hp_hessian_vals[hp_idx]],
                          device=self.device)
                wp.launch(_add_to_bsr_diagonal_kernel, dim=n_c,
                          inputs=[H_bsr.offsets, H_bsr.columns, H_bsr.values,
                                  self._hp_contact_verts[hp_idx],
                                  self._hp_hessian_vals[hp_idx]],
                          device=self.device)
                if self._friction_enabled:
                    hp_elem_id = s.hp_contact_element_ids[hp_idx]
                    kappa_dt2 = s.kappa * s.dt_sq
                    eps_vh = s.eps_velocity * s.dt
                    wp.launch(eval_hp_friction_hessian_kernel, dim=n_c,
                              inputs=[self._hp_contact_verts[hp_idx], s.positions,
                                      s.x_prev, s.thicknesses, plane_P, plane_N,
                                      s.d_hats, kappa_dt2, s.contact_element_ids,
                                      s.contact_table_mu, s.n_contact_elements,
                                      hp_elem_id, eps_vh,
                                      self._hp_friction_hessian_rows[hp_idx],
                                      self._hp_friction_hessian_cols[hp_idx],
                                      self._hp_friction_hessian_vals[hp_idx]],
                              device=self.device)
                    wp.launch(_add_to_bsr_diagonal_kernel, dim=n_c,
                              inputs=[H_bsr.offsets, H_bsr.columns, H_bsr.values,
                                      self._hp_contact_verts[hp_idx],
                                      self._hp_friction_hessian_vals[hp_idx]],
                              device=self.device)

        # ══════════════════════════════════════════════════════════════
        # Barrier/friction flags for CSR redirect + DOF-space matvec
        # ══════════════════════════════════════════════════════════════

        _has_barrier_matvec = (self._mesh_contact_enabled and self._abd_enabled
                               and _n_free_bodies > 0)
        _has_friction_matvec = (self._mesh_friction_enabled
                                and self._friction_candidates_saved
                                and _n_free_bodies > 0)

        # ══════════════════════════════════════════════════════════════
        # Phase 3-4: Precompute cached barrier/friction Hessians for matvec
        # ══════════════════════════════════════════════════════════════

        if _has_barrier_matvec:
            if self._n_pt_candidates > 0:
                wp.launch(pt_barrier_precompute_kernel, dim=self._n_pt_candidates,
                          inputs=[s.positions, s.surf_tris, s.thicknesses,
                                  self._pt_candidates, self._pt_active,
                                  s.d_hats, self._pt_kappas, s.dt_sq,
                                  self._pt_cached_H],
                          device=self.device)
            if self._n_ee_candidates > 0:
                wp.launch(ee_barrier_precompute_kernel, dim=self._n_ee_candidates,
                          inputs=[s.positions, s.surf_edges, s.thicknesses,
                                  self._ee_candidates, self._ee_active,
                                  s.d_hats, self._ee_kappas, s.dt_sq,
                                  s.rest_positions, self._ee_cached_H],
                          device=self.device)
            if self._n_pe_candidates > 0:
                wp.launch(pe_barrier_precompute_kernel, dim=self._n_pe_candidates,
                          inputs=[s.positions, s.surf_edges, s.thicknesses,
                                  self._pe_candidates, self._pe_active,
                                  s.d_hats, self._pe_kappas, s.dt_sq,
                                  self._pe_cached_H],
                          device=self.device)
            if self._n_pp_candidates > 0:
                wp.launch(pp_barrier_precompute_kernel, dim=self._n_pp_candidates,
                          inputs=[s.positions, s.thicknesses,
                                  self._pp_candidates, self._pp_active,
                                  s.d_hats, self._pp_kappas, s.dt_sq,
                                  self._pp_cached_H],
                          device=self.device)
            # No cloth-only zeroing needed: DOF-space kernels skip cloth-cloth
            # sub-blocks (handled by BSR), so cached_H can have all sub-blocks.

        # Friction precompute cached_H on GPU
        if _has_friction_matvec:
            kappa_dt2 = s.kappa * s.dt_sq
            eps_vh = s.eps_velocity * s.dt
            if self._n_pt_friction_candidates > 0:
                if not hasattr(self, '_pt_friction_cached_H') or len(self._pt_friction_cached_H) < self._n_pt_friction_candidates:
                    self._pt_friction_cached_H = wp.zeros(self._n_pt_friction_candidates, dtype=mat1212d, device=self.device)
                wp.launch(pt_friction_precompute_kernel, dim=self._n_pt_friction_candidates,
                          inputs=[s.positions, s.x_prev, s.surf_tris,
                                  self._pt_friction_candidates, self._pt_friction_active_saved,
                                  s.thicknesses, s.d_hats, self._pt_friction_kappas_dt2, s.contact_element_ids,
                                  s.contact_table_mu, s.n_contact_elements, eps_vh,
                                  self._pt_friction_cached_H],
                          device=self.device)
            if self._n_ee_friction_candidates > 0:
                if not hasattr(self, '_ee_friction_cached_H') or len(self._ee_friction_cached_H) < self._n_ee_friction_candidates:
                    self._ee_friction_cached_H = wp.zeros(self._n_ee_friction_candidates, dtype=mat1212d, device=self.device)
                wp.launch(ee_friction_precompute_kernel, dim=self._n_ee_friction_candidates,
                          inputs=[s.positions, s.x_prev, s.surf_edges,
                                  self._ee_friction_candidates, self._ee_friction_active_saved,
                                  s.thicknesses, s.d_hats, self._ee_friction_kappas_dt2, s.contact_element_ids,
                                  s.contact_table_mu, s.n_contact_elements, eps_vh,
                                  s.rest_positions, self._ee_friction_cached_H],
                          device=self.device)
            if self._n_pe_friction_candidates > 0:
                if not hasattr(self, '_pe_friction_cached_H') or len(self._pe_friction_cached_H) < self._n_pe_friction_candidates:
                    self._pe_friction_cached_H = wp.zeros(self._n_pe_friction_candidates, dtype=mat99d, device=self.device)
                wp.launch(pe_friction_precompute_kernel, dim=self._n_pe_friction_candidates,
                          inputs=[s.positions, s.x_prev, s.surf_edges,
                                  self._pe_friction_candidates, self._pe_friction_active_saved,
                                  s.thicknesses, s.d_hats, self._pe_friction_kappas_dt2, s.contact_element_ids,
                                  s.contact_table_mu, s.n_contact_elements, eps_vh,
                                  self._pe_friction_cached_H],
                          device=self.device)
            if self._n_pp_friction_candidates > 0:
                if not hasattr(self, '_pp_friction_cached_H') or len(self._pp_friction_cached_H) < self._n_pp_friction_candidates:
                    self._pp_friction_cached_H = wp.zeros(self._n_pp_friction_candidates, dtype=mat66d, device=self.device)
                wp.launch(pp_friction_precompute_kernel, dim=self._n_pp_friction_candidates,
                          inputs=[s.positions, s.x_prev,
                                  self._pp_friction_candidates, self._pp_friction_active_saved,
                                  s.thicknesses, s.d_hats, self._pp_friction_kappas_dt2, s.contact_element_ids,
                                  s.contact_table_mu, s.n_contact_elements, eps_vh,
                                  self._pp_friction_cached_H],
                          device=self.device)

        # ══════════════════════════════════════════════════════════════
        # ABD-ABD barrier coupling: scan contacts → build CSR sparsity
        # ══════════════════════════════════════════════════════════════
        # When ABD bodies have barrier/friction contacts, cross-body coupling
        # must be captured in the block-CSR operator (not just per-element matvec).
        # Scan contacts for ABD body pairs, include them in CSR sparsity,
        # then redirect J^T*H*J into CSR values after assembly.

        _abd_barrier_pairs = []
        if (_has_barrier_matvec or _has_friction_matvec) and _n_free_bodies > 0:
            scan_result = self._scan_abd_barrier_pairs()
            if scan_result is not None:
                _abd_barrier_pairs = scan_result
            else:
                # Bitmap unchanged — reuse cached pairs, skip CSR sparsity rebuild
                _abd_barrier_pairs = getattr(self, '_abd_cached_pairs', [])

        # ══════════════════════════════════════════════════════════════
        # Assemble unified system
        # ══════════════════════════════════════════════════════════════

        _cross = _unified_cross_blocks if self._abd_enabled else []
        assemble_unified_system(
            self._unified_op, self._unified_precond,
            s, self._unified_dof, H_bsr,
            abd_combined_hessian=abd_combined,
            abd_cross_blocks=_cross,
            abd_barrier_pairs=_abd_barrier_pairs,
            device=self.device,
        )

        # ══════════════════════════════════════════════════════════════
        # Redirect barrier/friction J^T*H*J into block-CSR (after assembly)
        # ══════════════════════════════════════════════════════════════
        # assemble_unified_system fills CSR diagonal + joint cross-body.
        # Now add barrier/friction cross-body coupling via CSR redirect.

        _op = self._unified_op
        if (_has_barrier_matvec or _has_friction_matvec) and _n_free_bodies > 0 and _op._abd_csr_lookup is not None:
            _op.zero_csr_barrier_flat()
            _n_free = _n_free_bodies
            _csr_flat = _op._abd_csr_barrier_flat
            _csr_lookup = _op._abd_csr_lookup
            _body_to_free = self._unified_dof.body_to_free_idx_gpu

            _csr_common = [_csr_flat, _csr_lookup, _body_to_free, _n_free]

            if _has_barrier_matvec:
                if self._n_pt_candidates > 0:
                    wp.launch(abd_pt_csr_redirect_kernel, dim=self._n_pt_candidates,
                              inputs=[self._pt_cached_H, self._pt_candidates,
                                      self._pt_active, s.surf_tris,
                                      s.abd_rest_positions, s.particle_affine]
                                      + _csr_common + [self._n_pt_candidates],
                              device=self.device)
                if self._n_ee_candidates > 0:
                    wp.launch(abd_ee_csr_redirect_kernel, dim=self._n_ee_candidates,
                              inputs=[self._ee_cached_H, self._ee_candidates,
                                      self._ee_active, s.surf_edges,
                                      s.abd_rest_positions, s.particle_affine]
                                      + _csr_common + [self._n_ee_candidates],
                              device=self.device)
                if self._n_pe_candidates > 0:
                    wp.launch(abd_pe_csr_redirect_kernel, dim=self._n_pe_candidates,
                              inputs=[self._pe_cached_H, self._pe_candidates,
                                      self._pe_active, s.surf_edges,
                                      s.abd_rest_positions, s.particle_affine]
                                      + _csr_common + [self._n_pe_candidates],
                              device=self.device)
                if self._n_pp_candidates > 0:
                    wp.launch(abd_pp_csr_redirect_kernel, dim=self._n_pp_candidates,
                              inputs=[self._pp_cached_H, self._pp_candidates,
                                      self._pp_active,
                                      s.abd_rest_positions, s.particle_affine]
                                      + _csr_common + [self._n_pp_candidates],
                              device=self.device)

            if _has_friction_matvec:
                if self._n_pt_friction_candidates > 0:
                    wp.launch(abd_pt_csr_redirect_kernel, dim=self._n_pt_friction_candidates,
                              inputs=[self._pt_friction_cached_H,
                                      self._pt_friction_candidates,
                                      self._pt_friction_active_saved, s.surf_tris,
                                      s.abd_rest_positions, s.particle_affine]
                                      + _csr_common + [self._n_pt_friction_candidates],
                              device=self.device)
                if self._n_ee_friction_candidates > 0:
                    wp.launch(abd_ee_csr_redirect_kernel, dim=self._n_ee_friction_candidates,
                              inputs=[self._ee_friction_cached_H,
                                      self._ee_friction_candidates,
                                      self._ee_friction_active_saved, s.surf_edges,
                                      s.abd_rest_positions, s.particle_affine]
                                      + _csr_common + [self._n_ee_friction_candidates],
                              device=self.device)
                if self._n_pe_friction_candidates > 0:
                    wp.launch(abd_pe_csr_redirect_kernel, dim=self._n_pe_friction_candidates,
                              inputs=[self._pe_friction_cached_H,
                                      self._pe_friction_candidates,
                                      self._pe_friction_active_saved, s.surf_edges,
                                      s.abd_rest_positions, s.particle_affine]
                                      + _csr_common + [self._n_pe_friction_candidates],
                              device=self.device)
                if self._n_pp_friction_candidates > 0:
                    wp.launch(abd_pp_csr_redirect_kernel, dim=self._n_pp_friction_candidates,
                              inputs=[self._pp_friction_cached_H,
                                      self._pp_friction_candidates,
                                      self._pp_friction_active_saved,
                                      s.abd_rest_positions, s.particle_affine]
                                      + _csr_common + [self._n_pp_friction_candidates],
                              device=self.device)

            # Symmetrize CSR barrier buffer
            wp.launch(abd_symmetrize_csr_kernel, dim=_n_free,
                      inputs=[_csr_flat, _op._abd_csr_offsets, _op._abd_csr_columns,
                              _csr_lookup, _n_free],
                      device=self.device)

            # Add barrier flat buffer to CSR mat12d values
            wp.launch(abd_add_csr_flat_to_values_kernel, dim=_op._abd_csr_nnz,
                      inputs=[_csr_flat, _op._abd_csr_values, _op._abd_csr_nnz],
                      device=self.device)

        # ══════════════════════════════════════════════════════════════
        # Compute friction diagonal addon for preconditioner
        # ══════════════════════════════════════════════════════════════
        # Friction cloth-cloth is in DOF-space matvec (not in BSR).
        # The preconditioner needs friction diagonal to match the operator.
        _friction_diag_buf = None
        _n_free_verts = self._unified_dof.n_free_verts
        if _has_friction_matvec and _n_free_verts > 0:
            from ..solver.unified_barrier_matvec import (
                friction_diag_pt_kernel, friction_diag_ee_kernel,
                friction_diag_pe_kernel, friction_diag_pp_kernel,
            )
            if not hasattr(self, '_friction_diag_buf') or len(self._friction_diag_buf) < _n_free_verts * 9:
                self._friction_diag_buf = wp.zeros(_n_free_verts * 9, dtype=wp.float64, device=self.device)
            self._friction_diag_buf.zero_()
            _friction_diag_buf = self._friction_diag_buf
            _abd_dofs = self._unified_dof.n_abd_dofs
            _vtd = self._unified_dof.vert_to_dof_offset_gpu

            if self._n_pt_friction_candidates > 0:
                wp.launch(friction_diag_pt_kernel, dim=self._n_pt_friction_candidates,
                          inputs=[self._pt_friction_cached_H, self._pt_friction_candidates,
                                  self._pt_friction_active_saved, s.surf_tris,
                                  s.particle_affine, _vtd, _friction_diag_buf, _abd_dofs],
                          device=self.device)
            if self._n_ee_friction_candidates > 0:
                wp.launch(friction_diag_ee_kernel, dim=self._n_ee_friction_candidates,
                          inputs=[self._ee_friction_cached_H, self._ee_friction_candidates,
                                  self._ee_friction_active_saved, s.surf_edges,
                                  s.particle_affine, _vtd, _friction_diag_buf, _abd_dofs],
                          device=self.device)
            if self._n_pe_friction_candidates > 0:
                wp.launch(friction_diag_pe_kernel, dim=self._n_pe_friction_candidates,
                          inputs=[self._pe_friction_cached_H, self._pe_friction_candidates,
                                  self._pe_friction_active_saved, s.surf_edges,
                                  s.particle_affine, _vtd, _friction_diag_buf, _abd_dofs],
                          device=self.device)
            if self._n_pp_friction_candidates > 0:
                wp.launch(friction_diag_pp_kernel, dim=self._n_pp_friction_candidates,
                          inputs=[self._pp_friction_cached_H, self._pp_friction_candidates,
                                  self._pp_friction_active_saved,
                                  s.particle_affine, _vtd, _friction_diag_buf, _abd_dofs],
                          device=self.device)

        # ══════════════════════════════════════════════════════════════
        # Build preconditioner from complete operator (CSR includes barrier)
        # ══════════════════════════════════════════════════════════════
        self._unified_precond.build_from_operator(_op, friction_diag_buf=_friction_diag_buf)

        # ══════════════════════════════════════════════════════════════
        # Register DOF-space barrier/friction matvec kernels on operator
        # ══════════════════════════════════════════════════════════════
        # Barrier: skip soft-soft (BSR) + ABD-ABD (CSR), handle cross only.
        # Friction: skip ABD-ABD (CSR), handle soft-soft + cross.

        from ..solver.unified_barrier_matvec import (
            barrier_dof_matvec_pt_kernel, barrier_dof_matvec_ee_kernel,
            barrier_dof_matvec_pe_kernel, barrier_dof_matvec_pp_kernel,
            friction_dof_matvec_pt_kernel, friction_dof_matvec_ee_kernel,
            friction_dof_matvec_pe_kernel, friction_dof_matvec_pp_kernel,
        )
        _dof = self._unified_dof
        _common_inputs = [
            s.particle_affine, s.abd_rest_positions,
            _dof.body_to_free_idx_gpu, _dof.vert_to_dof_offset_gpu,
        ]

        if _has_barrier_matvec:
            if self._n_pt_candidates > 0:
                self._unified_op.add_barrier_dof_matvec(
                    barrier_dof_matvec_pt_kernel, self._n_pt_candidates,
                    [self._pt_cached_H, self._pt_candidates, self._pt_active,
                     s.surf_tris] + _common_inputs)
            if self._n_ee_candidates > 0:
                self._unified_op.add_barrier_dof_matvec(
                    barrier_dof_matvec_ee_kernel, self._n_ee_candidates,
                    [self._ee_cached_H, self._ee_candidates, self._ee_active,
                     s.surf_edges] + _common_inputs)
            if self._n_pe_candidates > 0:
                self._unified_op.add_barrier_dof_matvec(
                    barrier_dof_matvec_pe_kernel, self._n_pe_candidates,
                    [self._pe_cached_H, self._pe_candidates, self._pe_active,
                     s.surf_edges] + _common_inputs)
            if self._n_pp_candidates > 0:
                self._unified_op.add_barrier_dof_matvec(
                    barrier_dof_matvec_pp_kernel, self._n_pp_candidates,
                    [self._pp_cached_H, self._pp_candidates, self._pp_active]
                    + _common_inputs)

        if _has_friction_matvec:
            if self._n_pt_friction_candidates > 0:
                self._unified_op.add_barrier_dof_matvec(
                    friction_dof_matvec_pt_kernel, self._n_pt_friction_candidates,
                    [self._pt_friction_cached_H, self._pt_friction_candidates,
                     self._pt_friction_active_saved, s.surf_tris] + _common_inputs)
            if self._n_ee_friction_candidates > 0:
                self._unified_op.add_barrier_dof_matvec(
                    friction_dof_matvec_ee_kernel, self._n_ee_friction_candidates,
                    [self._ee_friction_cached_H, self._ee_friction_candidates,
                     self._ee_friction_active_saved, s.surf_edges] + _common_inputs)
            if self._n_pe_friction_candidates > 0:
                self._unified_op.add_barrier_dof_matvec(
                    friction_dof_matvec_pe_kernel, self._n_pe_friction_candidates,
                    [self._pe_friction_cached_H, self._pe_friction_candidates,
                     self._pe_friction_active_saved, s.surf_edges] + _common_inputs)
            if self._n_pp_friction_candidates > 0:
                self._unified_op.add_barrier_dof_matvec(
                    friction_dof_matvec_pp_kernel, self._n_pp_friction_candidates,
                    [self._pp_friction_cached_H, self._pp_friction_candidates,
                     self._pp_friction_active_saved] + _common_inputs)

        # Build unified RHS
        abd_proxy_idx = s.abd_proxy_idx if self._abd_enabled else None
        rhs = build_unified_rhs(
            self._unified_dof, neg_g,
            abd_proxy_idx=abd_proxy_idx,
            device=self.device,
        )

        # Solve
        t1 = _time.perf_counter()
        n_dofs = self._unified_dof.n_total_dofs

        if n_dofs > 200:
            _pcg_tol = 1e-3
            _pcg_check = 10
            _pcg_max_iter = 1000
        else:
            _pcg_tol = 1e-6
            _pcg_check = 1
            _pcg_max_iter = 1000
        x_sol = self._unified_pcg.solve(
            self._unified_op, self._unified_precond, rhs,
            tol=_pcg_tol, max_iter=_pcg_max_iter, check_interval=_pcg_check,
        )
        t2 = _time.perf_counter()

        iters = self._unified_pcg.last_iterations
        if iters >= _pcg_max_iter:
            logger.warning("    UnifiedPCG did not converge in %d iters (n_dofs=%d)",
                           _pcg_max_iter, n_dofs)
        if _verbose:
            logger.debug("    UnifiedPCG: %d iters, assembly=%.1fms, solve=%.1fms",
                         iters, 1000 * (t1 - t0), 1000 * (t2 - t1))

        # Scatter solution back to vertex space
        scatter_unified_solution(
            self._unified_dof, x_sol, self._unified_dx,
            abd_proxy_idx=abd_proxy_idx,
            rest_pos=s.abd_rest_positions if self._abd_enabled else None,
            particle_affine=s.particle_affine if self._abd_enabled else None,
            device=self.device,
        )

        return self._unified_dx

    def _scan_abd_barrier_pairs(self):
        """Scan active barrier/friction contacts for unique ABD body pairs (GPU).

        Uses GPU kernels to mark a bitmap on device, then compares with cached
        bitmap to skip CSR rebuild when the sparsity pattern hasn't changed.

        Returns a list of (free_body_i, free_body_j) tuples (free body indices),
        or None if the pattern is unchanged from last call.
        """
        import numpy as np
        s = self.state
        dof = self._unified_dof
        n_free = dof.n_abd_bodies
        bitmap_size = n_free * n_free

        # Allocate/reuse bitmap
        if not hasattr(self, '_abd_pair_bitmap') or len(self._abd_pair_bitmap) < bitmap_size:
            self._abd_pair_bitmap = wp.zeros(bitmap_size, dtype=wp.int32, device=self.device)
            self._abd_pair_bitmap_prev = None
            self._abd_cached_pairs = []
        else:
            self._abd_pair_bitmap.zero_()

        bitmap = self._abd_pair_bitmap
        b2f = dof.body_to_free_idx_gpu

        def _launch_scan(kernel, n_cands, cands_attr, active_attr, extra_inputs):
            if n_cands == 0:
                return
            cands_gpu = getattr(self, cands_attr, None)
            active_gpu = getattr(self, active_attr, None)
            if cands_gpu is None or active_gpu is None:
                return
            wp.launch(kernel, dim=n_cands,
                      inputs=[cands_gpu, active_gpu] + extra_inputs +
                             [s.particle_affine, b2f, bitmap, n_free, n_cands],
                      device=self.device)

        # Barrier contacts
        _launch_scan(abd_scan_pt_pairs_kernel, self._n_pt_candidates,
                     '_pt_candidates', '_pt_active', [s.surf_tris])
        _launch_scan(abd_scan_ee_pairs_kernel, self._n_ee_candidates,
                     '_ee_candidates', '_ee_active', [s.surf_edges])
        _launch_scan(abd_scan_pe_pairs_kernel, self._n_pe_candidates,
                     '_pe_candidates', '_pe_active', [s.surf_edges])
        _launch_scan(abd_scan_pp_pairs_kernel, self._n_pp_candidates,
                     '_pp_candidates', '_pp_active', [])

        # Friction contacts
        if self._mesh_friction_enabled and self._friction_candidates_saved:
            _launch_scan(abd_scan_pt_pairs_kernel, self._n_pt_friction_candidates,
                         '_pt_friction_candidates', '_pt_friction_active_saved', [s.surf_tris])
            _launch_scan(abd_scan_ee_pairs_kernel, self._n_ee_friction_candidates,
                         '_ee_friction_candidates', '_ee_friction_active_saved', [s.surf_edges])
            _launch_scan(abd_scan_pe_pairs_kernel, self._n_pe_friction_candidates,
                         '_pe_friction_candidates', '_pe_friction_active_saved', [s.surf_edges])
            _launch_scan(abd_scan_pp_pairs_kernel, self._n_pp_friction_candidates,
                         '_pp_friction_candidates', '_pp_friction_active_saved', [])

        # Quick check: compare bitmap with previous (GPU-side)
        bitmap_np = bitmap.numpy()[:bitmap_size]
        if self._abd_pair_bitmap_prev is not None and np.array_equal(bitmap_np, self._abd_pair_bitmap_prev):
            return None  # Unchanged — caller skips CSR rebuild

        self._abd_pair_bitmap_prev = bitmap_np.copy()

        # Vectorized upper-triangle extraction
        bitmap_2d = bitmap_np.reshape(n_free, n_free)
        ii, jj = np.where(np.triu(bitmap_2d, k=1) > 0)
        pairs = [(int(ii[k]), int(jj[k])) for k in range(len(ii))]
        pairs += [(j, i) for (i, j) in pairs]
        self._abd_cached_pairs = pairs
        return pairs
