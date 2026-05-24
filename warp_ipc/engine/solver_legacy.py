"""
Legacy BSR solver mixin: Hessian assembly + PCG/dense solve for mixed scenes.
"""

import numpy as np
import warp as wp
from ..core.types import vec3d, mat33d, mat66d, mat99d, mat1212d
from ..kernels.constitution import eval_snh_hessian_kernel
from ..kernels.neo_hookean import eval_nh_hessian_kernel
from ..kernels.half_plane import eval_half_plane_barrier_hessian_kernel
from ..kernels.friction import eval_hp_friction_hessian_kernel
from ..kernels.soft_position_constraint import add_spc_to_bsr_diagonal_kernel
from ..kernels.soft_vertex_stitch import add_stitch_to_bsr_kernel
from ..kernels.hookean_spring import add_spring_hessian_to_bsr_kernel
from ..kernels.kirchhoff_rod_bending import add_krb_hessian_to_bsr_kernel
from ..kernels.baraff_witkin_shell import bws_hessian_matvec_kernel, bws_diagonal_kernel, bws_hessian_scatter_kernel
from ..kernels.discrete_shell_bending import dsb_hessian_matvec_kernel, dsb_diagonal_kernel, dsb_hessian_scatter_kernel
from ..kernels.abd import (
    abd_redirect_hp_hessian_kernel, abd_build_combined_hessian_kernel,
    abd_contact_diag_reduce_kernel, abd_apply_diag_redirect_kernel,
    abd_precond_inverse_kernel, abd_dbc_override_kernel,
    add_abd_hessians_to_bsr_kernel, abd_add_flat_to_combined_kernel,
    abd_zero_non_abd_kernel, zero_masked_cached_H_12x12,
    zero_masked_cached_H_9x9, zero_masked_cached_H_6x6,
    zero_non_cloth_triplets_16, zero_non_cloth_triplets_9,
    zero_non_cloth_triplets_4,
)
from ..kernels.mesh_contact import (
    add_contact_diag_to_precond_kernel,
    pt_barrier_precompute_kernel, ee_barrier_precompute_kernel,
    pe_barrier_precompute_kernel, pp_barrier_precompute_kernel,
    pt_barrier_diagonal_kernel, ee_barrier_diagonal_kernel,
    pe_barrier_diagonal_kernel, pp_barrier_diagonal_kernel,
)
from ..kernels.mesh_friction import (
    pt_friction_precompute_kernel, ee_friction_precompute_kernel,
    pe_friction_precompute_kernel, pp_friction_precompute_kernel,
    pt_friction_diagonal_kernel, ee_friction_diagonal_kernel,
    pe_friction_diagonal_kernel, pp_friction_diagonal_kernel,
)
from ._kernels import (
    _add_mat1212_kernel, _add_to_bsr_diagonal_kernel,
    _add_to_bsr_diagonal_skip_abd_kernel, _apply_block_jacobi_skip_abd_kernel,
    _apply_abd_12x12_precond_kernel,
)

class LegacySolverMixin:
    """Mixin: Legacy BSR solver — Hessian assembly + PCG/dense solve for mixed scenes."""

    def _hessian_solve(self, neg_g: wp.array) -> wp.array:
        """Build Hessian and solve H*dx = neg_g."""
        if hasattr(self, '_pcg_iter_log'):
            import time as _time
            self._hessian_solve_start = _time.perf_counter()
        s = self.state

        # Unified PCG solver path
        if self.solver_mode == "unified_pcg":
            return self._hessian_solve_unified(neg_g)

        # Fast path: ABD-only scenes use reduced dense solve on proxy DOFs.
        # With 4 bodies × 4 proxies = 16 DOFs (48 scalars), direct solve is fast.
        # Barrier contact coupling fills off-diagonal blocks via J^T*H*J redirect.
        # For large scenes (>40 free bodies / 480 DOFs), dense solve is O(n^3) and
        # the 378MB H_reduced download dominates. Fall back to BSR+PCG path instead.
        abd_only = (self._abd_enabled and s.n_tets == 0
                    and not self._shell_enabled and not self._dsb_enabled
                    and not self._krb_enabled)
        if abd_only:
            if not hasattr(self, '_cached_n_abd_free'):
                n_fixed = int(s.abd_is_fixed.numpy().sum()) if self._abd_has_fixed else 0
                self._cached_n_abd_free = s.n_abd_bodies - n_fixed
            # Small scenes: always use fast path (GPU redirect + dense solve)
            # Large scenes: use fast path only when no active mesh contacts
            #   (block-diagonal solve). When contacts exist, fall through to
            #   BSR+PCG which handles cross-body coupling on GPU.
            # Use candidate counts (not active counts) to detect mesh contacts
            _has_mesh_candidates = (self._n_pt_candidates > 0 or
                                    self._n_ee_candidates > 0 or
                                    self._n_pe_candidates > 0 or
                                    self._n_pp_candidates > 0)
            if self._cached_n_abd_free <= 40 or not _has_mesh_candidates:
                return self._abd_hessian_solve_fast(neg_g)
            else:
                # Large ABD with mesh contacts: reduced PCG (no BSR needed)
                return self._abd_hessian_solve_pcg(neg_g)

        # Compute per-element Hessians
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

        # Update BSR sparsity with dynamic contact candidates.
        # For mixed cloth+ABD scenes: put ALL barrier in BSR. Cloth-cloth
        # coupling is correctly captured by BSR; ABD mesh vertex entries are
        # inert (p=0 in PCG due to preconditioner). The extra_matvec only
        # handles ABD-involved pairs (cloth-only cached_H is zeroed).
        self._barrier_in_bsr = False
        if self._mesh_contact_enabled and not self._abd_enabled:
            self._barrier_in_bsr = True
            # Only rebuild BSR sparsity when candidates change (once per frame).
            # Within a frame, BSR structure is fixed; only values change.
            if getattr(self, '_contact_bsr_dirty', True):
                self._update_contact_bsr_sparsity()
                self._contact_bsr_dirty = False

        # Assemble global BSR (elastic + kinetic + shell + bending + contact)
        self.assembler.begin_assembly()
        self.assembler.fill_tet_hessians(self._elem_hessians, s.tet_indices)
        # For ABD: use abd_hessian_mass (zeros at ABD mesh verts) so vertex-level
        # kinetic Hessian is zero for ABD mesh verts. Proxy-level kinetic is in
        # the combined 12x12 ABD Hessian (from abd_proxy_mass).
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
        # Contact barrier Hessian:
        # Scatter to BSR when barrier_in_bsr is set. For mixed cloth+ABD scenes,
        # this puts cloth-cloth barrier coupling in BSR for better PCG preconditioning.
        # ABD mesh vertex entries in BSR are inert (zeroed by preconditioner),
        # but ABD body-level coupling goes through extra_matvec J^T redirect.
        if self._barrier_in_bsr:
            self.assembler.fill_contact_hessians(
                s.positions, s.surf_tris, s.surf_edges,
                getattr(self, '_pt_candidates', None), getattr(self, '_pt_active', None),
                getattr(self, '_ee_candidates', None), getattr(self, '_ee_active', None),
                getattr(self, '_pe_candidates', None), getattr(self, '_pe_active', None),
                getattr(self, '_pp_candidates', None), getattr(self, '_pp_active', None),
                s.thicknesses, s.d_hats, self._pt_kappas, self._ee_kappas, self._pe_kappas, self._pp_kappas, s.dt_sq,
                rest_positions=s.rest_positions,
            )
            # For mixed cloth+ABD scenes: zero BSR triplets for non-cloth-only pairs.
            # Only cloth-cloth barrier should be in BSR; mixed/ABD pairs go through
            # extra_matvec with J^T redirect (BSR can't represent ABD affine coupling).
            if self._abd_enabled:
                asm = self.assembler
                if self._n_pt_candidates > 0 and hasattr(self, '_pt_cloth_only_mask'):
                    wp.launch(zero_non_cloth_triplets_16, dim=self._n_pt_candidates,
                              inputs=[self._pt_cloth_only_mask, asm._pt_offset, asm._triplet_values],
                              device=self.device)
                if self._n_ee_candidates > 0 and hasattr(self, '_ee_cloth_only_mask'):
                    wp.launch(zero_non_cloth_triplets_16, dim=self._n_ee_candidates,
                              inputs=[self._ee_cloth_only_mask, asm._ee_offset, asm._triplet_values],
                              device=self.device)
                if self._n_pe_candidates > 0 and hasattr(self, '_pe_cloth_only_mask'):
                    wp.launch(zero_non_cloth_triplets_9, dim=self._n_pe_candidates,
                              inputs=[self._pe_cloth_only_mask, asm._pe_offset, asm._triplet_values],
                              device=self.device)
                if self._n_pp_candidates > 0 and hasattr(self, '_pp_cloth_only_mask'):
                    wp.launch(zero_non_cloth_triplets_4, dim=self._n_pp_candidates,
                              inputs=[self._pp_cloth_only_mask, asm._pp_offset, asm._triplet_values],
                              device=self.device)
        H_bsr = self.assembler.finalize()

        # ABD: build proxy combined Hessian (mass + orth + DBC + STC)
        # Barrier/friction redirect will be added below BEFORE BSR scatter.
        if self._abd_enabled:
            # All-GPU path: orth + SPD project + mass + STC in one kernel (no CPU sync)
            # DBC is added from cached GPU array (frame-constant)
            if self._spc_enabled:
                self._abd_compute_dbc_hessian()

            # Prepare STC mass array (may be None)
            has_stc = 1 if self._stc_enabled else 0
            stc_arr = s.abd_stc_mass if self._stc_enabled else s.abd_proxy_mass  # dummy

            wp.launch(
                abd_build_combined_hessian_kernel, dim=s.n_abd_bodies,
                inputs=[
                    s.positions, s.abd_proxy_idx, s.abd_volumes,
                    s.abd_kappa_affine, s.dt_sq, s.abd_proxy_mass,
                    stc_arr, has_stc, s.n_abd_bodies,
                    self._abd_combined_hessian,
                ],
                device=self.device,
            )

            # Add DBC from cached GPU array
            if self._spc_enabled:
                wp.launch(
                    _add_mat1212_kernel, dim=s.n_abd_bodies,
                    inputs=[self._abd_combined_hessian, self._abd_dbc_hessian,
                            s.n_abd_bodies],
                    device=self.device,
                )

            # Zero flat buffer for atomic HP redirect accumulation
            self._abd_combined_hessian_flat.zero_()

            # --- CPU-batched joint + HP redirect: ONE download, ONE upload ---
            # Collect HP redirect data on GPU first, then batch all CPU work
            _needs_cpu_combined = (self._rj_enabled or self._pj_enabled or
                                   self._art_enabled or self._hp_contact_enabled
                                   or self._ext_kinetic_bodies)

        # Add SPC Hessian to BSR diagonal (strength*mass*I)
        if self._spc_enabled:
            wp.launch(
                add_spc_to_bsr_diagonal_kernel, dim=s.n_verts,
                inputs=[
                    H_bsr.offsets, H_bsr.columns, H_bsr.values,
                    s.masses, s.constraint_strengths, s.is_constrained,
                ],
                device=self.device,
            )

        # Add stitch Hessian to BSR (diagonal + off-diagonal)
        if self._stitch_enabled:
            wp.launch(
                add_stitch_to_bsr_kernel, dim=s.n_stitches,
                inputs=[
                    H_bsr.offsets, H_bsr.columns, H_bsr.values,
                    s.stitch_pairs, s.stitch_kappas,
                ],
                device=self.device,
            )

        # Add spring Hessian to BSR (diagonal + off-diagonal)
        if self._spring_enabled:
            wp.launch(
                add_spring_hessian_to_bsr_kernel, dim=s.n_springs,
                inputs=[
                    s.positions, s.spring_edges, s.spring_rest_lengths,
                    s.spring_kappa_effs,
                    H_bsr.offsets, H_bsr.columns, H_bsr.values,
                ],
                device=self.device,
            )

        # Add Kirchhoff Rod Bending Hessian to BSR (3x3 blocks)
        if self._krb_enabled:
            wp.launch(
                add_krb_hessian_to_bsr_kernel, dim=s.n_krb_hinges,
                inputs=[
                    s.positions, s.krb_hinges, s.krb_rest_lengths,
                    s.krb_kappa_effs, s.krb_thicknesses,
                    H_bsr.offsets, H_bsr.columns, H_bsr.values,
                ],
                device=self.device,
            )

        # Add half-plane barrier Hessian to BSR diagonal (FEM) / collect data for ABD redirect
        # GPU kernels run first; ABD redirect is batched later with ONE combined_hessian download
        _hp_redirect_data = []  # list of (cv_np, hvals_np) for batched CPU redirect
        if self._hp_contact_enabled:
            kappa_dt2 = s.kappa * s.dt_sq
            eps_vh = s.eps_velocity * s.dt
            bsr_diag_kernel = (_add_to_bsr_diagonal_skip_abd_kernel
                               if self._abd_enabled else _add_to_bsr_diagonal_kernel)

            for hp_idx, (plane_P, plane_N) in enumerate(s.half_planes):
                n_c = self._hp_n_contacts.get(hp_idx, 0)
                if n_c == 0:
                    continue
                hp_elem_id = s.hp_contact_element_ids[hp_idx]
                wp.launch(
                    eval_half_plane_barrier_hessian_kernel, dim=n_c,
                    inputs=[
                        self._hp_contact_verts[hp_idx], s.positions, s.thicknesses,
                        plane_P, plane_N, s.d_hats, s.kappa, s.dt_sq,
                        self._hp_hessian_rows[hp_idx],
                        self._hp_hessian_cols[hp_idx],
                        self._hp_hessian_vals[hp_idx],
                    ],
                    device=self.device,
                )
                if self._abd_enabled:
                    wp.launch(
                        bsr_diag_kernel, dim=n_c,
                        inputs=[
                            H_bsr.offsets, H_bsr.columns, H_bsr.values,
                            self._hp_contact_verts[hp_idx],
                            self._hp_hessian_vals[hp_idx],
                            s.particle_affine,
                        ],
                        device=self.device,
                    )
                    # GPU redirect: J^T*H*J directly to combined_hessian (no CPU)
                    wp.launch(
                        abd_redirect_hp_hessian_kernel, dim=n_c,
                        inputs=[
                            self._hp_contact_verts[hp_idx],
                            self._hp_hessian_vals[hp_idx],
                            s.abd_rest_positions, s.particle_affine,
                            s.abd_proxy_idx, self._abd_combined_hessian_flat, s.n_abd_bodies],
                        device=self.device,
                    )
                else:
                    wp.launch(
                        _add_to_bsr_diagonal_kernel, dim=n_c,
                        inputs=[
                            H_bsr.offsets, H_bsr.columns, H_bsr.values,
                            self._hp_contact_verts[hp_idx],
                            self._hp_hessian_vals[hp_idx],
                        ],
                        device=self.device,
                    )

                # Friction Hessian
                if self._friction_enabled:
                    wp.launch(
                        eval_hp_friction_hessian_kernel, dim=n_c,
                        inputs=[
                            self._hp_contact_verts[hp_idx], s.positions,
                            s.x_prev, s.thicknesses, plane_P, plane_N,
                            s.d_hats, kappa_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, hp_elem_id, eps_vh,
                            self._hp_friction_hessian_rows[hp_idx],
                            self._hp_friction_hessian_cols[hp_idx],
                            self._hp_friction_hessian_vals[hp_idx],
                        ],
                        device=self.device,
                    )
                    if self._abd_enabled:
                        wp.launch(
                            bsr_diag_kernel, dim=n_c,
                            inputs=[
                                H_bsr.offsets, H_bsr.columns, H_bsr.values,
                                self._hp_contact_verts[hp_idx],
                                self._hp_friction_hessian_vals[hp_idx],
                                s.particle_affine,
                            ],
                            device=self.device,
                        )
                        # GPU redirect for friction too
                        wp.launch(
                            abd_redirect_hp_hessian_kernel, dim=n_c,
                            inputs=[
                                self._hp_contact_verts[hp_idx],
                                self._hp_friction_hessian_vals[hp_idx],
                                s.abd_rest_positions, s.particle_affine,
                                s.abd_proxy_idx, self._abd_combined_hessian_flat, s.n_abd_bodies],
                            device=self.device,
                        )
                    else:
                        wp.launch(
                            _add_to_bsr_diagonal_kernel, dim=n_c,
                            inputs=[
                                H_bsr.offsets, H_bsr.columns, H_bsr.values,
                                self._hp_contact_verts[hp_idx],
                                self._hp_friction_hessian_vals[hp_idx],
                            ],
                            device=self.device,
                        )

        # ABD: Add HP redirect contributions from flat buffer to mat buffer
        if self._abd_enabled and self._hp_contact_enabled:
            wp.launch(
                abd_add_flat_to_combined_kernel, dim=s.n_abd_bodies,
                inputs=[self._abd_combined_hessian_flat, self._abd_combined_hessian,
                        s.n_abd_bodies],
                device=self.device,
            )

        # ABD: Batched CPU work on combined_hessian — joints only (HP now on GPU)
        if self._abd_enabled:
            _needs_cpu = (self._rj_enabled or self._pj_enabled or
                          self._art_enabled or self._ext_kinetic_bodies)
            if _needs_cpu:
                combined_np = self._abd_combined_hessian.numpy()
                cross_blocks = []

                # Joint hessians (constant, fast)
                if self._rj_enabled:
                    self._rj_add_hessian(combined_np)
                    cross_blocks.extend(self._rj_cross_hessians)
                if self._pj_enabled:
                    self._pj_add_hessian(combined_np)
                    cross_blocks.extend(self._pj_cross_hessians)
                if self._art_enabled:
                    self._art_add_hessian(combined_np, cross_blocks)

                # Regularize external_kinetic bodies
                if self._ext_kinetic_bodies:
                    eps_reg = 1.0
                    for bid in self._ext_kinetic_bodies:
                        combined_np[bid] += eps_reg * np.eye(12)

                # DBC: override combined Hessian to identity for fixed bodies
                if self._abd_has_fixed:
                    is_fixed_np = self._cached_is_fixed_np
                    for bid in range(s.n_abd_bodies):
                        if is_fixed_np[bid]:
                            combined_np[bid] = np.eye(12)

                self._abd_combined_hessian = wp.array(
                    combined_np, dtype=mat1212d, device=self.device)

                # Scatter cross-body blocks to BSR
                if cross_blocks:
                    self._scatter_cross_body_hessian_to_bsr(H_bsr, cross_blocks)

            elif self._abd_has_fixed:
                # No joints, but still need DBC for fixed bodies
                wp.launch(
                    abd_dbc_override_kernel, dim=s.n_abd_bodies,
                    inputs=[self._abd_combined_hessian, s.abd_is_fixed,
                            s.n_abd_bodies],
                    device=self.device,
                )

            # Scatter combined 12x12 proxy Hessians to BSR
            wp.launch(
                add_abd_hessians_to_bsr_kernel, dim=s.n_abd_bodies,
                inputs=[
                    H_bsr.offsets, H_bsr.columns, H_bsr.values,
                    s.abd_proxy_idx, self._abd_combined_hessian,
                    s.n_abd_bodies,
                ],
                device=self.device,
            )

        # Extract diagonal for preconditioner (s.masses is always original, never zeroed)
        diag = self.assembler.get_diagonal(s.masses)

        # Shell diagonal is now captured by BSR (no separate scalar diagonal needed)

        # Contact barrier + friction Hessian paths:
        # - No ABD: barrier in BSR (already assembled), friction in extra_matvec
        # - ABD present: barrier + friction both in extra_matvec with ABD J mapping
        #   (BSR scatter at ABD mesh vertex positions is wrong — those are not DOFs)
        extra_mv = None
        _has_barrier_matvec = self._mesh_contact_enabled and self._abd_enabled
        _has_friction_matvec = self._mesh_friction_enabled and self._friction_candidates_saved

        if _has_barrier_matvec or _has_friction_matvec:
            # Build combined barrier+friction matvec (ABD case) or friction-only (no ABD)
            if self._abd_enabled:
                extra_mv = self._abd_barrier_friction_matvec_wrapper
            elif _has_friction_matvec:
                extra_mv = self._mesh_friction_only_matvec

            # Add diagonal preconditioner contributions for matvec terms
            self._contact_diag_scalar.zero_()
            kappa_dt2 = s.kappa * s.dt_sq
            eps_vh = s.eps_velocity * s.dt

            # Barrier diagonal (only when barrier is in matvec, i.e. ABD present)
            if _has_barrier_matvec:
                if self._n_pt_candidates > 0:
                    wp.launch(
                        pt_barrier_diagonal_kernel, dim=self._n_pt_candidates,
                        inputs=[s.positions, s.surf_tris, s.thicknesses,
                                self._pt_candidates, self._pt_active,
                                s.d_hats, self._pt_kappas, s.dt_sq,
                                self._contact_diag_scalar],
                        device=self.device,
                    )
                if self._n_ee_candidates > 0:
                    wp.launch(
                        ee_barrier_diagonal_kernel, dim=self._n_ee_candidates,
                        inputs=[s.positions, s.surf_edges, s.thicknesses,
                                self._ee_candidates, self._ee_active,
                                s.d_hats, self._ee_kappas, s.dt_sq,
                                s.rest_positions, self._contact_diag_scalar],
                        device=self.device,
                    )
                if self._n_pe_candidates > 0:
                    wp.launch(
                        pe_barrier_diagonal_kernel, dim=self._n_pe_candidates,
                        inputs=[s.positions, s.surf_edges, s.thicknesses,
                                self._pe_candidates, self._pe_active,
                                s.d_hats, self._pe_kappas, s.dt_sq,
                                self._contact_diag_scalar],
                        device=self.device,
                    )
                if self._n_pp_candidates > 0:
                    wp.launch(
                        pp_barrier_diagonal_kernel, dim=self._n_pp_candidates,
                        inputs=[s.positions, s.thicknesses,
                                self._pp_candidates, self._pp_active,
                                s.d_hats, self._pp_kappas, s.dt_sq,
                                self._contact_diag_scalar],
                        device=self.device,
                    )

            # Friction diagonal
            if _has_friction_matvec:
                if self._n_pt_friction_candidates > 0:
                    wp.launch(
                        pt_friction_diagonal_kernel, dim=self._n_pt_friction_candidates,
                        inputs=[s.positions, s.x_prev, s.surf_tris,
                                self._pt_friction_candidates, self._pt_friction_active_saved,
                                s.thicknesses, s.d_hats, self._pt_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                                self._contact_diag_scalar],
                        device=self.device,
                    )
                if self._n_ee_friction_candidates > 0:
                    wp.launch(
                        ee_friction_diagonal_kernel, dim=self._n_ee_friction_candidates,
                        inputs=[s.positions, s.x_prev, s.surf_edges,
                                self._ee_friction_candidates, self._ee_friction_active_saved,
                                s.thicknesses, s.d_hats, self._ee_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                                s.rest_positions, self._contact_diag_scalar],
                        device=self.device,
                    )
                if self._n_pe_friction_candidates > 0:
                    wp.launch(
                        pe_friction_diagonal_kernel, dim=self._n_pe_friction_candidates,
                        inputs=[s.positions, s.x_prev, s.surf_edges,
                                self._pe_friction_candidates, self._pe_friction_active_saved,
                                s.thicknesses, s.d_hats, self._pe_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                                self._contact_diag_scalar],
                        device=self.device,
                    )
                if self._n_pp_friction_candidates > 0:
                    wp.launch(
                        pp_friction_diagonal_kernel, dim=self._n_pp_friction_candidates,
                        inputs=[s.positions, s.x_prev,
                                self._pp_friction_candidates, self._pp_friction_active_saved,
                                s.thicknesses, s.d_hats, self._pp_friction_kappas_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                                self._contact_diag_scalar],
                        device=self.device,
                    )

            # Add contact diagonal to preconditioner for cloth vertices.
            # Skip when barrier is in BSR for mixed scenes: BSR diagonal already
            # has cloth-cloth barrier. Adding scalar on top would overestimate
            # and make the preconditioner too conservative.
            if not self._barrier_in_bsr:
                wp.launch(
                    add_contact_diag_to_precond_kernel, dim=s.n_verts,
                    inputs=[self._contact_diag_scalar, diag],
                    device=self.device,
                )

        # Redirect mesh-mesh contact diagonal + build preconditioner in ONE batch.
        # Contact diag for ABD mesh vertices is redirected to 12x12 proxy Hessian
        # via J^T*(d*I)*J. Then preconditioner inverse is computed.
        # Single download + all numpy work + single upload.
        # Skip when no extra_matvec (dense solver will be used, preconditioner unused).
        abd_precond_fn = None
        if self._abd_enabled and (_has_barrier_matvec or _has_friction_matvec):
            # All-GPU: contact diag redirect + preconditioner inverse (no CPU sync)

            # Save pre-redirect combined for reduced solve (GPU copy)
            if not hasattr(self, '_abd_combined_pre_diag_gpu'):
                self._abd_combined_pre_diag_gpu = wp.zeros(
                    s.n_abd_bodies, dtype=mat1212d, device=self.device)
            wp.copy(self._abd_combined_pre_diag_gpu, self._abd_combined_hessian)

            # Contact diag redirect: reduce per-body sums, then apply
            if not hasattr(self, '_diag_rr_sum'):
                self._diag_rr_sum = wp.zeros((s.n_abd_bodies, 9), dtype=wp.float64, device=self.device)
                self._diag_dr_sum = wp.zeros((s.n_abd_bodies, 3), dtype=wp.float64, device=self.device)
                self._diag_d_sum = wp.zeros(s.n_abd_bodies, dtype=wp.float64, device=self.device)

            self._diag_rr_sum.zero_()
            self._diag_dr_sum.zero_()
            self._diag_d_sum.zero_()

            wp.launch(
                abd_contact_diag_reduce_kernel, dim=s.n_verts,
                inputs=[self._contact_diag_scalar, s.abd_rest_positions,
                        s.particle_affine, self._diag_rr_sum,
                        self._diag_dr_sum, self._diag_d_sum, s.n_verts],
                device=self.device,
            )
            wp.launch(
                abd_apply_diag_redirect_kernel, dim=s.n_abd_bodies,
                inputs=[self._diag_rr_sum, self._diag_dr_sum,
                        self._diag_d_sum, self._abd_combined_hessian,
                        s.n_abd_bodies],
                device=self.device,
            )

            # Preconditioner inverse on GPU
            if not hasattr(self, '_abd_precond_inv'):
                self._abd_precond_inv = wp.zeros(
                    s.n_abd_bodies, dtype=mat1212d, device=self.device)
            wp.launch(
                abd_precond_inverse_kernel, dim=s.n_abd_bodies,
                inputs=[self._abd_combined_hessian, self._abd_precond_inv,
                        s.n_abd_bodies],
                device=self.device,
            )

            pa = s.particle_affine
            proxy_idx = s.abd_proxy_idx
            n_bd = s.n_abd_bodies

            def abd_precond_fn(r_vec, z_vec):
                # Pass 1: 3x3 block-Jacobi for non-ABD vertices, z=0 for ABD
                wp.launch(
                    _apply_block_jacobi_skip_abd_kernel,
                    dim=s.n_verts,
                    inputs=[r_vec, diag, pa, z_vec],
                    device=self.device,
                )
                # Pass 2: 12x12 inverse for ABD proxy vertices
                wp.launch(
                    _apply_abd_12x12_precond_kernel,
                    dim=n_bd,
                    inputs=[r_vec, self._abd_precond_inv, proxy_idx, n_bd, z_vec],
                    device=self.device,
                )

        # Precompute full SPD-projected barrier Hessians for cached matvec path.
        # The rank-1 matvec approximation (H ≈ bH * ∇D ⊗ ∇D) lacks tangential
        # stiffness, causing poor Newton directions and contact stagnation.
        # Precompute once per Newton iter, then cached matvec just reads H and does H*v.
        if _has_barrier_matvec:
            if self._n_pt_candidates > 0:
                wp.launch(
                    pt_barrier_precompute_kernel, dim=self._n_pt_candidates,
                    inputs=[s.positions, s.surf_tris, s.thicknesses,
                            self._pt_candidates, self._pt_active,
                            s.d_hats, self._pt_kappas, s.dt_sq,
                            self._pt_cached_H],
                    device=self.device,
                )
            if self._n_ee_candidates > 0:
                wp.launch(
                    ee_barrier_precompute_kernel, dim=self._n_ee_candidates,
                    inputs=[s.positions, s.surf_edges, s.thicknesses,
                            self._ee_candidates, self._ee_active,
                            s.d_hats, self._ee_kappas, s.dt_sq,
                            s.rest_positions, self._ee_cached_H],
                    device=self.device,
                )
            if self._n_pe_candidates > 0:
                wp.launch(
                    pe_barrier_precompute_kernel, dim=self._n_pe_candidates,
                    inputs=[s.positions, s.surf_edges, s.thicknesses,
                            self._pe_candidates, self._pe_active,
                            s.d_hats, self._pe_kappas, s.dt_sq,
                            self._pe_cached_H],
                    device=self.device,
                )
            if self._n_pp_candidates > 0:
                wp.launch(
                    pp_barrier_precompute_kernel, dim=self._n_pp_candidates,
                    inputs=[s.positions, s.thicknesses,
                            self._pp_candidates, self._pp_active,
                            s.d_hats, self._pp_kappas, s.dt_sq,
                            self._pp_cached_H],
                    device=self.device,
                )
            # Zero cached_H for cloth-only candidates when barrier is in BSR.
            # This prevents double-counting: cloth-cloth barrier is in BSR,
            # and zeroed cached_H means extra_matvec skips those pairs.
            if self._barrier_in_bsr and self._abd_enabled:
                if self._n_pt_candidates > 0 and hasattr(self, '_pt_cloth_only_mask'):
                    wp.launch(
                        zero_masked_cached_H_12x12, dim=self._n_pt_candidates,
                        inputs=[self._pt_cached_H, self._pt_cloth_only_mask],
                        device=self.device,
                    )
                if self._n_ee_candidates > 0 and hasattr(self, '_ee_cloth_only_mask'):
                    wp.launch(
                        zero_masked_cached_H_12x12, dim=self._n_ee_candidates,
                        inputs=[self._ee_cached_H, self._ee_cloth_only_mask],
                        device=self.device,
                    )
                if self._n_pe_candidates > 0 and hasattr(self, '_pe_cloth_only_mask'):
                    wp.launch(
                        zero_masked_cached_H_9x9, dim=self._n_pe_candidates,
                        inputs=[self._pe_cached_H, self._pe_cloth_only_mask],
                        device=self.device,
                    )
                if self._n_pp_candidates > 0 and hasattr(self, '_pp_cloth_only_mask'):
                    wp.launch(
                        zero_masked_cached_H_6x6, dim=self._n_pp_candidates,
                        inputs=[self._pp_cached_H, self._pp_cloth_only_mask],
                        device=self.device,
                    )
        # Solve linear system
        has_active_extra_mv = extra_mv is not None

        if self._use_dense_solver and not has_active_extra_mv:
            # No active contacts: extra_mv would be a no-op, skip probing entirely
            return self.dense_solver.solve(H_bsr, neg_g, extra_matvec=None)

        # Direct dense solve for small mixed cloth+ABD scenes with active contact.
        # Eliminates PCG convergence issues from weak diagonal preconditioner.
        # Check actual active barrier pairs (not just broad-phase candidates) to
        # avoid dense solver overhead (~400ms) on non-contact frames (~28ms PCG).
        _n_active_barrier = 0
        if self._abd_enabled and _has_barrier_matvec and s.n_verts < 2000:
            if self._n_pt_candidates > 0:
                _n_active_barrier += int(self._pt_active[:self._n_pt_candidates].numpy().sum())
            if self._n_ee_candidates > 0:
                _n_active_barrier += int(self._ee_active[:self._n_ee_candidates].numpy().sum())
            if self._n_pe_candidates > 0:
                _n_active_barrier += int(self._pe_active[:self._n_pe_candidates].numpy().sum())
            if self._n_pp_candidates > 0:
                _n_active_barrier += int(self._pp_active[:self._n_pp_candidates].numpy().sum())
        if (self._abd_enabled and has_active_extra_mv and
                s.n_verts < 2000 and _has_barrier_matvec and _n_active_barrier > 0):
            if hasattr(self, '_pcg_iter_log'):
                import time as _time
                _t_pcg_start = _time.perf_counter()
            result = self._mixed_dense_barrier_solve(
                H_bsr, neg_g, _has_barrier_matvec, _has_friction_matvec)
            if hasattr(self, '_pcg_iter_log'):
                _t_pcg_end = _time.perf_counter()
                self._pcg_iter_log.append(0)  # 0 = direct solve
                if not hasattr(self, '_pcg_time_log'):
                    self._pcg_time_log = []
                self._pcg_time_log.append(_t_pcg_end - _t_pcg_start)
            return result

        if hasattr(self, '_pcg_iter_log'):
            import time as _time
            _t_pcg_start = _time.perf_counter()
            if not hasattr(self, '_assembly_time_log'):
                self._assembly_time_log = []
            self._assembly_time_log.append(_t_pcg_start - self._hessian_solve_start)

        # Scale PCG iterations for small mixed scenes (cloth+ABD) where stiff
        # barrier coupling makes PCG converge slowly with diagonal preconditioner.
        _pcg_max = min(s.n_verts * 3, 1000) if has_active_extra_mv and s.n_verts < 2000 else 200
        result = self.pcg.solve_fast(
            H_bsr, neg_g, precond_diag=diag,
            max_iter=_pcg_max, check_interval=10,
            extra_matvec=extra_mv, precond_fn=abd_precond_fn,
        )
        # Track PCG iterations for profiling
        if hasattr(self, '_pcg_iter_log'):
            _t_pcg_end = _time.perf_counter()
            pcg_iters = getattr(self.pcg, 'last_iterations', -1)
            self._pcg_iter_log.append(pcg_iters)
            if not hasattr(self, '_pcg_time_log'):
                self._pcg_time_log = []
            self._pcg_time_log.append(_t_pcg_end - _t_pcg_start)
        return result

    def _mixed_dense_barrier_solve(self, H_bsr, neg_g, has_barrier, has_friction):
        """Dense direct solve for small mixed cloth+ABD scenes."""
        import numpy as np
        s = self.state
        n_verts = s.n_verts
        n_dofs = n_verts * 3

        # --- Step 0: Batch all GPU→CPU transfers ---
        wp.synchronize()
        _barrier_cache = {}
        if has_barrier:
            for _name, _nc, _cH, _act, _cands in [
                ('pt', self._n_pt_candidates, getattr(self, '_pt_cached_H', None),
                 getattr(self, '_pt_active', None), getattr(self, '_pt_candidates', None)),
                ('ee', self._n_ee_candidates, getattr(self, '_ee_cached_H', None),
                 getattr(self, '_ee_active', None), getattr(self, '_ee_candidates', None)),
                ('pe', self._n_pe_candidates, getattr(self, '_pe_cached_H', None),
                 getattr(self, '_pe_active', None), getattr(self, '_pe_candidates', None)),
                ('pp', self._n_pp_candidates, getattr(self, '_pp_cached_H', None),
                 getattr(self, '_pp_active', None), getattr(self, '_pp_candidates', None)),
            ]:
                if _nc > 0 and _cH is not None:
                    # Slice warp arrays before .numpy() to avoid transferring full buffer
                    _barrier_cache[_name] = (
                        _cH[:_nc].numpy(), _act[:_nc].numpy(), _cands.numpy())
        # --- Step 1: BSR to dense (vectorized) ---
        offsets_np = H_bsr.offsets.numpy()
        columns_np = H_bsr.columns.numpy()
        values_np = H_bsr.values.numpy()

        if not hasattr(self, '_mixed_H_dense'):
            self._mixed_H_dense = np.zeros((n_dofs, n_dofs), dtype=np.float64)
        H_dense = self._mixed_H_dense
        H_dense[:] = 0.0

        nnz = offsets_np[n_verts]
        block_rows = np.repeat(np.arange(n_verts, dtype=np.int64),
                               np.diff(offsets_np[:n_verts + 1]))
        block_cols = columns_np[:nnz].astype(np.int64)
        r3 = block_rows * 3
        c3 = block_cols * 3
        for di in range(3):
            for dj in range(3):
                H_dense[r3 + di, c3 + dj] = values_np[:nnz, di, dj]

        # --- Step 2: Prepare ABD mapping (cached across Newton iters) ---
        pa_np = self._cached_particle_affine_np
        rest_np = self._cached_abd_rest_np
        surf_tris_np = self._surf_tris_np
        surf_edges_np = self._surf_edges_np

        if not hasattr(self, '_proxy_idx_np_cached'):
            self._proxy_idx_np_cached = s.abd_proxy_idx.numpy()
        proxy_idx_np = self._proxy_idx_np_cached

        is_fixed_np = (self._cached_is_fixed_np
                       if hasattr(self, '_cached_is_fixed_np') and self._abd_has_fixed
                       else None)

        # Cache per-body DOF index array: (n_bodies, 12)
        if not hasattr(self, '_body_dof_arr'):
            n_bodies = s.n_abd_bodies
            self._body_dof_arr = np.zeros((n_bodies, 12), dtype=np.int64)
            for bid in range(n_bodies):
                for k in range(4):
                    vi = proxy_idx_np[bid, k]
                    self._body_dof_arr[bid, 3*k:3*k+3] = [vi*3, vi*3+1, vi*3+2]

        # Cache per-vertex J matrix (3x12) for ABD vertices, None for cloth
        if not hasattr(self, '_J_all'):
            self._J_all = np.zeros((n_verts, 3, 12), dtype=np.float64)
            abd_mask = pa_np >= 0
            abd_verts = np.where(abd_mask)[0]
            for vi in abd_verts:
                r = rest_np[vi]
                for k in range(3):
                    self._J_all[vi, k, 3*k:3*k+3] = r
                    self._J_all[vi, k, 9+k] = 1.0

            # Per-vertex DOF indices: cloth → [vi*3, vi*3+1, vi*3+2], ABD → proxy DOFs
            self._vert_dofs = np.zeros((n_verts, 12), dtype=np.int64)
            self._vert_ndofs = np.zeros(n_verts, dtype=np.int32)
            for vi in range(n_verts):
                bid = pa_np[vi]
                if bid >= 0:
                    self._vert_dofs[vi] = self._body_dof_arr[bid]
                    self._vert_ndofs[vi] = 12
                else:
                    self._vert_dofs[vi, :3] = [vi*3, vi*3+1, vi*3+2]
                    self._vert_ndofs[vi] = 3

        def _scatter_contact_fast(H_np, active_np, verts_all, nv):
            """Fast scatter of contact Hessians: one np.add.at per category.
            Takes pre-transferred numpy arrays (no GPU sync inside)."""
            amask = active_np > 0
            if not amask.any():
                return

            H_act = H_np[amask]  # (n_act, 3*nv, 3*nv)
            verts_act = verts_all[amask]  # (n_act, nv)
            n_act = verts_act.shape[0]
            dim = 3 * nv

            # Classify: cloth (bid<0) vs ABD (bid>=0)
            bids = pa_np[verts_act]  # (n_act, nv)
            any_abd = np.any(bids >= 0, axis=1)

            # --- Fast path: all-cloth stencils (single np.add.at) ---
            cc_mask = ~any_abd
            if cc_mask.any():
                H_cc = H_act[cc_mask]
                v_cc = verts_act[cc_mask]
                n_cc = v_cc.shape[0]
                dofs = np.empty((n_cc, dim), dtype=np.int64)
                for k in range(nv):
                    dofs[:, 3*k:3*k+3] = v_cc[:, k:k+1] * 3 + np.arange(3)
                r_idx = np.broadcast_to(dofs[:, :, None], (n_cc, dim, dim))
                c_idx = np.broadcast_to(dofs[:, None, :], (n_cc, dim, dim))
                np.add.at(H_dense, (r_idx.ravel(), c_idx.ravel()), H_cc.ravel())

            # --- Slow path: stencils with ABD vertices (per-stencil loop) ---
            abd_idx = np.where(any_abd)[0]
            if len(abd_idx) == 0:
                return

            J_all = self._J_all
            body_dof = self._body_dof_arr
            for k in abd_idx:
                H_k = H_act[k]
                v_k = verts_act[k]
                b_k = pa_np[v_k]

                dofs_k = []
                J_k = []
                fixed_k = []
                for s in range(nv):
                    bid = b_k[s]
                    if bid >= 0:
                        dofs_k.append(body_dof[bid])
                        J_k.append(J_all[v_k[s]])
                        fixed_k.append(
                            is_fixed_np[bid] if is_fixed_np is not None else False)
                    else:
                        dofs_k.append(np.array([v_k[s]*3, v_k[s]*3+1, v_k[s]*3+2]))
                        J_k.append(np.eye(3))
                        fixed_k.append(False)

                for si in range(nv):
                    if fixed_k[si]:
                        continue
                    for sj in range(nv):
                        if fixed_k[sj]:
                            continue
                        H_ij = H_k[3*si:3*si+3, 3*sj:3*sj+3]
                        block = J_k[si].T @ H_ij @ J_k[sj]
                        rd, cd = dofs_k[si], dofs_k[sj]
                        np.add.at(H_dense,
                                  (np.broadcast_to(rd[:, None], block.shape).ravel(),
                                   np.broadcast_to(cd[None, :], block.shape).ravel()),
                                  block.ravel())

        def _resolve_pt_verts(cands_np, n):
            verts = np.empty((n, 4), dtype=np.int64)
            verts[:, 0] = cands_np[:n, 0]
            tri_idx = cands_np[:n, 1]
            verts[:, 1] = surf_tris_np[tri_idx, 0]
            verts[:, 2] = surf_tris_np[tri_idx, 1]
            verts[:, 3] = surf_tris_np[tri_idx, 2]
            return verts

        def _resolve_ee_verts(cands_np, n):
            verts = np.empty((n, 4), dtype=np.int64)
            ea = cands_np[:n, 0]; eb = cands_np[:n, 1]
            verts[:, 0] = surf_edges_np[ea, 0]
            verts[:, 1] = surf_edges_np[ea, 1]
            verts[:, 2] = surf_edges_np[eb, 0]
            verts[:, 3] = surf_edges_np[eb, 1]
            return verts

        def _resolve_pe_verts(cands_np, n):
            verts = np.empty((n, 3), dtype=np.int64)
            verts[:, 0] = cands_np[:n, 0]
            ei = cands_np[:n, 1]
            verts[:, 1] = surf_edges_np[ei, 0]
            verts[:, 2] = surf_edges_np[ei, 1]
            return verts

        def _resolve_pp_verts(cands_np, n):
            return cands_np[:n].astype(np.int64)

        # --- Step 3: Scatter barrier Hessians (using pre-transferred data) ---
        if has_barrier:
            for _bname, _nc, _resolve_fn, _nv in [
                ('pt', self._n_pt_candidates, _resolve_pt_verts, 4),
                ('ee', self._n_ee_candidates, _resolve_ee_verts, 4),
                ('pe', self._n_pe_candidates, _resolve_pe_verts, 3),
                ('pp', self._n_pp_candidates, _resolve_pp_verts, 2),
            ]:
                if _nc > 0 and _bname in _barrier_cache:
                    H_np, act_np, cands_np = _barrier_cache[_bname]
                    verts = _resolve_fn(cands_np, _nc)
                    _scatter_contact_fast(H_np, act_np, verts, _nv)

        # --- Step 4: Scatter friction Hessians ---
        if has_friction:
            from ..kernels.mesh_friction import (
                pt_friction_precompute_kernel, ee_friction_precompute_kernel,
                pe_friction_precompute_kernel, pp_friction_precompute_kernel,
            )
            eps_vh = s.eps_velocity * s.dt

            # Launch all friction precompute kernels first
            _fric_data = []
            for _fname, _nc, _cH_attr, _cH_dtype, _precompute, _act, _cands, _resolve, _nv, _extra_inputs in [
                ('pt', self._n_pt_friction_candidates, '_pt_friction_cached_H', mat1212d,
                 pt_friction_precompute_kernel, '_pt_friction_active_saved',
                 '_pt_friction_candidates', _resolve_pt_verts, 4,
                 lambda: [s.positions, s.x_prev, s.surf_tris,
                          self._pt_friction_candidates, self._pt_friction_active_saved,
                          s.thicknesses, s.d_hats, self._pt_friction_kappas_dt2,
                          s.contact_element_ids, s.contact_table_mu,
                          s.n_contact_elements, eps_vh]),
                ('ee', self._n_ee_friction_candidates, '_ee_friction_cached_H', mat1212d,
                 ee_friction_precompute_kernel, '_ee_friction_active_saved',
                 '_ee_friction_candidates', _resolve_ee_verts, 4,
                 lambda: [s.positions, s.x_prev, s.surf_edges,
                          self._ee_friction_candidates, self._ee_friction_active_saved,
                          s.thicknesses, s.d_hats, self._ee_friction_kappas_dt2,
                          s.contact_element_ids, s.contact_table_mu,
                          s.n_contact_elements, eps_vh, s.rest_positions]),
                ('pe', self._n_pe_friction_candidates, '_pe_friction_cached_H', mat99d,
                 pe_friction_precompute_kernel, '_pe_friction_active_saved',
                 '_pe_friction_candidates', _resolve_pe_verts, 3,
                 lambda: [s.positions, s.x_prev, s.surf_edges,
                          self._pe_friction_candidates, self._pe_friction_active_saved,
                          s.thicknesses, s.d_hats, self._pe_friction_kappas_dt2,
                          s.contact_element_ids, s.contact_table_mu,
                          s.n_contact_elements, eps_vh]),
                ('pp', self._n_pp_friction_candidates, '_pp_friction_cached_H', mat66d,
                 pp_friction_precompute_kernel, '_pp_friction_active_saved',
                 '_pp_friction_candidates', _resolve_pp_verts, 2,
                 lambda: [s.positions, s.x_prev,
                          self._pp_friction_candidates, self._pp_friction_active_saved,
                          s.thicknesses, s.d_hats, self._pp_friction_kappas_dt2,
                          s.contact_element_ids, s.contact_table_mu,
                          s.n_contact_elements, eps_vh]),
            ]:
                if _nc > 0:
                    cH = getattr(self, _cH_attr, None)
                    if cH is None or len(cH) < _nc:
                        cH = wp.zeros(_nc, dtype=_cH_dtype, device=self.device)
                        setattr(self, _cH_attr, cH)
                    inputs = _extra_inputs()
                    inputs.append(cH)
                    wp.launch(_precompute, dim=_nc, inputs=inputs, device=self.device)
                    _fric_data.append((_nc, _cH_attr, _act, _cands, _resolve, _nv))

            # Batch transfer friction data after all kernels launched
            wp.synchronize()
            for _nc, _cH_attr, _act_attr, _cands_attr, _resolve_fn, _nv in _fric_data:
                cH = getattr(self, _cH_attr)
                act = getattr(self, _act_attr)
                cands = getattr(self, _cands_attr)
                H_np = cH[:_nc].numpy()
                act_np = act[:_nc].numpy()
                verts = _resolve_fn(cands.numpy(), _nc)
                _scatter_contact_fast(H_np, act_np, verts, _nv)

        # --- Step 5: Solve ---
        b_np = neg_g.numpy().reshape(n_dofs)
        try:
            dx_np = np.linalg.solve(H_dense, b_np)
        except np.linalg.LinAlgError:
            dx_np, _, _, _ = np.linalg.lstsq(H_dense, b_np, rcond=None)
        return wp.array(dx_np.reshape(n_verts, 3), dtype=vec3d, device=self.device)

    def _shell_matvec(self, p_vec: wp.array, Ap_vec: wp.array):
        """Apply shell (BWS + DSB) Hessian-vector product (atomic_add to Ap_vec)."""
        s = self.state
        if self._shell_enabled:
            wp.launch(
                bws_hessian_matvec_kernel, dim=s.n_shell_tris,
                inputs=[
                    s.positions, s.shell_tris, s.shell_IB,
                    s.shell_rest_area, s.shell_thickness,
                    s.shell_stretchS, s.shell_shearS, s.dt_sq,
                    p_vec, Ap_vec,
                ],
                device=self.device,
            )
        if self._dsb_enabled:
            wp.launch(
                dsb_hessian_matvec_kernel, dim=s.n_hinges,
                inputs=[
                    s.positions, s.hinge_indices, s.hinge_rest_length,
                    s.hinge_h_bar, s.hinge_theta_bar, s.hinge_V_bar,
                    s.hinge_kappa, s.dt_sq,
                    p_vec, Ap_vec,
                ],
                device=self.device,
            )
