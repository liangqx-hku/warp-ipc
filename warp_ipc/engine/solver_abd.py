"""
ABD-only solver mixin: reduced dense and PCG solvers for affine body scenes.
"""

import numpy as np
import warp as wp
from ..core.types import vec3d, mat66d, mat99d, mat1212d
from ..kernels.half_plane import eval_half_plane_barrier_hessian_kernel
from ..kernels.friction import eval_hp_friction_hessian_kernel
from ..kernels.abd import (
    abd_build_combined_hessian_kernel, abd_redirect_hp_hessian_kernel,
    abd_add_flat_to_combined_kernel, abd_dbc_override_kernel,
    abd_combined_matvec_kernel, abd_zero_fixed_gradient_kernel,
    abd_copy_diag_to_full_kernel, abd_extract_diag_from_full_kernel,
    abd_precond_inverse_kernel,
    abd_pt_full_redirect_kernel, abd_ee_full_redirect_kernel,
    abd_pe_full_redirect_kernel, abd_pp_full_redirect_kernel,
    abd_reduced_dense_matvec_kernel,
    abd_extract_proxy_to_flat_kernel, abd_scatter_flat_to_proxy_kernel,
)
from ..kernels.mesh_contact import (
    pt_barrier_precompute_kernel, ee_barrier_precompute_kernel,
    pe_barrier_precompute_kernel, pp_barrier_precompute_kernel,
    pt_barrier_redirect_kernel, ee_barrier_redirect_kernel,
    pe_barrier_redirect_kernel, pp_barrier_redirect_kernel,
)
from ..kernels.mesh_friction import (
    pt_friction_precompute_kernel, ee_friction_precompute_kernel,
    pe_friction_precompute_kernel, pp_friction_precompute_kernel,
)
from ._kernels import _add_mat1212_kernel, _apply_abd_12x12_precond_kernel

class ABDSolverMixin:
    """Mixin: ABD-only solver — reduced dense and PCG solvers for affine body scenes."""

    def _abd_hessian_solve_fast(self, neg_g: wp.array) -> wp.array:
        """Fast path for ABD-only scenes: reduced dense solve on proxy DOFs.

        Skips BSR assembly and PCG entirely. Builds the reduced system
        (mass + orth + DBC + HP + barrier contact J^T*H*J) and solves
        a small dense system (e.g. 24×24 for 2 free bodies).
        """
        import time as _time
        _t_start = _time.perf_counter()
        s = self.state
        n_bodies = s.n_abd_bodies

        # ── Phase 1: Launch ALL GPU kernels (no sync between) ──

        # 1a. ABD combined Hessian: SPD(orth) + mass + STC — all on GPU
        has_stc = 1 if self._stc_enabled else 0
        stc_arr = s.abd_stc_mass if self._stc_enabled else s.abd_proxy_mass  # dummy
        wp.launch(
            abd_build_combined_hessian_kernel, dim=n_bodies,
            inputs=[
                s.positions, s.abd_proxy_idx, s.abd_volumes,
                s.abd_kappa_affine, s.dt_sq, s.abd_proxy_mass,
                stc_arr, has_stc, n_bodies,
                self._abd_combined_hessian,
            ],
            device=self.device,
        )

        # 1b. HP barrier + friction Hessian kernels — redirect to combined_hessian on GPU
        if self._hp_contact_enabled:
            # Zero flat buffer for atomic HP redirect accumulation
            self._abd_combined_hessian_flat.zero_()

            kappa_dt2 = s.kappa * s.dt_sq
            eps_vh = s.eps_velocity * s.dt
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
                # GPU redirect to combined_hessian (no CPU download needed)
                wp.launch(
                    abd_redirect_hp_hessian_kernel, dim=n_c,
                    inputs=[
                        self._hp_contact_verts[hp_idx],
                        self._hp_hessian_vals[hp_idx],
                        s.abd_rest_positions, s.particle_affine,
                        s.abd_proxy_idx, self._abd_combined_hessian_flat, s.n_abd_bodies],
                    device=self.device,
                )

                if self._friction_enabled:
                    wp.launch(
                        eval_hp_friction_hessian_kernel, dim=n_c,
                        inputs=[
                            self._hp_contact_verts[hp_idx], s.positions,
                            s.x_prev, s.thicknesses, plane_P, plane_N,
                            s.d_hats, kappa_dt2, s.contact_element_ids,
                            s.contact_table_mu, s.n_contact_elements,
                            hp_elem_id, eps_vh,
                            self._hp_friction_hessian_rows[hp_idx],
                            self._hp_friction_hessian_cols[hp_idx],
                            self._hp_friction_hessian_vals[hp_idx],
                        ],
                        device=self.device,
                    )
                    # GPU redirect friction too
                    wp.launch(
                        abd_redirect_hp_hessian_kernel, dim=n_c,
                        inputs=[
                            self._hp_contact_verts[hp_idx],
                            self._hp_friction_hessian_vals[hp_idx],
                            s.abd_rest_positions, s.particle_affine,
                            s.abd_proxy_idx, self._abd_combined_hessian_flat, s.n_abd_bodies],
                        device=self.device,
                    )

            # Add HP redirect contributions from flat buffer to mat buffer
            wp.launch(
                abd_add_flat_to_combined_kernel, dim=n_bodies,
                inputs=[self._abd_combined_hessian_flat, self._abd_combined_hessian,
                        n_bodies],
                device=self.device,
            )

        # 1c. SPC/DBC Hessian: compute + add to combined_hessian on GPU
        if self._spc_enabled:
            self._abd_compute_dbc_hessian()
            wp.launch(
                _add_mat1212_kernel, dim=n_bodies,
                inputs=[self._abd_combined_hessian, self._abd_dbc_hessian,
                        n_bodies],
                device=self.device,
            )

        # 1d. Barrier precompute cached_H on GPU
        if self._mesh_contact_enabled:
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

        # 1e. Friction precompute cached_H on GPU
        _has_friction = self._mesh_friction_enabled and self._friction_candidates_saved
        if _has_friction:
            kappa_dt2 = s.kappa * s.dt_sq
            eps_vh = s.eps_velocity * s.dt
            if self._n_pt_friction_candidates > 0:
                if not hasattr(self, '_pt_friction_cached_H') or len(self._pt_friction_cached_H) < self._n_pt_friction_candidates:
                    self._pt_friction_cached_H = wp.zeros(self._n_pt_friction_candidates, dtype=mat1212d, device=self.device)
                wp.launch(
                    pt_friction_precompute_kernel, dim=self._n_pt_friction_candidates,
                    inputs=[s.positions, s.x_prev, s.surf_tris,
                            self._pt_friction_candidates, self._pt_friction_active_saved,
                            s.thicknesses, s.d_hats, self._pt_friction_kappas_dt2, s.contact_element_ids,
                            s.contact_table_mu, s.n_contact_elements, eps_vh,
                            self._pt_friction_cached_H],
                    device=self.device,
                )
            if self._n_ee_friction_candidates > 0:
                if not hasattr(self, '_ee_friction_cached_H') or len(self._ee_friction_cached_H) < self._n_ee_friction_candidates:
                    self._ee_friction_cached_H = wp.zeros(self._n_ee_friction_candidates, dtype=mat1212d, device=self.device)
                wp.launch(
                    ee_friction_precompute_kernel, dim=self._n_ee_friction_candidates,
                    inputs=[s.positions, s.x_prev, s.surf_edges,
                            self._ee_friction_candidates, self._ee_friction_active_saved,
                            s.thicknesses, s.d_hats, self._ee_friction_kappas_dt2, s.contact_element_ids,
                            s.contact_table_mu, s.n_contact_elements, eps_vh,
                            s.rest_positions, self._ee_friction_cached_H],
                    device=self.device,
                )
            if self._n_pe_friction_candidates > 0:
                if not hasattr(self, '_pe_friction_cached_H') or len(self._pe_friction_cached_H) < self._n_pe_friction_candidates:
                    self._pe_friction_cached_H = wp.zeros(self._n_pe_friction_candidates, dtype=mat99d, device=self.device)
                wp.launch(
                    pe_friction_precompute_kernel, dim=self._n_pe_friction_candidates,
                    inputs=[s.positions, s.x_prev, s.surf_edges,
                            self._pe_friction_candidates, self._pe_friction_active_saved,
                            s.thicknesses, s.d_hats, self._pe_friction_kappas_dt2, s.contact_element_ids,
                            s.contact_table_mu, s.n_contact_elements, eps_vh,
                            self._pe_friction_cached_H],
                    device=self.device,
                )
            if self._n_pp_friction_candidates > 0:
                if not hasattr(self, '_pp_friction_cached_H') or len(self._pp_friction_cached_H) < self._n_pp_friction_candidates:
                    self._pp_friction_cached_H = wp.zeros(self._n_pp_friction_candidates, dtype=mat66d, device=self.device)
                wp.launch(
                    pp_friction_precompute_kernel, dim=self._n_pp_friction_candidates,
                    inputs=[s.positions, s.x_prev,
                            self._pp_friction_candidates, self._pp_friction_active_saved,
                            s.thicknesses, s.d_hats, self._pp_friction_kappas_dt2, s.contact_element_ids,
                            s.contact_table_mu, s.n_contact_elements, eps_vh,
                            self._pp_friction_cached_H],
                    device=self.device,
                )

        # ── Phase 2: Setup body-dof mapping (cached) ──

        # Cache constant data (only download once across entire simulation)
        if not hasattr(self, '_cached_proxy_idx_np'):
            self._cached_proxy_idx_np = s.abd_proxy_idx.numpy()
            self._cached_is_fixed_np = (s.abd_is_fixed.numpy()
                                        if self._abd_has_fixed else None)

        proxy_idx_np = self._cached_proxy_idx_np
        is_fixed_np = self._cached_is_fixed_np

        # Build body_dof_offset (cached across iterations)
        if not hasattr(self, '_abd_body_dof_offset_gpu'):
            offset_arr = np.full(n_bodies, -1, dtype=np.int32)
            off = 0
            for bid in range(n_bodies):
                if is_fixed_np is not None and is_fixed_np[bid]:
                    continue
                offset_arr[bid] = off
                off += 12
            self._abd_n_proxy_dofs = off
            self._abd_body_dof_offset_np = offset_arr
            self._abd_body_dof_offset_gpu = wp.array(offset_arr, dtype=wp.int32, device=self.device)
            self._abd_body_dof_offset_dict = {
                bid: int(offset_arr[bid]) for bid in range(n_bodies) if offset_arr[bid] >= 0
            }

        n_proxy_dofs = self._abd_n_proxy_dofs
        n_free = self._cached_n_abd_free
        body_dof_offset = self._abd_body_dof_offset_dict
        if n_proxy_dofs == 0:
            return wp.zeros(s.n_verts, dtype=vec3d, device=self.device)

        # Determine if we have active mesh contacts (affects solve strategy)
        _n_active_mesh = getattr(self, '_n_active_mesh_contacts', 0)

        # For small systems (≤40 free bodies), use GPU redirect + dense solve
        _use_gpu_redirect = (n_free <= 40)

        if _use_gpu_redirect:
            # Allocate/zero H_reduced_flat on GPU
            n_flat = n_proxy_dofs * n_proxy_dofs
            if not hasattr(self, '_abd_H_reduced_flat') or len(self._abd_H_reduced_flat) < n_flat:
                self._abd_H_reduced_flat = wp.zeros(n_flat, dtype=wp.float64, device=self.device)
            else:
                self._abd_H_reduced_flat.zero_()

            # Launch GPU redirect kernels for barrier contacts
            _rp = s.abd_rest_positions
            _pa = s.particle_affine
            _bdo = self._abd_body_dof_offset_gpu
            _hf = self._abd_H_reduced_flat
            _nd = n_proxy_dofs
            if self._mesh_contact_enabled:
                if self._n_pt_candidates > 0:
                    wp.launch(pt_barrier_redirect_kernel, dim=self._n_pt_candidates,
                              inputs=[s.surf_tris, self._pt_candidates, self._pt_active,
                                      self._pt_cached_H, _rp, _pa, _bdo, _hf, _nd],
                              device=self.device)
                if self._n_ee_candidates > 0:
                    wp.launch(ee_barrier_redirect_kernel, dim=self._n_ee_candidates,
                              inputs=[s.surf_edges, self._ee_candidates, self._ee_active,
                                      self._ee_cached_H, _rp, _pa, _bdo, _hf, _nd],
                              device=self.device)
                if self._n_pe_candidates > 0:
                    wp.launch(pe_barrier_redirect_kernel, dim=self._n_pe_candidates,
                              inputs=[s.surf_edges, self._pe_candidates, self._pe_active,
                                      self._pe_cached_H, _rp, _pa, _bdo, _hf, _nd],
                              device=self.device)
                if self._n_pp_candidates > 0:
                    wp.launch(pp_barrier_redirect_kernel, dim=self._n_pp_candidates,
                              inputs=[self._pp_candidates, self._pp_active,
                                      self._pp_cached_H, _rp, _pa, _bdo, _hf, _nd],
                              device=self.device)

            # Launch GPU redirect kernels for friction contacts
            if _has_friction:
                if self._n_pt_friction_candidates > 0 and hasattr(self, '_pt_friction_cached_H'):
                    wp.launch(pt_barrier_redirect_kernel, dim=self._n_pt_friction_candidates,
                              inputs=[s.surf_tris, self._pt_friction_candidates,
                                      self._pt_friction_active_saved,
                                      self._pt_friction_cached_H, _rp, _pa, _bdo, _hf, _nd],
                              device=self.device)
                if self._n_ee_friction_candidates > 0 and hasattr(self, '_ee_friction_cached_H'):
                    wp.launch(ee_barrier_redirect_kernel, dim=self._n_ee_friction_candidates,
                              inputs=[s.surf_edges, self._ee_friction_candidates,
                                      self._ee_friction_active_saved,
                                      self._ee_friction_cached_H, _rp, _pa, _bdo, _hf, _nd],
                              device=self.device)
                if self._n_pe_friction_candidates > 0 and hasattr(self, '_pe_friction_cached_H'):
                    wp.launch(pe_barrier_redirect_kernel, dim=self._n_pe_friction_candidates,
                              inputs=[s.surf_edges, self._pe_friction_candidates,
                                      self._pe_friction_active_saved,
                                      self._pe_friction_cached_H, _rp, _pa, _bdo, _hf, _nd],
                              device=self.device)
                if self._n_pp_friction_candidates > 0 and hasattr(self, '_pp_friction_cached_H'):
                    wp.launch(pp_barrier_redirect_kernel, dim=self._n_pp_friction_candidates,
                              inputs=[self._pp_friction_candidates,
                                      self._pp_friction_active_saved,
                                      self._pp_friction_cached_H, _rp, _pa, _bdo, _hf, _nd],
                              device=self.device)

        # ── Phase 3: ONE sync + minimal downloads ──

        # DBC override for fixed bodies (GPU)
        if self._abd_has_fixed:
            wp.launch(
                abd_dbc_override_kernel, dim=n_bodies,
                inputs=[self._abd_combined_hessian, s.abd_is_fixed, n_bodies],
                device=self.device,
            )

        # Download combined_hessian (GPU-computed: orth+mass+STC+DBC+HP)
        combined_np = self._abd_combined_hessian.numpy()  # triggers sync
        neg_g_np = neg_g.numpy()

        # Only download H_reduced_flat for small systems
        H_reduced_flat_np = self._abd_H_reduced_flat.numpy() if _use_gpu_redirect else None

        # ── Phase 4: CPU work (joints only — orth/mass/STC/DBC/HP done on GPU) ──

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
                combined_np[bid] += np.eye(12)

        # Build vectorized index arrays (cached)
        if not hasattr(self, '_abd_free_bids'):
            free_bids = sorted(body_dof_offset.keys())
            self._abd_free_bids = np.array(free_bids, dtype=np.int32)
            # Proxy vertex indices for free bodies: shape (n_free, 4)
            self._abd_free_proxy_vis = np.array(
                [proxy_idx_np[bid] for bid in free_bids], dtype=np.int32)

        free_bids = self._abd_free_bids
        free_proxy_vis = self._abd_free_proxy_vis
        n_free_bodies = len(free_bids)

        # 4c. Build RHS — vectorized
        # neg_g_np shape: (n_verts, 3). Gather proxy vertices for free bodies
        # free_proxy_vis shape: (n_free, 4) → gather gives (n_free, 4, 3)
        proxy_g = neg_g_np[free_proxy_vis]  # (n_free, 4, 3)
        rhs_batch = proxy_g.reshape(n_free_bodies, 12)  # (n_free, 12)

        # 4d. Solve — strategy depends on system size
        if _use_gpu_redirect:
            # Small system: dense solve with GPU redirect data
            H_reduced = H_reduced_flat_np.reshape(n_proxy_dofs, n_proxy_dofs)
            for bid, off in body_dof_offset.items():
                H_reduced[off:off+12, off:off+12] += combined_np[bid]
            # Add joint/articulation cross-body blocks (+ symmetric transpose)
            for (ba, bb, H_ab) in cross_blocks:
                off_a = body_dof_offset.get(ba, -1)
                off_b = body_dof_offset.get(bb, -1)
                if off_a >= 0 and off_b >= 0:
                    H_reduced[off_a:off_a+12, off_b:off_b+12] += H_ab
                    H_reduced[off_b:off_b+12, off_a:off_a+12] += H_ab.T
            rhs = rhs_batch.ravel()
            dx_reduced = np.linalg.solve(H_reduced, rhs)
        else:
            # Large system, no cross-body coupling: batched block-diagonal solve
            H_batch = combined_np[free_bids]  # (n_free, 12, 12)
            dx_batch = np.linalg.solve(H_batch, rhs_batch[..., np.newaxis]).squeeze(-1)  # (n_free, 12)
            dx_reduced = dx_batch.ravel()

        # ── Phase 5: Upload result — vectorized ──
        dx_np = np.zeros((s.n_verts, 3), dtype=np.float64)
        dx_proxies = dx_reduced.reshape(n_free_bodies, 4, 3)  # (n_free, 4, 3)
        dx_np[free_proxy_vis.ravel()] = dx_proxies.reshape(-1, 3)

        # Re-upload combined_hessian only if CPU modified it (joints/ext_kinetic)
        _cpu_modified = (self._rj_enabled or self._pj_enabled or
                         self._art_enabled or self._ext_kinetic_bodies)
        if _cpu_modified:
            self._abd_combined_hessian = wp.array(
                combined_np, dtype=mat1212d, device=self.device)
        self._abd_combined_pre_diag = combined_np

        # Timing
        if hasattr(self, '_pcg_iter_log'):
            _t_end = _time.perf_counter()
            self._pcg_iter_log.append(0)  # 0 PCG iters (reduced direct solve)
            if not hasattr(self, '_pcg_time_log'):
                self._pcg_time_log = []
            self._pcg_time_log.append(_t_end - _t_start)
            if not hasattr(self, '_assembly_time_log'):
                self._assembly_time_log = []
            self._assembly_time_log.append(0.0)

        return wp.array(dx_np, dtype=vec3d, device=self.device)

    def _abd_hessian_solve_pcg(self, neg_g: wp.array) -> wp.array:
        """PCG solve for large ABD-only scenes with mesh contacts.

        Skips BSR assembly entirely. Uses:
        - 12x12 block-diagonal matvec (abd_combined_matvec_kernel) at proxy verts
        - Barrier/friction matvec through vertex-space J forward/backward
        - 12x12 block-diagonal preconditioner (with contact diagonal redirect)

        Operates in vertex space but only proxy vertices are active DOFs.
        """
        import time as _time
        _t_start = _time.perf_counter()
        s = self.state
        n_bodies = s.n_abd_bodies

        # ── Phase 1: Build combined Hessian (same as fast path) ──

        # 1a. ABD combined Hessian: SPD(orth) + mass + STC
        has_stc = 1 if self._stc_enabled else 0
        stc_arr = s.abd_stc_mass if self._stc_enabled else s.abd_proxy_mass
        wp.launch(
            abd_build_combined_hessian_kernel, dim=n_bodies,
            inputs=[s.positions, s.abd_proxy_idx, s.abd_volumes,
                    s.abd_kappa_affine, s.dt_sq, s.abd_proxy_mass,
                    stc_arr, has_stc, n_bodies, self._abd_combined_hessian],
            device=self.device,
        )

        # 1b. HP barrier + friction redirect to combined_hessian on GPU
        if self._hp_contact_enabled:
            # Zero flat buffer for atomic HP redirect accumulation
            self._abd_combined_hessian_flat.zero_()

            kappa_dt2 = s.kappa * s.dt_sq
            eps_vh = s.eps_velocity * s.dt
            for hp_idx, (plane_P, plane_N) in enumerate(s.half_planes):
                n_c = self._hp_n_contacts.get(hp_idx, 0)
                if n_c == 0:
                    continue
                hp_elem_id = s.hp_contact_element_ids[hp_idx]
                wp.launch(
                    eval_half_plane_barrier_hessian_kernel, dim=n_c,
                    inputs=[self._hp_contact_verts[hp_idx], s.positions, s.thicknesses,
                            plane_P, plane_N, s.d_hats, s.kappa, s.dt_sq,
                            self._hp_hessian_rows[hp_idx],
                            self._hp_hessian_cols[hp_idx],
                            self._hp_hessian_vals[hp_idx]],
                    device=self.device,
                )
                wp.launch(
                    abd_redirect_hp_hessian_kernel, dim=n_c,
                    inputs=[self._hp_contact_verts[hp_idx],
                            self._hp_hessian_vals[hp_idx],
                            s.abd_rest_positions, s.particle_affine,
                            s.abd_proxy_idx, self._abd_combined_hessian_flat, s.n_abd_bodies],
                    device=self.device,
                )
                if self._friction_enabled:
                    wp.launch(
                        eval_hp_friction_hessian_kernel, dim=n_c,
                        inputs=[self._hp_contact_verts[hp_idx], s.positions,
                                s.x_prev, s.thicknesses, plane_P, plane_N,
                                s.d_hats, kappa_dt2, s.contact_element_ids,
                                s.contact_table_mu, s.n_contact_elements,
                                hp_elem_id, eps_vh,
                                self._hp_friction_hessian_rows[hp_idx],
                                self._hp_friction_hessian_cols[hp_idx],
                                self._hp_friction_hessian_vals[hp_idx]],
                        device=self.device,
                    )
                    wp.launch(
                        abd_redirect_hp_hessian_kernel, dim=n_c,
                        inputs=[self._hp_contact_verts[hp_idx],
                                self._hp_friction_hessian_vals[hp_idx],
                                s.abd_rest_positions, s.particle_affine,
                                s.abd_proxy_idx, self._abd_combined_hessian_flat, s.n_abd_bodies],
                        device=self.device,
                    )

            # Add HP redirect contributions from flat buffer to mat buffer
            wp.launch(
                abd_add_flat_to_combined_kernel, dim=n_bodies,
                inputs=[self._abd_combined_hessian_flat, self._abd_combined_hessian,
                        n_bodies],
                device=self.device,
            )

        # 1c. DBC Hessian
        if self._spc_enabled:
            self._abd_compute_dbc_hessian()
            wp.launch(
                _add_mat1212_kernel, dim=n_bodies,
                inputs=[self._abd_combined_hessian, self._abd_dbc_hessian, n_bodies],
                device=self.device,
            )

        # 1d. DBC override for fixed bodies
        if self._abd_has_fixed:
            wp.launch(
                abd_dbc_override_kernel, dim=n_bodies,
                inputs=[self._abd_combined_hessian, s.abd_is_fixed, n_bodies],
                device=self.device,
            )

        # 1e. CPU joint hessians (if any)
        _needs_cpu = (self._rj_enabled or self._pj_enabled or
                      self._art_enabled or self._ext_kinetic_bodies)
        if _needs_cpu:
            combined_np = self._abd_combined_hessian.numpy()
            if self._rj_enabled:
                self._rj_add_hessian(combined_np)
            if self._pj_enabled:
                self._pj_add_hessian(combined_np)
            if self._art_enabled:
                self._art_add_hessian(combined_np, [])
            if self._ext_kinetic_bodies:
                for bid in self._ext_kinetic_bodies:
                    combined_np[bid] += np.eye(12)
            self._abd_combined_hessian = wp.array(
                combined_np, dtype=mat1212d, device=self.device)

        # ── Phase 2: Precompute barrier/friction cached_H ──

        if self._mesh_contact_enabled:
            if self._n_pt_candidates > 0:
                wp.launch(pt_barrier_precompute_kernel, dim=self._n_pt_candidates,
                          inputs=[s.positions, s.surf_tris, s.thicknesses,
                                  self._pt_candidates, self._pt_active,
                                  s.d_hats, self._pt_kappas, s.dt_sq,
                                  self._pt_cached_H], device=self.device)
            if self._n_ee_candidates > 0:
                wp.launch(ee_barrier_precompute_kernel, dim=self._n_ee_candidates,
                          inputs=[s.positions, s.surf_edges, s.thicknesses,
                                  self._ee_candidates, self._ee_active,
                                  s.d_hats, self._ee_kappas, s.dt_sq,
                                  s.rest_positions, self._ee_cached_H], device=self.device)
            if self._n_pe_candidates > 0:
                wp.launch(pe_barrier_precompute_kernel, dim=self._n_pe_candidates,
                          inputs=[s.positions, s.surf_edges, s.thicknesses,
                                  self._pe_candidates, self._pe_active,
                                  s.d_hats, self._pe_kappas, s.dt_sq,
                                  self._pe_cached_H], device=self.device)
            if self._n_pp_candidates > 0:
                wp.launch(pp_barrier_precompute_kernel, dim=self._n_pp_candidates,
                          inputs=[s.positions, s.thicknesses,
                                  self._pp_candidates, self._pp_active,
                                  s.d_hats, self._pp_kappas, s.dt_sq,
                                  self._pp_cached_H], device=self.device)

        _has_friction = self._mesh_friction_enabled and self._friction_candidates_saved
        if _has_friction:
            kappa_dt2 = s.kappa * s.dt_sq
            eps_vh = s.eps_velocity * s.dt
            if self._n_pt_friction_candidates > 0:
                if not hasattr(self, '_pt_friction_cached_H') or len(self._pt_friction_cached_H) < self._n_pt_friction_candidates:
                    self._pt_friction_cached_H = wp.zeros(self._n_pt_friction_candidates, dtype=mat1212d, device=self.device)
                wp.launch(pt_friction_precompute_kernel, dim=self._n_pt_friction_candidates,
                          inputs=[s.positions, s.x_prev, s.surf_tris,
                                  self._pt_friction_candidates, self._pt_friction_active_saved,
                                  s.thicknesses, s.d_hats, self._pt_friction_kappas_dt2,
                                  s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                                  self._pt_friction_cached_H], device=self.device)
            if self._n_ee_friction_candidates > 0:
                if not hasattr(self, '_ee_friction_cached_H') or len(self._ee_friction_cached_H) < self._n_ee_friction_candidates:
                    self._ee_friction_cached_H = wp.zeros(self._n_ee_friction_candidates, dtype=mat1212d, device=self.device)
                wp.launch(ee_friction_precompute_kernel, dim=self._n_ee_friction_candidates,
                          inputs=[s.positions, s.x_prev, s.surf_edges,
                                  self._ee_friction_candidates, self._ee_friction_active_saved,
                                  s.thicknesses, s.d_hats, self._ee_friction_kappas_dt2,
                                  s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                                  s.rest_positions, self._ee_friction_cached_H], device=self.device)
            if self._n_pe_friction_candidates > 0:
                if not hasattr(self, '_pe_friction_cached_H') or len(self._pe_friction_cached_H) < self._n_pe_friction_candidates:
                    self._pe_friction_cached_H = wp.zeros(self._n_pe_friction_candidates, dtype=mat99d, device=self.device)
                wp.launch(pe_friction_precompute_kernel, dim=self._n_pe_friction_candidates,
                          inputs=[s.positions, s.x_prev, s.surf_edges,
                                  self._pe_friction_candidates, self._pe_friction_active_saved,
                                  s.thicknesses, s.d_hats, self._pe_friction_kappas_dt2,
                                  s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                                  self._pe_friction_cached_H], device=self.device)
            if self._n_pp_friction_candidates > 0:
                if not hasattr(self, '_pp_friction_cached_H') or len(self._pp_friction_cached_H) < self._n_pp_friction_candidates:
                    self._pp_friction_cached_H = wp.zeros(self._n_pp_friction_candidates, dtype=mat66d, device=self.device)
                wp.launch(pp_friction_precompute_kernel, dim=self._n_pp_friction_candidates,
                          inputs=[s.positions, s.x_prev,
                                  self._pp_friction_candidates, self._pp_friction_active_saved,
                                  s.thicknesses, s.d_hats, self._pp_friction_kappas_dt2,
                                  s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, eps_vh,
                                  self._pp_friction_cached_H], device=self.device)

        # ── Phase 3: Build full reduced dense matrix ──
        # Assembles complete n_bodies × n_bodies matrix of 12×12 blocks.
        # Captures ALL cross-body coupling from barrier/friction contacts.
        # Diagonal blocks: combined_hessian (orth + mass + STC + HP + DBC)
        # Off-diagonal blocks: J^T * H_contact * J for ALL body pairs

        _has_barrier = self._mesh_contact_enabled
        full_size = n_bodies * n_bodies * 144
        if not hasattr(self, '_full_reduced_H') or len(self._full_reduced_H) < full_size:
            self._full_reduced_H = wp.zeros(
                full_size, dtype=wp.float64, device=self.device)
        self._full_reduced_H.zero_()

        # 3a. Copy combined_hessian to diagonal of full matrix
        wp.launch(abd_copy_diag_to_full_kernel, dim=n_bodies,
                  inputs=[self._abd_combined_hessian, self._full_reduced_H, n_bodies],
                  device=self.device)

        # 3b. Full redirect for ALL barrier types (cross-body + same-body)
        if _has_barrier:
            if self._n_pt_candidates > 0:
                wp.launch(abd_pt_full_redirect_kernel, dim=self._n_pt_candidates,
                          inputs=[self._pt_cached_H, self._pt_candidates,
                                  self._pt_active, s.surf_tris,
                                  s.abd_rest_positions, s.particle_affine,
                                  self._full_reduced_H, n_bodies,
                                  self._n_pt_candidates],
                          device=self.device)
            if self._n_ee_candidates > 0:
                wp.launch(abd_ee_full_redirect_kernel, dim=self._n_ee_candidates,
                          inputs=[self._ee_cached_H, self._ee_candidates,
                                  self._ee_active, s.surf_edges,
                                  s.abd_rest_positions, s.particle_affine,
                                  self._full_reduced_H, n_bodies,
                                  self._n_ee_candidates],
                          device=self.device)
            if self._n_pe_candidates > 0:
                wp.launch(abd_pe_full_redirect_kernel, dim=self._n_pe_candidates,
                          inputs=[self._pe_cached_H, self._pe_candidates,
                                  self._pe_active, s.surf_edges,
                                  s.abd_rest_positions, s.particle_affine,
                                  self._full_reduced_H, n_bodies,
                                  self._n_pe_candidates],
                          device=self.device)
            if self._n_pp_candidates > 0:
                wp.launch(abd_pp_full_redirect_kernel, dim=self._n_pp_candidates,
                          inputs=[self._pp_cached_H, self._pp_candidates,
                                  self._pp_active,
                                  s.abd_rest_positions, s.particle_affine,
                                  self._full_reduced_H, n_bodies,
                                  self._n_pp_candidates],
                          device=self.device)

        # 3c. Full redirect for ALL friction types
        if _has_friction:
            if self._n_pt_friction_candidates > 0:
                wp.launch(abd_pt_full_redirect_kernel, dim=self._n_pt_friction_candidates,
                          inputs=[self._pt_friction_cached_H,
                                  self._pt_friction_candidates,
                                  self._pt_friction_active_saved, s.surf_tris,
                                  s.abd_rest_positions, s.particle_affine,
                                  self._full_reduced_H, n_bodies,
                                  self._n_pt_friction_candidates],
                          device=self.device)
            if self._n_ee_friction_candidates > 0:
                wp.launch(abd_ee_full_redirect_kernel, dim=self._n_ee_friction_candidates,
                          inputs=[self._ee_friction_cached_H,
                                  self._ee_friction_candidates,
                                  self._ee_friction_active_saved, s.surf_edges,
                                  s.abd_rest_positions, s.particle_affine,
                                  self._full_reduced_H, n_bodies,
                                  self._n_ee_friction_candidates],
                          device=self.device)
            if self._n_pe_friction_candidates > 0:
                wp.launch(abd_pe_full_redirect_kernel, dim=self._n_pe_friction_candidates,
                          inputs=[self._pe_friction_cached_H,
                                  self._pe_friction_candidates,
                                  self._pe_friction_active_saved, s.surf_edges,
                                  s.abd_rest_positions, s.particle_affine,
                                  self._full_reduced_H, n_bodies,
                                  self._n_pe_friction_candidates],
                          device=self.device)
            if self._n_pp_friction_candidates > 0:
                wp.launch(abd_pp_full_redirect_kernel, dim=self._n_pp_friction_candidates,
                          inputs=[self._pp_friction_cached_H,
                                  self._pp_friction_candidates,
                                  self._pp_friction_active_saved,
                                  s.abd_rest_positions, s.particle_affine,
                                  self._full_reduced_H, n_bodies,
                                  self._n_pp_friction_candidates],
                          device=self.device)

        # 3d. Extract diagonal blocks for preconditioner
        if not hasattr(self, '_abd_precond_diag'):
            self._abd_precond_diag = wp.zeros(
                n_bodies, dtype=mat1212d, device=self.device)
        wp.launch(abd_extract_diag_from_full_kernel, dim=n_bodies,
                  inputs=[self._full_reduced_H, self._abd_precond_diag, n_bodies],
                  device=self.device)

        # 3e. Compute preconditioner inverse
        if not hasattr(self, '_abd_precond_inv'):
            self._abd_precond_inv = wp.zeros(
                n_bodies, dtype=mat1212d, device=self.device)
        wp.launch(abd_precond_inverse_kernel, dim=n_bodies,
                  inputs=[self._abd_precond_diag, self._abd_precond_inv, n_bodies],
                  device=self.device)

        # ── Phase 4: PCG with dense GEMV matvec ──

        proxy_idx = s.abd_proxy_idx
        n_flat = n_bodies * 12
        if not hasattr(self, '_reduced_p_flat'):
            self._reduced_p_flat = wp.zeros(n_flat, dtype=wp.float64, device=self.device)
            self._reduced_Ap_flat = wp.zeros(n_flat, dtype=wp.float64, device=self.device)

        def abd_matvec(p_vec, Ap_vec):
            Ap_vec.zero_()
            # Extract proxy DOFs to flat vector
            wp.launch(abd_extract_proxy_to_flat_kernel, dim=n_bodies,
                      inputs=[p_vec, proxy_idx, self._reduced_p_flat, n_bodies],
                      device=self.device)
            # Dense GEMV: Ap_flat = H_full @ p_flat
            wp.launch(abd_reduced_dense_matvec_kernel, dim=n_bodies * 12,
                      inputs=[self._full_reduced_H, self._reduced_p_flat,
                              self._reduced_Ap_flat, n_bodies],
                      device=self.device)
            # Scatter back to vertex space
            wp.launch(abd_scatter_flat_to_proxy_kernel, dim=n_bodies,
                      inputs=[self._reduced_Ap_flat, proxy_idx, Ap_vec, n_bodies],
                      device=self.device)
            # DBC: zero at fixed body proxy DOFs
            if self._abd_has_fixed:
                wp.launch(abd_zero_fixed_gradient_kernel, dim=n_bodies,
                          inputs=[Ap_vec, proxy_idx, s.abd_is_fixed, n_bodies],
                          device=self.device)

        def abd_precond(r_vec, z_vec):
            z_vec.zero_()
            wp.launch(
                _apply_abd_12x12_precond_kernel, dim=n_bodies,
                inputs=[r_vec, self._abd_precond_inv, proxy_idx, n_bodies, z_vec],
                device=self.device,
            )
            # DBC: zero at fixed body proxy DOFs
            if self._abd_has_fixed:
                wp.launch(abd_zero_fixed_gradient_kernel, dim=n_bodies,
                          inputs=[z_vec, proxy_idx, s.abd_is_fixed, n_bodies],
                          device=self.device)

        _t_pcg_start = _time.perf_counter()

        # Inline PCG in vertex space
        n = s.n_verts
        if not hasattr(self, '_rpcg_x'):
            self._rpcg_x = wp.zeros(n, dtype=vec3d, device=self.device)
            self._rpcg_r = wp.zeros(n, dtype=vec3d, device=self.device)
            self._rpcg_z = wp.zeros(n, dtype=vec3d, device=self.device)
            self._rpcg_p = wp.zeros(n, dtype=vec3d, device=self.device)
            self._rpcg_Ap = wp.zeros(n, dtype=vec3d, device=self.device)

        x = self._rpcg_x; r = self._rpcg_r; z = self._rpcg_z
        p = self._rpcg_p; Ap = self._rpcg_Ap

        x.zero_()
        wp.copy(r, neg_g)
        abd_precond(r, z)
        wp.copy(p, z)

        from ..solver.pcg import _native_dot_to_buf
        if not hasattr(self, '_rpcg_rz_old'):
            self._rpcg_rz_old = wp.zeros(1, dtype=wp.float64, device=self.device)
            self._rpcg_rz_new = wp.zeros(1, dtype=wp.float64, device=self.device)
            self._rpcg_pAp = wp.zeros(1, dtype=wp.float64, device=self.device)
            self._rpcg_alpha = wp.zeros(1, dtype=wp.float64, device=self.device)
            self._rpcg_beta = wp.zeros(1, dtype=wp.float64, device=self.device)
        _native_dot_to_buf(r, z, self._rpcg_rz_old)

        abs_rz0 = abs(float(self._rpcg_rz_old.numpy()[0]))
        tol = 1e-4  # Match libuipc's global_tol_rate (1e-4)
        max_iter = 200
        check_interval = 1  # Check every iteration like libuipc
        pcg_iters = 0

        if abs_rz0 > 0:
            from ..solver.pcg import (
                _div_scalar_kernel, _axpy_arr_kernel,
                _axpy_neg_arr_kernel, _div_and_swap_kernel,
            )
            for k in range(max_iter):
                abd_matvec(p, Ap)
                _native_dot_to_buf(p, Ap, self._rpcg_pAp)
                wp.launch(_div_scalar_kernel, dim=1,
                          inputs=[self._rpcg_rz_old, self._rpcg_pAp, self._rpcg_alpha],
                          device=self.device)
                wp.launch(_axpy_arr_kernel, dim=n,
                          inputs=[x, p, self._rpcg_alpha, x], device=self.device)
                wp.launch(_axpy_neg_arr_kernel, dim=n,
                          inputs=[r, Ap, self._rpcg_alpha, r], device=self.device)
                abd_precond(r, z)
                _native_dot_to_buf(r, z, self._rpcg_rz_new)
                if (k + 1) % check_interval == 0:
                    rz_new = float(self._rpcg_rz_new.numpy()[0])
                    if abs(rz_new) <= tol * abs_rz0:
                        pcg_iters = k + 1
                        break
                wp.launch(_div_and_swap_kernel, dim=1,
                          inputs=[self._rpcg_rz_new, self._rpcg_rz_old,
                                  self._rpcg_beta],
                          device=self.device)
                wp.launch(_axpy_arr_kernel, dim=n,
                          inputs=[z, p, self._rpcg_beta, p], device=self.device)
            else:
                pcg_iters = max_iter

        # Timing
        if hasattr(self, '_pcg_iter_log'):
            self._pcg_iter_log.append(pcg_iters)
            if not hasattr(self, '_pcg_time_log'):
                self._pcg_time_log = []
            self._pcg_time_log.append(_time.perf_counter() - _t_pcg_start)
            if not hasattr(self, '_assembly_time_log'):
                self._assembly_time_log = []
            self._assembly_time_log.append(_t_pcg_start - _t_start)

        return x

    def _abd_reduced_direct_solve(self, H_bsr, neg_g, extra_mv, diag, abd_precond_fn):
        """Solve the reduced ABD system directly on proxy DOFs.

        For ABD-only systems, the effective DOFs are just the 4 proxy vertices
        per body (12 scalar DOFs each). Builds the reduced Hessian directly
        from the combined 12x12 body blocks + mesh contact cached Hessians
        redirected via J^T*H*J. No GPU probing needed.

        Fixed body DOFs are excluded (DBC: dx=0).
        """
        s = self.state
        n_bodies = s.n_abd_bodies
        proxy_idx_np = s.abd_proxy_idx.numpy()  # (n_bodies, 4)
        is_fixed_np = self._cached_is_fixed_np if self._abd_has_fixed else None

        # Build body DOF offset map (non-fixed bodies only)
        body_dof_offset = {}  # bid -> offset in H_reduced
        offset = 0
        for bid in range(n_bodies):
            if is_fixed_np is not None and is_fixed_np[bid]:
                continue
            body_dof_offset[bid] = offset
            offset += 12
        n_proxy_dofs = offset
        if n_proxy_dofs == 0:
            return wp.zeros(s.n_verts, dtype=vec3d, device=self.device)

        # --- Step 1: Block-diagonal from combined_hessian ---
        # Use pre-diag-redirect version (mass + orth + DBC + STC + HP redirect)
        # to avoid double-counting with the full barrier redirect below.
        combined_np = getattr(self, '_abd_combined_pre_diag', None)
        if combined_np is None:
            combined_np = self._abd_combined_hessian.numpy()
        H_reduced = np.zeros((n_proxy_dofs, n_proxy_dofs), dtype=np.float64)
        for bid, off in body_dof_offset.items():
            H_reduced[off:off+12, off:off+12] = combined_np[bid]

        # --- Step 2: Mesh contact barrier redirect J^T * H * J ---
        pa_np = self._cached_particle_affine_np
        rest_np = self._cached_abd_rest_np
        surf_tris_np = getattr(self, '_surf_tris_np', None)
        surf_edges_np = getattr(self, '_surf_edges_np', None)

        def _build_J(vi):
            """Build 3x12 Jacobian for ABD vertex: dx = J * dq."""
            r = rest_np[vi]
            J = np.zeros((3, 12), dtype=np.float64)
            # [r_x*I, r_y*I, r_z*I, I]
            for k in range(3):
                J[k, k] = r[0]      # a1
                J[k, 3+k] = r[1]    # a2
                J[k, 6+k] = r[2]    # a3
                J[k, 9+k] = 1.0     # p
            return J

        def _redirect_contact_H(vert_indices, cached_H_np, active_np, n_cands):
            """Redirect n_verts x n_verts cached Hessian to proxy DOFs."""
            n_contact_verts = len(vert_indices[0]) if isinstance(vert_indices, tuple) else cached_H_np.shape[1] // 3
            for cid in range(n_cands):
                if active_np[cid] == 0:
                    continue
                verts = vert_indices[cid]
                nv = len(verts)
                H = cached_H_np[cid][:3*nv, :3*nv]
                # Build per-vertex Jacobians and body offsets
                Js = []
                bids = []
                for vi in verts:
                    bid = pa_np[vi]
                    bids.append(bid)
                    if bid >= 0 and bid in body_dof_offset:
                        Js.append(_build_J(vi))
                    else:
                        Js.append(None)  # fixed body or non-ABD
                # Accumulate J_i^T * H_ij * J_j for each (i,j) pair
                for i in range(nv):
                    if Js[i] is None:
                        continue
                    off_i = body_dof_offset[bids[i]]
                    for j in range(nv):
                        if Js[j] is None:
                            continue
                        off_j = body_dof_offset[bids[j]]
                        H_ij = H[3*i:3*i+3, 3*j:3*j+3]
                        # J_i^T @ H_ij @ J_j (12x12)
                        H_reduced[off_i:off_i+12, off_j:off_j+12] += Js[i].T @ H_ij @ Js[j]

        # PT candidates: vertices = [point, tri_v0, tri_v1, tri_v2]
        if self._n_pt_candidates > 0:
            pt_H = self._pt_cached_H.numpy()
            pt_active = self._pt_active.numpy()
            pt_cands = self._pt_candidates.numpy()
            pt_verts = []
            for cid in range(self._n_pt_candidates):
                p_vi = pt_cands[cid][0]
                tri_idx = pt_cands[cid][1]
                t = surf_tris_np[tri_idx]
                pt_verts.append([p_vi, t[0], t[1], t[2]])
            _redirect_contact_H(pt_verts, pt_H, pt_active, self._n_pt_candidates)

        # EE candidates: vertices = [ea_v0, ea_v1, eb_v0, eb_v1]
        if self._n_ee_candidates > 0:
            ee_H = self._ee_cached_H.numpy()
            ee_active = self._ee_active.numpy()
            ee_cands = self._ee_candidates.numpy()
            ee_verts = []
            for cid in range(self._n_ee_candidates):
                ea_idx = ee_cands[cid][0]
                eb_idx = ee_cands[cid][1]
                ea = surf_edges_np[ea_idx]
                eb = surf_edges_np[eb_idx]
                ee_verts.append([ea[0], ea[1], eb[0], eb[1]])
            _redirect_contact_H(ee_verts, ee_H, ee_active, self._n_ee_candidates)

        # PE candidates: vertices = [point, edge_v0, edge_v1]
        if self._n_pe_candidates > 0:
            pe_H = self._pe_cached_H.numpy()
            pe_active = self._pe_active.numpy()
            pe_cands = self._pe_candidates.numpy()
            pe_verts = []
            for cid in range(self._n_pe_candidates):
                p_vi = pe_cands[cid][0]
                e_idx = pe_cands[cid][1]
                e = surf_edges_np[e_idx]
                pe_verts.append([p_vi, e[0], e[1]])
            _redirect_contact_H(pe_verts, pe_H, pe_active, self._n_pe_candidates)

        # PP candidates: vertices = [v0, v1]
        if self._n_pp_candidates > 0:
            pp_H = self._pp_cached_H.numpy()
            pp_active = self._pp_active.numpy()
            pp_cands = self._pp_candidates.numpy()
            pp_verts = []
            for cid in range(self._n_pp_candidates):
                pp_verts.append([pp_cands[cid][0], pp_cands[cid][1]])
            _redirect_contact_H(pp_verts, pp_H, pp_active, self._n_pp_candidates)

        # --- Step 3: Mesh friction redirect (precomputed Hessian) ---
        if self._mesh_friction_enabled and self._friction_candidates_saved:
            kappa_dt2 = s.kappa * s.dt_sq
            eps_vh = s.eps_velocity * s.dt

            # Precompute friction cached_H on GPU, then redirect on CPU
            if self._n_pt_friction_candidates > 0:
                if not hasattr(self, '_pt_friction_cached_H') or len(self._pt_friction_cached_H) < self._n_pt_friction_candidates:
                    self._pt_friction_cached_H = wp.zeros(self._n_pt_friction_candidates, dtype=mat1212d, device=self.device)
                wp.launch(
                    pt_friction_precompute_kernel, dim=self._n_pt_friction_candidates,
                    inputs=[s.positions, s.x_prev, s.surf_tris,
                            self._pt_friction_candidates, self._pt_friction_active_saved,
                            s.thicknesses, s.d_hats, self._pt_friction_kappas_dt2, s.contact_element_ids,
                            s.contact_table_mu, s.n_contact_elements, eps_vh,
                            self._pt_friction_cached_H],
                    device=self.device,
                )
                fpt_H = self._pt_friction_cached_H.numpy()[:self._n_pt_friction_candidates]
                fpt_active = self._pt_friction_active_saved.numpy()[:self._n_pt_friction_candidates]
                fpt_cands = self._pt_friction_candidates.numpy()[:self._n_pt_friction_candidates]
                fpt_verts = []
                for cid in range(self._n_pt_friction_candidates):
                    p_vi = fpt_cands[cid][0]
                    t = surf_tris_np[fpt_cands[cid][1]]
                    fpt_verts.append([p_vi, t[0], t[1], t[2]])
                _redirect_contact_H(fpt_verts, fpt_H, fpt_active, self._n_pt_friction_candidates)

            if self._n_ee_friction_candidates > 0:
                if not hasattr(self, '_ee_friction_cached_H') or len(self._ee_friction_cached_H) < self._n_ee_friction_candidates:
                    self._ee_friction_cached_H = wp.zeros(self._n_ee_friction_candidates, dtype=mat1212d, device=self.device)
                wp.launch(
                    ee_friction_precompute_kernel, dim=self._n_ee_friction_candidates,
                    inputs=[s.positions, s.x_prev, s.surf_edges,
                            self._ee_friction_candidates, self._ee_friction_active_saved,
                            s.thicknesses, s.d_hats, self._ee_friction_kappas_dt2, s.contact_element_ids,
                            s.contact_table_mu, s.n_contact_elements, eps_vh,
                            s.rest_positions, self._ee_friction_cached_H],
                    device=self.device,
                )
                fee_H = self._ee_friction_cached_H.numpy()[:self._n_ee_friction_candidates]
                fee_active = self._ee_friction_active_saved.numpy()[:self._n_ee_friction_candidates]
                fee_cands = self._ee_friction_candidates.numpy()[:self._n_ee_friction_candidates]
                fee_verts = []
                for cid in range(self._n_ee_friction_candidates):
                    ea = surf_edges_np[fee_cands[cid][0]]
                    eb = surf_edges_np[fee_cands[cid][1]]
                    fee_verts.append([ea[0], ea[1], eb[0], eb[1]])
                _redirect_contact_H(fee_verts, fee_H, fee_active, self._n_ee_friction_candidates)

            if self._n_pe_friction_candidates > 0:
                if not hasattr(self, '_pe_friction_cached_H') or len(self._pe_friction_cached_H) < self._n_pe_friction_candidates:
                    self._pe_friction_cached_H = wp.zeros(self._n_pe_friction_candidates, dtype=mat99d, device=self.device)
                wp.launch(
                    pe_friction_precompute_kernel, dim=self._n_pe_friction_candidates,
                    inputs=[s.positions, s.x_prev, s.surf_edges,
                            self._pe_friction_candidates, self._pe_friction_active_saved,
                            s.thicknesses, s.d_hats, self._pe_friction_kappas_dt2, s.contact_element_ids,
                            s.contact_table_mu, s.n_contact_elements, eps_vh,
                            self._pe_friction_cached_H],
                    device=self.device,
                )
                fpe_H = self._pe_friction_cached_H.numpy()[:self._n_pe_friction_candidates]
                fpe_active = self._pe_friction_active_saved.numpy()[:self._n_pe_friction_candidates]
                fpe_cands = self._pe_friction_candidates.numpy()[:self._n_pe_friction_candidates]
                fpe_verts = []
                for cid in range(self._n_pe_friction_candidates):
                    p_vi = fpe_cands[cid][0]
                    e = surf_edges_np[fpe_cands[cid][1]]
                    fpe_verts.append([p_vi, e[0], e[1]])
                _redirect_contact_H(fpe_verts, fpe_H, fpe_active, self._n_pe_friction_candidates)

            if self._n_pp_friction_candidates > 0:
                if not hasattr(self, '_pp_friction_cached_H') or len(self._pp_friction_cached_H) < self._n_pp_friction_candidates:
                    self._pp_friction_cached_H = wp.zeros(self._n_pp_friction_candidates, dtype=mat66d, device=self.device)
                wp.launch(
                    pp_friction_precompute_kernel, dim=self._n_pp_friction_candidates,
                    inputs=[s.positions, s.x_prev,
                            self._pp_friction_candidates, self._pp_friction_active_saved,
                            s.thicknesses, s.d_hats, self._pp_friction_kappas_dt2, s.contact_element_ids,
                            s.contact_table_mu, s.n_contact_elements, eps_vh,
                            self._pp_friction_cached_H],
                    device=self.device,
                )
                fpp_H = self._pp_friction_cached_H.numpy()[:self._n_pp_friction_candidates]
                fpp_active = self._pp_friction_active_saved.numpy()[:self._n_pp_friction_candidates]
                fpp_cands = self._pp_friction_candidates.numpy()[:self._n_pp_friction_candidates]
                fpp_verts = []
                for cid in range(self._n_pp_friction_candidates):
                    fpp_verts.append([fpp_cands[cid][0], fpp_cands[cid][1]])
                _redirect_contact_H(fpp_verts, fpp_H, fpp_active, self._n_pp_friction_candidates)

        # --- Step 4: Build RHS and solve ---
        neg_g_np = neg_g.numpy()
        rhs_reduced = np.zeros(n_proxy_dofs, dtype=np.float64)
        for bid, off in body_dof_offset.items():
            for pi in range(4):
                vi = proxy_idx_np[bid][pi]
                rhs_reduced[off+pi*3:off+pi*3+3] = neg_g_np[vi]

        if self._use_reduced_pcg:
            dx_reduced = self._reduced_pcg(H_reduced, rhs_reduced, n_bodies, is_fixed_np)
        else:
            try:
                dx_reduced = np.linalg.solve(H_reduced, rhs_reduced)
            except np.linalg.LinAlgError:
                dx_reduced = np.linalg.lstsq(H_reduced, rhs_reduced, rcond=None)[0]

        # Write solution back
        dx_np = np.zeros((s.n_verts, 3), dtype=np.float64)
        for bid, off in body_dof_offset.items():
            for pi in range(4):
                vi = proxy_idx_np[bid][pi]
                dx_np[vi] = dx_reduced[off+pi*3:off+pi*3+3]

        return wp.array(dx_np, dtype=vec3d, device=self.device)

    def _reduced_pcg(self, H, b, n_bodies, is_fixed_np):
        """PCG solver on the reduced ABD system matching libuipc LinearPCG.

        libuipc parameters:
        - max_iter = 2 * N  (N = number of scalar DOFs)
        - convergence: |r^T z| <= tol_rate * |r0^T z0|  where tol_rate = 1e-3
        - preconditioner: block-diagonal inverse of per-body 12x12
          from _abd_combined_hessian (mass + orth + DBC + STC + same-body contacts)
          NOT the full H_reduced diagonal (which includes cross-body coupling)
        - accuracy_check always returns true for ABD
        """
        N = len(b)
        if N == 0:
            return np.zeros(0, dtype=np.float64)

        max_iter = 2 * N
        tol_rate = 1e-3  # libuipc default from config linear_system/tol_rate

        # Build block-diagonal preconditioner from _abd_combined_hessian
        # This matches libuipc's diag_hessian which accumulates:
        # kinetic + shape(SPD) + same-body contact hessians
        # NOT cross-body contact coupling (which is only in off-diagonal blocks)
        combined_np = self._abd_combined_hessian.numpy()
        P_inv = np.zeros((N, N), dtype=np.float64)
        dof_offset = 0
        for bid in range(n_bodies):
            if is_fixed_np is not None and is_fixed_np[bid]:
                continue
            block = combined_np[bid]
            try:
                block_inv = np.linalg.inv(block)
            except np.linalg.LinAlgError:
                block_inv = np.linalg.pinv(block)
            P_inv[dof_offset:dof_offset+12, dof_offset:dof_offset+12] = block_inv
            dof_offset += 12

        # PCG iteration (libuipc: x starts at 0, r = b - A*x = b)
        x = np.zeros(N, dtype=np.float64)
        r = b.copy()

        # z = P * r
        z = P_inv @ r
        p = z.copy()

        rz = np.dot(r, z)
        abs_rz0 = abs(rz)

        if abs_rz0 == 0.0:
            return x

        for k in range(1, max_iter + 1):
            Ap = H @ p
            pAp = np.dot(p, Ap)
            if abs(pAp) < 1e-30:
                break
            alpha = rz / pAp

            x += alpha * p
            r -= alpha * Ap

            z = P_inv @ r
            rz_new = np.dot(r, z)

            if abs(rz_new) <= tol_rate * abs_rz0:
                break

            beta = rz_new / rz
            p = z + beta * p
            rz = rz_new

        return x
