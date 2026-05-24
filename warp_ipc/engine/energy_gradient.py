"""
Energy and gradient computation mixin.
"""

import warp as wp
import numpy as np
from ..core.types import WP_FLOAT, vec3d, mat33d, mat1212d
from ..kernels.kinetic import eval_kinetic_energy_kernel, eval_kinetic_gradient_kernel
from ..kernels.constitution import eval_snh_energy_kernel, eval_snh_gradient_kernel
from ..kernels.neo_hookean import eval_nh_energy_kernel, eval_nh_gradient_kernel
from ..kernels.half_plane import (
    eval_half_plane_barrier_energy_kernel,
    eval_half_plane_barrier_gradient_kernel,
    eval_half_plane_barrier_hessian_kernel,
)
from ..kernels.friction import (
    eval_hp_friction_energy_kernel,
    eval_hp_friction_gradient_kernel,
    eval_hp_friction_hessian_kernel,
)
from ..kernels.joints import (
    revolute_joint_energy_kernel,
    revolute_joint_gradient_kernel,
    prismatic_joint_energy_kernel,
    prismatic_joint_gradient_kernel,
)
from ..kernels.soft_position_constraint import eval_spc_energy_kernel, eval_spc_gradient_kernel
from ..kernels.soft_vertex_stitch import eval_stitch_energy_kernel, eval_stitch_gradient_kernel
from ..kernels.hookean_spring import eval_spring_energy_kernel, eval_spring_gradient_kernel
from ..kernels.kirchhoff_rod_bending import eval_krb_energy_kernel, eval_krb_gradient_kernel
from ..kernels.baraff_witkin_shell import eval_bws_energy_kernel, eval_bws_gradient_kernel
from ..kernels.discrete_shell_bending import eval_dsb_energy_kernel, eval_dsb_gradient_kernel
from ..kernels.abd import (
    abd_redirect_all_gradient_kernel,
    abd_orthogonality_energy_kernel,
    abd_orthogonality_gradient_kernel,
    abd_proxy_kinetic_energy_kernel,
    abd_proxy_kinetic_gradient_kernel,
    abd_external_force_energy_kernel,
    abd_external_force_gradient_kernel,
    abd_zero_fixed_gradient_kernel,
)
from ._kernels import _sum_to_accum_kernel

class EnergyGradientMixin:
    """Mixin: Energy and gradient computation mixin."""

    def _accum_sum(self, buf: wp.array):
        """Add sum of a float64 GPU array to self._energy_accum on device (no sync)."""
        wp.launch(
            _sum_to_accum_kernel, dim=len(buf),
            inputs=[buf, self._energy_accum],
            device=self.device,
        )

    def _compute_energy(self) -> float:
        """Total energy = kinetic + dt^2*elastic + SPC + dt^2*barrier + friction + ABD.

        Uses a single GPU accumulator to avoid per-component .numpy() calls.
        Only ONE GPU→CPU sync at the very end.
        """
        import time as _time
        _t0 = _time.perf_counter()
        _result = self._compute_energy_impl()
        if hasattr(self, '_energy_time_log'):
            self._energy_time_log.append(_time.perf_counter() - _t0)
        return _result

    def _compute_energy_impl(self) -> float:
        """Total energy implementation.

        Matching libuipc's compute_energy() which calls filter_dcd_candidates()
        (sim_engine_do_advance.cu line 128): rebuild mesh contact candidates at the
        current positions so barrier energy reflects the correct contact configuration.
        """
        s = self.state

        # ABD: update mesh vertex positions from proxy DOFs BEFORE rebuilding contacts
        self._abd_sync_positions()

        # Re-detect HP contacts at current positions (matching libuipc's
        # filter_dcd_candidates() which updates the active set every iteration).
        # Without this, vertices that approach the half-plane during Newton
        # iterations won't have barrier energy until the next frame.
        if self._hp_contact_enabled:
            self._detect_half_plane_contacts()

        # NOTE: Do NOT rebuild mesh candidates here. libuipc's compute_energy()
        # calls filter_dcd_candidates() (re-filter active flags only), NOT
        # detect_dcd_candidates() (full BVH rebuild). The candidate list from
        # _compute_gradient()'s rebuild is reused; _compute_mesh_contact_energy_accum()
        # already calls _update_mesh_contact_active_set() to re-filter actives.
        acc = self._energy_accum
        acc.zero_()

        # Kinetic (use kinetic_masses for ext_kinetic: zero for ext_kinetic bodies)
        # For ABD: use abd_hessian_mass (zeros at ABD mesh verts) + proxy-level kinetic
        if self._abd_enabled:
            kin_masses = self._kinetic_masses if self._kinetic_masses is not None else s.abd_hessian_mass
        else:
            kin_masses = self._kinetic_masses if self._kinetic_masses is not None else s.masses
        self._energy_kin.zero_()
        wp.launch(
            eval_kinetic_energy_kernel, dim=s.n_verts,
            inputs=[s.positions, s.x_tilde, kin_masses, self._energy_kin],
            device=self.device,
        )
        self._accum_sum(self._energy_kin)
        # ABD proxy-level kinetic: E += 0.5 * dq^T * M_proxy * dq per body
        if self._abd_enabled:
            self._abd_proxy_kin_buf.zero_()
            abd_kin_mass = self._abd_proxy_kinetic_mass if self._abd_proxy_kinetic_mass is not None else s.abd_proxy_mass
            wp.launch(
                abd_proxy_kinetic_energy_kernel, dim=s.n_abd_bodies,
                inputs=[s.positions, s.x_tilde, s.abd_proxy_idx,
                        abd_kin_mass, s.n_abd_bodies,
                        self._abd_proxy_kin_buf],
                device=self.device,
            )
            self._accum_sum(self._abd_proxy_kin_buf)

        # Elastic
        if s.n_tets > 0:
            self._energy_tet.zero_()
            elas_kernel = eval_nh_energy_kernel if self._use_nh else eval_snh_energy_kernel
            wp.launch(
                elas_kernel, dim=s.n_tets,
                inputs=[
                    s.positions, s.tet_indices, s.tet_Dm_inv,
                    s.tet_volumes, s.tet_mu, s.tet_lambda, s.dt_sq,
                    self._energy_tet,
                ],
                device=self.device,
            )
            self._accum_sum(self._energy_tet)

        # Shell membrane (BWS) energy
        if self._shell_enabled:
            self._shell_energy_buf.zero_()
            wp.launch(
                eval_bws_energy_kernel, dim=s.n_shell_tris,
                inputs=[
                    s.positions, s.shell_tris, s.shell_IB,
                    s.shell_rest_area, s.shell_thickness,
                    s.shell_stretchS, s.shell_shearS, s.dt_sq,
                    self._shell_energy_buf,
                ],
                device=self.device,
            )
            self._accum_sum(self._shell_energy_buf)

        # Shell bending (DSB) energy
        if self._dsb_enabled:
            self._dsb_energy_buf.zero_()
            wp.launch(
                eval_dsb_energy_kernel, dim=s.n_hinges,
                inputs=[
                    s.positions, s.hinge_indices, s.hinge_rest_length,
                    s.hinge_h_bar, s.hinge_theta_bar, s.hinge_V_bar,
                    s.hinge_kappa, s.dt_sq,
                    self._dsb_energy_buf,
                ],
                device=self.device,
            )
            self._accum_sum(self._dsb_energy_buf)

        # Soft Position Constraint (NOT scaled by dt^2)
        if self._spc_enabled:
            self._spc_energy_buf.zero_()
            wp.launch(
                eval_spc_energy_kernel, dim=s.n_verts,
                inputs=[s.positions, s.aim_positions, s.masses,
                        s.constraint_strengths, s.is_constrained,
                        self._spc_energy_buf],
                device=self.device,
            )
            self._accum_sum(self._spc_energy_buf)

        # Stitch energy (NOT scaled by dt^2)
        if self._stitch_enabled:
            self._stitch_energy_buf.zero_()
            wp.launch(
                eval_stitch_energy_kernel, dim=s.n_stitches,
                inputs=[s.positions, s.stitch_pairs, s.stitch_kappas,
                        self._stitch_energy_buf],
                device=self.device,
            )
            self._accum_sum(self._stitch_energy_buf)

        # Spring energy (kappa_eff already includes dt^2 scaling)
        if self._spring_enabled:
            self._spring_energy_buf.zero_()
            wp.launch(
                eval_spring_energy_kernel, dim=s.n_springs,
                inputs=[s.positions, s.spring_edges, s.spring_rest_lengths,
                        s.spring_kappa_effs, self._spring_energy_buf],
                device=self.device,
            )
            self._accum_sum(self._spring_energy_buf)

        # Kirchhoff Rod Bending energy
        if self._krb_enabled:
            self._krb_energy_buf.zero_()
            wp.launch(
                eval_krb_energy_kernel, dim=s.n_krb_hinges,
                inputs=[s.positions, s.krb_hinges, s.krb_rest_lengths,
                        s.krb_kappa_effs, s.krb_thicknesses, self._krb_energy_buf],
                device=self.device,
            )
            self._accum_sum(self._krb_energy_buf)

        # Half-plane barrier
        if self._hp_contact_enabled:
            kappa_dt2 = s.kappa * s.dt_sq
            eps_vh = s.eps_velocity * s.dt

            for hp_idx, (plane_P, plane_N) in enumerate(s.half_planes):
                n_c = self._hp_n_contacts.get(hp_idx, 0)
                if n_c == 0:
                    continue
                hp_elem_id = s.hp_contact_element_ids[hp_idx]
                self._hp_energy_buf[hp_idx].zero_()
                wp.launch(
                    eval_half_plane_barrier_energy_kernel, dim=n_c,
                    inputs=[
                        self._hp_contact_verts[hp_idx], s.positions, s.thicknesses,
                        plane_P, plane_N, s.d_hats, s.kappa, s.dt_sq,
                        self._hp_energy_buf[hp_idx],
                    ],
                    device=self.device,
                )
                self._accum_sum(self._hp_energy_buf[hp_idx])

                # Friction energy
                if self._friction_enabled:
                    self._hp_friction_energy_buf[hp_idx].zero_()
                    wp.launch(
                        eval_hp_friction_energy_kernel, dim=n_c,
                        inputs=[
                            self._hp_contact_verts[hp_idx], s.positions,
                            s.x_prev, s.thicknesses, plane_P, plane_N,
                            s.d_hats, kappa_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, hp_elem_id, eps_vh,
                            self._hp_friction_energy_buf[hp_idx],
                        ],
                        device=self.device,
                    )
                    self._accum_sum(self._hp_friction_energy_buf[hp_idx])

        # ABD orthogonality energy (keeps proxy rotation vectors orthonormal)
        if self._abd_enabled:
            self._abd_orth_energy_buf.zero_()
            wp.launch(
                abd_orthogonality_energy_kernel, dim=s.n_abd_bodies,
                inputs=[
                    s.positions, s.abd_proxy_idx, s.abd_volumes,
                    s.abd_kappa_affine, s.dt_sq, s.n_abd_bodies,
                    self._abd_orth_energy_buf,
                ],
                device=self.device,
            )
            self._accum_sum(self._abd_orth_energy_buf)

        # STC energy: E = 0.5 * (q - q_aim)^T * M_stc * (q - q_aim)
        if self._stc_enabled and self._abd_enabled:
            self._stc_energy_buf.zero_()
            wp.launch(
                abd_proxy_kinetic_energy_kernel, dim=s.n_abd_bodies,
                inputs=[
                    s.positions, s.abd_stc_aim, s.abd_proxy_idx,
                    s.abd_stc_mass, s.n_abd_bodies,
                    self._stc_energy_buf,
                ],
                device=self.device,
            )
            self._accum_sum(self._stc_energy_buf)

        # ABD external body force energy: E = -dt^2 * sum(f . x)
        if self._abd_ext_force_enabled:
            self._abd_ext_force_energy_buf.zero_()
            wp.launch(
                abd_external_force_energy_kernel, dim=s.n_abd_bodies,
                inputs=[
                    s.positions, s.abd_proxy_idx, s.abd_external_forces,
                    s.dt_sq, s.n_abd_bodies,
                    self._abd_ext_force_energy_buf,
                ],
                device=self.device,
            )
            self._accum_sum(self._abd_ext_force_energy_buf)

        # Mesh-mesh barrier (PT + EE + PE + PP)
        if self._mesh_contact_enabled:
            self._compute_mesh_contact_energy_accum()

        # Mesh-mesh friction (PT + EE + PE + PP)
        if self._mesh_friction_enabled:
            self._compute_mesh_friction_energy_accum()

        # Joint energies: GPU kernels for RJ/PJ, CPU only for articulation
        if self._rj_enabled:
            self._rj_energy_gpu.zero_()
            wp.launch(
                revolute_joint_energy_kernel, dim=s.n_revolute_joints,
                inputs=[s.positions, s.abd_proxy_idx, self._rj_body_ids_gpu,
                        self._rj_rest_points_gpu, self._rj_kappas_gpu,
                        self._rj_energy_gpu],
                device=self.device,
            )
            self._accum_sum(self._rj_energy_gpu)
        if self._pj_enabled:
            self._pj_energy_gpu.zero_()
            wp.launch(
                prismatic_joint_energy_kernel, dim=s.n_prismatic_joints,
                inputs=[s.positions, s.abd_proxy_idx, self._pj_body_ids_gpu,
                        self._pj_rest_points_gpu, self._pj_kappas_gpu,
                        self._pj_axes_gpu, self._pj_energy_gpu],
                device=self.device,
            )
            self._accum_sum(self._pj_energy_gpu)

        # ONE GPU→CPU sync for accumulated energy
        gpu_total = float(acc.numpy()[0])

        # Articulation energy (CPU, finite-difference Jacobian)
        if self._art_enabled:
            pos_np = s.positions.numpy()
            gpu_total += self._art_compute_energy_np(pos_np)

        return gpu_total

    def _compute_gradient(self) -> wp.array:
        """Total gradient = kinetic + elastic + barrier + friction + ABD."""
        import time as _time
        _t0 = _time.perf_counter()
        s = self.state

        # ABD: update mesh vertex positions from proxy DOFs
        self._abd_sync_positions()

        # Re-detect mesh contact candidates (broad phase) every Newton iteration.
        # libuipc does this at line 332 of do_advance.cu: detect_dcd_candidates()
        # As bodies move during Newton, new contacts form that must be discovered.
        if self._mesh_contact_enabled:
            self._rebuild_mesh_candidates()
            self._precompute_per_candidate_kappa()
            self._contact_bsr_dirty = True  # BSR sparsity needs rebuild
            self._newton_iter_in_frame += 1

        # Kinetic gradient (overwrites _gradient)
        # For ABD: use abd_hessian_mass (zeros at ABD mesh verts) for vertex-level
        # kinetic, then add proxy-level kinetic using continuous M_proxy.
        # This matches libuipc where ABD kinetic uses the continuous dyadic mass.
        if self._abd_enabled:
            kin_masses = self._kinetic_masses if self._kinetic_masses is not None else s.abd_hessian_mass
        else:
            kin_masses = self._kinetic_masses if self._kinetic_masses is not None else s.masses
        wp.launch(
            eval_kinetic_gradient_kernel, dim=s.n_verts,
            inputs=[s.positions, s.x_tilde, kin_masses, self._gradient],
            device=self.device,
        )
        # ABD proxy-level kinetic: g += M_proxy * (q - q_tilde) at proxy DOFs
        if self._abd_enabled:
            abd_kin_mass = self._abd_proxy_kinetic_mass if self._abd_proxy_kinetic_mass is not None else s.abd_proxy_mass
            wp.launch(
                abd_proxy_kinetic_gradient_kernel, dim=s.n_abd_bodies,
                inputs=[s.positions, s.x_tilde, s.abd_proxy_idx,
                        abd_kin_mass, s.n_abd_bodies,
                        self._gradient],
                device=self.device,
            )
        # Elastic gradient (atomic_add into _gradient)
        if s.n_tets > 0:
            elas_grad_kernel = eval_nh_gradient_kernel if self._use_nh else eval_snh_gradient_kernel
            wp.launch(
                elas_grad_kernel, dim=s.n_tets,
                inputs=[
                    s.positions, s.tet_indices, s.tet_Dm_inv,
                    s.tet_volumes, s.tet_mu, s.tet_lambda, s.dt_sq,
                    self._gradient,
                ],
                device=self.device,
            )

        # Shell membrane (BWS) gradient (atomic_add)
        if self._shell_enabled:
            wp.launch(
                eval_bws_gradient_kernel, dim=s.n_shell_tris,
                inputs=[
                    s.positions, s.shell_tris, s.shell_IB,
                    s.shell_rest_area, s.shell_thickness,
                    s.shell_stretchS, s.shell_shearS, s.dt_sq,
                    self._gradient,
                ],
                device=self.device,
            )

        # Shell bending (DSB) gradient (atomic_add)
        if self._dsb_enabled:
            wp.launch(
                eval_dsb_gradient_kernel, dim=s.n_hinges,
                inputs=[
                    s.positions, s.hinge_indices, s.hinge_rest_length,
                    s.hinge_h_bar, s.hinge_theta_bar, s.hinge_V_bar,
                    s.hinge_kappa, s.dt_sq,
                    self._gradient,
                ],
                device=self.device,
            )

        # SPC gradient (atomic_add into _gradient, NOT scaled by dt^2)
        if self._spc_enabled:
            wp.launch(
                eval_spc_gradient_kernel, dim=s.n_verts,
                inputs=[s.positions, s.aim_positions, s.masses,
                        s.constraint_strengths, s.is_constrained,
                        self._gradient],
                device=self.device,
            )

        # Stitch gradient (atomic_add into _gradient, NOT scaled by dt^2)
        if self._stitch_enabled:
            wp.launch(
                eval_stitch_gradient_kernel, dim=s.n_stitches,
                inputs=[s.positions, s.stitch_pairs, s.stitch_kappas,
                        self._gradient],
                device=self.device,
            )

        # Spring gradient (atomic_add, kappa_eff includes dt^2)
        if self._spring_enabled:
            wp.launch(
                eval_spring_gradient_kernel, dim=s.n_springs,
                inputs=[s.positions, s.spring_edges, s.spring_rest_lengths,
                        s.spring_kappa_effs, self._gradient],
                device=self.device,
            )

        # Kirchhoff Rod Bending gradient (atomic_add)
        if self._krb_enabled:
            wp.launch(
                eval_krb_gradient_kernel, dim=s.n_krb_hinges,
                inputs=[s.positions, s.krb_hinges, s.krb_rest_lengths,
                        s.krb_kappa_effs, s.krb_thicknesses, self._gradient],
                device=self.device,
            )

        # Half-plane barrier gradient (atomic_add)
        if self._hp_contact_enabled:
            kappa_dt2 = s.kappa * s.dt_sq
            eps_vh = s.eps_velocity * s.dt

            for hp_idx, (plane_P, plane_N) in enumerate(s.half_planes):
                n_c = self._hp_n_contacts.get(hp_idx, 0)
                if n_c == 0:
                    continue
                hp_elem_id = s.hp_contact_element_ids[hp_idx]
                wp.launch(
                    eval_half_plane_barrier_gradient_kernel, dim=n_c,
                    inputs=[
                        self._hp_contact_verts[hp_idx], s.positions, s.thicknesses,
                        plane_P, plane_N, s.d_hats, s.kappa, s.dt_sq,
                        self._gradient,
                    ],
                    device=self.device,
                )

                # Friction gradient (atomic_add)
                if self._friction_enabled:
                    wp.launch(
                        eval_hp_friction_gradient_kernel, dim=n_c,
                        inputs=[
                            self._hp_contact_verts[hp_idx], s.positions,
                            s.x_prev, s.thicknesses, plane_P, plane_N,
                            s.d_hats, kappa_dt2, s.contact_element_ids, s.contact_table_mu, s.n_contact_elements, hp_elem_id, eps_vh,
                            self._gradient,
                        ],
                        device=self.device,
                    )

        # Mesh-mesh barrier gradient (PT + EE)
        if self._mesh_contact_enabled:
            self._compute_mesh_contact_gradient()

        # Mesh-mesh friction gradient (PT + EE + PE + PP)
        if self._mesh_friction_enabled:
            self._compute_mesh_friction_gradient()

        # ABD: redirect mesh vert gradients to proxy DOFs, then add proxy-level terms
        if self._abd_enabled:
            # Redirect elastic + contact + kinetic gradients from mesh verts to proxies
            self._abd_redirect_gradient()

            # Add orthogonality gradient directly on proxy DOFs
            wp.launch(
                abd_orthogonality_gradient_kernel, dim=s.n_abd_bodies,
                inputs=[
                    s.positions, s.abd_proxy_idx, s.abd_volumes,
                    s.abd_kappa_affine, s.dt_sq, s.n_abd_bodies,
                    self._gradient,
                ],
                device=self.device,
            )

            # STC gradient: g = M_stc * (q - q_aim), directly on proxy DOFs
            if self._stc_enabled:
                wp.launch(
                    abd_proxy_kinetic_gradient_kernel, dim=s.n_abd_bodies,
                    inputs=[
                        s.positions, s.abd_stc_aim, s.abd_proxy_idx,
                        s.abd_stc_mass, s.n_abd_bodies,
                        self._gradient,
                    ],
                    device=self.device,
                )

        # ABD external body force gradient: g_i = -dt^2 * f_i on proxy DOFs
        if self._abd_ext_force_enabled:
            wp.launch(
                abd_external_force_gradient_kernel, dim=s.n_abd_bodies,
                inputs=[
                    s.positions, s.abd_proxy_idx, s.abd_external_forces,
                    s.dt_sq, s.n_abd_bodies,
                    self._gradient,
                ],
                device=self.device,
            )

        # Joint gradients: GPU kernels for revolute/prismatic, CPU only for articulation
        if self._rj_enabled:
            wp.launch(
                revolute_joint_gradient_kernel, dim=s.n_revolute_joints,
                inputs=[s.positions, s.abd_proxy_idx, self._rj_body_ids_gpu,
                        self._rj_rest_points_gpu, self._rj_kappas_gpu,
                        self._gradient],
                device=self.device,
            )
        if self._pj_enabled:
            wp.launch(
                prismatic_joint_gradient_kernel, dim=s.n_prismatic_joints,
                inputs=[s.positions, s.abd_proxy_idx, self._pj_body_ids_gpu,
                        self._pj_rest_points_gpu, self._pj_kappas_gpu,
                        self._pj_axes_gpu, self._gradient],
                device=self.device,
            )
        if self._art_enabled:
            # Articulation uses finite-difference Jacobian, must stay on CPU
            self._add_art_gradient_cpu()

        # DBC: zero gradient at fixed ABD body proxy DOFs (matching libuipc)
        if self._abd_enabled and self._abd_has_fixed:
            wp.launch(
                abd_zero_fixed_gradient_kernel, dim=s.n_abd_bodies,
                inputs=[self._gradient, s.abd_proxy_idx, s.abd_is_fixed,
                        s.n_abd_bodies],
                device=self.device,
            )

        wp.synchronize_device(self.device)
        if hasattr(self, '_gradient_time_log'):
            self._gradient_time_log.append(_time.perf_counter() - _t0)
        return self._gradient
