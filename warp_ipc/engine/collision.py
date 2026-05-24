"""
Collision detection mixin: CCD filtering, trajectory candidates, active vertex labeling.
"""

import logging
import numpy as np
import warp as wp
from ..core.types import vec3d, vec3i, vec4i
from ..kernels.kinetic import axpy_kernel

logger = logging.getLogger(__name__)
from ..kernels.half_plane import (
    ccd_half_plane_kernel, ccd_half_plane_all_surf_kernel,
    cfl_step_size_kernel, cfl_step_size_surf_kernel,
    cfl_world_space_surf_kernel, cfl_world_space_active_kernel,
    cfl_active_kernel, label_hp_active_verts_kernel,
)
from ..kernels.mesh_contact import (
    label_pt_active_verts_kernel, label_ee_active_verts_kernel,
    label_pe_active_verts_kernel, label_pp_active_verts_kernel,
)
from ..kernels.mesh_ccd import ccd_pt_kernel, ccd_ee_kernel, ccd_pe_kernel, ccd_pp_kernel
from ..kernels.abd import abd_update_all_mesh_positions_kernel
from ..collision.collision_detection import build_all_candidates
from ._kernels import _init_scalar_kernel, _atomic_min_kernel

class CollisionMixin:
    """Mixin: Collision detection mixin: CCD filtering, trajectory candidates, active vertex labeling."""

    def _label_active_contact_vertices(self, positions: wp.array):
        """Label vertices in active contact primitives for CFL computation.

        Matches libuipc: global_trajectory_filter->label_active_vertices().
        Only vertices near a contact boundary contribute to the CFL limit.
        """
        s = self.state

        # Half-plane contacts: vertices within d_hat of any half-plane
        for hp_idx, (plane_P, plane_N) in enumerate(s.half_planes):
            n_c = self._hp_n_contacts.get(hp_idx, 0)
            if n_c == 0:
                continue
            wp.launch(
                label_hp_active_verts_kernel, dim=n_c,
                inputs=[self._hp_contact_verts[hp_idx], positions, s.thicknesses,
                        plane_P, plane_N, s.d_hats,
                        self._vert_is_active_contact],
                device=self.device,
            )

        # Mesh-mesh contacts: vertices in active PT/EE/PE/PP pairs
        if self._mesh_contact_enabled:
            if self._n_pt_candidates > 0:
                wp.launch(
                    label_pt_active_verts_kernel, dim=self._n_pt_candidates,
                    inputs=[s.surf_tris, self._pt_candidates, self._pt_active,
                            self._vert_is_active_contact],
                    device=self.device,
                )
            if self._n_ee_candidates > 0:
                wp.launch(
                    label_ee_active_verts_kernel, dim=self._n_ee_candidates,
                    inputs=[s.surf_edges, self._ee_candidates, self._ee_active,
                            self._vert_is_active_contact],
                    device=self.device,
                )
            if self._n_pe_candidates > 0:
                wp.launch(
                    label_pe_active_verts_kernel, dim=self._n_pe_candidates,
                    inputs=[s.surf_edges, self._pe_candidates, self._pe_active,
                            self._vert_is_active_contact],
                    device=self.device,
                )
            if self._n_pp_candidates > 0:
                wp.launch(
                    label_pp_active_verts_kernel, dim=self._n_pp_candidates,
                    inputs=[self._pp_candidates, self._pp_active,
                            self._vert_is_active_contact],
                    device=self.device,
                )

    # ─────────────────────────────────────────────────────────────
    # CCD filter for line search
    # ─────────────────────────────────────────────────────────────

    def _build_trajectory_candidates(self, positions_start, positions_end):
        """Build CCD trajectory candidates using displacement-aware BVH.

        Builds swept-volume AABBs covering both start and end positions,
        ensuring all potentially colliding pairs are checked by CCD.
        Returns (pt, ee, pe, pp) matching libuipc's 4-type CCD.

        When CFL is enabled, uses tight BVH expansion (d_hat only, no extra)
        to reduce candidate count. The CCD kernel's inner broadphase handles
        the full d_hat + thickness gap check, so BVH expansion can be smaller.
        """
        empty = np.zeros((0, 2), dtype=np.int32)
        if self._gpu_bvh_broad_phase is not None:
            # CCD trajectory broadphase: use thickness-aware expansion.
            # The CCD kernel's inner broadphase uses d_hat + xi (e.g. 0.001 + 0.002 = 0.003).
            # The trajectory query must use the same distance to avoid filtering out
            # pairs that CCD needs. For non-codim (ABD only, thickness=0), this is 0.
            max_th = self._cached_max_thickness if hasattr(self, '_cached_max_thickness') else 0.0
            ccd_expansion = (self.state.d_hat_max + max_th * 2.0) if max_th > 0 else 0.0
            pt, ee, pe, pp = self._gpu_bvh_broad_phase.build_trajectory_candidates(
                positions_start, positions_end, d_hat=0.0, extra_expansion=ccd_expansion)
        elif self._gpu_broad_phase is not None:
            pt_s, ee_s, pe_s, pp_s = self._gpu_broad_phase.build_all_candidates(
                positions_start, self.state.d_hat_max)
            pt_e, ee_e, pe_e, pp_e = self._gpu_broad_phase.build_all_candidates(
                positions_end, self.state.d_hat_max)
            parts_pt = [x for x in [pt_s, pt_e] if len(x) > 0]
            parts_ee = [x for x in [ee_s, ee_e] if len(x) > 0]
            parts_pe = [x for x in [pe_s, pe_e] if len(x) > 0]
            parts_pp = [x for x in [pp_s, pp_e] if len(x) > 0]
            pt = np.unique(np.vstack(parts_pt), axis=0) if parts_pt else empty
            ee = np.unique(np.vstack(parts_ee), axis=0) if parts_ee else empty
            pe = np.unique(np.vstack(parts_pe), axis=0) if parts_pe else empty
            pp = np.unique(np.vstack(parts_pp), axis=0) if parts_pp else empty
        else:
            pt = self._pt_candidates.numpy().reshape(-1, 2) if self._n_pt_candidates > 0 else empty
            ee = self._ee_candidates.numpy().reshape(-1, 2) if self._n_ee_candidates > 0 else empty
            pe = self._pe_candidates.numpy().reshape(-1, 2) if self._n_pe_candidates > 0 else empty
            pp = self._pp_candidates.numpy().reshape(-1, 2) if self._n_pp_candidates > 0 else empty

        # Filter trajectory candidates by contact_table_enabled (all 4 types)
        pt, ee, pe, pp = self._filter_traj_by_contact_table(pt, ee, pe, pp)
        return pt, ee, pe, pp

    def _filter_traj_by_contact_table(self, pt, ee, pe=None, pp=None):
        """Filter trajectory candidates by contact_table_enabled (all 4 types)."""
        s = self.state
        ct_enabled = getattr(s, 'contact_table_enabled', None)
        if ct_enabled is None:
            if pe is not None:
                return pt, ee, pe, pp
            return pt, ee
        ct_np = ct_enabled.numpy()
        elem_np = s.contact_element_ids.numpy()
        n_el = s.n_contact_elements
        surf_tris_np = self._surf_tris_np
        surf_edges_np = self._surf_edges_np

        def _is_en(va, vb):
            return ct_np[int(elem_np[va]) * n_el + int(elem_np[vb])] != 0

        if len(pt) > 0:
            mask = np.array([_is_en(p[0], surf_tris_np[p[1]][0]) for p in pt])
            pt = pt[mask]
        if len(ee) > 0:
            mask = np.array([_is_en(surf_edges_np[p[0]][0], surf_edges_np[p[1]][0]) for p in ee])
            ee = ee[mask]
        if pe is not None and len(pe) > 0:
            mask = np.array([_is_en(p[0], surf_edges_np[p[1]][0]) for p in pe])
            pe = pe[mask]
        if pp is not None and len(pp) > 0:
            mask = np.array([_is_en(p[0], p[1]) for p in pp])
            pp = pp[mask]
        if pe is not None:
            return pt, ee, pe, pp
        return pt, ee

    def _gpu_min_toi(self, toi_buf: wp.array, n: int) -> float:
        """Compute min TOI on GPU using atomic_min, single .numpy() call."""
        self._scalar_buf.zero_()
        # Initialize to 1.0 (max TOI)
        wp.launch(_init_scalar_kernel, dim=1,
                  inputs=[self._scalar_buf, 1.0], device=self.device)
        wp.launch(_atomic_min_kernel, dim=n,
                  inputs=[toi_buf, self._scalar_buf], device=self.device)
        return float(self._scalar_buf.numpy()[0])

    def _ccd_filter(self, positions: wp.array, dx: wp.array, alpha: float) -> float:
        """Apply CFL, half-plane CCD, and mesh-mesh CCD to limit step size.

        Optimized: uses GPU-side atomic min for TOI reduction to minimize
        GPU->CPU synchronization points.
        """
        import time as _time
        _t0 = _time.perf_counter()
        _result = self._ccd_filter_impl(positions, dx, alpha)
        wp.synchronize_device(self.device)
        if hasattr(self, '_ccd_time_log'):
            self._ccd_time_log.append(_time.perf_counter() - _t0)
        return _result

    def _ccd_filter_impl(self, positions: wp.array, dx: wp.array, alpha: float) -> float:
        """CCD filter implementation.
        """
        s = self.state
        self._mesh_ccd_alpha = 1.0  # Reset each call

        # CFL: alpha = min(0.5 * d_hat / max_disp_active, alpha)
        # libuipc default: cfl.enable = 0 (disabled). When disabled, skip CFL entirely.
        cfl_enable = getattr(s, 'cfl_enable', False)
        if cfl_enable:
            self._vert_is_active_contact.zero_()
            self._label_active_contact_vertices(positions)

            self._cfl_buf.zero_()
            if self._abd_enabled:
                wp.launch(
                    axpy_kernel, dim=s.n_verts,
                    inputs=[positions, dx, 1.0, self._x_end_buf],
                    device=self.device,
                )
                self._abd_sync_array(self._x_end_buf)
                wp.launch(
                    cfl_world_space_active_kernel, dim=self._n_surf,
                    inputs=[positions, self._x_end_buf, s.surf_verts,
                            self._vert_is_active_contact, self._cfl_buf],
                    device=self.device,
                )
            else:
                wp.launch(
                    cfl_active_kernel, dim=s.n_verts,
                    inputs=[dx, self._vert_is_active_contact, self._cfl_buf],
                    device=self.device,
                )
            max_disp_sq = float(self._cfl_buf.numpy()[0])
            if max_disp_sq > 0:
                max_disp = math.sqrt(max_disp_sq)
                cfl_alpha = 0.5 * s.d_hat_max / max_disp
                alpha = min(alpha, cfl_alpha)

        # Half-plane CCD: check ALL surface vertices (not just pre-detected contacts).
        # This prevents vertices from crossing the half-plane even when they start
        # outside the barrier zone (d > d_hat) and would skip barrier detection.
        if len(s.half_planes) > 0:
            wp.launch(
                axpy_kernel, dim=s.n_verts,
                inputs=[positions, dx, alpha, self._x_end_buf],
                device=self.device,
            )
            self._abd_sync_array(self._x_end_buf)

            if not hasattr(self, '_hp_ccd_toi_buf'):
                self._hp_ccd_toi_buf = wp.zeros(1, dtype=wp.float64, device=self.device)

            for hp_idx, (plane_P, plane_N) in enumerate(s.half_planes):
                self._hp_ccd_toi_buf.fill_(1.0)
                wp.launch(
                    ccd_half_plane_all_surf_kernel, dim=self._n_surf,
                    inputs=[
                        s.surf_verts,
                        positions, self._x_end_buf, s.thicknesses,
                        plane_P, plane_N, self._hp_ccd_toi_buf,
                    ],
                    device=self.device,
                )
                min_toi = float(self._hp_ccd_toi_buf.numpy()[0])
                if min_toi < 1.0:
                    if self._debug_ccd:
                        logger.debug("    CCD: hp[%d] toi=%.6e, alpha_after=%.6e",
                                     hp_idx, min_toi, alpha * min_toi)
                    alpha = alpha * min_toi

        # Mesh-mesh CCD (PT + EE + PE + PP) using TRAJECTORY candidates
        # All 4 types launched in parallel, single global min toi (matching libuipc).
        #
        # Matching libuipc (sim_engine_do_advance.cu lines 370-373):
        #   alpha = filter_toi(alpha)   // CCD hard-limits step
        #   alpha = cfl_condition(alpha) // CFL further reduces if enabled
        # CCD ALWAYS hard-limits the step size to prevent penetration.
        if self._mesh_contact_enabled:
            wp.launch(
                axpy_kernel, dim=s.n_verts,
                inputs=[positions, dx, alpha, self._x_end_buf],
                device=self.device,
            )
            self._abd_sync_array(self._x_end_buf)

            # GPU-native path: build trajectory candidates on GPU, run CCD on GPU,
            # only download the single min_toi scalar. No CPU roundtrip for candidates.
            bvh = self._gpu_bvh_broad_phase
            if bvh is not None and getattr(self, '_use_gpu_candidates', False):
                # For codim-IPC, CCD must prevent distance from going below xi = 2*thickness.
                # The CCD kernel's inner broadphase uses d_hat + xi (e.g. 0.001 + 0.002 = 0.003).
                # The trajectory query's inner broadphase must use the same distance,
                # otherwise it rejects pairs that CCD would need to process.
                # For ABD-only (thickness=0), this reduces to 0 (tight, as before).
                max_th = self._cached_max_thickness if hasattr(self, '_cached_max_thickness') else 0.0
                ccd_expansion = (s.d_hat_max + max_th * 2.0) if max_th > 0 else 0.0
                n_traj_pt, n_traj_ee, n_traj_pe, n_traj_pp = \
                    bvh.build_trajectory_candidates_gpu(
                        positions, self._x_end_buf, d_hat=0.0, extra_expansion=ccd_expansion)

                if self._debug_ccd:
                    logger.debug("    CCD: traj PT=%d, EE=%d, PE=%d, PP=%d",
                                 n_traj_pt, n_traj_ee, n_traj_pe, n_traj_pp)

                # Pre-allocate CCD toi/active buffers (reuse across Newton steps)
                max_ccd = max(n_traj_pt, n_traj_ee, n_traj_pe, n_traj_pp, 1)
                if not hasattr(self, '_ccd_toi_buf') or len(self._ccd_toi_buf) < max_ccd:
                    self._ccd_toi_buf = wp.zeros(max_ccd, dtype=wp.float64, device=self.device)
                    self._ccd_active_buf = wp.zeros(max_ccd, dtype=wp.int32, device=self.device)

                # Single global min toi accumulator
                self._scalar_buf.zero_()
                wp.launch(_init_scalar_kernel, dim=1,
                          inputs=[self._scalar_buf, 1.0], device=self.device)

                if n_traj_pt > 0:
                    wp.launch(
                        ccd_pt_kernel, dim=n_traj_pt,
                        inputs=[positions, self._x_end_buf, s.surf_tris, s.thicknesses,
                                bvh._pt_buf, self._ccd_active_buf, self._ccd_toi_buf, s.d_hats],
                        device=self.device,
                    )
                    wp.launch(_atomic_min_kernel, dim=n_traj_pt,
                              inputs=[self._ccd_toi_buf, self._scalar_buf], device=self.device)

                if n_traj_ee > 0:
                    wp.launch(
                        ccd_ee_kernel, dim=n_traj_ee,
                        inputs=[positions, self._x_end_buf, s.surf_edges, s.thicknesses,
                                bvh._ee_buf, self._ccd_active_buf, self._ccd_toi_buf, s.d_hats],
                        device=self.device,
                    )
                    wp.launch(_atomic_min_kernel, dim=n_traj_ee,
                              inputs=[self._ccd_toi_buf, self._scalar_buf], device=self.device)

                if n_traj_pe > 0:
                    wp.launch(
                        ccd_pe_kernel, dim=n_traj_pe,
                        inputs=[positions, self._x_end_buf, s.surf_edges, s.thicknesses,
                                bvh._pe_buf, self._ccd_active_buf, self._ccd_toi_buf, s.d_hats],
                        device=self.device,
                    )
                    wp.launch(_atomic_min_kernel, dim=n_traj_pe,
                              inputs=[self._ccd_toi_buf, self._scalar_buf], device=self.device)

                if n_traj_pp > 0:
                    wp.launch(
                        ccd_pp_kernel, dim=n_traj_pp,
                        inputs=[positions, self._x_end_buf, s.thicknesses,
                                bvh._pp_buf, self._ccd_active_buf, self._ccd_toi_buf, s.d_hats],
                        device=self.device,
                    )
                    wp.launch(_atomic_min_kernel, dim=n_traj_pp,
                              inputs=[self._ccd_toi_buf, self._scalar_buf], device=self.device)

                # Single GPU sync to read min_toi
                min_toi = float(self._scalar_buf.numpy()[0])
                if min_toi < 1.0:
                    alpha = alpha * min_toi
                    self._mesh_ccd_alpha = alpha
            else:
                # Fallback: CPU path for non-GPU BVH backends
                traj_pt, traj_ee, traj_pe, traj_pp = self._build_trajectory_candidates(positions, self._x_end_buf)
                n_traj_pt = len(traj_pt)
                n_traj_ee = len(traj_ee)
                n_traj_pe = len(traj_pe)
                n_traj_pp = len(traj_pp)

                toi_bufs = []
                if n_traj_pt > 0:
                    traj_pt_gpu = wp.array(traj_pt, dtype=vec2i, device=self.device)
                    traj_pt_toi = wp.zeros(n_traj_pt, dtype=wp.float64, device=self.device)
                    traj_pt_active = wp.zeros(n_traj_pt, dtype=wp.int32, device=self.device)
                    wp.launch(ccd_pt_kernel, dim=n_traj_pt,
                              inputs=[positions, self._x_end_buf, s.surf_tris, s.thicknesses,
                                      traj_pt_gpu, traj_pt_active, traj_pt_toi, s.d_hats],
                              device=self.device)
                    toi_bufs.append(("PT", traj_pt_toi, n_traj_pt))
                if n_traj_ee > 0:
                    traj_ee_gpu = wp.array(traj_ee, dtype=vec2i, device=self.device)
                    traj_ee_toi = wp.zeros(n_traj_ee, dtype=wp.float64, device=self.device)
                    traj_ee_active = wp.zeros(n_traj_ee, dtype=wp.int32, device=self.device)
                    wp.launch(ccd_ee_kernel, dim=n_traj_ee,
                              inputs=[positions, self._x_end_buf, s.surf_edges, s.thicknesses,
                                      traj_ee_gpu, traj_ee_active, traj_ee_toi, s.d_hats],
                              device=self.device)
                    toi_bufs.append(("EE", traj_ee_toi, n_traj_ee))
                if n_traj_pe > 0:
                    traj_pe_gpu = wp.array(traj_pe, dtype=vec2i, device=self.device)
                    traj_pe_toi = wp.zeros(n_traj_pe, dtype=wp.float64, device=self.device)
                    traj_pe_active = wp.zeros(n_traj_pe, dtype=wp.int32, device=self.device)
                    wp.launch(ccd_pe_kernel, dim=n_traj_pe,
                              inputs=[positions, self._x_end_buf, s.surf_edges, s.thicknesses,
                                      traj_pe_gpu, traj_pe_active, traj_pe_toi, s.d_hats],
                              device=self.device)
                    toi_bufs.append(("PE", traj_pe_toi, n_traj_pe))
                if n_traj_pp > 0:
                    traj_pp_gpu = wp.array(traj_pp, dtype=vec2i, device=self.device)
                    traj_pp_toi = wp.zeros(n_traj_pp, dtype=wp.float64, device=self.device)
                    traj_pp_active = wp.zeros(n_traj_pp, dtype=wp.int32, device=self.device)
                    wp.launch(ccd_pp_kernel, dim=n_traj_pp,
                              inputs=[positions, self._x_end_buf, s.thicknesses,
                                      traj_pp_gpu, traj_pp_active, traj_pp_toi, s.d_hats],
                              device=self.device)
                    toi_bufs.append(("PP", traj_pp_toi, n_traj_pp))
                if toi_bufs:
                    self._scalar_buf.zero_()
                    wp.launch(_init_scalar_kernel, dim=1,
                              inputs=[self._scalar_buf, 1.0], device=self.device)
                    for name, toi_buf, n in toi_bufs:
                        wp.launch(_atomic_min_kernel, dim=n,
                                  inputs=[toi_buf, self._scalar_buf], device=self.device)
                    min_toi = float(self._scalar_buf.numpy()[0])
                    if min_toi < 1.0:
                        alpha = alpha * min_toi
                        self._mesh_ccd_alpha = alpha

        if self._debug_ccd:
            logger.debug("    CCD: final_alpha=%.6e", alpha)
        return max(alpha, 1e-10)

