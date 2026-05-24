"""
IPC Engine: main simulation loop.

Phase 1: predict → Newton (kinetic + elastic) → update velocity
Phase 2: + barrier contact (half-plane), CCD, CFL
Phase 3: + friction (lagged normal force, C1 smooth mollifier)
Phase 4: + mesh-mesh contact (PT + EE barriers), mesh CCD

Reference: LibUIPC src/backends/cuda/engine/sim_engine_do_advance.cu
"""

import math
import logging
import numpy as np
import warp as wp
from typing import Optional
from ..core.types import WP_FLOAT, vec3d, vec2i, vec3i, vec4i, mat33d, mat66d, mat99d, mat1212d
from ..core.sim_state import SimState
from ..kernels.kinetic import (
    predict_positions_kernel, eval_kinetic_energy_kernel,
    eval_kinetic_gradient_kernel, update_velocity_kernel, copy_positions_kernel,
    axpy_kernel, scale_array_kernel,
)
from ..kernels.half_plane import (
    detect_half_plane_contacts_kernel,
)
from ..kernels.mesh_contact import (
    compute_pt_pair_kappa_kernel,
    compute_ee_pair_kappa_kernel,
    compute_pe_pair_kappa_kernel,
    compute_pp_pair_kappa_kernel,
)
from ..kernels.abd import (
    abd_update_all_mesh_positions_kernel,
    abd_redirect_all_gradient_kernel,
    abd_max_affine_change_kernel,
    abd_max_vertex_displacement_kernel,
    abd_zero_fixed_gradient_kernel,
    abd_fix_proxy_x_tilde_kernel,
)
from ..collision.collision_detection import build_all_candidates
from ..collision.gpu_broad_phase import GPUBroadPhase
from ..collision.gpu_bvh_broad_phase import GPUBvhBroadPhase
from ..assembly.sparse import HessianAssembler
from ..solver.pcg import PCGSolver, _bsr_matvec_3x3_kernel as _bsr_matvec_kernel
from ..solver.dense import DenseDirectSolver
from ..solver.newton import NewtonSolver, NewtonConfig, NewtonResult

logger = logging.getLogger(__name__)

# Mixin imports
from .articulation import ArticulationMixin
from .energy_gradient import EnergyGradientMixin
from .solver_dispatch import SolverDispatchMixin
from .mesh_contact import MeshContactMixin
from .collision import CollisionMixin


class IPCEngine(ArticulationMixin, EnergyGradientMixin, SolverDispatchMixin,
                MeshContactMixin, CollisionMixin):
    """IPC simulation engine with half-plane contact support."""
    def __init__(
        self,
        state: SimState,
        newton_config: Optional[NewtonConfig] = None,
        device: str = "cuda:0",
        solver_mode: str = "legacy",
        precond_mode: str = "jacobi",
    ):
        self.state = state
        self.device = device
        self.solver_mode = solver_mode  # "legacy" or "unified_pcg"
        self.precond_mode = precond_mode  # "jacobi" or "gauss_seidel"
        s = state

        # Newton iteration counter (initialized early, used by _rebuild_mesh_candidates)
        self._newton_iter_in_frame = 0

        # Newton solver
        if newton_config is None:
            newton_config = NewtonConfig()
        self.newton = NewtonSolver(s.n_verts, newton_config, device)

        # PCG solver
        self.pcg = PCGSolver(s.n_verts, device)

        # --- Unified PCG solver (Phase 1: cloth + ABD diagonal) ---
        if solver_mode == "unified_pcg":
            from ..solver.unified_dof import UnifiedDofLayout
            from ..solver.unified_operator import UnifiedOperator
            from ..solver.unified_precond import UnifiedPreconditioner, GaussSeidelPreconditioner
            from ..solver.unified_pcg import UnifiedPCGSolver

            self._unified_dof = UnifiedDofLayout(s, device)
            self._unified_dof.describe()
            self._unified_op = UnifiedOperator(self._unified_dof, s.n_verts, device)
            if precond_mode == "gauss_seidel":
                self._unified_precond = GaussSeidelPreconditioner(self._unified_dof, device)
            else:
                self._unified_precond = UnifiedPreconditioner(self._unified_dof, device)
            self._unified_pcg = UnifiedPCGSolver(self._unified_dof.n_total_dofs, device)
            self._unified_dx = wp.zeros(s.n_verts, dtype=vec3d, device=device)

        # Dense direct solver for small systems (exact Newton directions)
        self._use_dense_solver = s.n_verts <= 500
        # Use reduced PCG for ABD (matches libuipc's LinearPCG on 12N system)
        # libuipc solves the reduced ABD system with PCG using a block-diagonal
        # preconditioner from diag_hessian (mass + orth + same-body contacts).
        # This naturally regularizes the near-zero rotation eigenvalue, preventing
        # spurious rotation from asymmetric contact forces.
        self._use_reduced_pcg = True
        if self._use_dense_solver:
            self.dense_solver = DenseDirectSolver(s.n_verts, device)

        # Hessian assembler (include stitch + spring + ABD proxy pairs in sparsity)
        tet_indices_np = s.tet_indices.numpy()
        extra_pairs_list = []
        if s.n_stitches > 0:
            extra_pairs_list.append(s.stitch_pairs.numpy())
        if s.n_springs > 0:
            extra_pairs_list.append(s.spring_edges.numpy())
        if s.n_krb_hinges > 0:
            # Add all 6 off-diagonal pairs per hinge (v0,v1), (v0,v2), (v1,v2) + reverses
            hinges_np = s.krb_hinges.numpy()
            hinge_pairs = []
            for h in hinges_np:
                for i in range(3):
                    for j in range(3):
                        if i != j:
                            hinge_pairs.append([h[i], h[j]])
            if hinge_pairs:
                extra_pairs_list.append(np.array(hinge_pairs, dtype=np.int32))
        # ABD proxy pairs: 4 proxies per body, fully connected (intra-body)
        if s.n_abd_bodies > 0:
            proxy_idx_np = s.abd_proxy_idx.numpy()
            for bid in range(s.n_abd_bodies):
                proxies = proxy_idx_np[bid]
                for i in range(4):
                    for j in range(4):
                        if i != j:
                            extra_pairs_list.append(np.array([[proxies[i], proxies[j]]], dtype=np.int32))
            # Cross-body proxy pairs: ALL body pairs (for barrier contact coupling)
            # Also covers joint-connected bodies (revolute, prismatic, articulation)
            for ba in range(s.n_abd_bodies):
                for bb in range(ba + 1, s.n_abd_bodies):
                    pa = proxy_idx_np[ba]
                    pb = proxy_idx_np[bb]
                    for i in range(4):
                        for j in range(4):
                            extra_pairs_list.append(np.array([[pa[i], pb[j]]], dtype=np.int32))
                            extra_pairs_list.append(np.array([[pb[j], pa[i]]], dtype=np.int32))
        extra_pairs = np.vstack(extra_pairs_list) if extra_pairs_list else None
        shell_tris_np = s.shell_tris.numpy() if getattr(s, 'n_shell_tris', 0) > 0 else None
        hinge_indices_np = s.hinge_indices.numpy() if getattr(s, 'n_hinges', 0) > 0 else None
        self.assembler = HessianAssembler(
            s.n_verts, tet_indices_np, device, extra_pairs=extra_pairs,
            shell_tris_np=shell_tris_np, hinge_indices_np=hinge_indices_np,
        )

        # Work buffers for energy
        self._energy_kin = wp.zeros(s.n_verts, dtype=wp.float64, device=device)
        self._energy_tet = wp.zeros(s.n_tets, dtype=wp.float64, device=device)
        self._gradient = wp.zeros(s.n_verts, dtype=vec3d, device=device)
        self._elem_hessians = wp.zeros(s.n_tets, dtype=mat1212d, device=device)
        self._scalar_buf = wp.zeros(1, dtype=wp.float64, device=device)
        # GPU-side energy accumulator (single reduction, one .numpy() call)
        self._energy_accum = wp.zeros(1, dtype=wp.float64, device=device)

        # Contact buffers (per half-plane)
        self._hp_contact_verts = {}
        self._hp_n_contacts = {}
        self._hp_energy_buf = {}
        self._hp_hessian_rows = {}
        self._hp_hessian_cols = {}
        self._hp_hessian_vals = {}

        # Detection / CCD buffers
        n_surf = len(s.surf_verts.numpy())
        self._n_surf = n_surf
        self._hp_contact_flags = wp.zeros(n_surf, dtype=wp.int32, device=device)
        self._cfl_buf = wp.zeros(1, dtype=wp.float64, device=device)
        self._x_end_buf = wp.zeros(s.n_verts, dtype=vec3d, device=device)
        self._vert_is_active_contact = wp.zeros(s.n_verts, dtype=wp.int32, device=device)

        self._hp_contact_enabled = len(s.half_planes) > 0
        self._contact_enabled = self._hp_contact_enabled  # updated after mesh contact init
        self._has_friction_mu = float(np.nanmax(s.contact_table_mu.numpy())) > 0.0
        self._friction_enabled = self._hp_contact_enabled and self._has_friction_mu

        # Friction buffers (per half-plane)
        self._hp_friction_energy_buf = {}
        self._hp_friction_hessian_rows = {}
        self._hp_friction_hessian_cols = {}
        self._hp_friction_hessian_vals = {}

        # SPC buffers
        self._spc_enabled = bool(np.any(s.is_constrained.numpy() > 0))
        if self._spc_enabled:
            self._spc_energy_buf = wp.zeros(s.n_verts, dtype=wp.float64, device=device)

        # Stitch buffers
        self._stitch_enabled = s.n_stitches > 0
        if self._stitch_enabled:
            self._stitch_energy_buf = wp.zeros(s.n_stitches, dtype=wp.float64, device=device)

        # Spring buffers
        self._spring_enabled = s.n_springs > 0
        if self._spring_enabled:
            self._spring_energy_buf = wp.zeros(s.n_springs, dtype=wp.float64, device=device)

        # Kirchhoff Rod Bending buffers
        self._krb_enabled = s.n_krb_hinges > 0
        if self._krb_enabled:
            self._krb_energy_buf = wp.zeros(s.n_krb_hinges, dtype=wp.float64, device=device)

        # ── Mesh-mesh contact ──
        self._mesh_contact_enabled = getattr(s, 'mesh_contact_enabled', False)
        self._mesh_ccd_alpha = 1.0  # Tracks mesh CCD alpha for convergence check
        self._n_pt_candidates = 0
        self._n_ee_candidates = 0
        self._n_pe_candidates = 0
        self._n_pp_candidates = 0
        self._pt_candidates = None
        self._ee_candidates = None
        self._pe_candidates = None
        self._pp_candidates = None
        self._n_active_mesh_contacts = 0

        # Contact diagonal preconditioner buffer
        self._contact_diag_scalar = wp.zeros(s.n_verts, dtype=wp.float64, device=device)

        # ── Mesh-mesh friction ──
        self._mesh_friction_enabled = self._mesh_contact_enabled and self._has_friction_mu
        self._friction_candidates_saved = False

        if self._mesh_contact_enabled:
            # Store references for dynamic candidate rebuild
            self._surf_verts_np = s.surf_verts.numpy()
            self._surf_tris_np = s.surf_tris.numpy()
            self._surf_edges_np = s.surf_edges.numpy()
            self._body_ranges = getattr(s, 'body_vert_ranges', None)
            # Initialize GPU BVH broad phase (fully GPU, replaces CPU cKDTree)
            if self._body_ranges is not None and len(self._body_ranges) > 0:
                codim_bodies = getattr(s, 'codim_bodies', None)
                # Extract fixed body IDs from abd_body_info, using GLOBAL body indices.
                # body_vert_ranges order: FEM meshes, shell meshes, ABD bodies.
                # ABD body i has global index = n_total_bodies - n_abd + i.
                fixed_bodies = None
                abd_info = getattr(s, 'abd_body_info', None)
                if abd_info:
                    abd_offset = len(self._body_ranges) - len(abd_info)
                    fixed_bodies = {abd_offset + i for i, info in enumerate(abd_info) if info.get('is_fixed', False)}
                self._gpu_bvh_broad_phase = GPUBvhBroadPhase(
                    s.n_verts, s.surf_verts, s.surf_tris, s.surf_edges,
                    self._body_ranges, device, codim_bodies=codim_bodies,
                    fixed_bodies=fixed_bodies)
                self._gpu_broad_phase = None  # Superseded by BVH
            else:
                self._gpu_bvh_broad_phase = None
                self._gpu_broad_phase = None
            # Pre-allocate work buffers at BVH max capacity (avoids per-iter GPU allocs)
            self._use_gpu_candidates = self._gpu_bvh_broad_phase is not None
            if self._use_gpu_candidates:
                bvh = self._gpu_bvh_broad_phase
                self._pt_active = wp.zeros(len(bvh._pt_buf), dtype=wp.int32, device=device)
                self._pt_distances = wp.zeros(len(bvh._pt_buf), dtype=wp.float64, device=device)
                self._pt_energy_buf = wp.zeros(len(bvh._pt_buf), dtype=wp.float64, device=device)
                self._pt_toi_buf = wp.zeros(len(bvh._pt_buf), dtype=wp.float64, device=device)
                self._pt_cached_H = wp.zeros(len(bvh._pt_buf), dtype=mat1212d, device=device)
                self._ee_active = wp.zeros(len(bvh._ee_buf), dtype=wp.int32, device=device)
                self._ee_distances = wp.zeros(len(bvh._ee_buf), dtype=wp.float64, device=device)
                self._ee_energy_buf = wp.zeros(len(bvh._ee_buf), dtype=wp.float64, device=device)
                self._ee_toi_buf = wp.zeros(len(bvh._ee_buf), dtype=wp.float64, device=device)
                self._ee_cached_H = wp.zeros(len(bvh._ee_buf), dtype=mat1212d, device=device)
                self._pe_active = wp.zeros(len(bvh._pe_buf), dtype=wp.int32, device=device)
                self._pe_distances = wp.zeros(len(bvh._pe_buf), dtype=wp.float64, device=device)
                self._pe_energy_buf = wp.zeros(len(bvh._pe_buf), dtype=wp.float64, device=device)
                self._pe_cached_H = wp.zeros(len(bvh._pe_buf), dtype=mat99d, device=device)
                self._pp_active = wp.zeros(len(bvh._pp_buf), dtype=wp.int32, device=device)
                self._pp_distances = wp.zeros(len(bvh._pp_buf), dtype=wp.float64, device=device)
                self._pp_energy_buf = wp.zeros(len(bvh._pp_buf), dtype=wp.float64, device=device)
                self._pp_cached_H = wp.zeros(len(bvh._pp_buf), dtype=mat66d, device=device)
                # Friction candidate buffers (deep copies, preserved across Newton iters)
                self._pt_friction_candidates_buf = wp.zeros(len(bvh._pt_buf), dtype=vec2i, device=device)
                self._ee_friction_candidates_buf = wp.zeros(len(bvh._ee_buf), dtype=vec2i, device=device)
                self._pe_friction_candidates_buf = wp.zeros(len(bvh._pe_buf), dtype=vec2i, device=device)
                self._pp_friction_candidates_buf = wp.zeros(len(bvh._pp_buf), dtype=vec2i, device=device)
                self._pt_friction_active_buf = wp.zeros(len(bvh._pt_buf), dtype=wp.int32, device=device)
                self._ee_friction_active_buf = wp.zeros(len(bvh._ee_buf), dtype=wp.int32, device=device)
                self._pe_friction_active_buf = wp.zeros(len(bvh._pe_buf), dtype=wp.int32, device=device)
                self._pp_friction_active_buf = wp.zeros(len(bvh._pp_buf), dtype=wp.int32, device=device)
                self._pt_friction_energy_buf = wp.zeros(len(bvh._pt_buf), dtype=wp.float64, device=device)
                self._ee_friction_energy_buf = wp.zeros(len(bvh._ee_buf), dtype=wp.float64, device=device)
                self._pe_friction_energy_buf = wp.zeros(len(bvh._pe_buf), dtype=wp.float64, device=device)
                self._pp_friction_energy_buf = wp.zeros(len(bvh._pp_buf), dtype=wp.float64, device=device)
            else:
                self._use_gpu_candidates = False

            # Build initial candidates from current positions
            self._rebuild_mesh_candidates()
            self._precompute_per_candidate_kappa()

        # Update contact enabled flag
        self._contact_enabled = self._hp_contact_enabled or self._mesh_contact_enabled
        # Update friction enabled to include mesh friction
        self._friction_enabled = self._friction_enabled or self._mesh_friction_enabled

        # Constitution dispatch
        self._use_nh = getattr(s, 'constitution', 'snh') == 'nh'

        # ── ABD ──
        self._abd_enabled = s.n_abd_bodies > 0
        self._abd_has_fixed = (self._abd_enabled
                               and hasattr(s, 'abd_is_fixed')
                               and bool(np.any(s.abd_is_fixed.numpy())))
        if self._abd_enabled:
            n_abd = s.n_abd_bodies
            self._abd_orth_energy_buf = wp.zeros(n_abd, dtype=wp.float64, device=device)
            self._abd_orth_hessian_buf = wp.zeros(n_abd, dtype=mat1212d, device=device)
            # Combined Hessian buffer: proxy mass + orthogonality + DBC per body
            self._abd_combined_hessian = wp.zeros(n_abd, dtype=mat1212d, device=device)
            # Flat view for atomic_add in HP hessian redirect (n_abd * 144 float64)
            self._abd_combined_hessian_flat = wp.zeros(n_abd * 144, dtype=wp.float64, device=device)
            # DBC Hessian buffer for ABD bodies (J^T * diag(s*m) * J)
            self._abd_dbc_hessian_np = np.zeros((n_abd, 12, 12), dtype=np.float64)
            self._abd_dbc_hessian = wp.zeros(n_abd, dtype=mat1212d, device=device)
            self._abd_dbc_dirty = True  # recompute when constraints change
            # Temp buffers for ABD matvec forward/backward pass
            self._abd_p_temp = wp.zeros(s.n_verts, dtype=vec3d, device=device)
            self._abd_Ap_temp = wp.zeros(s.n_verts, dtype=vec3d, device=device)
            # ABD proxy-level kinetic energy buffer (one per body)
            self._abd_proxy_kin_buf = wp.zeros(n_abd, dtype=wp.float64, device=device)
        # ── STC (Soft Transform Constraint) for RotatingMotor ──
        # Auto-call setup_stc if motors are registered but setup wasn't called yet
        if (hasattr(s, '_stc_motors') and s._stc_motors
                and not getattr(s, 'stc_enabled', False)):
            from .rotating_motor import setup_stc
            setup_stc(s, device=device)
        self._stc_enabled = getattr(s, 'stc_enabled', False)
        if self._stc_enabled and self._abd_enabled:
            n_abd = s.n_abd_bodies
            self._stc_energy_buf = wp.zeros(n_abd, dtype=wp.float64, device=device)

        # ── ABD External Body Force ──
        self._abd_ext_force_enabled = (self._abd_enabled
                                        and getattr(s, 'abd_external_forces', None) is not None)
        if self._abd_ext_force_enabled:
            self._abd_ext_force_energy_buf = wp.zeros(s.n_abd_bodies, dtype=wp.float64, device=device)

        # ── Revolute Joints (ABRJ) ──
        self._rj_enabled = getattr(s, 'n_revolute_joints', 0) > 0
        if self._rj_enabled:
            self._rj_precompute()

        # ── Prismatic Joints (ABPJ) ──
        self._pj_enabled = getattr(s, 'n_prismatic_joints', 0) > 0
        if self._pj_enabled:
            self._pj_precompute()

        # ── External Articulation Constraint ──
        self._art_enabled = len(getattr(s, 'articulation_constraints', [])) > 0
        if self._art_enabled:
            self._art_precompute()

        # ── External Kinetic ──
        # When external_kinetic=1 for an ABD body, disable standard kinetic E/G/H.
        # s.masses is kept UNCHANGED (needed for BSR diagonal conditioning).
        # A separate _kinetic_masses array has zeros for ext_kinetic vertices,
        # used only in kinetic energy and gradient kernels.
        ext_kin = getattr(s, 'external_kinetic', None)
        self._ext_kinetic_bodies = set()
        if ext_kin is not None and self._abd_enabled and np.any(ext_kin):
            proxy_idx_np = s.abd_proxy_idx.numpy()
            pa_np = s.particle_affine.numpy()
            kinetic_masses_np = s.masses.numpy().copy()
            proxy_mass_np = s.abd_proxy_mass.numpy().copy()
            for bid in range(len(ext_kin)):
                if ext_kin[bid]:
                    self._ext_kinetic_bodies.add(bid)
                    # Zero kinetic masses for proxy vertices
                    for k in range(4):
                        kinetic_masses_np[proxy_idx_np[bid][k]] = 0.0
                    # Zero kinetic masses for mesh vertices
                    for vi in range(len(pa_np)):
                        if pa_np[vi] == bid:
                            kinetic_masses_np[vi] = 0.0
                    # Zero 12x12 proxy mass for KINETIC energy only
                    proxy_mass_np[bid] = 0.0
            self._kinetic_masses = wp.array(kinetic_masses_np, dtype=wp.float64, device=device)
            # Separate kinetic proxy mass (zeroed for ext_kinetic) from Hessian proxy mass (preserved)
            self._abd_proxy_kinetic_mass = wp.array(proxy_mass_np, dtype=mat1212d, device=device)
            # s.abd_proxy_mass is NOT modified — kept for Hessian conditioning
            self._mass_orig = None  # s.masses already has original values
        else:
            self._kinetic_masses = None  # use s.masses for kinetic
            self._abd_proxy_kinetic_mass = None
            self._mass_orig = None

        # ── Cache static numpy arrays (avoid repeated GPU→CPU downloads in Newton loop) ──
        if self._abd_enabled:
            self._cached_particle_affine_np = s.particle_affine.numpy()
            self._cached_abd_rest_np = s.abd_rest_positions.numpy()
            self._cached_abd_proxy_idx_np = s.abd_proxy_idx.numpy()
            self._cached_abd_proxy_mass_np = s.abd_proxy_mass.numpy()
        else:
            self._cached_particle_affine_np = None
            self._cached_abd_rest_np = None
            self._cached_abd_proxy_idx_np = None
            self._cached_abd_proxy_mass_np = None

        # ── Shell (BWS + DSB) ──
        self._shell_enabled = getattr(s, 'n_shell_tris', 0) > 0
        self._dsb_enabled = getattr(s, 'n_hinges', 0) > 0
        if self._shell_enabled:
            self._shell_energy_buf = wp.zeros(s.n_shell_tris, dtype=wp.float64, device=device)
        if self._dsb_enabled:
            self._dsb_energy_buf = wp.zeros(s.n_hinges, dtype=wp.float64, device=device)

        # Convergence check buffer (for dual-tolerance ABD check)
        self._convergence_buf = wp.zeros(1, dtype=wp.float64, device=device)

        # Frame counter (for animator)
        self._frame = 0
        self._debug_ccd = False
        # Newton iteration counter within current frame (for BVH refit optimization)
        self._newton_iter_in_frame = 0


    def _ensure_work_buffers_capacity(self, bvh, device):
        """Reallocate engine work buffers if BVH candidate buffers grew beyond their capacity."""
        pt_cap = len(bvh._pt_buf)
        ee_cap = len(bvh._ee_buf)
        pe_cap = len(bvh._pe_buf)
        pp_cap = len(bvh._pp_buf)

        if len(self._pt_active) < pt_cap:
            self._pt_active = wp.zeros(pt_cap, dtype=wp.int32, device=device)
            self._pt_distances = wp.zeros(pt_cap, dtype=wp.float64, device=device)
            self._pt_energy_buf = wp.zeros(pt_cap, dtype=wp.float64, device=device)
            self._pt_toi_buf = wp.zeros(pt_cap, dtype=wp.float64, device=device)
            self._pt_cached_H = wp.zeros(pt_cap, dtype=mat1212d, device=device)
            self._pt_friction_candidates_buf = wp.zeros(pt_cap, dtype=vec2i, device=device)
            self._pt_friction_active_buf = wp.zeros(pt_cap, dtype=wp.int32, device=device)
            self._pt_friction_energy_buf = wp.zeros(pt_cap, dtype=wp.float64, device=device)

        if len(self._ee_active) < ee_cap:
            self._ee_active = wp.zeros(ee_cap, dtype=wp.int32, device=device)
            self._ee_distances = wp.zeros(ee_cap, dtype=wp.float64, device=device)
            self._ee_energy_buf = wp.zeros(ee_cap, dtype=wp.float64, device=device)
            self._ee_toi_buf = wp.zeros(ee_cap, dtype=wp.float64, device=device)
            self._ee_cached_H = wp.zeros(ee_cap, dtype=mat1212d, device=device)
            self._ee_friction_candidates_buf = wp.zeros(ee_cap, dtype=vec2i, device=device)
            self._ee_friction_active_buf = wp.zeros(ee_cap, dtype=wp.int32, device=device)
            self._ee_friction_energy_buf = wp.zeros(ee_cap, dtype=wp.float64, device=device)

        if len(self._pe_active) < pe_cap:
            self._pe_active = wp.zeros(pe_cap, dtype=wp.int32, device=device)
            self._pe_distances = wp.zeros(pe_cap, dtype=wp.float64, device=device)
            self._pe_energy_buf = wp.zeros(pe_cap, dtype=wp.float64, device=device)
            self._pe_cached_H = wp.zeros(pe_cap, dtype=mat99d, device=device)
            self._pe_friction_candidates_buf = wp.zeros(pe_cap, dtype=vec2i, device=device)
            self._pe_friction_active_buf = wp.zeros(pe_cap, dtype=wp.int32, device=device)
            self._pe_friction_energy_buf = wp.zeros(pe_cap, dtype=wp.float64, device=device)

        if len(self._pp_active) < pp_cap:
            self._pp_active = wp.zeros(pp_cap, dtype=wp.int32, device=device)
            self._pp_distances = wp.zeros(pp_cap, dtype=wp.float64, device=device)
            self._pp_energy_buf = wp.zeros(pp_cap, dtype=wp.float64, device=device)
            self._pp_cached_H = wp.zeros(pp_cap, dtype=mat66d, device=device)
            self._pp_friction_candidates_buf = wp.zeros(pp_cap, dtype=vec2i, device=device)
            self._pp_friction_active_buf = wp.zeros(pp_cap, dtype=wp.int32, device=device)
            self._pp_friction_energy_buf = wp.zeros(pp_cap, dtype=wp.float64, device=device)

    def _rebuild_mesh_candidates(self):
        """Rebuild mesh contact candidate pairs using current positions.

        Fast path: When GPU BVH is available and no contact table filtering,
        use BVH's internal GPU buffers directly (zero CPU roundtrip for candidates).
        Fallback: CPU-based candidate generation with numpy.
        """
        s = self.state
        device = self.device
        d_hat = s.d_hat_max
        # Cache max_thickness to avoid GPU→CPU sync every Newton iteration
        if not hasattr(self, '_cached_max_thickness'):
            self._cached_max_thickness = float(s.thicknesses.numpy().max()) if s.thicknesses is not None and len(s.thicknesses) > 0 else 0.0
        max_thickness = self._cached_max_thickness
        ct_enabled = getattr(s, 'contact_table_enabled', None)

        # Optimization: if contact table only disables self-collision (diagonal=0,
        # off-diagonal=1), BVH's body-check already handles this, so skip CPU filtering.
        if not hasattr(self, '_ct_needs_cpu_filter'):
            if ct_enabled is not None:
                ct_np = ct_enabled.numpy()
                n_el = s.n_contact_elements
                # Check: all off-diagonal entries enabled?
                all_off_diag = True
                for i in range(n_el):
                    for j in range(n_el):
                        if i != j and ct_np[i * n_el + j] == 0:
                            all_off_diag = False
                            break
                    if not all_off_diag:
                        break
                self._ct_needs_cpu_filter = not all_off_diag
            else:
                self._ct_needs_cpu_filter = False

        # Fast path: GPU BVH + no subscene filtering → zero candidate CPU roundtrip
        if getattr(self, '_use_gpu_candidates', False) and not self._ct_needs_cpu_filter:
            bvh = self._gpu_bvh_broad_phase
            # Use BVH refit (not rebuild) for Newton iterations after the first.
            # Within a Newton solve, positions change incrementally so the tree
            # structure remains valid — just update bounding boxes.
            # First iter (or frame start): full LBVH rebuild for correct tree topology.
            # BVH refit only updates AABBs, not tree structure. For codim (cloth)
            # scenes with large deformation during Newton iterations, refit can miss
            # collision pairs. Always rebuild for codim scenes.
            refit = self._newton_iter_in_frame > 0 and not self._shell_enabled
            # For codim-IPC, barrier activates at d_hat + xi = d_hat + 2*thickness.
            # Broadphase expansion must match this activation distance.
            bp_expansion = max_thickness * 2 if max_thickness > 0 else max_thickness
            n_pt, n_ee, n_pe, n_pp = bvh.build_all_candidates_gpu(
                s.positions, d_hat, extra_expansion=bp_expansion, refit_only=refit)
            self._n_pt_candidates = n_pt
            self._n_ee_candidates = n_ee
            self._n_pe_candidates = n_pe
            self._n_pp_candidates = n_pp
            # Use BVH's internal GPU buffers directly as candidate arrays
            self._pt_candidates = bvh._pt_buf
            self._ee_candidates = bvh._ee_buf
            self._pe_candidates = bvh._pe_buf
            self._pp_candidates = bvh._pp_buf

            # After BVH dynamic grow, engine work buffers may be undersized.
            # Reallocate any buffer that is smaller than the BVH candidate buffer.
            self._ensure_work_buffers_capacity(bvh, device)
            return

        # Slow path: download candidates to CPU (for filtering or non-BVH backends)
        if self._gpu_bvh_broad_phase is not None:
            bp_expansion = max_thickness * 2 if max_thickness > 0 else max_thickness
            pt_cands, ee_cands, pe_cands, pp_cands = self._gpu_bvh_broad_phase.build_all_candidates(
                s.positions, d_hat, extra_expansion=bp_expansion)
        elif self._gpu_broad_phase is not None:
            pt_cands, ee_cands, pe_cands, pp_cands = self._gpu_broad_phase.build_all_candidates(
                s.positions, d_hat)
        else:
            positions_np = s.positions.numpy().reshape(-1, 3)
            pt_cands, ee_cands, pe_cands, pp_cands = build_all_candidates(
                self._surf_verts_np, self._surf_tris_np, self._surf_edges_np,
                self._body_ranges, positions_np, d_hat)

        # Filter candidates by contact_table_enabled (subscene contact control)
        if ct_enabled is not None:
            ct_np = ct_enabled.numpy()
            elem_np = s.contact_element_ids.numpy()
            n_el = s.n_contact_elements
            surf_tris_np = self._surf_tris_np
            surf_edges_np = self._surf_edges_np

            def _is_enabled(va, vb):
                ea, eb = int(elem_np[va]), int(elem_np[vb])
                return ct_np[ea * n_el + eb] != 0

            if len(pt_cands) > 0:
                mask = np.array([_is_enabled(p[0], surf_tris_np[p[1]][0]) for p in pt_cands])
                pt_cands = pt_cands[mask]
            if len(ee_cands) > 0:
                mask = np.array([_is_enabled(surf_edges_np[p[0]][0], surf_edges_np[p[1]][0]) for p in ee_cands])
                ee_cands = ee_cands[mask]
            if len(pe_cands) > 0:
                mask = np.array([_is_enabled(p[0], surf_edges_np[p[1]][0]) for p in pe_cands])
                pe_cands = pe_cands[mask]
            if len(pp_cands) > 0:
                mask = np.array([_is_enabled(p[0], p[1]) for p in pp_cands])
                pp_cands = pp_cands[mask]

        self._n_pt_candidates = len(pt_cands)
        self._n_ee_candidates = len(ee_cands)
        self._n_pe_candidates = len(pe_cands)
        self._n_pp_candidates = len(pp_cands)

        # Reallocate GPU buffers (slow path only)
        if self._n_pt_candidates > 0:
            self._pt_candidates = wp.array(pt_cands, dtype=vec2i, device=device)
            self._pt_active = wp.zeros(self._n_pt_candidates, dtype=wp.int32, device=device)
            self._pt_distances = wp.zeros(self._n_pt_candidates, dtype=wp.float64, device=device)
            self._pt_energy_buf = wp.zeros(self._n_pt_candidates, dtype=wp.float64, device=device)
            self._pt_toi_buf = wp.zeros(self._n_pt_candidates, dtype=wp.float64, device=device)
            self._pt_cached_H = wp.zeros(self._n_pt_candidates, dtype=mat1212d, device=device)

        if self._n_ee_candidates > 0:
            self._ee_candidates = wp.array(ee_cands, dtype=vec2i, device=device)
            self._ee_active = wp.zeros(self._n_ee_candidates, dtype=wp.int32, device=device)
            self._ee_distances = wp.zeros(self._n_ee_candidates, dtype=wp.float64, device=device)
            self._ee_energy_buf = wp.zeros(self._n_ee_candidates, dtype=wp.float64, device=device)
            self._ee_toi_buf = wp.zeros(self._n_ee_candidates, dtype=wp.float64, device=device)
            self._ee_cached_H = wp.zeros(self._n_ee_candidates, dtype=mat1212d, device=device)

        if self._n_pe_candidates > 0:
            self._pe_candidates = wp.array(pe_cands, dtype=vec2i, device=device)
            self._pe_active = wp.zeros(self._n_pe_candidates, dtype=wp.int32, device=device)
            self._pe_distances = wp.zeros(self._n_pe_candidates, dtype=wp.float64, device=device)
            self._pe_energy_buf = wp.zeros(self._n_pe_candidates, dtype=wp.float64, device=device)
            self._pe_cached_H = wp.zeros(self._n_pe_candidates, dtype=mat99d, device=device)

        if self._n_pp_candidates > 0:
            self._pp_candidates = wp.array(pp_cands, dtype=vec2i, device=device)
            self._pp_active = wp.zeros(self._n_pp_candidates, dtype=wp.int32, device=device)
            self._pp_distances = wp.zeros(self._n_pp_candidates, dtype=wp.float64, device=device)
            self._pp_energy_buf = wp.zeros(self._n_pp_candidates, dtype=wp.float64, device=device)
            self._pp_cached_H = wp.zeros(self._n_pp_candidates, dtype=mat66d, device=device)

        # Friction buffers (slow path: allocate; fast path uses pre-allocated buffers)
        if self._mesh_friction_enabled and not self._friction_candidates_saved:
            if self._n_pp_candidates > 0:
                self._pp_friction_active = wp.zeros(self._n_pp_candidates, dtype=wp.int32, device=device)
                self._pp_friction_energy_buf = wp.zeros(self._n_pp_candidates, dtype=wp.float64, device=device)

    def _init_kappa_buffers(self):
        """One-time init: detect uniform kappa and pre-allocate reusable buffers."""
        s = self.state
        ct_kappa = getattr(s, 'contact_table_kappa', None)
        if ct_kappa is not None:
            ct_np = ct_kappa.numpy()
            self._kappa_is_uniform = bool(np.all(ct_np == ct_np[0]))
            self._kappa_uniform_val = float(ct_np[0]) if self._kappa_is_uniform else 0.0
        else:
            self._kappa_is_uniform = True
            self._kappa_uniform_val = float(s.kappa)
        # Pre-allocated buffer capacity (grows as needed, never shrinks)
        self._kappa_buf_cap = {}  # ptype -> capacity
        self._kappa_bufs = {}     # ptype -> wp.array
        self._kappa_dt2_bufs = {} # ptype -> wp.array

    def _ensure_kappa_buf(self, ptype, nc):
        """Ensure kappa buffer for ptype has capacity >= nc. Returns (kappas, kappas_dt2)."""
        s = self.state
        cap = self._kappa_buf_cap.get(ptype, 0)
        if cap < nc:
            new_cap = max(nc, cap * 2, 64)  # grow with headroom
            self._kappa_bufs[ptype] = wp.zeros(new_cap, dtype=wp.float64, device=self.device)
            self._kappa_dt2_bufs[ptype] = wp.zeros(new_cap, dtype=wp.float64, device=self.device)
            self._kappa_buf_cap[ptype] = new_cap
        return self._kappa_bufs[ptype], self._kappa_dt2_bufs[ptype]

    def _precompute_per_candidate_kappa(self):
        """Precompute per-candidate kappa arrays from contact table.

        Matching libuipc: PT_kappa, EE_kappa, PE_kappa, PP_kappa from
        codim_ipc_simplex_normal_contact_function.h.
        Called after candidate arrays are built.

        Optimized: uniform kappa uses wp.full (single fill kernel, no table lookup);
        pre-allocated buffers avoid repeated GPU memory allocation.
        """
        s = self.state
        if not hasattr(self, '_kappa_is_uniform'):
            self._init_kappa_buffers()

        ptypes_barrier = [
            ('pt', '_n_pt_candidates', '_pt_candidates', compute_pt_pair_kappa_kernel, [s.surf_tris]),
            ('ee', '_n_ee_candidates', '_ee_candidates', compute_ee_pair_kappa_kernel, [s.surf_edges]),
            ('pe', '_n_pe_candidates', '_pe_candidates', compute_pe_pair_kappa_kernel, [s.surf_edges]),
            ('pp', '_n_pp_candidates', '_pp_candidates', compute_pp_pair_kappa_kernel, []),
        ]

        if self._kappa_is_uniform:
            # Use s.kappa (may be updated by adaptive kappa) instead of cached init value
            kval = float(s.kappa)
            kdt2_val = kval * s.dt_sq
            for ptype, n_attr, _, _, _ in ptypes_barrier:
                nc = getattr(self, n_attr, 0)
                if nc > 0:
                    kbuf, kdt2buf = self._ensure_kappa_buf(ptype, nc)
                    kbuf.fill_(kval)
                    kdt2buf.fill_(kdt2_val)
                    setattr(self, f'_{ptype}_kappas', kbuf)
                    setattr(self, f'_{ptype}_kappas_dt2', kdt2buf)
                else:
                    setattr(self, f'_{ptype}_kappas', None)
                    setattr(self, f'_{ptype}_kappas_dt2', None)
            return

        ct_kappa = s.contact_table_kappa
        n_elem = s.n_contact_elements
        for ptype, n_attr, cands_attr, kernel, extras in ptypes_barrier:
            nc = getattr(self, n_attr, 0)
            if nc > 0:
                kbuf, kdt2buf = self._ensure_kappa_buf(ptype, nc)
                inputs = extras + [getattr(self, cands_attr), s.contact_element_ids, ct_kappa, n_elem, kbuf]
                wp.launch(kernel, dim=nc, inputs=inputs, device=self.device)
                wp.launch(_scale_array_f64_kernel, dim=nc,
                          inputs=[kbuf, s.dt_sq, kdt2buf], device=self.device)
                setattr(self, f'_{ptype}_kappas', kbuf)
                setattr(self, f'_{ptype}_kappas_dt2', kdt2buf)
            else:
                setattr(self, f'_{ptype}_kappas', None)
                setattr(self, f'_{ptype}_kappas_dt2', None)

    def _precompute_friction_candidate_kappa(self):
        """Precompute per-friction-candidate kappa_dt2 arrays.

        Called after friction candidates are saved.
        Optimized: reuses buffer infrastructure from _init_kappa_buffers.
        """
        s = self.state
        if not hasattr(self, '_kappa_is_uniform'):
            self._init_kappa_buffers()

        ptypes_friction = [
            ('pt_f', '_n_pt_friction_candidates', '_pt_friction_candidates',
             compute_pt_pair_kappa_kernel, [s.surf_tris]),
            ('ee_f', '_n_ee_friction_candidates', '_ee_friction_candidates',
             compute_ee_pair_kappa_kernel, [s.surf_edges]),
            ('pe_f', '_n_pe_friction_candidates', '_pe_friction_candidates',
             compute_pe_pair_kappa_kernel, [s.surf_edges]),
            ('pp_f', '_n_pp_friction_candidates', '_pp_friction_candidates',
             compute_pp_pair_kappa_kernel, []),
        ]
        ptype_to_attr = {'pt_f': 'pt', 'ee_f': 'ee', 'pe_f': 'pe', 'pp_f': 'pp'}

        if self._kappa_is_uniform:
            kdt2_val = float(s.kappa) * s.dt_sq
            for buf_key, n_attr, _, _, _ in ptypes_friction:
                nc = getattr(self, n_attr, 0)
                real_ptype = ptype_to_attr[buf_key]
                if nc > 0:
                    kbuf, kdt2buf = self._ensure_kappa_buf(buf_key, nc)
                    kdt2buf.fill_(kdt2_val)
                    setattr(self, f'_{real_ptype}_friction_kappas_dt2', kdt2buf)
                else:
                    setattr(self, f'_{real_ptype}_friction_kappas_dt2', None)
            return

        ct_kappa = s.contact_table_kappa
        n_elem = s.n_contact_elements
        for buf_key, n_attr, cands_attr, kernel, extras in ptypes_friction:
            nc = getattr(self, n_attr, 0)
            real_ptype = ptype_to_attr[buf_key]
            if nc > 0:
                kbuf, kdt2buf = self._ensure_kappa_buf(buf_key, nc)
                inputs = extras + [getattr(self, cands_attr), s.contact_element_ids, ct_kappa, n_elem, kbuf]
                wp.launch(kernel, dim=nc, inputs=inputs, device=self.device)
                wp.launch(_scale_array_f64_kernel, dim=nc,
                          inputs=[kbuf, s.dt_sq, kdt2buf], device=self.device)
                setattr(self, f'_{real_ptype}_friction_kappas_dt2', kdt2buf)
            else:
                setattr(self, f'_{real_ptype}_friction_kappas_dt2', None)

    def _update_contact_bsr_sparsity(self):
        """Resolve contact candidates to vertex indices and update BSR sparsity.

        Uses GPU-native path (zero CPU sync) when cloth-only masks are not
        needed. Falls back to CPU path when masks are required (mixed
        cloth+ABD with free bodies).
        """
        s = self.state

        # Determine if cloth-only masks are needed
        _dof = getattr(self, '_unified_dof', None)
        _need_masks = (self._abd_enabled and
                       (_dof is None or _dof.n_abd_bodies > 0))

        if not _need_masks:
            # GPU-native path: resolve stencils entirely on GPU, zero CPU sync
            self.assembler.set_contact_candidates_gpu(
                self._pt_candidates, self._n_pt_candidates,
                self._ee_candidates, self._n_ee_candidates,
                self._pe_candidates, self._n_pe_candidates,
                self._pp_candidates, self._n_pp_candidates,
                s.surf_tris, s.surf_edges,
            )
            return

        # CPU fallback: download candidates, resolve vertices, compute masks
        surf_tris_np = self._surf_tris_np
        surf_edges_np = self._surf_edges_np

        if self._n_pt_candidates > 0:
            pt_cands_np = self._pt_candidates.numpy()[:self._n_pt_candidates]
            pt_verts = np.empty((self._n_pt_candidates, 4), dtype=np.int32)
            pt_verts[:, 0] = pt_cands_np[:, 0]
            tri_indices = pt_cands_np[:, 1]
            pt_verts[:, 1] = surf_tris_np[tri_indices, 0]
            pt_verts[:, 2] = surf_tris_np[tri_indices, 1]
            pt_verts[:, 3] = surf_tris_np[tri_indices, 2]
        else:
            pt_verts = np.empty((0, 4), dtype=np.int32)

        if self._n_ee_candidates > 0:
            ee_cands_np = self._ee_candidates.numpy()[:self._n_ee_candidates]
            ee_verts = np.empty((self._n_ee_candidates, 4), dtype=np.int32)
            ea_indices = ee_cands_np[:, 0]
            eb_indices = ee_cands_np[:, 1]
            ee_verts[:, 0] = surf_edges_np[ea_indices, 0]
            ee_verts[:, 1] = surf_edges_np[ea_indices, 1]
            ee_verts[:, 2] = surf_edges_np[eb_indices, 0]
            ee_verts[:, 3] = surf_edges_np[eb_indices, 1]
        else:
            ee_verts = np.empty((0, 4), dtype=np.int32)

        if self._n_pe_candidates > 0:
            pe_cands_np = self._pe_candidates.numpy()[:self._n_pe_candidates]
            pe_verts = np.empty((self._n_pe_candidates, 3), dtype=np.int32)
            pe_verts[:, 0] = pe_cands_np[:, 0]
            e_indices = pe_cands_np[:, 1]
            pe_verts[:, 1] = surf_edges_np[e_indices, 0]
            pe_verts[:, 2] = surf_edges_np[e_indices, 1]
        else:
            pe_verts = np.empty((0, 3), dtype=np.int32)

        if self._n_pp_candidates > 0:
            pp_cands_np = self._pp_candidates.numpy()[:self._n_pp_candidates]
            pp_verts = pp_cands_np.astype(np.int32)
        else:
            pp_verts = np.empty((0, 2), dtype=np.int32)

        self.assembler.set_contact_candidates(pt_verts, ee_verts, pe_verts, pp_verts)

        # Cloth-only masks for mixed cloth+ABD with free bodies
        pa_np = self._cached_particle_affine_np
        device = self.device

        def _make_cloth_mask(vert_arr):
            if len(vert_arr) == 0:
                return wp.zeros(0, dtype=wp.int32, device=device)
            is_cloth = np.all(pa_np[vert_arr] < 0, axis=1).astype(np.int32)
            return wp.array(is_cloth, dtype=wp.int32, device=device)

        self._pt_cloth_only_mask = _make_cloth_mask(pt_verts)
        self._ee_cloth_only_mask = _make_cloth_mask(ee_verts)
        self._pe_cloth_only_mask = _make_cloth_mask(pe_verts)
        self._pp_cloth_only_mask = _make_cloth_mask(pp_verts)

    def _compute_adaptive_kappa(self):
        """Compute adaptive kappa using GIPC strategy (matching libuipc).

        Formula: new_kappa = clamp(-dot(g_c, g_nc) / dot(g_c, g_c), min_kappa, max_kappa)
        where g_c = barrier gradient with kappa=1, g_nc = non-contact gradient.

        Called once per frame before Newton, at positions = x_prev.
        Reference: src/backends/cuda/contact_system/adaptive_strategies/gipc_adaptive_parameter_strategy.cu
        """
        s = self.state
        if not getattr(s, 'adaptive_kappa', False):
            return
        if not self._contact_enabled:
            return

        n = s.n_verts
        device = self.device

        # Allocate temp gradient buffers (reuse across frames)
        if not hasattr(self, '_g_contact'):
            self._g_contact = wp.zeros(n, dtype=vec3d, device=device)
            self._g_noncontact = wp.zeros(n, dtype=vec3d, device=device)
            self._adaptive_dot_buf = wp.zeros(1, dtype=wp.float64, device=device)

        g_c = self._g_contact
        g_nc = self._g_noncontact

        # --- Contact gradient (barrier only, kappa=1.0) ---
        g_c.zero_()

        # Half-plane barrier gradient with kappa=1.0
        if self._hp_contact_enabled:
            for hp_idx, (plane_P, plane_N) in enumerate(s.half_planes):
                n_c = self._hp_n_contacts.get(hp_idx, 0)
                if n_c == 0:
                    continue
                wp.launch(
                    eval_half_plane_barrier_gradient_kernel, dim=n_c,
                    inputs=[
                        self._hp_contact_verts[hp_idx], s.positions, s.thicknesses,
                        plane_P, plane_N, s.d_hats,
                        1.0,  # kappa=1 for adaptive computation
                        s.dt_sq, g_c,
                    ],
                    device=device,
                )

        # Mesh contact barrier gradient with kappa=1.0
        if self._mesh_contact_enabled:
            # Compute active set first
            self._update_mesh_contact_active_set()

            # Create per-candidate kappa arrays filled with 1.0
            def _ones_buf(n, attr_name):
                if n <= 0:
                    return None
                if not hasattr(self, attr_name) or self.__dict__[attr_name].shape[0] < n:
                    self.__dict__[attr_name] = wp.ones(n, dtype=wp.float64, device=device)
                return self.__dict__[attr_name]

            if self._n_pt_candidates > 0:
                kappas_pt = _ones_buf(self._n_pt_candidates, '_adaptive_kappa_pt')
                wp.launch(
                    eval_pt_barrier_gradient_kernel, dim=self._n_pt_candidates,
                    inputs=[s.positions, s.surf_tris, s.thicknesses, self._pt_candidates,
                            self._pt_active, s.d_hats, kappas_pt, s.dt_sq, g_c],
                    device=device,
                )
            if self._n_ee_candidates > 0:
                kappas_ee = _ones_buf(self._n_ee_candidates, '_adaptive_kappa_ee')
                wp.launch(
                    eval_ee_barrier_gradient_kernel, dim=self._n_ee_candidates,
                    inputs=[s.positions, s.surf_edges, s.thicknesses, self._ee_candidates,
                            self._ee_active, s.d_hats, kappas_ee, s.dt_sq, g_c],
                    device=device,
                )
            if self._n_pe_candidates > 0:
                kappas_pe = _ones_buf(self._n_pe_candidates, '_adaptive_kappa_pe')
                wp.launch(
                    eval_pe_barrier_gradient_kernel, dim=self._n_pe_candidates,
                    inputs=[s.positions, s.surf_edges, s.thicknesses, self._pe_candidates,
                            self._pe_active, s.d_hats, kappas_pe, s.dt_sq, g_c],
                    device=device,
                )
            if self._n_pp_candidates > 0:
                kappas_pp = _ones_buf(self._n_pp_candidates, '_adaptive_kappa_pp')
                wp.launch(
                    eval_pp_barrier_gradient_kernel, dim=self._n_pp_candidates,
                    inputs=[s.positions, s.thicknesses, self._pp_candidates,
                            self._pp_active, s.d_hats, kappas_pp, s.dt_sq, g_c],
                    device=device,
                )

        # ABD redirect for contact gradient
        if self._abd_enabled:
            wp.launch(
                abd_redirect_all_gradient_kernel, dim=n,
                inputs=[g_c, s.abd_rest_positions, s.particle_affine, s.abd_proxy_idx],
                device=device,
            )

        # --- Non-contact gradient (kinetic + elastic + shell + DSB + SPC + orth) ---
        g_nc.zero_()

        # Kinetic (ABD: use zeroed mesh vert masses + proxy-level kinetic)
        if self._abd_enabled:
            kin_masses = self._kinetic_masses if self._kinetic_masses is not None else s.abd_hessian_mass
        else:
            kin_masses = self._kinetic_masses if self._kinetic_masses is not None else s.masses
        wp.launch(
            eval_kinetic_gradient_kernel, dim=n,
            inputs=[s.positions, s.x_tilde, kin_masses, g_nc],
            device=device,
        )
        if self._abd_enabled:
            abd_kin_mass = self._abd_proxy_kinetic_mass if self._abd_proxy_kinetic_mass is not None else s.abd_proxy_mass
            wp.launch(
                abd_proxy_kinetic_gradient_kernel, dim=s.n_abd_bodies,
                inputs=[s.positions, s.x_tilde, s.abd_proxy_idx,
                        abd_kin_mass, s.n_abd_bodies, g_nc],
                device=device,
            )

        # FEM elastic
        if s.n_tets > 0:
            elas_grad_kernel = eval_nh_gradient_kernel if self._use_nh else eval_snh_gradient_kernel
            wp.launch(
                elas_grad_kernel, dim=s.n_tets,
                inputs=[s.positions, s.tet_indices, s.tet_Dm_inv,
                        s.tet_volumes, s.tet_mu, s.tet_lambda, s.dt_sq, g_nc],
                device=device,
            )

        # Shell membrane (BWS)
        if self._shell_enabled:
            wp.launch(
                eval_bws_gradient_kernel, dim=s.n_shell_tris,
                inputs=[s.positions, s.shell_tris, s.shell_IB,
                        s.shell_rest_area, s.shell_thickness,
                        s.shell_stretchS, s.shell_shearS, s.dt_sq, g_nc],
                device=device,
            )

        # Shell bending (DSB)
        if self._dsb_enabled:
            wp.launch(
                eval_dsb_gradient_kernel, dim=s.n_hinges,
                inputs=[s.positions, s.hinge_indices, s.hinge_rest_length,
                        s.hinge_h_bar, s.hinge_theta_bar, s.hinge_V_bar,
                        s.hinge_kappa, s.dt_sq, g_nc],
                device=device,
            )

        # SPC
        if self._spc_enabled:
            wp.launch(
                eval_spc_gradient_kernel, dim=n,
                inputs=[s.positions, s.aim_positions, s.masses,
                        s.constraint_strengths, s.is_constrained, g_nc],
                device=device,
            )

        # ABD: redirect non-contact gradient to proxies + add orthogonality
        if self._abd_enabled:
            wp.launch(
                abd_redirect_all_gradient_kernel, dim=n,
                inputs=[g_nc, s.abd_rest_positions, s.particle_affine, s.abd_proxy_idx],
                device=device,
            )
            wp.launch(
                abd_orthogonality_gradient_kernel, dim=s.n_abd_bodies,
                inputs=[s.positions, s.abd_proxy_idx, s.abd_volumes,
                        s.abd_kappa_affine, s.dt_sq, s.n_abd_bodies, g_nc],
                device=device,
            )

            # STC gradient (rotation constraint) — was missing before
            if self._stc_enabled:
                wp.launch(
                    abd_proxy_kinetic_gradient_kernel, dim=s.n_abd_bodies,
                    inputs=[
                        s.positions, s.abd_stc_aim, s.abd_proxy_idx,
                        s.abd_stc_mass, s.n_abd_bodies, g_nc,
                    ],
                    device=device,
                )

            # External body force gradient
            if self._abd_ext_force_enabled:
                wp.launch(
                    abd_external_force_gradient_kernel, dim=s.n_abd_bodies,
                    inputs=[
                        s.positions, s.abd_proxy_idx, s.abd_external_forces,
                        s.dt_sq, s.n_abd_bodies, g_nc,
                    ],
                    device=device,
                )

        # DBC: zero gradients at fixed ABD body proxy DOFs
        if self._abd_has_fixed:
            wp.launch(
                abd_zero_fixed_gradient_kernel, dim=s.n_abd_bodies,
                inputs=[g_c, s.abd_proxy_idx, s.abd_is_fixed, s.n_abd_bodies],
                device=device,
            )
            wp.launch(
                abd_zero_fixed_gradient_kernel, dim=s.n_abd_bodies,
                inputs=[g_nc, s.abd_proxy_idx, s.abd_is_fixed, s.n_abd_bodies],
                device=device,
            )

        # --- Compute adaptive kappa via dot products ---
        from ..solver.pcg import _native_dot_to_buf

        dot_buf = self._adaptive_dot_buf

        # contact² = dot(g_c, g_c)
        _native_dot_to_buf(g_c, g_c, dot_buf)
        contact_sq = float(dot_buf.numpy()[0])

        if contact_sq == 0.0:
            # No contact contribution, keep init kappa
            s.kappa = s.init_kappa
            return

        # proj = dot(g_c, g_nc)
        _native_dot_to_buf(g_c, g_nc, dot_buf)
        proj = float(dot_buf.numpy()[0])

        proj_kappa = -proj / contact_sq
        new_kappa = max(s.min_kappa, min(s.max_kappa, proj_kappa))

        if self.newton.config.verbose:
            logger.debug("  Adaptive kappa: %.3e (proj_kappa=%.3e, contact²=%.3e)",
                         new_kappa, proj_kappa, contact_sq)

        s.kappa = new_kappa

    def advance(self, animator=None) -> NewtonResult:
        """Perform one time step.

        Args:
            animator: Optional callback(frame, state) called before physics.
                      Used to update aim_positions for SPC animation.
        """
        s = self.state
        self._frame += 1
        self._newton_iter_in_frame = 0  # Reset for BVH refit optimization

        # 0. Call animator (updates aim_positions before physics)
        if animator is not None:
            animator(self._frame, s)
            # Re-check SPC enabled in case animator set new constraints
            self._spc_enabled = bool(np.any(s.is_constrained.numpy() > 0))
            if self._spc_enabled and not hasattr(self, '_spc_energy_buf'):
                self._spc_energy_buf = wp.zeros(s.n_verts, dtype=wp.float64, device=self.device)
            # Mark ABD DBC Hessian for recomputation
            if self._abd_enabled:
                self._abd_dbc_dirty = True
        # 0b. Rebuild mesh contact candidates using current positions (AABB broad phase)
        if self._mesh_contact_enabled:
            self._rebuild_mesh_candidates()
            self._precompute_per_candidate_kappa()

        # 1. Save previous positions
        wp.launch(
            copy_positions_kernel, dim=s.n_verts,
            inputs=[s.positions, s.x_prev],
            device=self.device,
        )

        # 2. Velocity damping: v *= (1 - damping) before prediction
        vd = getattr(s, 'velocity_damping', 0.0)
        if vd > 0.0:
            wp.launch(
                scale_array_kernel, dim=s.n_verts,
                inputs=[s.velocities, wp.float64(1.0 - vd)],
                device=self.device,
            )

        # Predict: x_tilde = x + v*dt + g*dt^2
        wp.launch(
            predict_positions_kernel, dim=s.n_verts,
            inputs=[s.positions, s.velocities, s.masses, s.gravity, s.dt, s.x_tilde],
            device=self.device,
        )

        # Fix ABD rotation proxy x_tilde: remove gravity from a1, a2, a3 DOFs
        # Only translation proxy (p) should include gravity.
        if self._abd_enabled:
            wp.launch(
                abd_fix_proxy_x_tilde_kernel, dim=s.n_abd_bodies,
                inputs=[s.x_tilde, s.positions, s.velocities,
                        s.abd_proxy_idx, s.dt, s.n_abd_bodies],
                device=self.device,
            )

        # 3. Detect half-plane contacts (check all surface verts)
        if self._hp_contact_enabled:
            self._detect_half_plane_contacts()

        # 3b. Compute mesh friction active set at prev_positions (lagged, fixed during Newton)
        if self._mesh_friction_enabled:
            self._compute_mesh_friction_active_set()
            self._save_friction_candidates()
            self._precompute_friction_candidate_kappa()

        # 3c. Initialize articulation q_prev if first frame
        if self._art_enabled and not self._art_q_prev:
            self._art_update_q_prev()

        # 3d. Adaptive kappa (GIPC strategy, once per frame before Newton)
        self._compute_adaptive_kappa()

        # 3e. Cache frame-constant numpy arrays (avoid repeated GPU→CPU transfers)
        if self._abd_enabled:
            if self._stc_enabled:
                self._cached_stc_mass_np = s.abd_stc_mass.numpy()
            if self._abd_has_fixed:
                self._cached_is_fixed_np = s.abd_is_fixed.numpy()

        # 4. Newton solve
        filter_fn = self._ccd_filter if self._contact_enabled else None
        convergence_fn = self._convergence_check if self._abd_enabled else None
        result = self.newton.solve(
            x_start=s.x_prev,
            positions=s.positions,
            energy_fn=self._compute_energy,
            gradient_fn=self._compute_gradient,
            hessian_solve_fn=self._hessian_solve,
            filter_fn=filter_fn,
            convergence_check_fn=convergence_fn,
            dt=s.dt,
            candidates_rebuild=self._mesh_contact_enabled,
        )

        # 5. Sync ABD mesh positions from final proxy DOFs
        self._abd_sync_positions()

        # 6. Update velocity: v = (x_new - x_old) / dt
        wp.launch(
            update_velocity_kernel, dim=s.n_verts,
            inputs=[s.positions, s.x_prev, s.dt, s.velocities],
            device=self.device,
        )

        # 7. Reset friction candidate snapshot so next frame rebuilds fresh
        self._friction_candidates_saved = False

        # 8. Update articulation q_prev for next frame
        if self._art_enabled:
            self._art_update_q_prev()

        return result

    # ─────────────────────────────────────────────────────────────
    # ABD helpers
    # ─────────────────────────────────────────────────────────────

    def _abd_sync_positions(self):
        """Update ABD mesh vertex positions from proxy DOFs in state.positions."""
        if not self._abd_enabled:
            return
        self._abd_sync_array(self.state.positions)

    def _abd_sync_array(self, x: wp.array):
        """Update ABD mesh vertex positions from proxy DOFs in the given array."""
        if not self._abd_enabled:
            return
        s = self.state
        wp.launch(
            abd_update_all_mesh_positions_kernel,
            dim=s.n_verts,
            inputs=[x, s.abd_rest_positions, s.particle_affine, s.abd_proxy_idx],
            device=self.device,
        )

    def _abd_redirect_gradient(self):
        """Redirect gradient from ABD mesh vertices to proxy DOFs via J^T."""
        if not self._abd_enabled:
            return
        s = self.state
        wp.launch(
            abd_redirect_all_gradient_kernel,
            dim=s.n_verts,
            inputs=[self._gradient, s.abd_rest_positions, s.particle_affine, s.abd_proxy_idx],
            device=self.device,
        )

    def _convergence_check(self, dx: wp.array) -> bool:
        """Dual-tolerance convergence check matching libuipc.

        1. ABDToleranceChecker: max |dx[affine_proxy_component]| < transrate_tol * dt
           (checks rotation/scaling proxy DOFs only, skips translation)
        2. MaxTranslationChecker: max |vertex_displacement_component| < velocity_tol * dt
           (maps proxy DOF dx to actual vertex displacements via affine transform)
        3. Mesh CCD alpha check: when CFL is enabled, mesh CCD alpha tracks
           contact activity without limiting step size. If mesh CCD alpha < ccd_tol,
           contacts are still active and Newton should keep iterating.

        Returns True if ALL checks pass (matching libuipc's all_converged logic).
        """
        s = self.state
        cfg = self.newton.config
        dt = s.dt

        # Check 1: ABD transrate (affine proxy DOF changes)
        self._convergence_buf.zero_()
        wp.launch(
            abd_max_affine_change_kernel,
            dim=s.n_abd_bodies,
            inputs=[dx, s.abd_proxy_idx, s.n_abd_bodies, self._convergence_buf],
            device=self.device,
        )
        max_affine = float(self._convergence_buf.numpy()[0])
        abd_converged = max_affine <= cfg.transrate_tol * dt

        # Check 2: Max vertex displacement (actual vertex positions)
        self._convergence_buf.zero_()
        wp.launch(
            abd_max_vertex_displacement_kernel,
            dim=s.n_verts,
            inputs=[dx, s.abd_rest_positions, s.particle_affine, s.abd_proxy_idx,
                    self._convergence_buf],
            device=self.device,
        )
        max_vertex_disp = float(self._convergence_buf.numpy()[0])
        vertex_converged = max_vertex_disp <= cfg.velocity_tol * dt

        # NOTE: CCD alpha check is handled by the Newton loop's local ccd_alpha
        # variable (newton.py line 139), which is reset to 1.0 each frame and
        # updated after each CCD filter call. We do NOT duplicate it here
        # because self._mesh_ccd_alpha carries over from the previous frame's
        # last Newton iteration, which would permanently block convergence
        # once any frame has mesh CCD alpha < 1.0.
        # libuipc uses a single local ccd_alpha reset per frame (line 22 of
        # sim_engine_do_advance.cu), checked in convergence_check (line 203).

        if cfg.verbose:
            logger.debug("    ABD transrate: %.6e (tol=%.6e)  vertex: %.6e (tol=%.6e)",
                         max_affine, cfg.transrate_tol * dt,
                         max_vertex_disp, cfg.velocity_tol * dt)

        return abd_converged and vertex_converged

    def _abd_compute_dbc_hessian(self):
        """Compute DBC Hessian contribution for ABD bodies: J^T * diag(s*m) * J.

        This is the Hessian of the SPC/DBC energy for ABD mesh vertices,
        projected onto proxy DOFs via the affine Jacobian.
        Only needs recomputation when constraints change.
        """
        if not self._abd_enabled or not self._spc_enabled:
            return
        if not self._abd_dbc_dirty:
            return

        s = self.state
        masses_np = s.masses.numpy()
        strengths_np = s.constraint_strengths.numpy()
        is_con_np = s.is_constrained.numpy()
        rest_np = s.abd_rest_positions.numpy()

        self._abd_dbc_hessian_np[:] = 0.0

        for abd_id, info in enumerate(s.abd_body_info):
            H = self._abd_dbc_hessian_np[abd_id]
            for i in range(info['mesh_start'], info['mesh_end']):
                if is_con_np[i] == 0:
                    continue
                sm = strengths_np[i] * masses_np[i]
                if sm == 0.0:
                    continue
                r = rest_np[i]
                rr = np.outer(r, r)
                # Block[a][a] = sm * outer(r, r) for a in {0,1,2}
                for a in range(3):
                    H[a*3:(a+1)*3, a*3:(a+1)*3] += sm * rr
                # Block[a][3] and [3][a] cross terms
                for a in range(3):
                    for ra in range(3):
                        H[a*3+ra, 9+a] += sm * r[ra]
                        H[9+a, a*3+ra] += sm * r[ra]
                # Block[3][3] = sm * I
                for d in range(3):
                    H[9+d, 9+d] += sm

        self._abd_dbc_hessian = wp.array(
            self._abd_dbc_hessian_np, dtype=mat1212d, device=self.device)
        self._abd_dbc_dirty = False

    def _abd_redirect_hp_hessian_cpu(self, contact_verts_gpu, hessian_vals_gpu):
        """Redirect 3×3 barrier/friction Hessian from ABD mesh verts to proxy DOFs.

        Legacy method — downloads/uploads combined_hessian each call.
        Prefer _abd_redirect_hp_hessian_np() in batched context.
        """
        cv = contact_verts_gpu.numpy()
        hvals = hessian_vals_gpu.numpy()
        combined_np = self._abd_combined_hessian.numpy()
        self._abd_redirect_hp_hessian_np(cv, hvals, combined_np)
        self._abd_combined_hessian = wp.array(
            combined_np, dtype=mat1212d, device=self.device)

    def _abd_redirect_hp_hessian_np(self, cv, hvals, combined_np):
        """Redirect 3×3 barrier/friction Hessian to proxy DOFs (in-place on numpy).

        Args:
            cv: contact vertex indices (numpy int32 array)
            hvals: 3×3 Hessian values per contact (numpy, shape (n, 3, 3))
            combined_np: per-body 12×12 combined hessian (modified in-place)
        """
        pa = self._cached_particle_affine_np
        rest = self._cached_abd_rest_np

        for tid in range(len(cv)):
            vi = cv[tid]
            affine_id = pa[vi]
            if affine_id < 0:
                continue

            H = hvals[tid]
            r = rest[vi]
            rr = np.outer(r, r)
            proxy_H = combined_np[affine_id]

            for a in range(3):
                for b in range(3):
                    proxy_H[a*3:(a+1)*3, b*3:(b+1)*3] += H[a, b] * rr
            for a in range(3):
                proxy_H[a*3:(a+1)*3, 9:12] += np.outer(r, H[a, :])
            for b in range(3):
                proxy_H[9:12, b*3:(b+1)*3] += np.outer(H[:, b], r)
            proxy_H[9:12, 9:12] += H

    def _abd_matvec_wrapper(self, p_vec: wp.array, Ap_vec: wp.array):
        """Mesh contact matvec with ABD forward/backward mapping.

        Forward: expand proxy search direction to ABD mesh verts via J
        Then: normal mesh contact matvec
        Backward: redirect ABD mesh vert Ap to proxies via J^T

        Uses a temporary buffer to avoid corrupting the PCG search direction p.
        """
        s = self.state

        # Copy p to temp buffer to avoid corrupting PCG p vector
        wp.copy(self._abd_p_temp, p_vec)

        # Forward: p_mesh = J * p_proxy (expand proxy search dir to mesh verts)
        # Use single merged kernel instead of per-body launches
        wp.launch(
            abd_update_all_mesh_positions_kernel,
            dim=s.n_verts,
            inputs=[self._abd_p_temp, s.abd_rest_positions,
                    s.particle_affine, s.abd_proxy_idx],
            device=self.device,
        )

        # Normal mesh contact + friction matvec (uses temp p, adds to Ap)
        self._mesh_contact_and_friction_matvec(self._abd_p_temp, Ap_vec)

        # Backward: redirect Ap from ABD mesh verts to proxies
        # Use single merged kernel instead of per-body launches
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

    # ─────────────────────────────────────────────────────────────
    # Revolute Joint (ABRJ) — CPU-side helpers
    # ─────────────────────────────────────────────────────────────

    # ─────────────────────────────────────────────────────────────
    # Contact detection
    # ─────────────────────────────────────────────────────────────

    def _detect_half_plane_contacts(self):
        """Detect which surface vertices are within d_hat of each half-plane.

        Uses a generous detection: all surface verts within d_hat.
        Detection is done once per frame (before Newton iterations).
        """
        s = self.state

        for hp_idx, (plane_P, plane_N) in enumerate(s.half_planes):
            self._hp_contact_flags.zero_()
            wp.launch(
                detect_half_plane_contacts_kernel, dim=self._n_surf,
                inputs=[s.positions, s.surf_verts, s.thicknesses,
                        plane_P, plane_N, s.d_hats, self._hp_contact_flags],
                device=self.device,
            )

            # Compact flagged vertices (CPU for simplicity)
            flags = self._hp_contact_flags.numpy()
            surf_verts_np = s.surf_verts.numpy()

            # Use detection flags to filter — only include vertices that
            # are within barrier range of the half-plane. The kernel already
            # checks codim_is_active(D, xi, d_hat). This avoids processing
            # distant vertices that contribute zero barrier energy.
            active_mask = flags[:len(surf_verts_np)] != 0
            contact_indices = surf_verts_np[active_mask]

            # Filter by contact_table_enabled (subscene contact control)
            ct_enabled = getattr(s, 'contact_table_enabled', None)
            if ct_enabled is not None and len(contact_indices) > 0:
                ct_np = ct_enabled.numpy()
                elem_np = s.contact_element_ids.numpy()
                n_el = s.n_contact_elements
                hp_elem = s.hp_contact_element_ids[hp_idx]
                mask = np.array([ct_np[hp_elem * n_el + int(elem_np[vi])] != 0
                                 for vi in contact_indices])
                contact_indices = contact_indices[mask]

            n_contacts = len(contact_indices)

            if n_contacts > 0:
                self._hp_contact_verts[hp_idx] = wp.array(
                    contact_indices.astype(np.int32), dtype=wp.int32, device=self.device)
                self._hp_n_contacts[hp_idx] = n_contacts
                self._hp_energy_buf[hp_idx] = wp.zeros(n_contacts, dtype=wp.float64, device=self.device)
                self._hp_hessian_rows[hp_idx] = wp.zeros(n_contacts, dtype=wp.int32, device=self.device)
                self._hp_hessian_cols[hp_idx] = wp.zeros(n_contacts, dtype=wp.int32, device=self.device)
                self._hp_hessian_vals[hp_idx] = wp.zeros(n_contacts, dtype=mat33d, device=self.device)
                # Friction buffers
                if self._friction_enabled:
                    self._hp_friction_energy_buf[hp_idx] = wp.zeros(n_contacts, dtype=wp.float64, device=self.device)
                    self._hp_friction_hessian_rows[hp_idx] = wp.zeros(n_contacts, dtype=wp.int32, device=self.device)
                    self._hp_friction_hessian_cols[hp_idx] = wp.zeros(n_contacts, dtype=wp.int32, device=self.device)
                    self._hp_friction_hessian_vals[hp_idx] = wp.zeros(n_contacts, dtype=mat33d, device=self.device)
            else:
                self._hp_contact_verts[hp_idx] = None
                self._hp_n_contacts[hp_idx] = 0

    # ─────────────────────────────────────────────────────────────
    # Energy, gradient, Hessian
    # ─────────────────────────────────────────────────────────────
