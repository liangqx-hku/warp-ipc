"""
Simulation state: all GPU arrays for the IPC solver.

Reference: LibUIPC src/backends/cuda/sim_system.h
"""

import numpy as np
import warp as wp
from .types import WP_FLOAT, vec3d, vec4i, vec3i, vec2i, mat33d, mat1212d


class SimState:
    """Holds all simulation arrays on GPU."""

    def __init__(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        masses: np.ndarray,
        tet_indices: np.ndarray,
        Dm_inv: np.ndarray,
        volumes: np.ndarray,
        tet_mu: np.ndarray,
        tet_lambda: np.ndarray,
        surf_tris: np.ndarray,
        surf_edges: np.ndarray,
        surf_verts: np.ndarray,
        gravity: np.ndarray = None,
        dt: float = 0.01,
        device: str = "cuda:0",
    ):
        self.device = device
        self.dt = dt
        self.n_verts = len(positions)
        self.n_tets = len(tet_indices)

        if gravity is None:
            gravity = np.array([0.0, -9.8, 0.0])

        # Convert positions to vec3d format
        pos_vec3 = positions.astype(np.float64)
        vel_vec3 = velocities.astype(np.float64)

        self.positions = wp.array(pos_vec3, dtype=vec3d, device=device)
        self.velocities = wp.array(vel_vec3, dtype=vec3d, device=device)
        self.x_prev = wp.array(pos_vec3, dtype=vec3d, device=device)
        self.rest_positions = wp.array(pos_vec3, dtype=vec3d, device=device)  # undeformed config for EE mollifier
        self.x_tilde = wp.zeros(self.n_verts, dtype=vec3d, device=device)
        self.masses = wp.array(masses.astype(np.float64), dtype=wp.float64, device=device)
        self.gravity = vec3d(gravity[0], gravity[1], gravity[2])

        # FEM data
        self.tet_indices = wp.array(tet_indices.astype(np.int32), dtype=vec4i, device=device)
        self.tet_Dm_inv = wp.array(Dm_inv.astype(np.float64), dtype=mat33d, device=device)
        self.tet_volumes = wp.array(volumes.astype(np.float64), dtype=wp.float64, device=device)
        self.tet_mu = wp.array(tet_mu.astype(np.float64), dtype=wp.float64, device=device)
        self.tet_lambda = wp.array(tet_lambda.astype(np.float64), dtype=wp.float64, device=device)

        # Surface data
        self.surf_tris = wp.array(surf_tris.astype(np.int32), dtype=vec3i, device=device)
        self.surf_edges = wp.array(surf_edges.astype(np.int32), dtype=vec2i, device=device)
        self.surf_verts = wp.array(surf_verts.astype(np.int32), dtype=wp.int32, device=device)

        # Work buffers (allocated lazily or at init)
        self._gradient = wp.zeros(self.n_verts, dtype=vec3d, device=device)

        # Contact parameters
        self.d_hat = 0.01
        self.kappa = 1e8
        self.half_planes = []  # List of (origin_vec3d, normal_vec3d) tuples
        self.mesh_contact_enabled = False  # Enable PT + EE mesh-mesh contact

        # Per-vertex thickness for codim-IPC contact (0 for volumetric, >0 for shells/rods)
        self.thicknesses = wp.zeros(self.n_verts, dtype=wp.float64, device=device)

        # Per-vertex d_hat (contact distance threshold).
        # Matching libuipc: each geometry can have its own d_hat.
        # For contact pairs, effective d_hat = average of the two primitives' d_hats.
        self.d_hats = None  # wp.array(dtype=float64), set by Scene.build()
        self.d_hat_max = 0.01  # max(d_hats), used for broad phase AABB expansion

        # Friction parameters
        self.mu_friction = 0.0  # Global friction coefficient (0 = disabled)
        self.eps_velocity = 1e-3  # Velocity threshold for smooth friction
        self.per_vertex_mu = wp.zeros(self.n_verts, dtype=wp.float64, device=device)  # Per-vertex friction coeff

        # Soft Position Constraint (SPC) data
        self.aim_positions = wp.array(pos_vec3, dtype=vec3d, device=device)
        self.constraint_strengths = wp.zeros(self.n_verts, dtype=wp.float64, device=device)
        self.is_constrained = wp.zeros(self.n_verts, dtype=wp.int32, device=device)

        # Soft Vertex Stitch data
        self.stitch_pairs = None  # wp.array(dtype=vec2i) — (n_stitches, 2)
        self.stitch_kappas = None  # wp.array(dtype=float64) — (n_stitches,)
        self.n_stitches = 0

        # Hookean Spring data
        self.spring_edges = None    # wp.array(dtype=vec2i) — (n_springs, 2) vertex indices
        self.spring_rest_lengths = None  # wp.array(dtype=float64) — (n_springs,)
        self.spring_kappa_effs = None    # wp.array(dtype=float64) — (n_springs,) = kappa * V * dt^2
        self.n_springs = 0

        # Kirchhoff Rod Bending data
        self.krb_hinges = None       # wp.array(dtype=vec3i) — (n_hinges, 3) [v0, v1_center, v2]
        self.krb_rest_lengths = None # wp.array(dtype=float64) — (n_hinges,) average rest edge length
        self.krb_kappa_effs = None   # wp.array(dtype=float64) — (n_hinges,) = k * dt^2
        self.krb_thicknesses = None  # wp.array(dtype=float64) — (n_hinges,) rod radius
        self.n_krb_hinges = 0

        # Constitution type: 'snh' (stable neo-hookean) or 'nh' (standard neo-hookean)
        self.constitution = 'snh'

        # ABD data (populated by Scene.build if ABD bodies present)
        self.n_abd_bodies = 0
        self.particle_affine = None   # wp.array(int32), per-vert: -1=FEM/kinematic, -2=proxy, >=0=body_id
        self.abd_rest_positions = None  # wp.array(vec3d), per-vert rest positions for affine mapping
        self.abd_proxy_idx = None     # wp.array(vec4i), per-body [a1,a2,a3,p] global vertex indices
        self.abd_volumes = None       # wp.array(float64), per-body volume for orthogonality
        self.abd_body_info = []       # list of dicts {proxy_start, mesh_start, mesh_end}
        self.abd_proxy_mass = None    # wp.array(mat1212d), precomputed J^T*M*J per body
        self.abd_kappa_affine = 1e3   # orthogonality stiffness
        self.abd_hessian_mass = None  # mass array with ABD mesh vert masses zeroed (for Hessian)
        self.abd_external_forces = None  # wp.array(vec3d), 4*n_abd_bodies external forces on proxy DOFs

    @property
    def dt_sq(self) -> float:
        return self.dt * self.dt

    @property
    def d_hat_sq(self) -> float:
        return self.d_hat * self.d_hat

    def add_half_plane(self, origin: np.ndarray, normal: np.ndarray):
        """Add an implicit half-plane for contact."""
        o = np.asarray(origin, dtype=np.float64).flatten()
        n = np.asarray(normal, dtype=np.float64).flatten()
        n = n / np.linalg.norm(n)
        self.half_planes.append((vec3d(o[0], o[1], o[2]), vec3d(n[0], n[1], n[2])))

    def set_constraint(self, vertex_idx, strength):
        """Mark vertex(es) as constrained with given strength.

        Args:
            vertex_idx: int or array-like of vertex indices
            strength: float or array-like of strengths (same length as vertex_idx)
        """
        strengths_np = self.constraint_strengths.numpy()
        constrained_np = self.is_constrained.numpy()
        vertex_idx = np.atleast_1d(np.asarray(vertex_idx, dtype=np.intp))
        strength = np.broadcast_to(np.atleast_1d(np.asarray(strength, dtype=np.float64)), vertex_idx.shape)
        strengths_np[vertex_idx] = strength
        constrained_np[vertex_idx] = np.where(strength > 0, 1, 0).astype(np.int32)
        self.constraint_strengths = wp.array(strengths_np, dtype=wp.float64, device=self.device)
        self.is_constrained = wp.array(constrained_np, dtype=wp.int32, device=self.device)

    def set_abd_external_force(self, abd_id: int, force_12d: np.ndarray):
        """Set external body force on an ABD body's 12 proxy DOFs.

        Args:
            abd_id: ABD body index
            force_12d: (12,) array — [f_a1(3), f_a2(3), f_a3(3), f_p(3)]
                       where f_p is translational force, f_a* are affine column forces
        """
        if self.abd_external_forces is None:
            return
        f = np.asarray(force_12d, dtype=np.float64).flatten()
        assert len(f) == 12
        forces_np = self.abd_external_forces.numpy().reshape(-1, 3)
        base = abd_id * 4
        forces_np[base:base + 4] = f.reshape(4, 3)
        self.abd_external_forces = wp.array(forces_np, dtype=vec3d, device=self.device)

    def set_articulation_delta_theta_tilde(self, art_idx: int, values: np.ndarray):
        """Update delta_theta_tilde for an articulation constraint."""
        if hasattr(self, 'articulation_constraints') and art_idx < len(self.articulation_constraints):
            self.articulation_constraints[art_idx]['delta_theta_tilde'] = \
                np.asarray(values, dtype=np.float64).flatten()

    def set_articulation_mass(self, art_idx: int, mass_matrix: np.ndarray):
        """Update mass matrix for an articulation constraint."""
        if hasattr(self, 'articulation_constraints') and art_idx < len(self.articulation_constraints):
            n = len(self.articulation_constraints[art_idx]['joints'])
            self.articulation_constraints[art_idx]['mass_matrix'] = \
                np.asarray(mass_matrix, dtype=np.float64).reshape(n, n)

    def update_aim_position(self, vertex_idx: int, aim_pos: np.ndarray):
        """Update the aim position for a constrained vertex."""
        aim_np = self.aim_positions.numpy()
        aim_np[vertex_idx] = aim_pos
        self.aim_positions = wp.array(aim_np, dtype=vec3d, device=self.device)

    def set_stitches(self, pairs: np.ndarray, kappas: np.ndarray):
        """Set vertex stitch constraints.

        Args:
            pairs: (n_stitches, 2) array of vertex index pairs (global indices)
            kappas: (n_stitches,) array of stitch stiffness values
        """
        pairs = np.asarray(pairs, dtype=np.int32)
        kappas = np.asarray(kappas, dtype=np.float64)
        self.n_stitches = len(pairs)
        self.stitch_pairs = wp.array(pairs, dtype=vec2i, device=self.device)
        self.stitch_kappas = wp.array(kappas, dtype=wp.float64, device=self.device)

    def set_springs(self, edges: np.ndarray, rest_lengths: np.ndarray, kappa_effs: np.ndarray):
        """Set Hookean spring data.

        Args:
            edges: (n_springs, 2) vertex index pairs
            rest_lengths: (n_springs,) rest lengths
            kappa_effs: (n_springs,) effective stiffness (= kappa * V * dt^2)
        """
        edges = np.asarray(edges, dtype=np.int32)
        rest_lengths = np.asarray(rest_lengths, dtype=np.float64)
        kappa_effs = np.asarray(kappa_effs, dtype=np.float64)
        self.n_springs = len(edges)
        self.spring_edges = wp.array(edges, dtype=vec2i, device=self.device)
        self.spring_rest_lengths = wp.array(rest_lengths, dtype=wp.float64, device=self.device)
        self.spring_kappa_effs = wp.array(kappa_effs, dtype=wp.float64, device=self.device)

    def set_rod_bending(self, hinges: np.ndarray, rest_lengths: np.ndarray,
                         kappa_effs: np.ndarray, thicknesses: np.ndarray):
        """Set Kirchhoff rod bending data.

        Args:
            hinges: (n_hinges, 3) vertex index triplets [v0, v1_center, v2]
            rest_lengths: (n_hinges,) average rest edge length (L0)
            kappa_effs: (n_hinges,) effective stiffness (= k * dt^2)
            thicknesses: (n_hinges,) rod cross-section radius
        """
        hinges = np.asarray(hinges, dtype=np.int32)
        rest_lengths = np.asarray(rest_lengths, dtype=np.float64)
        kappa_effs = np.asarray(kappa_effs, dtype=np.float64)
        thicknesses = np.asarray(thicknesses, dtype=np.float64)
        self.n_krb_hinges = len(hinges)
        self.krb_hinges = wp.array(hinges, dtype=vec3i, device=self.device)
        self.krb_rest_lengths = wp.array(rest_lengths, dtype=wp.float64, device=self.device)
        self.krb_kappa_effs = wp.array(kappa_effs, dtype=wp.float64, device=self.device)
        self.krb_thicknesses = wp.array(thicknesses, dtype=wp.float64, device=self.device)

    def set_kinematic_targets(self, vertex_indices: np.ndarray, target_positions: np.ndarray,
                              strength: float = 1e5):
        """Set DBC/kinematic targets for a batch of vertices.

        Matches SAPIENIPC's set_kinematic_target(): uses SPC with high strength.
        Energy: E = 0.5 * strength * mass * ||x - target||^2

        Args:
            vertex_indices: (N,) global vertex indices
            target_positions: (N, 3) target positions in world space
            strength: constraint strength (kappa_con). Default 1e5.
        """
        vertex_indices = np.asarray(vertex_indices, dtype=np.int32)
        target_positions = np.asarray(target_positions, dtype=np.float64)

        aim_np = self.aim_positions.numpy()
        strengths_np = self.constraint_strengths.numpy()
        constrained_np = self.is_constrained.numpy()

        for i, vi in enumerate(vertex_indices):
            aim_np[vi] = target_positions[i]
            strengths_np[vi] = strength
            constrained_np[vi] = 1

        self.aim_positions = wp.array(aim_np, dtype=vec3d, device=self.device)
        self.constraint_strengths = wp.array(strengths_np, dtype=wp.float64, device=self.device)
        self.is_constrained = wp.array(constrained_np, dtype=wp.int32, device=self.device)

    def update_kinematic_targets(self, vertex_indices: np.ndarray, target_positions: np.ndarray):
        """Update target positions for already-constrained vertices (fast path).

        Only updates aim_positions, does not change constraint_strengths.
        """
        vertex_indices = np.asarray(vertex_indices, dtype=np.int32)
        target_positions = np.asarray(target_positions, dtype=np.float64)

        aim_np = self.aim_positions.numpy()
        for i, vi in enumerate(vertex_indices):
            aim_np[vi] = target_positions[i]
        self.aim_positions = wp.array(aim_np, dtype=vec3d, device=self.device)

    def get_positions_numpy(self) -> np.ndarray:
        return self.positions.numpy()

    def get_velocities_numpy(self) -> np.ndarray:
        return self.velocities.numpy()
