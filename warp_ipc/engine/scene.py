"""
Scene builder: creates SimState from mesh data and material parameters.

Reference: LibUIPC Scene class
"""

import numpy as np
from typing import Optional
from ..core.sim_state import SimState
from ..kernels.fem_utils import compute_Ds, compute_element_volume, compute_Dm_inv
from ..kernels.constitution import lame_parameters, snh_reparameterize
from ..io.mesh_loader import extract_surface_verts


def _orthonormal_basis(t):
    """Compute orthonormal basis (n, b) perpendicular to t."""
    t = t / np.linalg.norm(t)
    ref = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    n = np.cross(ref, t)
    n = n / np.linalg.norm(n)
    b = np.cross(t, n)
    b = b / np.linalg.norm(b)
    return n, b


class Scene:
    """Build a SimState from mesh and material specification."""

    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self._meshes = []
        self._shell_meshes = []  # Shell/cloth meshes (BWS + DSB)
        self._abd_bodies = []
        self._half_planes = []
        self._springs = []  # List of (edges, rest_lengths, kappa, thickness) dicts
        self._gravity = np.array([0.0, -9.8, 0.0])
        self._dt = 0.01
        self._d_hat = 0.01
        self._kappa = 1e8
        self._mu_friction = 0.0
        self._eps_velocity = 1e-3
        self._mesh_contact = False
        self._adaptive_kappa = False  # libuipc default: positive kappa = fixed
        self._min_kappa = 1e8      # 100 MPa (libuipc default)
        self._max_kappa = 1e11     # 100 GPa (libuipc default)
        self._constitution = 'snh'  # Default constitution for all meshes
        self._abd_kappa_affine = 1e3  # ABD orthogonality stiffness
        # Contact tabular (per-element-pair friction, matching libuipc)
        self._contact_elements = [{'name': 'default'}]  # element 0 = default
        self._contact_pairs = []  # list of (elem_a, elem_b, mu, kappa)
        # Revolute joints
        self._revolute_joints = []  # list of joint dicts
        self._prismatic_joints = []  # list of prismatic joint dicts
        # External articulation constraint
        self._articulation_constraints = []
        # External kinetic flags per ABD body
        self._external_kinetic = {}  # body_id -> bool
        self._cfl_enable = False  # libuipc default: cfl.enable = 0
        self._velocity_damping = 0.0  # Rayleigh velocity damping coefficient [0, 1)

    def set_gravity(self, g: np.ndarray):
        self._gravity = np.asarray(g, dtype=np.float64)

    def set_dt(self, dt: float):
        self._dt = dt

    def set_velocity_damping(self, damping: float):
        """Set velocity damping coefficient in [0, 1). Applied as v *= (1 - damping) each frame."""
        self._velocity_damping = damping

    def set_contact_params(
        self, d_hat: float = 0.01, kappa: float = 1e8,
        mu_friction: float = 0.0, eps_velocity: float = 1e-3,
        mesh_contact: bool = False,
        adaptive_kappa: bool = None,
        min_kappa: float = 1e8,
        max_kappa: float = 1e11,
        cfl_enable: bool = None,
    ):
        self._d_hat = d_hat
        self._kappa = kappa
        self._mu_friction = mu_friction
        self._eps_velocity = eps_velocity
        self._mesh_contact = mesh_contact
        # libuipc convention: positive kappa = fixed, negative kappa = adaptive.
        # When adaptive_kappa is not explicitly set, infer from kappa sign.
        if adaptive_kappa is None:
            self._adaptive_kappa = (kappa < 0)
        else:
            self._adaptive_kappa = adaptive_kappa
        self._min_kappa = min_kappa
        self._max_kappa = max_kappa
        # libuipc default: cfl.enable = 0 (scene_default_config.cpp:13).
        # Match libuipc: CFL disabled by default.
        if cfl_enable is None:
            self._cfl_enable = False
        else:
            self._cfl_enable = cfl_enable

    def create_contact_element(self, name: str = '') -> int:
        """Create a named contact element. Returns element_id."""
        elem_id = len(self._contact_elements)
        self._contact_elements.append({'name': name or f'element_{elem_id}'})
        return elem_id

    def insert_contact(self, elem_a: int, elem_b: int,
                       mu: Optional[float] = None,
                       kappa: Optional[float] = None,
                       enabled: bool = True):
        """Set per-pair friction/kappa between two contact elements.

        Matches libuipc: contact_tabular.insert(elem_a, elem_b, friction_rate, resistance, enabled).
        """
        self._contact_pairs.append((elem_a, elem_b,
                                    mu if mu is not None else self._mu_friction,
                                    kappa if kappa is not None else self._kappa,
                                    enabled))

    def add_half_plane(self, origin: np.ndarray, normal: np.ndarray,
                       contact_element: int = 0):
        """Add an implicit half-plane for contact.

        Args:
            contact_element: contact element id (default 0 = default element)
        """
        o = np.asarray(origin, dtype=np.float64).flatten()
        n = np.asarray(normal, dtype=np.float64).flatten()
        n = n / np.linalg.norm(n)
        self._half_planes.append((o, n, contact_element))

    def add_revolute_joint(
        self,
        body_a: int,
        body_b: int,
        axis_points: np.ndarray,
        strength_ratio: float = 100.0,
    ):
        """Add a revolute (hinge) joint between two ABD bodies.

        The joint constrains two axis endpoints on body A to coincide with
        two axis endpoints on body B (allowing free rotation around the axis).

        Args:
            body_a: ABD body index (returned by add_abd_body/add_abd_trimesh)
            body_b: ABD body index
            axis_points: (2, 3) world-space axis endpoints [P0, P1]
            strength_ratio: joint stiffness multiplier (kappa = ratio * (m_A + m_B))

        Reference: libuipc AffineBodyRevoluteJoint
        """
        axis_points = np.asarray(axis_points, dtype=np.float64).reshape(2, 3)
        # Normalize axis: re-center at midpoint with unit half-length
        mid = (axis_points[0] + axis_points[1]) / 2.0
        d = axis_points[1] - axis_points[0]
        half_axis = d / np.linalg.norm(d) / 2.0
        P0 = mid - half_axis
        P1 = mid + half_axis
        self._revolute_joints.append({
            'body_a': body_a,
            'body_b': body_b,
            'P0': P0,
            'P1': P1,
            'strength_ratio': strength_ratio,
        })

    def add_prismatic_joint(
        self,
        body_a: int,
        body_b: int,
        axis_points: np.ndarray,
        strength_ratio: float = 100.0,
    ):
        """Add a prismatic (sliding) joint between two ABD bodies.

        The joint constrains relative motion to only along the axis direction.
        Perpendicular displacement and rotation misalignment are penalized.

        Args:
            body_a: ABD body index
            body_b: ABD body index
            axis_points: (2, 3) world-space axis endpoints [P0, P1]
            strength_ratio: joint stiffness multiplier (kappa = ratio * (m_A + m_B))

        Reference: libuipc AffineBodyPrismaticJoint
        """
        axis_points = np.asarray(axis_points, dtype=np.float64).reshape(2, 3)
        P0 = axis_points[0].copy()
        P1 = axis_points[1].copy()
        self._prismatic_joints.append({
            'body_a': body_a,
            'body_b': body_b,
            'P0': P0,
            'P1': P1,
            'strength_ratio': strength_ratio,
        })

    def add_articulation_constraint(
        self,
        joints: list,
        mass_matrix: np.ndarray,
        delta_theta_tilde: Optional[np.ndarray] = None,
    ):
        """Add an external articulation constraint coupling multiple joints.

        Args:
            joints: list of (joint_type, joint_index) tuples.
                    joint_type: 'revolute' or 'prismatic'
                    joint_index: index into the respective joint list
            mass_matrix: (n_joints, n_joints) mass matrix in joint space
            delta_theta_tilde: (n_joints,) initial target joint velocities * dt
        """
        n = len(joints)
        M = np.asarray(mass_matrix, dtype=np.float64).reshape(n, n)
        dtt = np.zeros(n, dtype=np.float64) if delta_theta_tilde is None else \
              np.asarray(delta_theta_tilde, dtype=np.float64).flatten()
        self._articulation_constraints.append({
            'joints': joints,
            'mass_matrix': M,
            'delta_theta_tilde': dtt,
        })

    def set_external_kinetic(self, body_ids, enabled=True):
        """Mark ABD bodies as externally controlled (disable standard kinetic energy).

        When external_kinetic=True, the standard BDF kinetic energy is disabled
        for these bodies. The articulation constraint provides the only inertia.
        """
        if isinstance(body_ids, int):
            body_ids = [body_ids]
        for bid in body_ids:
            self._external_kinetic[bid] = enabled

    def add_rigid_mesh(
        self,
        positions: np.ndarray,
        surf_tris: np.ndarray,
        surf_edges: np.ndarray,
        density: float = 1000.0,
    ) -> int:
        """Add a surface-only rigid mesh for kinematic control via DBC.

        Returns body_id for use with state.set_kinematic_targets().
        """
        positions = np.asarray(positions, dtype=np.float64)
        surf_tris = np.asarray(surf_tris, dtype=np.int32)
        surf_edges = np.asarray(surf_edges, dtype=np.int32)
        n_verts = len(positions)
        masses = np.ones(n_verts, dtype=np.float64) * density * 1e-6

        body_id = len(self._meshes)
        self._meshes.append({
            'positions': positions,
            'velocities': np.zeros((n_verts, 3), dtype=np.float64),
            'masses': masses,
            'tet_indices': np.zeros((0, 4), dtype=np.int32),
            'Dm_inv': np.zeros((0, 3, 3), dtype=np.float64),
            'volumes': np.zeros(0, dtype=np.float64),
            'tet_mu': np.zeros(0, dtype=np.float64),
            'tet_lambda': np.zeros(0, dtype=np.float64),
            'surf_tris': surf_tris,
            'surf_edges': surf_edges,
            'is_kinematic': True,
        })
        return body_id

    def add_springs(
        self,
        edges: np.ndarray,
        kappa: float = 1e5,
        thickness: float = 0.01,
    ):
        """Add Hookean springs connecting vertex pairs.

        Args:
            edges: (n_springs, 2) global vertex index pairs.
                   Vertices must belong to already-added tet meshes.
            kappa: Spring stiffness (Pa-like units)
            thickness: Edge thickness / radius for volume computation (m)
        """
        self._springs.append({
            'edges': np.asarray(edges, dtype=np.int32),
            'kappa': kappa,
            'thickness': thickness,
        })

    def add_free_vertices(
        self,
        positions: np.ndarray,
        masses: np.ndarray,
        surf_edges: Optional[np.ndarray] = None,
        surf_tris: Optional[np.ndarray] = None,
        velocity: Optional[np.ndarray] = None,
        contact_element: Optional[int] = None,
    ):
        """Add free vertices (particles, rope nodes) without tetrahedral elements.

        These vertices participate in contact, springs, and SPC but have
        no elastic energy from tets.

        Args:
            positions: (N, 3) vertex positions
            masses: (N,) per-vertex masses
            surf_edges: optional (E, 2) surface edges for contact/visualization
            surf_tris: optional (T, 3) surface triangles for mesh-mesh contact
            velocity: optional (3,) or (N, 3) initial velocity
            contact_element: optional contact element id
        """
        positions = np.asarray(positions, dtype=np.float64)
        masses = np.asarray(masses, dtype=np.float64)
        n_verts = len(positions)

        if velocity is None:
            vel = np.zeros((n_verts, 3), dtype=np.float64)
        else:
            vel = np.broadcast_to(
                np.asarray(velocity, dtype=np.float64), (n_verts, 3)
            ).copy()

        if surf_edges is None:
            surf_edges = np.zeros((0, 2), dtype=np.int32)
        else:
            surf_edges = np.asarray(surf_edges, dtype=np.int32)

        if surf_tris is None:
            surf_tris = np.zeros((0, 3), dtype=np.int32)
        else:
            surf_tris = np.asarray(surf_tris, dtype=np.int32)

        # Represent as a mesh with zero tets — the vertex masses are explicit
        self._meshes.append({
            'positions': positions,
            'velocities': vel,
            'masses': masses,
            'tet_indices': np.zeros((0, 4), dtype=np.int32),
            'Dm_inv': np.zeros((0, 3, 3), dtype=np.float64),
            'volumes': np.zeros(0, dtype=np.float64),
            'tet_mu': np.zeros(0, dtype=np.float64),
            'tet_lambda': np.zeros(0, dtype=np.float64),
            'surf_tris': surf_tris,
            'surf_edges': surf_edges,
            'contact_element': contact_element,
        })

    def add_rod_mesh(
        self,
        positions: np.ndarray,
        edges: np.ndarray,
        spring_kappa: float = 40e3,
        bending_stiffness: float = 1e5,
        density: float = 1000.0,
        thickness: float = 0.01,
        fixed_vertices: Optional[np.ndarray] = None,
        contact_element: Optional[int] = None,
    ):
        """Add a rod (line mesh) with Hookean springs and Kirchhoff rod bending.

        Matches libuipc's linemesh() + HookeanSpring.apply_to() + KirchhoffRodBending.apply_to().

        Args:
            positions: (N, 3) vertex positions
            edges: (E, 2) edge indices forming a polyline
            spring_kappa: Spring stiffness (Pa-like, default 40 kPa)
            bending_stiffness: Bending stiffness k (default 1e5)
            density: Mass density (kg/m^3, default 1000)
            thickness: Rod cross-section radius (m, default 0.01)
            fixed_vertices: optional array of local vertex indices to fix
            contact_element: optional contact element id
        """
        positions = np.asarray(positions, dtype=np.float64)
        edges = np.asarray(edges, dtype=np.int32)
        n_verts = len(positions)

        # Compute masses from edge volumes (cylindrical)
        masses = np.zeros(n_verts, dtype=np.float64)
        for e in edges:
            v0, v1 = e
            L = np.linalg.norm(positions[v1] - positions[v0])
            V = L * np.pi * thickness * thickness
            m_edge = density * V / 2.0
            masses[v0] += m_edge
            masses[v1] += m_edge

        # Store as mesh with free vertices + spring + bending info
        self._meshes.append({
            'positions': positions,
            'velocities': np.zeros((n_verts, 3), dtype=np.float64),
            'masses': masses,
            'tet_indices': np.zeros((0, 4), dtype=np.int32),
            'Dm_inv': np.zeros((0, 3, 3), dtype=np.float64),
            'volumes': np.zeros(0, dtype=np.float64),
            'tet_mu': np.zeros(0, dtype=np.float64),
            'tet_lambda': np.zeros(0, dtype=np.float64),
            'surf_tris': np.zeros((0, 3), dtype=np.int32),
            'surf_edges': edges,
            'rod_info': {
                'edges': edges,
                'spring_kappa': spring_kappa,
                'bending_stiffness': bending_stiffness,
                'thickness': thickness,
                'fixed_vertices': fixed_vertices,
            },
            'contact_element': contact_element,
        })

    def set_abd_kappa_affine(self, kappa: float):
        """Set ABD orthogonality stiffness."""
        self._abd_kappa_affine = kappa

    def add_abd_body(
        self,
        positions: np.ndarray,
        tet_indices: np.ndarray,
        surf_tris: np.ndarray,
        surf_edges: np.ndarray,
        density: float = 500.0,
        transform: Optional[np.ndarray] = None,
        is_fixed: bool = False,
        velocity: Optional[np.ndarray] = None,
        kappa_affine: Optional[float] = None,
        mu_friction: Optional[float] = None,
        contact_element: Optional[int] = None,
        d_hat: Optional[float] = None,
    ) -> int:
        """Add an ABD (Affine Body Dynamics) rigid body.

        ABD represents rigid bodies with 4 proxy DOFs [a1, a2, a3, p].
        Mesh vertex position: x_i = [dot(a1, r_i), dot(a2, r_i), dot(a3, r_i)] + p

        Args:
            positions: (N, 3) vertex positions in local/rest frame
            tet_indices: (n_tets, 4) tetrahedra for mass computation
            surf_tris: (n_tris, 3) surface triangles
            surf_edges: (n_edges, 2) surface edges
            density: material density (kg/m^3)
            transform: optional 4x4 transform (default: identity)
            is_fixed: if True, body is completely fixed
            velocity: optional (3,) translational velocity
            kappa_affine: per-body orthogonality stiffness (default: scene global)
            mu_friction: per-body friction coefficient (default: scene global)
            contact_element: contact element id for contact tabular lookup

        Returns:
            abd_body_id (index into abd_bodies list)
        """
        positions = np.asarray(positions, dtype=np.float64)
        tet_indices = np.asarray(tet_indices, dtype=np.int32)
        surf_tris = np.asarray(surf_tris, dtype=np.int32)
        surf_edges = np.asarray(surf_edges, dtype=np.int32)

        if transform is None:
            transform = np.eye(4, dtype=np.float64)
        transform = np.asarray(transform, dtype=np.float64)
        R = transform[:3, :3]
        t = transform[:3, 3]

        # Compute masses from tet volumes (need this before centering)
        n_verts = len(positions)
        masses = np.zeros(n_verts, dtype=np.float64)
        total_volume = 0.0
        for tet in tet_indices:
            x0, x1, x2, x3 = positions[tet[0]], positions[tet[1]], positions[tet[2]], positions[tet[3]]
            Dm = np.column_stack([x1 - x0, x2 - x0, x3 - x0])
            vol = abs(np.linalg.det(Dm)) / 6.0
            total_volume += vol
            m_tet = density * vol / 4.0
            for v in tet:
                masses[v] += m_tet

        # Center rest positions at mass-weighted centroid.
        # This ensures: sum_i m_i * r_i = 0, which:
        # 1. Eliminates gravity torque on rotation proxies (J^T * M * g = 0 for a1,a2,a3)
        # 2. Decouples translation-rotation blocks in mass matrix (M_a_p = 0)
        # 3. Improves PCG conditioning
        total_mass = masses.sum()
        com = (masses[:, None] * positions).sum(axis=0) / total_mass
        rest_positions_centered = positions - com

        # Proxy initial values: rows of R and translation (adjusted for centering)
        proxy_a1 = R[0, :]
        proxy_a2 = R[1, :]
        proxy_a3 = R[2, :]
        # p = t + R * com (so that world_pos = R * r_centered + p = R * (pos - com) + t + R*com = R*pos + t)
        proxy_p = t + R @ com

        # World-frame positions (unchanged: R * pos + t)
        world_pos = positions @ R.T + t

        abd_body_id = len(self._abd_bodies)
        self._abd_bodies.append({
            'rest_positions': rest_positions_centered,
            'world_positions': world_pos,
            'proxy_a1': proxy_a1,
            'proxy_a2': proxy_a2,
            'proxy_a3': proxy_a3,
            'proxy_p': proxy_p,
            'masses': masses,
            'tet_indices': tet_indices,
            'volume': total_volume,
            'surf_tris': surf_tris,
            'surf_edges': surf_edges,
            'density': density,
            'is_fixed': is_fixed,
            'velocity': np.asarray(velocity, dtype=np.float64).flatten() if velocity is not None else None,
            'kappa_affine': kappa_affine,
            'mu_friction': mu_friction,
            'contact_element': contact_element,
            'd_hat': d_hat,
        })
        return abd_body_id

    def add_abd_trimesh(
        self,
        positions: np.ndarray,
        surf_tris: np.ndarray,
        density: float = 1000.0,
        transform: Optional[np.ndarray] = None,
        is_fixed: bool = False,
        velocity: Optional[np.ndarray] = None,
        kappa_affine: Optional[float] = None,
        mu_friction: Optional[float] = None,
        contact_element: Optional[int] = None,
        tet_indices: Optional[np.ndarray] = None,
        d_hat: Optional[float] = None,
    ) -> int:
        """Add an ABD body from a surface mesh (no tets required).

        Uses the divergence theorem to compute volume and mass from
        a closed triangle mesh.

        Args:
            positions: (N, 3) vertex positions in local/rest frame
            surf_tris: (n_tris, 3) surface triangles (must form closed surface)
            density: material density (kg/m^3)
            transform: optional 4x4 transform (default: identity)
            is_fixed: if True, body is completely fixed
            velocity: optional (3,) translational velocity
            kappa_affine: per-body orthogonality stiffness (default: scene global)
            mu_friction: per-body friction coefficient (default: scene global)
            contact_element: contact element id for contact tabular lookup

        Returns:
            abd_body_id
        """
        positions = np.asarray(positions, dtype=np.float64)
        surf_tris = np.asarray(surf_tris, dtype=np.int32)

        # Compute volume: use tets if available, otherwise divergence theorem
        if tet_indices is not None and len(tet_indices) > 0:
            total_volume = 0.0
            for tet in tet_indices:
                p0, p1, p2, p3 = (positions[tet[0]], positions[tet[1]],
                                   positions[tet[2]], positions[tet[3]])
                e1, e2, e3 = p1 - p0, p2 - p0, p3 - p0
                total_volume += abs(np.dot(e1, np.cross(e2, e3))) / 6.0
        else:
            # Orient triangles consistently then use divergence theorem
            centroid = positions.mean(axis=0)
            total_volume = 0.0
            for tri in surf_tris:
                v0, v1, v2 = positions[tri[0]], positions[tri[1]], positions[tri[2]]
                N = np.cross(v1 - v0, v2 - v0)
                face_center = (v0 + v1 + v2) / 3.0
                sign = 1.0 if np.dot(N, face_center - centroid) >= 0 else -1.0
                total_volume += sign * np.dot(v0, np.cross(v1, v2)) / 6.0
            total_volume = abs(total_volume)

        # Distribute mass uniformly to vertices via triangle areas
        n_verts = len(positions)
        masses = np.zeros(n_verts, dtype=np.float64)
        total_mass = density * total_volume
        total_area = 0.0
        tri_areas = np.zeros(len(surf_tris), dtype=np.float64)
        for ti, tri in enumerate(surf_tris):
            v0, v1, v2 = positions[tri[0]], positions[tri[1]], positions[tri[2]]
            area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))
            tri_areas[ti] = area
            total_area += area
        if total_area > 1e-20:
            for ti, tri in enumerate(surf_tris):
                m_tri = total_mass * tri_areas[ti] / total_area / 3.0
                for v in tri:
                    masses[v] += m_tri

        # Extract edges from triangles
        edge_set = set()
        for tri in surf_tris:
            for i in range(3):
                e = tuple(sorted([int(tri[i]), int(tri[(i+1)%3])]))
                edge_set.add(e)
        surf_edges = np.array(sorted(edge_set), dtype=np.int32) if edge_set else np.zeros((0, 2), dtype=np.int32)

        # Use the same logic as add_abd_body for proxy setup
        if transform is None:
            transform = np.eye(4, dtype=np.float64)
        transform = np.asarray(transform, dtype=np.float64)
        R = transform[:3, :3]
        t = transform[:3, 3]

        total_mass_check = masses.sum()
        com = (masses[:, None] * positions).sum(axis=0) / total_mass_check
        rest_positions_centered = positions - com

        proxy_a1 = R[0, :]
        proxy_a2 = R[1, :]
        proxy_a3 = R[2, :]
        proxy_p = t + R @ com

        world_pos = positions @ R.T + t

        # Use provided tet_indices for accurate dyadic mass; empty if not provided
        if tet_indices is not None:
            tet_indices = np.asarray(tet_indices, dtype=np.int32)
        else:
            tet_indices = np.zeros((0, 4), dtype=np.int32)

        abd_body_id = len(self._abd_bodies)
        self._abd_bodies.append({
            'rest_positions': rest_positions_centered,
            'world_positions': world_pos,
            'proxy_a1': proxy_a1,
            'proxy_a2': proxy_a2,
            'proxy_a3': proxy_a3,
            'proxy_p': proxy_p,
            'masses': masses,
            'tet_indices': tet_indices,
            'volume': total_volume,
            'surf_tris': surf_tris,
            'surf_edges': surf_edges,
            'density': density,
            'is_fixed': is_fixed,
            'velocity': np.asarray(velocity, dtype=np.float64).flatten() if velocity is not None else None,
            'kappa_affine': kappa_affine,
            'mu_friction': mu_friction,
            'contact_element': contact_element,
            'd_hat': d_hat,
        })
        return abd_body_id

    def add_tet_mesh(
        self,
        positions: np.ndarray,
        tet_indices: np.ndarray,
        surf_tris: np.ndarray,
        surf_edges: np.ndarray,
        youngs_modulus: float = 1e5,
        poissons_ratio: float = 0.49,
        density: float = 1000.0,
        velocity: Optional[np.ndarray] = None,
        constitution: str = None,
        mu_friction: Optional[float] = None,
    ):
        """Add a tetrahedral mesh with material properties.

        Args:
            constitution: 'snh' (Stable Neo-Hookean) or 'nh' (Standard Neo-Hookean).
                          If None, uses scene default (set via set_constitution).
            mu_friction: per-body friction coefficient (default: scene global)
        """
        positions = np.asarray(positions, dtype=np.float64)
        tet_indices = np.asarray(tet_indices, dtype=np.int32)
        n_verts = len(positions)
        n_tets = len(tet_indices)

        constitution = constitution or self._constitution

        # Compute Lame parameters
        mu_raw, lmbda_raw = lame_parameters(youngs_modulus, poissons_ratio)
        if constitution == 'snh':
            mu, lmbda = snh_reparameterize(mu_raw, lmbda_raw)
        else:
            mu, lmbda = mu_raw, lmbda_raw

        # Track constitution for engine dispatch
        self._constitution = constitution

        # Compute per-element Dm_inv and volumes
        Dm_inv_list = []
        volumes_list = []
        for tet in tet_indices:
            x0, x1, x2, x3 = positions[tet[0]], positions[tet[1]], positions[tet[2]], positions[tet[3]]
            Dm = np.column_stack([x1 - x0, x2 - x0, x3 - x0])
            Dm_inv_list.append(np.linalg.inv(Dm))
            vol = abs(np.linalg.det(Dm)) / 6.0
            volumes_list.append(vol)

        Dm_inv_arr = np.array(Dm_inv_list, dtype=np.float64)
        volumes_arr = np.array(volumes_list, dtype=np.float64)
        tet_mu_arr = np.full(n_tets, mu, dtype=np.float64)
        tet_lambda_arr = np.full(n_tets, lmbda, dtype=np.float64)

        # Compute vertex masses from tet volumes
        masses = np.zeros(n_verts, dtype=np.float64)
        for i, tet in enumerate(tet_indices):
            m_tet = density * volumes_arr[i] / 4.0
            for v in tet:
                masses[v] += m_tet

        # Default velocity
        if velocity is None:
            vel = np.zeros((n_verts, 3), dtype=np.float64)
        else:
            vel = np.broadcast_to(np.asarray(velocity, dtype=np.float64), (n_verts, 3)).copy()

        self._meshes.append({
            'positions': positions,
            'velocities': vel,
            'masses': masses,
            'tet_indices': tet_indices,
            'Dm_inv': Dm_inv_arr,
            'volumes': volumes_arr,
            'tet_mu': tet_mu_arr,
            'tet_lambda': tet_lambda_arr,
            'surf_tris': surf_tris,
            'surf_edges': surf_edges,
            'mu_friction': mu_friction,
        })

    def add_shell_mesh(
        self,
        positions: np.ndarray,
        triangles: np.ndarray,
        youngs_modulus: float = 5e6,
        poissons_ratio: float = 0.4,
        density: float = 200.0,
        thickness: float = 0.001,
        bending_stiffness: float = 0.006,
        velocity: Optional[np.ndarray] = None,
        mu_friction: Optional[float] = None,
        contact_element: Optional[int] = None,
    ):
        """Add a shell/cloth mesh with BWS membrane + DSB bending.

        Args:
            positions: (N, 3) vertex positions
            triangles: (M, 3) triangle indices
            youngs_modulus: Young's modulus (Pa)
            poissons_ratio: Poisson's ratio
            density: mass density (kg/m^2 surface density = kg/m^3 * thickness)
            thickness: shell thickness (m)
            bending_stiffness: DSB bending stiffness (kappa)
            velocity: optional (3,) initial velocity
            mu_friction: per-body friction coefficient
            contact_element: optional contact element id
        """
        positions = np.asarray(positions, dtype=np.float64)
        triangles = np.asarray(triangles, dtype=np.int32)
        n_verts = len(positions)

        # 2D plane-stress Lame parameters
        lam_2d = youngs_modulus * poissons_ratio / ((1.0 + poissons_ratio) * (1.0 - poissons_ratio))
        mu_2d = youngs_modulus / (2.0 * (1.0 + poissons_ratio))

        # Compute per-triangle IB (rest shape inverse), rest_area
        IB_list = []
        rest_area_list = []
        for tri in triangles:
            x0, x1, x2 = positions[tri[0]], positions[tri[1]], positions[tri[2]]
            e01 = x1 - x0; e02 = x2 - x0
            n = np.cross(e01, e02)
            n_len = np.linalg.norm(n)
            rest_area = 0.5 * n_len

            if n_len < 1e-30:
                IB_list.append(np.eye(2))
                rest_area_list.append(0.0)
                continue

            rest_area_list.append(rest_area)

            # Rodrigues rotation to align normal with (0,0,1)
            n_hat = n / n_len
            target = np.array([0.0, 0.0, 1.0])
            dot_nt = np.dot(n_hat, target)
            if abs(dot_nt - 1.0) < 1e-12:
                R = np.eye(3)
            elif abs(dot_nt + 1.0) < 1e-12:
                R = np.diag([1.0, -1.0, -1.0])
            else:
                v = np.cross(n_hat, target)
                s = np.linalg.norm(v)
                c = dot_nt
                vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                R = np.eye(3) + vx + vx @ vx * (1.0 - c) / (s * s)

            uv0 = (R @ x0)[:2]
            uv1 = (R @ x1)[:2]
            uv2 = (R @ x2)[:2]
            Dm = np.column_stack([uv1 - uv0, uv2 - uv0])
            IB = np.linalg.inv(Dm)
            IB_list.append(IB)

        IB_arr = np.array(IB_list, dtype=np.float64)
        rest_area_arr = np.array(rest_area_list, dtype=np.float64)

        # Vertex masses from triangle areas
        # thickness is one-sided (radius), total height = 2 * thickness
        # volume = area * 2 * thickness, mass = density * volume (matching libuipc)
        masses = np.zeros(n_verts, dtype=np.float64)
        volume_density = density * thickness * 2  # kg/m^2
        for i, tri in enumerate(triangles):
            m_tri = volume_density * rest_area_arr[i] / 3.0
            for v in tri:
                masses[v] += m_tri

        # Find hinges (interior edges shared by two triangles)
        edge_map = {}
        for ti, tri in enumerate(triangles):
            for li in range(3):
                v0_idx = tri[li]
                v1_idx = tri[(li + 1) % 3]
                v2_idx = tri[(li + 2) % 3]
                edge_key = (min(v1_idx, v2_idx), max(v1_idx, v2_idx))
                if edge_key not in edge_map:
                    edge_map[edge_key] = []
                edge_map[edge_key].append(v0_idx)

        hinge_indices = []
        hinge_rest_lengths = []
        hinge_h_bars = []
        hinge_theta_bars = []
        hinge_V_bars = []
        hinge_kappas = []

        for (e0, e1), oppo_verts in edge_map.items():
            if len(oppo_verts) != 2:
                continue
            x0_idx, x3_idx = oppo_verts[0], oppo_verts[1]
            x0 = positions[x0_idx]; x1 = positions[e0]
            x2 = positions[e1]; x3 = positions[x3_idx]

            L0 = np.linalg.norm(x2 - x1)
            n1 = np.cross(x1 - x0, x2 - x0)
            n2 = np.cross(x2 - x3, x1 - x3)
            A = (np.linalg.norm(n1) + np.linalg.norm(n2)) / 2.0
            h_bar = A / (3.0 * L0) if L0 > 1e-30 else 1.0
            V_bar = A * thickness

            # Dihedral angle
            n1_norm = np.linalg.norm(n1); n2_norm = np.linalg.norm(n2)
            if n1_norm > 1e-30 and n2_norm > 1e-30:
                cos_t = np.clip(np.dot(n1, n2) / (n1_norm * n2_norm), -1.0, 1.0)
                theta_bar = np.arccos(cos_t)
                if np.dot(np.cross(n2, n1), x1 - x2) < 0:
                    theta_bar = -theta_bar
            else:
                theta_bar = 0.0

            hinge_indices.append([x0_idx, e0, e1, x3_idx])
            hinge_rest_lengths.append(L0)
            hinge_h_bars.append(h_bar)
            hinge_theta_bars.append(theta_bar)
            hinge_V_bars.append(V_bar)
            hinge_kappas.append(bending_stiffness)

        # Extract surface edges from triangles
        edge_set = set()
        for tri in triangles:
            for i in range(3):
                e = tuple(sorted([tri[i], tri[(i + 1) % 3]]))
                edge_set.add(e)
        surf_edges = np.array(list(edge_set), dtype=np.int32) if edge_set else np.zeros((0, 2), dtype=np.int32)

        if velocity is None:
            vel = np.zeros((n_verts, 3), dtype=np.float64)
        else:
            vel = np.broadcast_to(np.asarray(velocity, dtype=np.float64), (n_verts, 3)).copy()

        self._shell_meshes.append({
            'positions': positions,
            'velocities': vel,
            'masses': masses,
            'triangles': triangles,
            'IB': IB_arr,
            'rest_area': rest_area_arr,
            'thickness': thickness,
            'stretchS': lam_2d,  # lambda_2D
            'shearS': mu_2d,     # mu_2D
            'surf_tris': triangles,  # shell tris ARE the surface
            'surf_edges': surf_edges,
            'hinge_indices': np.array(hinge_indices, dtype=np.int32) if hinge_indices else np.zeros((0, 4), dtype=np.int32),
            'hinge_rest_lengths': np.array(hinge_rest_lengths, dtype=np.float64),
            'hinge_h_bars': np.array(hinge_h_bars, dtype=np.float64),
            'hinge_theta_bars': np.array(hinge_theta_bars, dtype=np.float64),
            'hinge_V_bars': np.array(hinge_V_bars, dtype=np.float64),
            'hinge_kappas': np.array(hinge_kappas, dtype=np.float64),
            'mu_friction': mu_friction,
            'contact_element': contact_element,
        })

    @staticmethod
    def _compute_trimesh_dyadic_mass(positions, surf_tris, density):
        """Compute ABD dyadic mass via divergence theorem on closed trimesh.

        Matches libuipc's compute_trimesh_dyadic_mass (volume integrals of
        rho, rho*x, rho*x*x^T converted to surface integrals).

        NOTE: Requires consistently oriented triangles. If the input mesh has
        inconsistent orientations, this function orients them outward first.

        Returns: (m_total, m_x_bar, m_xx)
        """
        # Ensure consistent outward orientation: for each triangle, check if
        # the normal points away from the mesh centroid. If not, flip it.
        centroid = positions.mean(axis=0)
        oriented_tris = surf_tris.copy()
        for ti in range(len(oriented_tris)):
            tri = oriented_tris[ti]
            p0, p1, p2 = positions[tri[0]], positions[tri[1]], positions[tri[2]]
            N = np.cross(p1 - p0, p2 - p0)
            face_center = (p0 + p1 + p2) / 3.0
            if np.dot(N, face_center - centroid) < 0:
                oriented_tris[ti] = [tri[0], tri[2], tri[1]]

        m = 0.0
        m_x_bar = np.zeros(3, dtype=np.float64)
        m_xx = np.zeros((3, 3), dtype=np.float64)

        for tri in oriented_tris:
            p0, p1, p2 = positions[tri[0]], positions[tri[1]], positions[tri[2]]
            N = np.cross(p1 - p0, p2 - p0)

            # Total mass: integral_V rho dV = rho * sum_tri p0.N/6
            m += density * np.dot(p0, N) / 6.0

            # First moment: integral_V rho * x_a dV
            for a in range(3):
                V = (p0[a]*p0[a] + p0[a]*p1[a] + p0[a]*p2[a]
                     + p1[a]*p1[a] + p1[a]*p2[a] + p2[a]*p2[a]) / 12.0
                m_x_bar[a] += density / 2.0 * N[a] * V

            # Second moment diagonal: integral_V rho * x_a^2 dV
            for a in range(3):
                p0a, p1a, p2a = p0[a], p1[a], p2[a]
                p0a2, p1a2, p2a2 = p0a*p0a, p1a*p1a, p2a*p2a
                V = (p0a2*p0a + p0a2*p1a + p0a2*p2a
                     + p0a*p1a2 + p0a*p1a*p2a + p0a*p2a2
                     + p1a2*p1a + p1a2*p2a + p1a*p2a2
                     + p2a2*p2a) / 20.0
                m_xx[a, a] += density / 3.0 * N[a] * V

            # Second moment off-diagonal: integral_V rho * x_a * x_b dV
            for a, b in [(0, 1), (0, 2), (1, 2)]:
                p0a, p1a, p2a = p0[a], p1[a], p2[a]
                p0a2, p1a2, p2a2 = p0a*p0a, p1a*p1a, p2a*p2a
                V = (p0a2*p0[b]/20 + p0a2*p1[b]/60 + p0a2*p2[b]/60
                     + p0a*p0[b]*p1a/30 + p0a*p0[b]*p2a/30
                     + p0a*p1a*p1[b]/30 + p0a*p1a*p2[b]/60
                     + p0a*p1[b]*p2a/60 + p0a*p2a*p2[b]/30
                     + p0[b]*p1a2/60 + p0[b]*p1a*p2a/60 + p0[b]*p2a2/60
                     + p1a2*p1[b]/20 + p1a2*p2[b]/60
                     + p1a*p1[b]*p2a/30 + p1a*p2a*p2[b]/30
                     + p1[b]*p2a2/60 + p2a2*p2[b]/20)
                m_xx[a, b] += density / 2.0 * N[a] * V
                m_xx[b, a] = m_xx[a, b]

        return m, m_x_bar, m_xx

    @staticmethod
    def _compute_tetmesh_dyadic_mass(positions, tet_indices, density):
        """Compute ABD dyadic mass via direct integration over tetrahedra.

        Matches libuipc's compute_tetmesh_dyadic_mass.

        Returns: (m_total, m_x_bar, m_xx)
        """
        m = 0.0
        m_x_bar = np.zeros(3, dtype=np.float64)
        m_xx = np.zeros((3, 3), dtype=np.float64)

        for tet in tet_indices:
            p0, p1, p2, p3 = (positions[tet[0]], positions[tet[1]],
                               positions[tet[2]], positions[tet[3]])
            e1, e2, e3 = p1 - p0, p2 - p0, p3 - p0
            D = np.dot(e1, np.cross(e2, e3))

            m += density * D / 6.0

            # First moment
            for a in range(3):
                V = (p0[a] + p1[a] + p2[a] + p3[a]) / 24.0
                m_x_bar[a] += density * D * V

            # Second moment
            pts = [p0, p1, p2, p3]
            for a in range(3):
                for b in range(3):
                    V = 0.0
                    for i in range(4):
                        for j in range(4):
                            if i == j:
                                V += pts[i][a] * pts[j][b] / 60.0
                            else:
                                V += pts[i][a] * pts[j][b] / 120.0
                    m_xx[a, b] += density * D * V

        return m, m_x_bar, m_xx

    def build(self) -> SimState:
        """Build SimState from all added meshes and ABD bodies.

        Multiple meshes are merged into a single global system.
        Tet indices, surface tris, and edges are offset by cumulative vertex counts.
        ABD bodies append 4 proxy verts + N mesh verts per body.
        """
        if len(self._meshes) == 0 and len(self._abd_bodies) == 0 and len(self._shell_meshes) == 0:
            raise ValueError("No meshes, shell meshes, or ABD bodies added to scene")

        # Track vertex offsets per mesh for body indexing
        self._body_vert_ranges = []

        # Merge all meshes into global arrays
        all_positions = []
        all_velocities = []
        all_masses = []
        all_tet_indices = []
        all_Dm_inv = []
        all_volumes = []
        all_tet_mu = []
        all_tet_lambda = []
        all_surf_tris = []
        all_surf_edges = []

        # Also build particle_affine and rest_positions incrementally
        particle_affine_parts = []
        rest_positions_parts = []

        vert_offset = 0
        for m in self._meshes:
            n_v = len(m['positions'])
            self._body_vert_ranges.append((vert_offset, vert_offset + n_v))
            all_positions.append(m['positions'])
            all_velocities.append(m['velocities'])
            all_masses.append(m['masses'])
            if len(m['tet_indices']) > 0:
                all_tet_indices.append(m['tet_indices'] + vert_offset)
                all_Dm_inv.append(m['Dm_inv'])
                all_volumes.append(m['volumes'])
                all_tet_mu.append(m['tet_mu'])
                all_tet_lambda.append(m['tet_lambda'])
            all_surf_tris.append(m['surf_tris'] + vert_offset)
            all_surf_edges.append(m['surf_edges'] + vert_offset)

            # FEM/kinematic: particle_affine = -1, rest_pos unused (zeros)
            particle_affine_parts.append(np.full(n_v, -1, dtype=np.int32))
            rest_positions_parts.append(np.zeros((n_v, 3), dtype=np.float64))

            vert_offset += n_v

        # ── Shell meshes (BWS + DSB) ──
        all_shell_tris = []
        all_shell_IB = []
        all_shell_rest_area = []
        all_shell_thickness = []
        all_shell_stretchS = []
        all_shell_shearS = []
        all_hinge_indices = []
        all_hinge_rest_lengths = []
        all_hinge_h_bars = []
        all_hinge_theta_bars = []
        all_hinge_V_bars = []
        all_hinge_kappas = []

        for sm in self._shell_meshes:
            n_v = len(sm['positions'])
            self._body_vert_ranges.append((vert_offset, vert_offset + n_v))
            all_positions.append(sm['positions'])
            all_velocities.append(sm['velocities'])
            all_masses.append(sm['masses'])
            all_surf_tris.append(sm['surf_tris'] + vert_offset)
            all_surf_edges.append(sm['surf_edges'] + vert_offset)

            # Shell-specific data (offset triangle and hinge indices)
            all_shell_tris.append(sm['triangles'] + vert_offset)
            all_shell_IB.append(sm['IB'])
            n_tris = len(sm['triangles'])
            all_shell_rest_area.append(sm['rest_area'])
            all_shell_thickness.append(np.full(n_tris, sm['thickness'], dtype=np.float64))
            all_shell_stretchS.append(np.full(n_tris, sm['stretchS'], dtype=np.float64))
            all_shell_shearS.append(np.full(n_tris, sm['shearS'], dtype=np.float64))

            if len(sm['hinge_indices']) > 0:
                all_hinge_indices.append(sm['hinge_indices'] + vert_offset)
                all_hinge_rest_lengths.append(sm['hinge_rest_lengths'])
                all_hinge_h_bars.append(sm['hinge_h_bars'])
                all_hinge_theta_bars.append(sm['hinge_theta_bars'])
                all_hinge_V_bars.append(sm['hinge_V_bars'])
                all_hinge_kappas.append(sm['hinge_kappas'])

            particle_affine_parts.append(np.full(n_v, -1, dtype=np.int32))
            rest_positions_parts.append(np.zeros((n_v, 3), dtype=np.float64))
            vert_offset += n_v

        # ── ABD bodies ──
        abd_proxy_idx_list = []
        abd_volumes_list = []
        abd_body_info_list = []

        for abd_id, body in enumerate(self._abd_bodies):
            # 4 proxy vertices
            proxy_start = vert_offset
            proxy_positions = np.vstack([
                body['proxy_a1'].reshape(1, 3),
                body['proxy_a2'].reshape(1, 3),
                body['proxy_a3'].reshape(1, 3),
                body['proxy_p'].reshape(1, 3),
            ])
            all_positions.append(proxy_positions)
            # ABD proxy velocities: translation velocity goes to p proxy (index 3)
            proxy_vel = np.zeros((4, 3), dtype=np.float64)
            if body.get('velocity') is not None:
                proxy_vel[3, :] = body['velocity']  # p proxy gets translational velocity
            all_velocities.append(proxy_vel)
            all_masses.append(np.zeros(4, dtype=np.float64))  # proxy mass=0

            particle_affine_parts.append(np.full(4, -2, dtype=np.int32))
            rest_positions_parts.append(proxy_positions)  # proxies: rest = initial
            vert_offset += 4

            # N mesh vertices
            mesh_start = vert_offset
            n_mesh = len(body['world_positions'])
            all_positions.append(body['world_positions'])
            # Mesh vertex velocity = J * proxy_velocity
            # v_mesh_i = dot(v_a1, r_i)*ex + dot(v_a2, r_i)*ey + dot(v_a3, r_i)*ez + v_p
            mesh_vel = np.zeros((n_mesh, 3), dtype=np.float64)
            r = body['rest_positions']
            for k in range(3):  # a1, a2, a3
                mesh_vel[:, k] += r @ proxy_vel[k]
            mesh_vel += proxy_vel[3]  # p translation
            all_velocities.append(mesh_vel)
            all_masses.append(body['masses'])

            particle_affine_parts.append(np.full(n_mesh, abd_id, dtype=np.int32))
            rest_positions_parts.append(body['rest_positions'])

            # Surface data references mesh verts (offset by mesh_start)
            all_surf_tris.append(body['surf_tris'] + mesh_start)
            all_surf_edges.append(body['surf_edges'] + mesh_start)
            vert_offset += n_mesh
            mesh_end = vert_offset

            abd_proxy_idx_list.append([proxy_start, proxy_start + 1,
                                       proxy_start + 2, proxy_start + 3])
            abd_volumes_list.append(body['volume'])
            abd_body_info_list.append({
                'proxy_start': proxy_start,
                'mesh_start': mesh_start,
                'mesh_end': mesh_end,
                'is_fixed': body.get('is_fixed', False),
            })

            # Body vert range covers proxies + mesh
            self._body_vert_ranges.append((proxy_start, mesh_end))

        def safe_vstack(arrays, shape1):
            non_empty = [a for a in arrays if len(a) > 0]
            return np.vstack(non_empty) if non_empty else np.zeros((0, shape1), dtype=np.float64)

        merged = {
            'positions': np.vstack(all_positions) if all_positions else np.zeros((0, 3), dtype=np.float64),
            'velocities': np.vstack(all_velocities) if all_velocities else np.zeros((0, 3), dtype=np.float64),
            'masses': np.concatenate(all_masses) if all_masses else np.zeros(0, dtype=np.float64),
            'tet_indices': safe_vstack(all_tet_indices, 4).astype(np.int32),
            'Dm_inv': safe_vstack(all_Dm_inv, 3).reshape(-1, 3, 3),
            'volumes': np.concatenate(all_volumes) if all_volumes else np.zeros(0, dtype=np.float64),
            'tet_mu': np.concatenate(all_tet_mu) if all_tet_mu else np.zeros(0, dtype=np.float64),
            'tet_lambda': np.concatenate(all_tet_lambda) if all_tet_lambda else np.zeros(0, dtype=np.float64),
            'surf_tris': np.vstack(all_surf_tris) if all_surf_tris else np.zeros((0, 3), dtype=np.int32),
            'surf_edges': np.vstack(all_surf_edges) if all_surf_edges else np.zeros((0, 2), dtype=np.int32),
        }
        # Surface verts: union of tri verts, edge verts, and isolated free vertices
        sv_parts = []
        if len(merged['surf_tris']) > 0:
            sv_parts.append(merged['surf_tris'].flatten())
        if len(merged['surf_edges']) > 0:
            sv_parts.append(merged['surf_edges'].flatten())
        # Include all vertices from free-vertex bodies (no tets = all are surface)
        for m_idx, m in enumerate(self._meshes):
            if len(m['tet_indices']) == 0 and len(m['positions']) > 0:
                v_start = self._body_vert_ranges[m_idx][0]
                sv_parts.append(np.arange(v_start, v_start + len(m['positions']), dtype=np.int32))
        surf_verts = np.unique(np.concatenate(sv_parts)).astype(np.int32) if sv_parts else np.zeros(0, dtype=np.int32)

        state = SimState(
            positions=merged['positions'],
            velocities=merged['velocities'],
            masses=merged['masses'],
            tet_indices=merged['tet_indices'],
            Dm_inv=merged['Dm_inv'],
            volumes=merged['volumes'],
            tet_mu=merged['tet_mu'],
            tet_lambda=merged['tet_lambda'],
            surf_tris=merged['surf_tris'],
            surf_edges=merged['surf_edges'],
            surf_verts=surf_verts,
            gravity=self._gravity,
            dt=self._dt,
            device=self.device,
        )

        state.d_hat = self._d_hat
        state.kappa = self._kappa

        # Per-vertex d_hat: default to global d_hat, override per-mesh/body
        import warp as wp_mod2
        n_total = len(merged['positions'])
        d_hats_np = np.full(n_total, self._d_hat, dtype=np.float64)
        # Override per FEM mesh
        for m_idx, m in enumerate(self._meshes):
            if 'd_hat' in m and m['d_hat'] is not None:
                v_start, v_end = self._body_vert_ranges[m_idx]
                d_hats_np[v_start:v_end] = m['d_hat']
        # Override per shell mesh
        n_fem = len(self._meshes)
        for sm_idx, sm in enumerate(self._shell_meshes):
            if 'd_hat' in sm and sm['d_hat'] is not None:
                v_start, v_end = self._body_vert_ranges[n_fem + sm_idx]
                d_hats_np[v_start:v_end] = sm['d_hat']
        # Override per ABD body (proxies + mesh verts)
        for abd_id, body in enumerate(self._abd_bodies):
            if 'd_hat' in body and body['d_hat'] is not None:
                info = abd_body_info_list[abd_id]
                # Set for proxy and mesh vertices
                d_hats_np[info['proxy_start']:info['proxy_start']+4] = body['d_hat']
                d_hats_np[info['mesh_start']:info['mesh_end']] = body['d_hat']
        state.d_hats = wp_mod2.array(d_hats_np, dtype=wp_mod2.float64, device=self.device)
        state.d_hat_max = float(np.max(d_hats_np))
        state.init_kappa = self._kappa
        state.mu_friction = self._mu_friction
        state.eps_velocity = self._eps_velocity
        state.mesh_contact_enabled = self._mesh_contact
        state.adaptive_kappa = self._adaptive_kappa
        state.min_kappa = self._min_kappa
        state.max_kappa = self._max_kappa
        state.constitution = self._constitution
        state.cfl_enable = self._cfl_enable
        state.velocity_damping = self._velocity_damping
        state.body_vert_ranges = self._body_vert_ranges

        # ── Shell data (BWS + DSB) ──
        import warp as wp_mod
        from ..core.types import mat22d as mat22d_type, vec4i as vec4i_type, vec3i as vec3i_type

        if all_shell_tris:
            shell_tris_merged = np.vstack(all_shell_tris).astype(np.int32)
            shell_IB_merged = np.vstack(all_shell_IB).astype(np.float64)
            state.n_shell_tris = len(shell_tris_merged)
            state.shell_tris = wp_mod.array(shell_tris_merged, dtype=vec3i_type, device=self.device)
            state.shell_IB = wp_mod.array(shell_IB_merged, dtype=mat22d_type, device=self.device)
            state.shell_rest_area = wp_mod.array(np.concatenate(all_shell_rest_area), dtype=wp_mod.float64, device=self.device)
            state.shell_thickness = wp_mod.array(np.concatenate(all_shell_thickness), dtype=wp_mod.float64, device=self.device)
            state.shell_stretchS = wp_mod.array(np.concatenate(all_shell_stretchS), dtype=wp_mod.float64, device=self.device)
            state.shell_shearS = wp_mod.array(np.concatenate(all_shell_shearS), dtype=wp_mod.float64, device=self.device)
        else:
            state.n_shell_tris = 0

        if all_hinge_indices:
            hinge_idx_merged = np.vstack(all_hinge_indices).astype(np.int32)
            state.n_hinges = len(hinge_idx_merged)
            state.hinge_indices = wp_mod.array(hinge_idx_merged, dtype=vec4i_type, device=self.device)
            state.hinge_rest_length = wp_mod.array(np.concatenate(all_hinge_rest_lengths), dtype=wp_mod.float64, device=self.device)
            state.hinge_h_bar = wp_mod.array(np.concatenate(all_hinge_h_bars), dtype=wp_mod.float64, device=self.device)
            state.hinge_theta_bar = wp_mod.array(np.concatenate(all_hinge_theta_bars), dtype=wp_mod.float64, device=self.device)
            state.hinge_V_bar = wp_mod.array(np.concatenate(all_hinge_V_bars), dtype=wp_mod.float64, device=self.device)
            state.hinge_kappa = wp_mod.array(np.concatenate(all_hinge_kappas), dtype=wp_mod.float64, device=self.device)
        else:
            state.n_hinges = 0

        # Track codim (shell/cloth) body indices for self-collision
        shell_body_offset = len(self._meshes)  # shell bodies come after FEM meshes
        state.codim_bodies = set()
        for sm_idx in range(len(self._shell_meshes)):
            state.codim_bodies.add(shell_body_offset + sm_idx)

        # ── Contact Tabular (per-element-pair friction, matching libuipc) ──
        # Build contact element table
        n_elements = len(self._contact_elements)

        # Auto-assign unique contact elements to each body for same-body filtering.
        # In libuipc, each body gets its own contact element so that same-body pairs
        # (diagonal of contact table) can be disabled (no self-contact for ABD).
        auto_elem_map = {}  # body_key -> element_id
        def _get_body_element(body_dict, body_key):
            """Get or auto-create a contact element for a body."""
            ce = body_dict.get('contact_element')
            if ce is not None:
                return ce
            # Always assign a unique element per body (matching libuipc behavior).
            # This ensures same-body pairs can be filtered via contact table diagonal.
            if body_key not in auto_elem_map:
                nonlocal n_elements
                auto_elem_map[body_key] = n_elements
                self._contact_elements.append({'name': f'auto_{body_key}'})
                body_mu = body_dict.get('mu_friction')
                if body_mu is None:
                    body_mu = self._mu_friction
                # Register cross-body contact with default element and all existing auto elements
                for existing_elem in range(n_elements):
                    self._contact_pairs.append((n_elements, existing_elem, body_mu, self._kappa, True))
                n_elements += 1
            return auto_elem_map[body_key]

        # Assign contact elements to bodies
        body_contact_elements = {}
        for m_idx, m in enumerate(self._meshes):
            body_contact_elements[('mesh', m_idx)] = _get_body_element(m, f'mesh_{m_idx}')
        for sm_idx, sm in enumerate(self._shell_meshes):
            body_contact_elements[('shell', sm_idx)] = _get_body_element(sm, f'shell_{sm_idx}')
        for abd_id, body in enumerate(self._abd_bodies):
            body_contact_elements[('abd', abd_id)] = _get_body_element(body, f'abd_{abd_id}')

        # Build n_elements x n_elements tables (flattened)
        contact_table_mu = np.full(n_elements * n_elements, self._mu_friction, dtype=np.float64)
        contact_table_kappa = np.full(n_elements * n_elements, self._kappa, dtype=np.float64)
        contact_table_enabled = np.ones(n_elements * n_elements, dtype=np.int32)
        # Fill explicit pairs (symmetric)
        for pair in self._contact_pairs:
            if len(pair) == 5:
                elem_a, elem_b, mu, kappa, enabled = pair
            else:
                elem_a, elem_b, mu, kappa = pair
                enabled = True
            contact_table_mu[elem_a * n_elements + elem_b] = mu
            contact_table_mu[elem_b * n_elements + elem_a] = mu
            contact_table_kappa[elem_a * n_elements + elem_b] = kappa
            contact_table_kappa[elem_b * n_elements + elem_a] = kappa
            if not enabled:
                contact_table_enabled[elem_a * n_elements + elem_b] = 0
                contact_table_enabled[elem_b * n_elements + elem_a] = 0
        # Disable self-contact (diagonal) for non-codim bodies.
        # ABD bodies can't self-collide. FEM bodies skip self-contact.
        # Codim bodies (shell/cloth) KEEP self-contact enabled for self-collision.
        codim_elements = set()
        for sm_idx in range(len(self._shell_meshes)):
            elem = body_contact_elements.get(('shell', sm_idx))
            if elem is not None:
                codim_elements.add(elem)
        for e in range(n_elements):
            if e not in codim_elements:
                contact_table_enabled[e * n_elements + e] = 0
        state.contact_table_mu = wp_mod.array(contact_table_mu, dtype=wp_mod.float64, device=self.device)
        state.contact_table_kappa = wp_mod.array(contact_table_kappa, dtype=wp_mod.float64, device=self.device)
        state.contact_table_enabled = wp_mod.array(contact_table_enabled, dtype=wp_mod.int32, device=self.device)
        state.n_contact_elements = n_elements

        # Build per-vertex contact_element_ids
        contact_element_ids = np.zeros(state.n_verts, dtype=np.int32)
        for m_idx in range(len(self._meshes)):
            start, end = self._body_vert_ranges[m_idx]
            contact_element_ids[start:end] = body_contact_elements[('mesh', m_idx)]
        for sm_idx in range(len(self._shell_meshes)):
            start, end = self._body_vert_ranges[shell_body_offset + sm_idx]
            contact_element_ids[start:end] = body_contact_elements[('shell', sm_idx)]
        for abd_id in range(len(self._abd_bodies)):
            info = abd_body_info_list[abd_id]
            contact_element_ids[info['mesh_start']:info['mesh_end']] = body_contact_elements[('abd', abd_id)]
            # ABD proxy verts: use element 0 (they don't participate in contact)
            contact_element_ids[info['proxy_start']:info['proxy_start']+4] = 0
        state.contact_element_ids = wp_mod.array(contact_element_ids, dtype=wp_mod.int32, device=self.device)

        # Build per-half-plane contact element ids
        hp_element_ids = []
        for hp_data in self._half_planes:
            origin, normal = hp_data[0], hp_data[1]
            hp_elem = hp_data[2] if len(hp_data) > 2 else 0
            hp_element_ids.append(hp_elem)
            state.add_half_plane(origin, normal)
        state.hp_contact_element_ids = hp_element_ids

        # Keep per_vertex_mu for backward compat (friction enable check)
        per_vertex_mu = np.zeros(state.n_verts, dtype=np.float64)
        for vi in range(state.n_verts):
            ci = contact_element_ids[vi]
            per_vertex_mu[vi] = contact_table_mu[ci * n_elements + 0]  # vs default
        state.per_vertex_mu = wp_mod.array(per_vertex_mu, dtype=wp_mod.float64, device=self.device)

        # Build per-vertex thickness for codim-IPC contact
        # FEM tet meshes: thickness = 0 (volumetric)
        # Shell meshes: thickness = shell physical thickness
        # ABD bodies: thickness = 0 (volumetric)
        # Rod meshes: thickness = rod radius
        per_vertex_thickness = np.zeros(state.n_verts, dtype=np.float64)
        for sm_idx, sm in enumerate(self._shell_meshes):
            start, end = self._body_vert_ranges[shell_body_offset + sm_idx]
            per_vertex_thickness[start:end] = sm['thickness']
        for rod_idx, rod in enumerate(getattr(self, '_rod_meshes', [])):
            body_idx = len(self._meshes) + len(self._shell_meshes) + rod_idx
            if body_idx < len(self._body_vert_ranges):
                start, end = self._body_vert_ranges[body_idx]
                per_vertex_thickness[start:end] = rod.get('thickness', 0.0)
        state.thicknesses = wp_mod.array(per_vertex_thickness, dtype=wp_mod.float64, device=self.device)

        # Process springs (explicit + from rod meshes)
        all_edges_sp = []
        all_rest_lengths_sp = []
        all_kappa_effs_sp = []

        # Rod bending data
        all_krb_hinges = []
        all_krb_rest_lengths = []
        all_krb_kappa_effs = []
        all_krb_thicknesses = []

        positions = merged['positions']

        # Explicit springs
        for sp in self._springs:
            edges = sp['edges']
            kappa_sp = sp['kappa']
            r = sp['thickness']
            for edge in edges:
                v0, v1 = edge
                L0 = float(np.linalg.norm(positions[v1] - positions[v0]))
                if L0 < 1e-20:
                    continue
                V = L0 * np.pi * r * r
                kappa_eff = kappa_sp * V * self._dt * self._dt
                all_edges_sp.append(edge)
                all_rest_lengths_sp.append(L0)
                all_kappa_effs_sp.append(kappa_eff)

        # Rod mesh springs + bending
        for m_idx, m in enumerate(self._meshes):
            rod_info = m.get('rod_info')
            if rod_info is None:
                continue
            v_start = self._body_vert_ranges[m_idx][0]
            edges_local = rod_info['edges']
            kappa_sp = rod_info['spring_kappa']
            bending_k = rod_info['bending_stiffness']
            r = rod_info['thickness']

            # Springs from rod edges
            for edge in edges_local:
                v0_g = edge[0] + v_start
                v1_g = edge[1] + v_start
                L0 = float(np.linalg.norm(positions[v1_g] - positions[v0_g]))
                if L0 < 1e-20:
                    continue
                V = L0 * np.pi * r * r
                kappa_eff = kappa_sp * V * self._dt * self._dt
                all_edges_sp.append([v0_g, v1_g])
                all_rest_lengths_sp.append(L0)
                all_kappa_effs_sp.append(kappa_eff)

            # Build bending hinges from edge pairs sharing a vertex
            from collections import defaultdict
            vert_edges = defaultdict(list)
            for v0, v1 in edges_local:
                vert_edges[v0].append(v1)
                vert_edges[v1].append(v0)

            seen_hinges = set()
            for mid_v, neighbors in vert_edges.items():
                if len(neighbors) < 2:
                    continue
                for i in range(len(neighbors)):
                    for j in range(i + 1, len(neighbors)):
                        v0_l = neighbors[i]
                        v2_l = neighbors[j]
                        key = (min(v0_l, v2_l), mid_v, max(v0_l, v2_l))
                        if key in seen_hinges:
                            continue
                        seen_hinges.add(key)

                        v0_g = v0_l + v_start
                        v1_g = mid_v + v_start
                        v2_g = v2_l + v_start
                        L0_a = float(np.linalg.norm(positions[v1_g] - positions[v0_g]))
                        L0_b = float(np.linalg.norm(positions[v2_g] - positions[v1_g]))
                        L0 = L0_a + L0_b  # total length (libuipc uses sum, not average)

                        all_krb_hinges.append([v0_g, v1_g, v2_g])
                        all_krb_rest_lengths.append(L0)
                        all_krb_kappa_effs.append(bending_k * self._dt * self._dt)
                        all_krb_thicknesses.append(r)

            # Fixed vertices from rod
            fixed_verts = rod_info.get('fixed_vertices')
            if fixed_verts is not None:
                fixed_verts = np.asarray(fixed_verts, dtype=np.int32)
                for vi_local in fixed_verts:
                    vi_global = vi_local + v_start
                    mass = float(state.masses.numpy()[vi_global])
                    state.set_constraint(vi_global, 1e8 * mass)

        if all_edges_sp:
            state.set_springs(
                np.array(all_edges_sp, dtype=np.int32),
                np.array(all_rest_lengths_sp, dtype=np.float64),
                np.array(all_kappa_effs_sp, dtype=np.float64),
            )

        if all_krb_hinges:
            state.set_rod_bending(
                np.array(all_krb_hinges, dtype=np.int32),
                np.array(all_krb_rest_lengths, dtype=np.float64),
                np.array(all_krb_kappa_effs, dtype=np.float64),
                np.array(all_krb_thicknesses, dtype=np.float64),
            )

        # ── ABD setup ──
        if self._abd_bodies:
            import warp as wp
            from ..core.types import vec3d, vec4i, mat1212d

            n_abd = len(self._abd_bodies)
            state.n_abd_bodies = n_abd
            state.abd_body_info = abd_body_info_list

            # Per-body kappa_affine: use per-body value if set, otherwise scene global
            kappa_arr = np.array([
                body.get('kappa_affine') if body.get('kappa_affine') is not None else self._abd_kappa_affine
                for body in self._abd_bodies
            ], dtype=np.float64)
            state.abd_kappa_affine = wp.array(kappa_arr, dtype=wp.float64, device=self.device)

            # particle_affine and rest_positions
            pa_np = np.concatenate(particle_affine_parts)
            rp_np = np.vstack(rest_positions_parts)
            state.particle_affine = wp.array(pa_np, dtype=wp.int32, device=self.device)
            state.abd_rest_positions = wp.array(rp_np, dtype=vec3d, device=self.device)

            # Proxy indices and volumes
            state.abd_proxy_idx = wp.array(
                np.array(abd_proxy_idx_list, dtype=np.int32), dtype=vec4i, device=self.device)
            state.abd_volumes = wp.array(
                np.array(abd_volumes_list, dtype=np.float64), dtype=wp.float64, device=self.device)

            # Hessian mass: masses with ABD mesh vert masses zeroed
            hess_mass = merged['masses'].copy()
            for info in abd_body_info_list:
                hess_mass[info['mesh_start']:info['mesh_end']] = 0.0
            state.abd_hessian_mass = wp.array(hess_mass, dtype=wp.float64, device=self.device)

            # Pre-compute proxy mass matrices using continuous volume integrals
            # (divergence theorem for trimesh, direct integration for tetmesh).
            # This matches libuipc's compute_dyadic_mass which integrates
            # rho*x*x^T over the body volume, NOT discrete vertex sums.
            proxy_mass_np = np.zeros((n_abd, 12, 12), dtype=np.float64)
            for abd_id, body in enumerate(self._abd_bodies):
                rest_pos = body['rest_positions']  # centered at COM
                density = body['density']
                surf_tris = body['surf_tris']
                tet_indices = body['tet_indices']

                if len(tet_indices) > 0:
                    m_total, m_x_bar, m_xx = self._compute_tetmesh_dyadic_mass(
                        rest_pos, tet_indices, density)
                elif len(surf_tris) > 0:
                    m_total, m_x_bar, m_xx = self._compute_trimesh_dyadic_mass(
                        rest_pos, surf_tris, density)
                else:
                    # Fallback: discrete vertex sum
                    masses_body = body['masses']
                    m_total = masses_body.sum()
                    m_x_bar = np.zeros(3, dtype=np.float64)
                    m_xx = np.zeros((3, 3), dtype=np.float64)
                    for i in range(len(rest_pos)):
                        m = masses_body[i]; r = rest_pos[i]
                        m_x_bar += m * r
                        m_xx += m * np.outer(r, r)

                M = np.zeros((12, 12), dtype=np.float64)
                for a in range(3):
                    M[a*3:(a+1)*3, a*3:(a+1)*3] = m_xx
                for a in range(3):
                    for ra in range(3):
                        M[a*3+ra, 9+a] = m_x_bar[ra]
                        M[9+a, a*3+ra] = m_x_bar[ra]
                for d in range(3):
                    M[9+d, 9+d] = m_total
                proxy_mass_np[abd_id] = M
            state.abd_proxy_mass = wp.array(
                proxy_mass_np.reshape(n_abd, 12, 12), dtype=mat1212d, device=self.device)

            # Initialize external forces buffer (4 proxy DOFs * n_abd, zero by default)
            state.abd_external_forces = wp_mod.array(
                np.zeros((n_abd * 4, 3), dtype=np.float64), dtype=vec3d, device=self.device)

            # Store per-body is_fixed flags for true DBC in the engine.
            # libuipc zeros gradient and sets Hessian=I for fixed bodies,
            # effectively removing them from the solve (dx_fixed = 0).
            abd_is_fixed_np = np.array(
                [1 if body.get('is_fixed', False) else 0
                 for body in self._abd_bodies], dtype=np.int32)
            state.abd_is_fixed = wp_mod.array(
                abd_is_fixed_np, dtype=wp_mod.int32, device=self.device)

        # ── Revolute Joints ──
        if self._revolute_joints and self._abd_bodies:
            joint_body_ids = []
            joint_rest_positions = []  # (n_joints, 4, 3): x0_bar, x1_bar (body A), x2_bar, x3_bar (body B)
            joint_kappas = []

            for jnt in self._revolute_joints:
                body_a = jnt['body_a']
                body_b = jnt['body_b']
                P0, P1 = jnt['P0'], jnt['P1']

                # Transform world-space axis points to each body's rest frame
                # In ABD: world_pos = A * rest_pos + p, where A = [a1;a2;a3]^T
                # At init: A = R (rotation), p = t + R*com
                # So rest_pos = A^{-1} * (world_pos - p) = R^T * (world_pos - p)
                # But our rest_positions are CENTERED, so:
                # rest_pos_centered = original_rest - com
                # world_pos = R * rest_pos_centered + (t + R*com) = R*(orig-com) + t + R*com = R*orig + t
                # So rest_pos_centered = R^T * (world_pos - t - R*com) = R^T * world_pos - R^T*t - com
                # More simply: rest_pos_centered = R^T * (world_pos - proxy_p)
                # where proxy_p = t + R*com at init, and R^T = A^{-1} = [a1|a2|a3] (cols)
                # At init, a_k = R[k,:], so A = R, A^{-1} = R^T

                def _world_to_rest(body_id, world_pt):
                    body = self._abd_bodies[body_id]
                    a1 = body['proxy_a1']
                    a2 = body['proxy_a2']
                    a3 = body['proxy_a3']
                    p = body['proxy_p']
                    A = np.vstack([a1, a2, a3])  # 3x3 rotation matrix
                    return np.linalg.solve(A, world_pt - p)

                x0_bar = _world_to_rest(body_a, P0)
                x1_bar = _world_to_rest(body_a, P1)
                x2_bar = _world_to_rest(body_b, P0)
                x3_bar = _world_to_rest(body_b, P1)

                joint_body_ids.append([body_a, body_b])
                joint_rest_positions.append([x0_bar, x1_bar, x2_bar, x3_bar])

                # Kappa = strength_ratio * (mass_A + mass_B)
                mass_a = self._abd_bodies[body_a]['masses'].sum()
                mass_b = self._abd_bodies[body_b]['masses'].sum()
                kappa = jnt['strength_ratio'] * (mass_a + mass_b)
                joint_kappas.append(kappa)

            state.n_revolute_joints = len(self._revolute_joints)
            state.revolute_joint_body_ids = np.array(joint_body_ids, dtype=np.int32)
            state.revolute_joint_rest_positions = np.array(joint_rest_positions, dtype=np.float64)  # (n, 4, 3)
            state.revolute_joint_kappas = np.array(joint_kappas, dtype=np.float64)
        else:
            state.n_revolute_joints = 0

        # ── Prismatic Joints ──
        if self._prismatic_joints and self._abd_bodies:
            pj_body_ids = []
            pj_rest_positions = []  # (n, 4, 3): c_bar_A, t_bar_A, c_bar_B, t_bar_B
            pj_kappas = []
            pj_axes = []  # world-space axis direction per joint

            def _world_to_rest_pj(body_id, world_pt):
                body = self._abd_bodies[body_id]
                a1 = body['proxy_a1']
                a2 = body['proxy_a2']
                a3 = body['proxy_a3']
                p = body['proxy_p']
                A = np.vstack([a1, a2, a3])
                return np.linalg.solve(A, world_pt - p)

            def _world_dir_to_rest(body_id, world_dir):
                body = self._abd_bodies[body_id]
                a1 = body['proxy_a1']
                a2 = body['proxy_a2']
                a3 = body['proxy_a3']
                A = np.vstack([a1, a2, a3])
                return np.linalg.solve(A, world_dir)

            for jnt in self._prismatic_joints:
                body_a = jnt['body_a']
                body_b = jnt['body_b']
                P0, P1 = jnt['P0'], jnt['P1']

                t_world = P1 - P0
                t_world = t_world / np.linalg.norm(t_world)

                # Rest-frame positions and directions
                c_bar_a = _world_to_rest_pj(body_a, P0)
                c_bar_b = _world_to_rest_pj(body_b, P0)
                t_bar_a = _world_dir_to_rest(body_a, t_world)
                t_bar_b = _world_dir_to_rest(body_b, t_world)

                pj_body_ids.append([body_a, body_b])
                pj_rest_positions.append([c_bar_a, t_bar_a, c_bar_b, t_bar_b])
                pj_axes.append(t_world)

                mass_a = self._abd_bodies[body_a]['masses'].sum()
                mass_b = self._abd_bodies[body_b]['masses'].sum()
                kappa = jnt['strength_ratio'] * (mass_a + mass_b)
                pj_kappas.append(kappa)

            state.n_prismatic_joints = len(self._prismatic_joints)
            state.prismatic_joint_body_ids = np.array(pj_body_ids, dtype=np.int32)
            state.prismatic_joint_rest_positions = np.array(pj_rest_positions, dtype=np.float64)
            state.prismatic_joint_kappas = np.array(pj_kappas, dtype=np.float64)
            state.prismatic_joint_axes = np.array(pj_axes, dtype=np.float64)
        else:
            state.n_prismatic_joints = 0

        # ── External Articulation Constraints ──
        if self._articulation_constraints and self._abd_bodies:
            art_list = []
            for art in self._articulation_constraints:
                joints_info = []
                for jtype, jidx in art['joints']:
                    if jtype == 'revolute':
                        body_a, body_b = self._revolute_joints[jidx]['body_a'], self._revolute_joints[jidx]['body_b']
                        # Compute bn_bar (basis for revolute DeltaTheta)
                        P0 = self._revolute_joints[jidx]['P0']
                        P1 = self._revolute_joints[jidx]['P1']
                        t = P1 - P0
                        t = t / np.linalg.norm(t)
                        n, b = _orthonormal_basis(t)
                        bn_bar_a = np.concatenate([_world_dir_to_rest(body_a, b), _world_dir_to_rest(body_a, n)])
                        bn_bar_b = np.concatenate([_world_dir_to_rest(body_b, b), _world_dir_to_rest(body_b, n)])
                        joints_info.append({
                            'type': 'revolute', 'body_a': body_a, 'body_b': body_b,
                            'L_basis': bn_bar_a, 'R_basis': bn_bar_b,
                        })
                    elif jtype == 'prismatic':
                        body_a, body_b = self._prismatic_joints[jidx]['body_a'], self._prismatic_joints[jidx]['body_b']
                        P0 = self._prismatic_joints[jidx]['P0']
                        P1 = self._prismatic_joints[jidx]['P1']
                        t = P1 - P0
                        t = t / np.linalg.norm(t)
                        ct_bar_a = np.concatenate([_world_to_rest_pj(body_a, P0), _world_dir_to_rest(body_a, t)])
                        ct_bar_b = np.concatenate([_world_to_rest_pj(body_b, P0), _world_dir_to_rest(body_b, t)])
                        joints_info.append({
                            'type': 'prismatic', 'body_a': body_a, 'body_b': body_b,
                            'L_basis': ct_bar_a, 'R_basis': ct_bar_b,
                        })
                art_list.append({
                    'joints': joints_info,
                    'mass_matrix': art['mass_matrix'].copy(),
                    'delta_theta_tilde': art['delta_theta_tilde'].copy(),
                })
            state.articulation_constraints = art_list
        else:
            state.articulation_constraints = []

        # ── External kinetic flags ──
        state.external_kinetic = np.zeros(len(self._abd_bodies), dtype=np.int32)
        for bid, enabled in self._external_kinetic.items():
            if enabled:
                state.external_kinetic[bid] = 1

        return state
