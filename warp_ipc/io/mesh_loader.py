"""
Mesh I/O for loading tetrahedral and surface meshes.

Supports .msh (Gmsh) and .obj formats, plus programmatic primitives.
"""

import numpy as np
from typing import Tuple, Optional
from ..core.types import WP_FLOAT


def load_msh(filename: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a Gmsh .msh tetrahedral mesh file via meshio.

    Returns:
        positions: (n_verts, 3) float64
        tet_indices: (n_tets, 4) int32
        surf_tris: (n_surf_tris, 3) int32
        surf_edges: (n_surf_edges, 2) int32
    """
    import meshio
    mesh = meshio.read(filename)
    positions = mesh.points.astype(np.float64)
    tets = mesh.cells_dict["tetra"].astype(np.int32)
    surf_tris, surf_edges = _extract_surface(tets, len(positions), positions)
    return positions, tets, surf_tris, surf_edges


def load_obj(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load .obj mesh file (triangles and quads).

    Quads are automatically triangulated into 2 triangles each.

    Returns:
        positions: (n_verts, 3) float64
        triangles: (n_tris, 3) int32
    """
    verts = []
    faces = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == 'v':
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == 'f':
                # OBJ is 1-indexed, handle v/vt/vn format
                idx = [int(p.split('/')[0]) - 1 for p in parts[1:]]
                if len(idx) == 3:
                    faces.append(idx)
                elif len(idx) >= 4:
                    # Fan triangulation for quads and n-gons
                    for i in range(1, len(idx) - 1):
                        faces.append([idx[0], idx[i], idx[i + 1]])
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32)


def create_single_tet() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a single regular tetrahedron for testing.

    Returns:
        positions: (4, 3) float64
        tet_indices: (1, 4) int32
        surf_tris: (4, 3) int32
        surf_edges: (6, 2) int32
    """
    # Regular tetrahedron centered at origin
    a = 1.0 / np.sqrt(3.0)
    positions = np.array([
        [a, a, a],
        [a, -a, -a],
        [-a, a, -a],
        [-a, -a, a],
    ], dtype=np.float64)

    tet_indices = np.array([[0, 1, 2, 3]], dtype=np.int32)

    # 4 triangular faces (outward-facing)
    surf_tris = np.array([
        [0, 2, 1],
        [0, 1, 3],
        [0, 3, 2],
        [1, 2, 3],
    ], dtype=np.int32)

    # 6 edges
    surf_edges = np.array([
        [0, 1], [0, 2], [0, 3],
        [1, 2], [1, 3], [2, 3],
    ], dtype=np.int32)

    return positions, tet_indices, surf_tris, surf_edges


def create_beam_tet(
    nx: int = 2, ny: int = 2, nz: int = 2,
    lx: float = 1.0, ly: float = 1.0, lz: float = 1.0,
    origin: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a tetrahedral beam mesh via subdivision of hexahedral grid.

    Each hex cell is divided into 5 tetrahedra.

    Returns:
        positions: (n_verts, 3)
        tet_indices: (n_tets, 4)
        surf_tris: (n_surf_tris, 3)
        surf_edges: (n_surf_edges, 2)
    """
    if origin is None:
        origin = np.zeros(3)

    # Generate grid vertices
    verts = []
    for iz in range(nz + 1):
        for iy in range(ny + 1):
            for ix in range(nx + 1):
                x = origin[0] + ix * lx / nx
                y = origin[1] + iy * ly / ny
                z = origin[2] + iz * lz / nz
                verts.append([x, y, z])
    positions = np.array(verts, dtype=np.float64)

    def vid(ix, iy, iz):
        return iz * (ny + 1) * (nx + 1) + iy * (nx + 1) + ix

    # Tetrahedralize each hex into 5 tets
    tets = []
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                v = [
                    vid(ix, iy, iz),         # 0
                    vid(ix + 1, iy, iz),     # 1
                    vid(ix, iy + 1, iz),     # 2
                    vid(ix + 1, iy + 1, iz), # 3
                    vid(ix, iy, iz + 1),     # 4
                    vid(ix + 1, iy, iz + 1), # 5
                    vid(ix, iy + 1, iz + 1), # 6
                    vid(ix + 1, iy + 1, iz + 1), # 7
                ]
                # 5-tet decomposition
                tets.append([v[0], v[1], v[3], v[5]])
                tets.append([v[0], v[3], v[2], v[6]])
                tets.append([v[0], v[5], v[4], v[6]])
                tets.append([v[5], v[3], v[7], v[6]])
                tets.append([v[0], v[3], v[5], v[6]])

    tet_indices = np.array(tets, dtype=np.int32)

    # Extract surface triangles and edges
    surf_tris, surf_edges = _extract_surface(tet_indices, len(positions), positions)

    return positions, tet_indices, surf_tris, surf_edges


def _extract_surface(
    tet_indices: np.ndarray, n_verts: int,
    positions: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract surface triangles and edges from tet mesh.

    Surface triangles are oriented with outward-facing normals when positions
    are provided.  For each boundary face the opposite (interior) vertex of
    the owning tet is used to determine the outward direction.

    Reference: Umi_Simulation extract_surface_fallback()
    """
    # For each face, store {sorted_key: (count, original_face, opposite_vertex)}
    face_info: dict = {}
    for tet in tet_indices:
        # 4 faces per tet: face vertices + opposite vertex
        faces_with_opp = [
            ([tet[0], tet[1], tet[2]], tet[3]),
            ([tet[0], tet[1], tet[3]], tet[2]),
            ([tet[0], tet[2], tet[3]], tet[1]),
            ([tet[1], tet[2], tet[3]], tet[0]),
        ]
        for face, opp in faces_with_opp:
            key = tuple(sorted(face))
            if key not in face_info:
                face_info[key] = {'count': 0, 'face': face, 'opposite': opp}
            face_info[key]['count'] += 1

    # Surface faces appear exactly once
    surface_faces = []
    for key, info in face_info.items():
        if info['count'] != 1:
            continue
        face = list(info['face'])
        if positions is not None:
            # Orient outward: normal should point away from opposite vertex
            v0, v1, v2 = positions[face[0]], positions[face[1]], positions[face[2]]
            v_opp = positions[info['opposite']]
            normal = np.cross(v1 - v0, v2 - v0)
            if np.dot(normal, v_opp - (v0 + v1 + v2) / 3.0) > 0:
                face = [face[0], face[2], face[1]]
        surface_faces.append(face)

    surf_tris = np.array(surface_faces, dtype=np.int32) if surface_faces else np.zeros((0, 3), dtype=np.int32)

    # Extract unique edges from surface triangles
    edge_set = set()
    for tri in surf_tris:
        for i in range(3):
            e = tuple(sorted([int(tri[i]), int(tri[(i + 1) % 3])]))
            edge_set.add(e)
    surf_edges = np.array(sorted(edge_set), dtype=np.int32) if edge_set else np.zeros((0, 2), dtype=np.int32)

    return surf_tris, surf_edges


def extract_surface_verts(surf_tris: np.ndarray) -> np.ndarray:
    """Extract unique surface vertex indices."""
    return np.unique(surf_tris.flatten()).astype(np.int32)
