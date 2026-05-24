"""
libuipc Sample 35: Mesh Check

Reproduces: libuipc-samples/python/35_mesh_check/main.py

Checks if a triangle mesh is valid for AffineBodyConstitution:
- 2D (triangle) meshes must be closed (no open/boundary edges)
- An open edge is one shared by only 1 triangle (boundary)
- A closed edge is shared by exactly 2 triangles (manifold)

The example loads bad_abd_mesh.obj (a cube missing one face) and
visualizes the mesh with open edges highlighted in red.

Key concepts:
  - Open edge detection for mesh quality validation
  - Polyscope visualization of mesh defects
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_ipc.io.mesh_loader import load_obj


# --- Mesh checking utilities ---

def extract_edges(triangles):
    """Extract unique edges from triangle mesh.

    Returns:
        edges: (n_edges, 2) int32, sorted vertex pairs
    """
    edge_set = set()
    for tri in triangles:
        for i in range(3):
            e = tuple(sorted([int(tri[i]), int(tri[(i + 1) % 3])]))
            edge_set.add(e)
    return np.array(sorted(edge_set), dtype=np.int32)


def label_open_edges(triangles, edges):
    """Label each edge as open (1) or closed (0).

    An edge is open if it belongs to only 1 triangle (boundary edge).
    An edge is closed if it belongs to exactly 2 triangles (manifold interior).

    Args:
        triangles: (n_tris, 3) int32
        edges: (n_edges, 2) int32

    Returns:
        is_open: (n_edges,) int32, 1 for open, 0 for closed
    """
    # Count how many triangles each edge belongs to
    edge_count = {}
    for tri in triangles:
        for i in range(3):
            e = tuple(sorted([int(tri[i]), int(tri[(i + 1) % 3])]))
            edge_count[e] = edge_count.get(e, 0) + 1

    # Build edge-to-index map
    edge_to_idx = {}
    for idx, edge in enumerate(edges):
        key = (int(edge[0]), int(edge[1]))
        edge_to_idx[key] = idx

    # Label edges
    is_open = np.ones(len(edges), dtype=np.int32)  # default: open
    for edge_key, count in edge_count.items():
        if count >= 3:
            print(f"WARNING: Edge {edge_key} shared by {count} triangles (non-manifold)")
        if edge_key in edge_to_idx:
            idx = edge_to_idx[edge_key]
            is_open[idx] = 1 if count == 1 else 0

    return is_open


def check_abd_mesh(positions, triangles):
    """Check if a triangle mesh is valid for AffineBodyConstitution.

    Returns:
        is_valid: bool
        edges: (n_edges, 2) int32
        is_open: (n_edges,) int32
        open_count: int
    """
    edges = extract_edges(triangles)
    is_open = label_open_edges(triangles, edges)
    open_count = int(np.sum(is_open))

    print(f"Mesh: {len(positions)} vertices, {len(triangles)} triangles, {len(edges)} edges")

    if open_count > 0:
        print(f"FAILED: Mesh has {open_count} open edges (must be 0 for ABD)")
        is_valid = False
    else:
        print(f"PASSED: Mesh is closed (all edges shared by 2 triangles)")
        is_valid = True

    return is_valid, edges, is_open, open_count


def visualize_mesh_check(positions, triangles, edges, is_open):
    """Visualize mesh with open edges highlighted in red using Polyscope."""
    import polyscope as ps

    if not ps.is_initialized():
        ps.init()

    # Register base mesh (semi-transparent)
    ps_mesh = ps.register_surface_mesh(
        "Affine Body Mesh",
        positions.astype(np.float32),
        triangles,
    )
    ps_mesh.set_transparency(0.7)

    # Extract open edges
    open_mask = is_open > 0
    open_edges = edges[open_mask]

    if len(open_edges) > 0:
        # Remap vertices to only include those used by open edges
        used_verts = np.unique(open_edges.flatten())
        remap = {int(old): new for new, old in enumerate(used_verts)}
        open_pos = positions[used_verts].astype(np.float32)
        remapped_edges = np.array(
            [[remap[int(e[0])], remap[int(e[1])]] for e in open_edges],
            dtype=np.int32,
        )

        # Register open edges as red curve network
        ps_edges = ps.register_curve_network(
            "Open Edges",
            open_pos,
            remapped_edges,
            radius=None,
            color=[1.0, 0.0, 0.0],
        )
        ps_edges.set_enabled(True)
        print(f"Visualizing {len(open_edges)} open edges in red")
    else:
        print("No open edges to visualize")

    ps.show()


# --- Main ---

assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
trimesh_path = os.path.join(assets_dir, "trimesh")
mesh_path = os.path.join(trimesh_path, "bad_abd_mesh.obj")

print(f"Loading mesh: {mesh_path}")
positions, triangles = load_obj(mesh_path)

is_valid, edges, is_open, open_count = check_abd_mesh(positions, triangles)

if is_valid:
    print("\nMesh check passed!")
else:
    print(f"\nMesh check failed! {open_count} open edges detected.")
    print("See visualization for details.")
    visualize_mesh_check(positions, triangles, edges, is_open)
