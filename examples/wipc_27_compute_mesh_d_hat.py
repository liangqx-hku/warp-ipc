"""
libuipc Sample 27: Compute Mesh d_hat — automatic contact distance from mesh resolution.

Reproduces: libuipc-samples/python/27_compute_mesh_d_hat/main.py

Setup:
- Two ABD cubes (0.1 scale), upper translated +0.2 in Y
- Upper cube: d_hat computed from minimum surface edge length (dynamic)
- Lower cube: d_hat manually set to 0.01
- Scene default d_hat = 1 (very large), per-mesh d_hat overrides it
- Ground at y = -0.15
- ABD 100 MPa, dt = 0.01

Key concept: compute_mesh_d_hat() finds the minimum surface edge length
of a mesh and uses it as d_hat, ensuring contact detection resolution
matches mesh resolution. Per-vertex d_hat allows different meshes to have
different contact thresholds; pair d_hat = average of two primitives' d_hats.
"""

import os
import sys
import numpy as np
import warp as wp

wp.init()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_ipc.io.mesh_loader import load_obj
from warp_ipc.engine.scene import Scene
from warp_ipc.engine.ipc_engine import IPCEngine
from warp_ipc.solver.newton import NewtonConfig
from warp_ipc.render.polyscope_gui import PolyscopeGUI


def compute_mesh_d_hat(positions, triangles, max_d_hat=1.0):
    """Compute d_hat from minimum surface edge length.

    Matches libuipc: geometry/compute_mesh_d_hat.cpp
    d_hat = min(min_edge_length, max_d_hat)

    Args:
        positions: (N, 3) vertex positions
        triangles: (M, 3) triangle indices
        max_d_hat: upper bound for d_hat

    Returns:
        d_hat: float
    """
    min_sq = max_d_hat * max_d_hat
    # Extract unique edges from triangles
    for tri in triangles:
        for i in range(3):
            v0, v1 = tri[i], tri[(i + 1) % 3]
            d = positions[v1] - positions[v0]
            sq = float(np.dot(d, d))
            if sq < min_sq:
                min_sq = sq
    return np.sqrt(min_sq)


# --- Paths ---
trimesh_path = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data", "trimesh")

# --- Load cube mesh ---
cube_pos, cube_tris = load_obj(os.path.join(trimesh_path, "cube.obj"))
# Scale by 0.1 (matching libuipc Transform.scale(0.10))
cube_pos = cube_pos * 0.1
print(f"Cube: {len(cube_pos)} verts, {len(cube_tris)} tris")

# --- Compute d_hat from mesh resolution ---
default_d_hat = 1.0  # Very large, matching libuipc config
upper_d_hat = compute_mesh_d_hat(cube_pos, cube_tris, max_d_hat=default_d_hat)
lower_d_hat = 0.01
print(f"Upper d_hat (from mesh): {upper_d_hat:.6f}")
print(f"Lower d_hat (manual):    {lower_d_hat:.6f}")

# --- Extract surface edges ---
edge_set = set()
for tri in cube_tris:
    for i in range(3):
        e = tuple(sorted([int(tri[i]), int(tri[(i + 1) % 3])]))
        edge_set.add(e)
cube_edges = np.array(list(edge_set), dtype=np.int32)

# --- Scene ---
scene = Scene()
scene.set_dt(0.01)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=default_d_hat,  # Scene default, overridden per-body
    kappa=1e9,
    mu_friction=0.5,
    mesh_contact=True,  # Enable mesh-mesh contact between ABD bodies
)

# Ground at y = -0.15
scene.add_half_plane(
    origin=np.array([0.0, -0.15, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# Upper cube: translated +0.2 in Y, d_hat from mesh resolution
upper_pos = cube_pos.copy()
upper_pos[:, 1] += 0.2
scene.add_abd_trimesh(
    positions=upper_pos,
    surf_tris=cube_tris,
    density=1000.0,
    kappa_affine=1e8,  # 100 MPa, matching libuipc
    d_hat=upper_d_hat,
)

# Lower cube: at origin, d_hat = 0.01 (NOT fixed — matching libuipc)
scene.add_abd_trimesh(
    positions=cube_pos.copy(),
    surf_tris=cube_tris,
    density=1000.0,
    kappa_affine=1e8,  # 100 MPa, matching libuipc
    d_hat=lower_d_hat,
)

state = scene.build()

print(f"d_hat_max (for broad phase): {state.d_hat_max:.6f}")
print(f"Per-vertex d_hats: {state.d_hats.numpy()}")

# --- Engine ---
config = NewtonConfig()
config.max_iter = 1024
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")


# --- Polyscope GUI ---
gui = PolyscopeGUI(scene, state, engine, ground_height=-0.15)
gui.register()
gui.set_edge_width(1)


def info_overlay():
    """Display d_hat info in the GUI, matching libuipc's imgui overlay."""
    from polyscope import imgui
    imgui.Text(f"Upper d_hat: {upper_d_hat:.6f} <- Compute From Mesh Resolution")
    imgui.Text(f"Lower d_hat: {lower_d_hat:.6f} <- Manually Set to 0.01")


gui.set_callback(info_overlay)
gui.show()
