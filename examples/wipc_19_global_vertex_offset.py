"""
libuipc Sample 19: Global Vertex Offset — ABD + FEM cubes with z-velocity.

Reproduces: libuipc-samples/python/19_global_vertex_offset/main.py

Setup:
- ABD cube at x=1.1, initial velocity = [0, 0, 1] m/s (10 MPa)
- FEM cube at origin, initial velocity = [0, 0, 1] m/s (SNH default)
- Ground half-plane at y=-2
- Friction=0.5, resistance=1 GPa
- dt = 0.02

Same physics as Sample 13 (init_velocity). The libuipc version demonstrates
the global_vertex_offset metadata feature; here we just simulate the same scene.
"""

import os
import sys
import numpy as np
import warp as wp

wp.init()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_ipc.io.mesh_loader import load_msh
from warp_ipc.engine.scene import Scene
from warp_ipc.engine.ipc_engine import IPCEngine
from warp_ipc.solver.newton import NewtonConfig
from warp_ipc.render.polyscope_gui import PolyscopeGUI

# ─── Load cube.msh ───
assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
tetmesh_path = os.path.join(assets_dir, "tetmesh")

pos, tets, surf_tris, surf_edges = load_msh(os.path.join(tetmesh_path, "cube.msh"))
print(f"Cube: {len(pos)} verts, {len(tets)} tets")

# ─── Scene ───
scene = Scene()
scene.set_dt(0.02)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.01,
    kappa=1e9,
    mu_friction=0.5,
    mesh_contact=True,
)
scene.set_abd_kappa_affine(1e7)  # 10 MPa

# Ground at y = -2
ground_height = -2.0
scene.add_half_plane(
    origin=np.array([0.0, ground_height, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# ABD cube at x=1.1, velocity=[0,0,1], kappa_affine = 10 MPa
T_abd = np.eye(4, dtype=np.float64)
T_abd[0, 3] = 1.1
scene.add_abd_body(
    pos, tets, surf_tris, surf_edges,
    density=1000.0,
    transform=T_abd,
    velocity=np.array([0.0, 0.0, 1.0]),
    kappa_affine=10e6,  # 10 MPa
)

# FEM cube at origin, velocity=[0,0,1]
scene.add_tet_mesh(
    pos, tets, surf_tris, surf_edges,
    youngs_modulus=1e5,  # SNH default
    poissons_ratio=0.49,
    density=1000.0,
    velocity=np.array([0.0, 0.0, 1.0]),
)

state = scene.build()

# Build body info for display (matching libuipc's global_vertex_offset metadata)
body_names = ['ABD cube', 'FEM cube', 'ground']
body_vert_ranges = scene._body_vert_ranges
for i, (start, end) in enumerate(body_vert_ranges):
    print(f"Body {i} ({body_names[i] if i < len(body_names) else '?'}): "
          f"global vertex offset = {start}, n_verts = {end - start}")

config = NewtonConfig()
config.max_iter = 1024
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")

# ─── Polyscope GUI with vertex offset display ───
def vertex_offset_ui():
    from polyscope import imgui
    for i, (start, end) in enumerate(body_vert_ranges):
        name = body_names[i] if i < len(body_names) else f'body_{i}'
        imgui.Text(f"[{name}] Global Vertex Offset: {start}, n_verts: {end - start}")

gui = PolyscopeGUI(scene, state, engine, ground_height=ground_height)
gui.register()
gui.set_edge_width(1)
gui.set_callback(vertex_offset_ui)
gui.show()
