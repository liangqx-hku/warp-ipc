"""
libuipc Sample 29: Subscene — per-element-pair contact enable/disable.

Reproduces: libuipc-samples/python/29_subscene/main.py

Setup:
- Two ABD cubes (0.1 scale), left at x=-0.02, right at x=+0.02 (overlapping)
- Ground at y = -0.15
- Contact elements: default (ground), subscene_1 (left), subscene_2 (right)
- default <-> subscene_1: enabled (left cube contacts ground)
- default <-> subscene_2: enabled (right cube contacts ground)
- subscene_1 <-> subscene_2: DISABLED (cubes pass through each other)
- ABD 100 MPa, dt = 0.01, d_hat = 0.01

Key concept: subscene_tabular controls which groups of objects can contact
each other, allowing objects in different subscenes to pass through each other.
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


# --- Paths ---
trimesh_path = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data", "trimesh")

# --- Load cube mesh ---
cube_pos, cube_tris = load_obj(os.path.join(trimesh_path, "cube.obj"))
cube_pos = cube_pos * 0.1  # Scale by 0.1
print(f"Cube: {len(cube_pos)} verts, {len(cube_tris)} tris")

# --- Scene ---
scene = Scene()
scene.set_dt(0.01)
scene.set_gravity([0.0, -9.8, 0.0])

# Contact elements: default (0) = ground, subscene_1 = left, subscene_2 = right
subscene_1 = scene.create_contact_element("subscene_1")
subscene_2 = scene.create_contact_element("subscene_2")
print(f"Contact elements: default=0, subscene_1={subscene_1}, subscene_2={subscene_2}")

scene.set_contact_params(
    d_hat=0.01,
    kappa=1e9,
    mu_friction=0.0,
    mesh_contact=True,
)

# default (0) <-> subscene_1: enabled (implicit, default is enabled)
# default (0) <-> subscene_2: enabled (implicit, default is enabled)
# subscene_1 <-> subscene_2: DISABLED
scene.insert_contact(subscene_1, subscene_2, enabled=False)

# Ground at y = -0.15
scene.add_half_plane(
    origin=np.array([0.0, -0.15, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# Left cube: translated -0.02 in X (subscene_1)
left_pos = cube_pos.copy()
left_pos[:, 0] -= 0.02
scene.add_abd_trimesh(
    positions=left_pos,
    surf_tris=cube_tris,
    density=1000.0,
    kappa_affine=1e8,  # 100 MPa
    contact_element=subscene_1,
)

# Right cube: translated +0.02 in X (subscene_2)
right_pos = cube_pos.copy()
right_pos[:, 0] += 0.02
scene.add_abd_trimesh(
    positions=right_pos,
    surf_tris=cube_tris,
    density=1000.0,
    kappa_affine=1e8,  # 100 MPa
    contact_element=subscene_2,
)

state = scene.build()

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
gui.show()
