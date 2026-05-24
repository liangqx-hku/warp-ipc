"""
libuipc Sample 28: Advanced Scene Config — demonstrates scene configuration.

Reproduces: libuipc-samples/python/28_advanced_scene_config/main.py

Setup:
- One ABD cube (0.1 scale) falling onto ground
- dt = 0.03
- Friction enabled (mu = 0.5)
- Ground at y = -0.15
- ABD 100 MPa

Key concept: In libuipc, scene config is accessed via config API (find/view).
In warp_ipc, we use set_dt() and set_contact_params() directly.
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
scene.set_dt(0.03)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.01,
    kappa=1e9,
    mu_friction=0.5,  # friction enabled
)

# Ground at y = -0.15
scene.add_half_plane(
    origin=np.array([0.0, -0.15, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# One ABD cube at origin
scene.add_abd_trimesh(
    positions=cube_pos.copy(),
    surf_tris=cube_tris,
    density=1000.0,
    kappa_affine=1e8,  # 100 MPa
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
