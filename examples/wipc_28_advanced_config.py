"""
libuipc Sample 28: Advanced Scene Config — ABD cube falling to ground.

Reproduces: libuipc-samples/python/28_advanced_scene_config/main.py

Setup:
- Single ABD cube (100 MPa, scaled 0.1)
- Ground half-plane at y=-0.15
- dt = 0.03, friction enabled

Expected: Small cube falls and lands on ground.
"""

import os
import sys
import numpy as np
import warp as wp

wp.init()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_ipc.engine.scene import Scene
from warp_ipc.engine.ipc_engine import IPCEngine
from warp_ipc.solver.newton import NewtonConfig
from warp_ipc.render.polyscope_gui import PolyscopeGUI

# ─── Mesh: cube.msh scaled by 0.1 ───
tetmesh_path = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data", "tetmesh")
from warp_ipc.io.mesh_loader import load_msh
pos, tets, surf_tris, surf_edges = load_msh(os.path.join(tetmesh_path, "cube.msh"))

# Scale by 0.1
pos = pos * 0.1

# ─── Scene ───
scene = Scene()
scene.set_dt(0.03)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.01,
    kappa=1e9,
    mu_friction=0.5,
)
scene.set_abd_kappa_affine(1e8)  # 100 MPa

scene.add_half_plane(
    origin=np.array([0.0, -0.15, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

scene.add_abd_body(pos, tets, surf_tris, surf_edges, density=1000.0)

state = scene.build()

config = NewtonConfig()
config.max_iter = 50
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")


# ─── Polyscope GUI ───
gui = PolyscopeGUI(scene, state, engine, ground_height=-0.15)
gui.register()
gui.set_edge_width(1)
gui.show()
