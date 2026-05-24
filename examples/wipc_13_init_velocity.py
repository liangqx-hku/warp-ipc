"""
libuipc Sample 13: Initial Velocity — ABD + FEM cubes with z-velocity.

Reproduces: libuipc-samples/python/13_init_velocity/main.py

Setup:
- ABD cube at x=1.1, initial velocity = [0, 0, 1] m/s (10 MPa)
- FEM cube at origin, initial velocity = [0, 0, 1] m/s (SNH default)
- Ground half-plane at y=-2
- Friction=0.5, resistance=1 GPa
- dt = 0.02

Expected: Both cubes slide along z-axis while falling under gravity.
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
    mesh_contact=True,  # enable mesh-mesh contact between cubes
)
scene.set_abd_kappa_affine(1e7)  # 10 MPa

# Ground at y = -2
scene.add_half_plane(
    origin=np.array([0.0, -2.0, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# ABD cube at x=1.1, velocity=[0,0,1]
T_abd = np.eye(4, dtype=np.float64)
T_abd[0, 3] = 1.1
scene.add_abd_body(
    pos, tets, surf_tris, surf_edges,
    density=1000.0,
    transform=T_abd,
    velocity=np.array([0.0, 0.0, 1.0]),
)

# FEM cube at origin, velocity=[0,0,1]
scene.add_tet_mesh(
    pos, tets, surf_tris, surf_edges,
    youngs_modulus=1.2e5,  # SNH default (120 kPa)
    poissons_ratio=0.49,
    density=1000.0,
    velocity=np.array([0.0, 0.0, 1.0]),
)

state = scene.build()

config = NewtonConfig()
config.max_iter = 1024  # libuipc default
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")

# ─── Polyscope GUI ───
gui = PolyscopeGUI(scene, state, engine, ground_height=-2.0)
gui.register()
gui.set_edge_width(1)
gui.show()
