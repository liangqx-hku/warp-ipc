"""
libuipc Sample 2: Walking Cube — ABD + RotatingMotor + ground + friction.

Reproduces: libuipc-samples/python/2_walking_cube/main.py

Setup:
- ABD cube (10 MPa) at y=2, RotatingMotor around X-axis at pi rad/s
- Ground half-plane at y=0
- Friction=0.5, resistance=1 GPa
- dt = 0.02
- Motor strength = 100

Expected: Cube tumbles forward on the ground due to rotation constraint.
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
from warp_ipc.engine.rotating_motor import RotatingMotor, setup_stc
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
    mesh_contact=False,  # half-plane only
)
scene.set_abd_kappa_affine(1e7)  # 10 MPa

# Ground at y = 0
scene.add_half_plane(
    origin=np.array([0.0, 0.0, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# ABD cube at y=2
T_cube = np.eye(4, dtype=np.float64)
T_cube[1, 3] = 2.0
scene.add_abd_body(
    pos, tets, surf_tris, surf_edges,
    density=1000.0,
    transform=T_cube,
)

state = scene.build()

# ─── Create RotatingMotor ───
# Rotates around X-axis at pi rad/s, strength=100 (matching libuipc)
motor = RotatingMotor(
    state, abd_id=0,
    axis=np.array([1.0, 0.0, 0.0]),
    rot_vel=np.pi,
    strength=100.0,
)

# Finalize STC buffers (must be called after creating all motors, before IPCEngine)
setup_stc(state)

config = NewtonConfig()
config.max_iter = 50
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")

# ─── Animator callback ───
def animator(frame, state):
    motor.animate(state, state.dt)

# ─── Polyscope GUI ───
gui = PolyscopeGUI(scene, state, engine, ground_height=0.0)
gui.register()
gui.set_edge_width(1)
gui.set_animator(animator)
gui.show()
