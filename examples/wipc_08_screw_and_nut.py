"""
libuipc Sample 8: Screw and Nut — ABD + RotatingMotor + mesh-mesh contact.

Reproduces: libuipc-samples/python/8_screw_and_nut/main.py

Setup:
- Screw: screw-big-2.obj with RotatingMotor(Y-axis, -pi rad/s, strength=100)
- Nut: nut-big-2.obj (fixed)
- No gravity, no friction, d_hat=0.02, kappa=1e9, dt=0.005
- kappa_affine = 100 MPa for both

Expected: Screw rotates and threads through the nut via contact.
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
from warp_ipc.engine.rotating_motor import RotatingMotor, setup_stc
from warp_ipc.solver.newton import NewtonConfig
from warp_ipc.render.polyscope_gui import PolyscopeGUI

# ─── Load meshes ───
assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
trimesh_path = os.path.join(assets_dir, "trimesh", "screw-and-nut")

screw_pos, screw_tris = load_obj(os.path.join(trimesh_path, "screw-big-2.obj"))
nut_pos, nut_tris = load_obj(os.path.join(trimesh_path, "nut-big-2.obj"))

print(f"Screw: {len(screw_pos)} verts, {len(screw_tris)} tris")
print(f"Nut:   {len(nut_pos)} verts, {len(nut_tris)} tris")

# ─── Scene ───
scene = Scene()
dt = 0.005
scene.set_dt(dt)
scene.set_gravity([0.0, 0.0, 0.0])  # no gravity
scene.set_contact_params(
    d_hat=0.02,
    kappa=1e9,
    mu_friction=0.0,  # no friction
    mesh_contact=True,
)
scene.set_abd_kappa_affine(1e8)  # 100 MPa

# Screw: ABD, RotatingMotor(Y-axis, -pi rad/s)
scene.add_abd_trimesh(screw_pos, screw_tris, density=1000.0)

# Nut: ABD, fixed
scene.add_abd_trimesh(nut_pos, nut_tris, density=1000.0, is_fixed=True)

state = scene.build()

# ─── Create RotatingMotor for screw (abd_id=0, Y-axis, -pi rad/s) ───
motor = RotatingMotor(
    state, abd_id=0,
    axis=np.array([0.0, 1.0, 0.0]),
    rot_vel=-np.pi,
    strength=100.0,
)
setup_stc(state)

config = NewtonConfig()
config.max_iter = 50
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")

print(f"PT: {engine._n_pt_candidates}, EE: {engine._n_ee_candidates}, "
      f"PE: {engine._n_pe_candidates}, PP: {engine._n_pp_candidates}")

# ─── Animator ───
def animator(frame, state):
    motor.animate(state, state.dt)

# ─── Polyscope GUI ───
gui = PolyscopeGUI(scene, state, engine, ground_height=-5.0)
gui.register()
gui.set_edge_width(1)
gui.set_animator(animator)
gui.show()
