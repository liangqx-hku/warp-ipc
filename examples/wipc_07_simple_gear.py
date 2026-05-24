"""
libuipc Sample 7: Simple Gear — ABD + RotatingMotor + mesh-mesh contact.

Reproduces: libuipc-samples/python/7_simple_gear/main.py

Setup:
- Gear: gear.obj with RotatingMotor(Z-axis, pi rad/s, strength=100)
  - Pre-rotated 90° around X axis
- Pin: pin.obj (fixed)
- Rail: rail.obj at y=-1.3 (free, driven by gear contact)
- Rail guard: rail-guard.obj at y=-1.3 (fixed, prevents rail from sliding off)
- Ground at y=-1.5
- No friction, d_hat=0.01, kappa=1e9, dt=0.01

Expected: Gear rotates and pushes the rail through contact.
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

# ─── Load gear meshes ───
assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
trimesh_path = os.path.join(assets_dir, "trimesh", "gear0")

# Pre-transform: rotate 90° around X
R_x90 = np.array([
    [1, 0, 0],
    [0, 0, -1],
    [0, 1, 0],
], dtype=np.float64)
T_prerot = np.eye(4, dtype=np.float64)
T_prerot[:3, :3] = R_x90

def load_and_rotate(name):
    pos, tris = load_obj(os.path.join(trimesh_path, name))
    # Apply pre-rotation
    pos = pos @ R_x90.T
    return pos, tris

gear_pos, gear_tris = load_and_rotate("gear.obj")
pin_pos, pin_tris = load_and_rotate("pin.obj")
rail_pos, rail_tris = load_and_rotate("rail.obj")
guard_pos, guard_tris = load_and_rotate("rail-guard.obj")

print(f"Gear: {len(gear_pos)} verts, {len(gear_tris)} tris")
print(f"Pin:  {len(pin_pos)} verts, {len(pin_tris)} tris")
print(f"Rail: {len(rail_pos)} verts, {len(rail_tris)} tris")
print(f"Guard: {len(guard_pos)} verts, {len(guard_tris)} tris")

# ─── Scene ───
scene = Scene()
dt = 0.01
scene.set_dt(dt)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.01,
    kappa=1e9,
    mu_friction=0.0,  # no friction
    mesh_contact=True,
)
scene.set_abd_kappa_affine(1e8)  # 100 MPa

# Gear: ABD, RotatingMotor(Z-axis, pi rad/s)
scene.add_abd_trimesh(gear_pos, gear_tris, density=1000.0)

# Pin: ABD, fixed
scene.add_abd_trimesh(pin_pos, pin_tris, density=1000.0, is_fixed=True)

# Rail: ABD, free, at y=-1.3
T_rail = np.eye(4, dtype=np.float64)
T_rail[1, 3] = -1.3
scene.add_abd_trimesh(rail_pos, rail_tris, density=1000.0, transform=T_rail)

# Rail guard: ABD, fixed, at y=-1.3
scene.add_abd_trimesh(guard_pos, guard_tris, density=1000.0, transform=T_rail, is_fixed=True)

# Ground at y = -1.5
ground_height = -1.5
scene.add_half_plane(
    origin=np.array([0.0, ground_height, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

state = scene.build()

# ─── Create RotatingMotor for gear (abd_id=0, Z-axis) ───
motor = RotatingMotor(
    state, abd_id=0,
    axis=np.array([0.0, 0.0, 1.0]),
    rot_vel=np.pi,
    strength=100.0,
)
setup_stc(state)

config = NewtonConfig()
config.max_iter = 50
config.velocity_tol = 0.1   # Match libuipc default (was 0.05)
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")


print(f"PT: {engine._n_pt_candidates}, EE: {engine._n_ee_candidates}, "
      f"PE: {engine._n_pe_candidates}, PP: {engine._n_pp_candidates}")

# ─── Animator ───
def animator(frame, state):
    motor.animate(state, state.dt)

# ─── Polyscope GUI ───
gui = PolyscopeGUI(scene, state, engine, ground_height=ground_height)
gui.register()
gui.set_edge_width(1)
gui.set_animator(animator)
gui.show()
