"""
libuipc Sample 9: Pendulum — ABD + RotatingMotor (timed) + mesh-mesh contact.

Reproduces: libuipc-samples/python/9_pendulum/main.py

Setup:
- Arm: arm.obj (pre-scaled 0.5x) with RotatingMotor(Z-axis, -0.2*pi rad/s, strength=100)
  Motor is active only for first 1 frame, then released.
- Pin: pin-short.obj (pre-scaled 0.5x), fixed, at y=-1
- Gravity: y=-9.8, no friction
- d_hat=0.001, kappa=1e9, dt=0.01
- kappa_affine = 100 MPa for both

Expected: Arm starts rotating, motor releases after 1 frame,
arm swings as pendulum around the fixed pin via contact.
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

# ─── Load meshes (pre-scaled 0.5x) ───
assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
trimesh_path = os.path.join(assets_dir, "trimesh", "pendulum")

arm_pos, arm_tris = load_obj(os.path.join(trimesh_path, "arm.obj"))
pin_pos, pin_tris = load_obj(os.path.join(trimesh_path, "pin-short.obj"))

# Apply pre-transform: scale 0.5
arm_pos = arm_pos * 0.5
pin_pos = pin_pos * 0.5

print(f"Arm: {len(arm_pos)} verts, {len(arm_tris)} tris")
print(f"Pin: {len(pin_pos)} verts, {len(pin_tris)} tris")

# ─── Scene ───
scene = Scene()
dt = 0.01
scene.set_dt(dt)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.001,
    kappa=1e9,
    mu_friction=0.0,  # no friction
    mesh_contact=True,
)
scene.set_abd_kappa_affine(1e8)  # 100 MPa

# Arm: ABD, RotatingMotor(Z-axis, -0.2*pi rad/s)
scene.add_abd_trimesh(arm_pos, arm_tris, density=1000.0)

# Pin: ABD, fixed, at y=-1
T_pin = np.eye(4, dtype=np.float64)
T_pin[1, 3] = -1.0
scene.add_abd_trimesh(pin_pos, pin_tris, density=1000.0, transform=T_pin, is_fixed=True)

state = scene.build()

# ─── Create RotatingMotor for arm (abd_id=0, Z-axis, -0.2*pi rad/s) ───
motor = RotatingMotor(
    state, abd_id=0,
    axis=np.array([0.0, 0.0, 1.0]),
    rot_vel=-0.2 * np.pi,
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

# ─── Animator: motor active only for frame <= 1 ───
motor_active = True

def animator(frame, state):
    global motor_active
    if frame <= 1:
        motor.animate(state, state.dt)
        motor_active = True
    else:
        if motor_active:
            # Disable STC for the arm by zeroing its STC mass
            stc_mass_np = state.abd_stc_mass.numpy()
            stc_mass_np[0] = np.zeros((12, 12), dtype=np.float64)
            import warp as wp
            from warp_ipc.core.types import mat1212d
            state.abd_stc_mass = wp.array(stc_mass_np, dtype=mat1212d, device=state.device)
            motor_active = False

# ─── Polyscope GUI ───
gui = PolyscopeGUI(scene, state, engine, ground_height=-5.0)
gui.register()
gui.set_edge_width(1)
gui.set_animator(animator)
gui.show()
