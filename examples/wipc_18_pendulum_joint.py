"""
libuipc Sample 18: Pendulum Joint

Reproduces: libuipc-samples/python/18_pendulum_joint/main.py

An arm connected to a fixed pin by a revolute (hinge) joint.
A RotatingMotor gives the arm a small rotational kick for 2 frames,
then releases it to swing freely as a pendulum.

Bodies:
  - Arm: ABD body, scaled 0.5, at origin
  - Pin: ABD body, scaled 0.5, at y=-1, FIXED

Joint: Z-axis at (0, -1, +-1), connecting pin to arm

Motor: axis=Z, rot_vel=-0.2*pi rad/s, strength=100
  - Frame 1-2: motor active (constrained rotation)
  - Frame 3+: motor released, arm swings freely

Parameters: dt=0.01, d_hat=0.001, kappa_affine=100MPa, NO contact.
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

# --- Parameters ---
DT = 0.01
KAPPA_AFFINE = 100e6   # 100 MPa
MOTOR_STRENGTH = 100.0
MOTOR_AXIS = np.array([0.0, 0.0, 1.0])
MOTOR_ROT_VEL = -0.2 * np.pi

# --- Load meshes ---
assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
trimesh_path = os.path.join(assets_dir, "trimesh", "pendulum")

arm_pos_raw, arm_tris_raw = load_obj(os.path.join(trimesh_path, "arm.obj"))
pin_pos_raw, pin_tris_raw = load_obj(os.path.join(trimesh_path, "pin-short.obj"))

# Scale by 0.5
arm_pos = arm_pos_raw * 0.5
pin_pos = pin_pos_raw * 0.5

# --- Scene ---
scene = Scene()
scene.set_dt(DT)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.001,
    kappa=1e9,
    mu_friction=0.0,
)
scene.set_abd_kappa_affine(KAPPA_AFFINE)

# Arm: at origin
T_arm = np.eye(4, dtype=np.float64)
arm_id = scene.add_abd_trimesh(
    arm_pos.copy(), arm_tris_raw.copy(),
    density=1000.0, transform=T_arm,
)

# Pin: at y=-1, FIXED
T_pin = np.eye(4, dtype=np.float64)
T_pin[1, 3] = -1.0
pin_id = scene.add_abd_trimesh(
    pin_pos.copy(), pin_tris_raw.copy(),
    density=1000.0, transform=T_pin, is_fixed=True,
)

# Revolute joint: pin ↔ arm, axis along Z at y=-1
scene.add_revolute_joint(
    body_a=pin_id, body_b=arm_id,
    axis_points=np.array([[0.0, -1.0, -1.0], [0.0, -1.0, 1.0]]),
    strength_ratio=100.0,
)

# --- Build ---
state = scene.build()

# --- Motor on arm ---
motor = RotatingMotor(state, abd_id=arm_id,
                      axis=MOTOR_AXIS, rot_vel=MOTOR_ROT_VEL,
                      strength=MOTOR_STRENGTH)
setup_stc(state)

# --- Engine ---
config = NewtonConfig()
config.max_iter = 1024
config.verbose = False
engine = IPCEngine(state, newton_config=config)

# --- Animator ---
def animator(frame, state):
    if frame <= 2:
        # Motor active: animate rotation
        motor.animate(state, DT)
    elif frame == 3:
        # Release: disable motor constraint
        motor.disable(state)

print(f"Pendulum Joint: arm (id={arm_id}) + pin (id={pin_id}, fixed)")
print(f"  Motor: axis={MOTOR_AXIS}, rot_vel={MOTOR_ROT_VEL:.4f} rad/s, strength={MOTOR_STRENGTH}")
print(f"  Motor active frames: 1-2, released at frame 3")
print(f"  kappa_affine={KAPPA_AFFINE:.0e}")

# --- Polyscope GUI ---
gui = PolyscopeGUI(scene, state, engine, ground_height=-5.0)
gui.register()
gui.set_edge_width(1)
gui.set_animator(animator)
gui.show()
