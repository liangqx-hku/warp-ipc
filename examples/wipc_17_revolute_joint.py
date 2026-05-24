"""
libuipc Sample 17: Affine Body Revolute Joint

Reproduces: libuipc-samples/python/17_affine_body_revolute_joint/main.py

3 ABD flat plates connected by revolute (hinge) joints:
  - Left (x=-1.2): free, connected to mid
  - Mid (x=0): FIXED, connected to left and right
  - Right (x=1.2): free, connected to mid

Joint axes (world-space):
  - Joint 0 (left-mid): (-0.6, 0, -1) to (-0.6, 0, 1) — Z-axis at x=-0.6
  - Joint 1 (mid-right): (0.6, 0, -1) to (0.6, 0, 1) — Z-axis at x=0.6

Parameters: dt=0.01, d_hat=0.01, kappa=1GPa, kappa_affine=100MPa,
            ABRJ strength_ratio=100, NO friction.
Ground at y=-1.1.

Expected: Left and right plates swing like a pendulum on hinges.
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

# --- Parameters ---
DT = 0.01
GROUND_HEIGHT = -1.1
SCALE = np.array([0.9, 0.04, 0.6])
KAPPA_CONTACT = 1e9     # 1 GPa
KAPPA_AFFINE = 100e6    # 100 MPa
ABRJ_STRENGTH = 100.0   # strength_ratio for revolute joint

# --- Load mesh ---
assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
trimesh_path = os.path.join(assets_dir, "trimesh")
cube_pos_raw, cube_tris_raw = load_obj(os.path.join(trimesh_path, "cube.obj"))

# Scale to flat plate
cube_pos_scaled = cube_pos_raw * SCALE[None, :]

# --- Scene ---
scene = Scene()
scene.set_dt(DT)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.01,
    kappa=KAPPA_CONTACT,
    mu_friction=0.0,  # no friction
    mesh_contact=True,  # ABD body-body contact (libuipc default)
)
scene.set_abd_kappa_affine(KAPPA_AFFINE)

# --- Add 3 bodies ---
# Left: translated to x=-1.2
T_left = np.eye(4, dtype=np.float64)
T_left[0, 3] = -1.2
left_id = scene.add_abd_trimesh(
    cube_pos_scaled.copy(), cube_tris_raw.copy(),
    density=1000.0, transform=T_left,
)

# Mid: at origin, FIXED
T_mid = np.eye(4, dtype=np.float64)
mid_id = scene.add_abd_trimesh(
    cube_pos_scaled.copy(), cube_tris_raw.copy(),
    density=1000.0, transform=T_mid, is_fixed=True,
)

# Right: translated to x=1.2
T_right = np.eye(4, dtype=np.float64)
T_right[0, 3] = 1.2
right_id = scene.add_abd_trimesh(
    cube_pos_scaled.copy(), cube_tris_raw.copy(),
    density=1000.0, transform=T_right,
)

# --- Revolute joints ---
# Joint 0: left ↔ mid, axis at x=-0.6 along Z
scene.add_revolute_joint(
    body_a=left_id, body_b=mid_id,
    axis_points=np.array([[-0.6, 0, -1], [-0.6, 0, 1]]),
    strength_ratio=ABRJ_STRENGTH,
)

# Joint 1: mid ↔ right, axis at x=0.6 along Z
scene.add_revolute_joint(
    body_a=mid_id, body_b=right_id,
    axis_points=np.array([[0.6, 0, -1], [0.6, 0, 1]]),
    strength_ratio=ABRJ_STRENGTH,
)

# --- Ground ---
scene.add_half_plane(
    origin=np.array([0.0, GROUND_HEIGHT, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# --- Build and run ---
state = scene.build()

config = NewtonConfig()
config.max_iter = 1024
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")

print(f"Revolute Joint: 3 bodies, 2 joints")
print(f"  Left (id={left_id}), Mid (id={mid_id}, fixed), Right (id={right_id})")
print(f"  ABRJ strength_ratio={ABRJ_STRENGTH}")
print(f"  kappa_affine={KAPPA_AFFINE:.0e}, kappa_contact={KAPPA_CONTACT:.0e}")
print(f"  n_revolute_joints={state.n_revolute_joints}")

# --- Polyscope GUI ---
gui = PolyscopeGUI(scene, state, engine, ground_height=GROUND_HEIGHT)
gui.register()
gui.set_edge_width(1)
gui.show()
