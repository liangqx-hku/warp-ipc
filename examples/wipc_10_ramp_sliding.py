"""
libuipc Sample 10: Ramp Sliding — ABD cubes with per-pair friction on tilted ramp.

Reproduces: libuipc-samples/python/10_ramp_sliding/main.py

Setup:
- 8 ABD cubes (0.3 scale) placed on a 30-degree tilted ramp
- Each cube has a different friction coefficient: mu_i = i/7 (0 to 1)
- Cubes with low mu slide; cubes with high mu grip the ramp
- Ramp: cube.obj scaled (4, 0.1, 5), rotated 30 deg around X, fixed ABD body
- Ground: half-plane at y=-2
- dt=0.01, d_hat=0.01, kappa=1e9, kappa_affine=1e8

Contact tabular (matching libuipc):
- default_element (id=0): used by ramp body and ground half-plane
- element_i (id=1..8): one per cube
- Pairs: (element_i, default_element) → mu = i/7, kappa = 1e9

Expected: Cubes with low friction slide down, cubes with high friction stay put.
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

# --- Parameters (matching libuipc Example 10) ---
N = 8
dt = 0.01
CUBE_SCALE = 0.3
CUBE_STEP = 0.5
GROUND_HEIGHT = -2.0
ROT_ANGLE_DEG = 30.0
ROT_ANGLE = ROT_ANGLE_DEG * np.pi / 180.0
DEFAULT_MU = 0.5  # default friction rate

# Per-cube friction: friction_rate_i = i / (N-1)
FRICTION_RATES = [i / (N - 1) for i in range(N)]

# 30 deg rotation around X
R_x = np.array([
    [1, 0, 0],
    [0, np.cos(ROT_ANGLE), -np.sin(ROT_ANGLE)],
    [0, np.sin(ROT_ANGLE),  np.cos(ROT_ANGLE)],
], dtype=np.float64)

# --- Load cube mesh ---
assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
trimesh_path = os.path.join(assets_dir, "trimesh")

cube_pos_raw, cube_tris_raw = load_obj(os.path.join(trimesh_path, "cube.obj"))

# --- Scene ---
scene = Scene()
scene.set_dt(dt)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.01,
    kappa=1e9,
    mu_friction=DEFAULT_MU,
    mesh_contact=True,
    eps_velocity=0.01,
)
scene.set_abd_kappa_affine(1e8)

# --- Contact tabular (matching libuipc) ---
# default_element = 0 (built-in), used by ramp and ground
contact_elements = []
for i in range(N):
    elem = scene.create_contact_element(f'element_{i}')
    scene.insert_contact(elem, 0, mu=FRICTION_RATES[i], kappa=1e9)
    contact_elements.append(elem)

# --- Add 8 cubes with per-element contact ---
cube_pos_scaled = cube_pos_raw * CUBE_SCALE

start_x = -CUBE_STEP * (N - 1) / 2.0
for i in range(N):
    T_final = np.eye(4, dtype=np.float64)
    T_final[:3, :3] = R_x
    T_final[:3, 3] = np.array([start_x + i * CUBE_STEP, 1.0, -0.7])

    scene.add_abd_trimesh(
        cube_pos_scaled.copy(), cube_tris_raw.copy(),
        density=1000.0,
        transform=T_final,
        contact_element=contact_elements[i],
    )

print(f"Cubes: N={N}, friction rates = {FRICTION_RATES}")

# --- Ramp: fixed ABD mesh body (matching libuipc) ---
# cube.obj scaled (0.5*N, 0.1, 5), rotated 30 deg around X, fixed
ramp_scale = np.array([0.5 * N, 0.1, 5.0])
ramp_pos_local = cube_pos_raw * ramp_scale[None, :]
T_ramp = np.eye(4, dtype=np.float64)
T_ramp[:3, :3] = R_x
scene.add_abd_trimesh(
    ramp_pos_local.copy(), cube_tris_raw.copy(),
    density=1000.0,
    transform=T_ramp,
    is_fixed=True,
    contact_element=0,  # default element
)

# --- Ground half-plane at y=-2 (default_element=0) ---
scene.add_half_plane(
    origin=np.array([0.0, GROUND_HEIGHT, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

state = scene.build()

config = NewtonConfig()
config.max_iter = 1024  # libuipc default
config.verbose = False
engine = IPCEngine(state, newton_config=config)

# Print friction info
for i in range(N):
    print(f"  Cube {i}: mu = {FRICTION_RATES[i]:.3f}")

# --- Polyscope GUI ---
# Ramp is now a physics body (fixed ABD mesh), rendered automatically by GUI
gui = PolyscopeGUI(scene, state, engine, ground_height=GROUND_HEIGHT)
gui.register()
gui.set_edge_width(1)

gui.show()
