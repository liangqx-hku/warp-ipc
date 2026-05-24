"""
libuipc Sample 14 (part 1): Build Scene — construct ramp scene and save to JSON.

Reproduces: libuipc-samples/python/14_load_scene/build_scene.py

This script builds the same scene as Example 10 (ramp sliding) and saves it
to scene.json via SceneIO.save(). The companion script wipc_14_load_scene.py
loads the scene from JSON and runs the simulation.

Contact tabular (matching libuipc):
- default_element (id=0): used by ramp and ground half-planes
- element_i (id=1..8): one per cube
- Pairs: (element_i, default_element) → mu = i/7, kappa = 1e9
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_ipc.io.mesh_loader import load_obj
from warp_ipc.io.scene_io import SceneIO
from warp_ipc.engine.scene import Scene

# --- Parameters (matching libuipc Example 10) ---
N = 8
dt = 0.01
CUBE_SCALE = 0.3
CUBE_STEP = 0.5
GROUND_HEIGHT = -2.0
ROT_ANGLE_DEG = 30.0
ROT_ANGLE = ROT_ANGLE_DEG * np.pi / 180.0
DEFAULT_MU = 0.5

FRICTION_RATES = [i / (N - 1) for i in range(N)]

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
)
scene.set_abd_kappa_affine(1e8)

# --- Contact tabular ---
contact_elements = []
for i in range(N):
    elem = scene.create_contact_element(f'element_{i}')
    scene.insert_contact(elem, 0, mu=FRICTION_RATES[i], kappa=1e9)
    contact_elements.append(elem)

# --- Add 8 cubes ---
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

# --- Ramp half-plane ---
ramp_normal = R_x @ np.array([0.0, 1.0, 0.0])
ramp_origin = R_x @ np.array([0.0, 0.05, 0.0])
scene.add_half_plane(origin=ramp_origin, normal=ramp_normal)

# --- Ground half-plane ---
scene.add_half_plane(
    origin=np.array([0.0, GROUND_HEIGHT, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# --- Save scene to JSON ---
output_path = os.path.join(os.path.dirname(__file__), "scene_14.json")
SceneIO.save(scene, output_path)

print(f"Cubes: N={N}, friction rates = {FRICTION_RATES}")
for i in range(N):
    print(f"  Cube {i}: mu = {FRICTION_RATES[i]:.3f}, contact_element = {contact_elements[i]}")
