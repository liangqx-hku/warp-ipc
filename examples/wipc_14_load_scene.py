"""
libuipc Sample 14 (part 2): Load Scene — load scene from JSON and run simulation.

Reproduces: libuipc-samples/python/14_load_scene/main.py

Loads the scene saved by wipc_14_build_scene.py and runs IPC simulation.
This demonstrates the scene serialization/deserialization workflow:
1. Build scene → save to JSON (build_scene.py)
2. Load scene from JSON → run simulation (this file)

Usage:
    python wipc_14_build_scene.py   # first: build and save scene
    python wipc_14_load_scene.py    # then: load and run
"""

import os
import sys
import numpy as np
import warp as wp

wp.init()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_ipc.io.mesh_loader import load_obj
from warp_ipc.io.scene_io import SceneIO
from warp_ipc.engine.ipc_engine import IPCEngine
from warp_ipc.solver.newton import NewtonConfig
from warp_ipc.render.polyscope_gui import PolyscopeGUI

# --- Load scene from JSON ---
scene_path = os.path.join(os.path.dirname(__file__), "scene_14.json")
if not os.path.exists(scene_path):
    print(f"Error: {scene_path} not found.")
    print("Run wipc_14_build_scene.py first to create the scene JSON.")
    sys.exit(1)

scene = SceneIO.load(scene_path)
state = scene.build()

config = NewtonConfig()
config.max_iter = 1024
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")


# --- Ramp visual mesh (rendered in polyscope, not in physics) ---
N = 8
ROT_ANGLE = 30.0 * np.pi / 180.0
R_x = np.array([
    [1, 0, 0],
    [0, np.cos(ROT_ANGLE), -np.sin(ROT_ANGLE)],
    [0, np.sin(ROT_ANGLE),  np.cos(ROT_ANGLE)],
], dtype=np.float64)

assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
trimesh_path = os.path.join(assets_dir, "trimesh")
cube_pos_raw, cube_tris_raw = load_obj(os.path.join(trimesh_path, "cube.obj"))

ramp_scale = np.array([0.5 * N, 0.1, 5.0])
ramp_pos_local = cube_pos_raw * ramp_scale[None, :]
ramp_pos_world = ramp_pos_local @ R_x.T
ramp_tris = cube_tris_raw

GROUND_HEIGHT = -2.0

# --- Polyscope GUI ---
gui = PolyscopeGUI(scene, state, engine, ground_height=GROUND_HEIGHT)
gui.register()
gui.set_edge_width(1)

import polyscope as ps
ramp_mesh = ps.register_surface_mesh("ramp", ramp_pos_world, ramp_tris)
ramp_mesh.set_color((0.6, 0.6, 0.6))
ramp_mesh.set_edge_width(1)
ramp_mesh.set_smooth_shade(True)

gui.show()
