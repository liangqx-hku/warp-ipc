"""
libuipc Sample 5: Walking Cube + Moving Board — ABD + RotatingMotor + STC + ground.

Reproduces: libuipc-samples/python/5_walking_cube_moving_board/main.py

Setup:
- Spinning ABD cube (cube.obj trimesh) at y=2.5, RotatingMotor(X-axis, pi rad/s, strength=100)
  kappa_affine=1e8 (100 MPa)
- Board 0: cube.msh scaled (3, 0.1, 6), at z=2, FIXED, kappa_affine=1e7 (10 MPa)
- Board 1: cube.msh scaled (3, 0.1, 6), at y=1 z=-0.5, STC(100,100), kappa_affine=1e7 (10 MPa)
- Ground half-plane at y=-1.0
- Contact: mu=0.2, kappa=1e9, d_hat=0.05, dt=0.02

Expected: Cube tumbles onto the oscillating board, interacts with friction,
eventually falls off onto the fixed board or ground.
"""

import os
import sys
import numpy as np
import warp as wp

wp.init()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_ipc.io.mesh_loader import load_msh, load_obj
from warp_ipc.engine.scene import Scene
from warp_ipc.engine.ipc_engine import IPCEngine
from warp_ipc.engine.rotating_motor import RotatingMotor, SoftTransformConstraint, setup_stc
from warp_ipc.solver.newton import NewtonConfig
from warp_ipc.render.polyscope_gui import PolyscopeGUI

# ─── Load meshes ───
assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
tetmesh_path = os.path.join(assets_dir, "tetmesh")
trimesh_path = os.path.join(assets_dir, "trimesh")

# Cube: surface-only mesh (cube.obj) — matches libuipc which uses trimesh_path/cube.obj
cube_pos, cube_tris = load_obj(os.path.join(trimesh_path, "cube.obj"))
print(f"Cube: {len(cube_pos)} verts, {len(cube_tris)} tris")

# Boards: tetrahedral mesh (cube.msh) scaled (3, 0.1, 6)
board_pos, board_tets, board_surf_tris, board_surf_edges = load_msh(
    os.path.join(tetmesh_path, "cube.msh"))
# Scale like libuipc: pre_transform.scale([3, 0.1, 6])
board_pos = board_pos * np.array([3.0, 0.1, 6.0])
print(f"Board: {len(board_pos)} verts, {len(board_tets)} tets")

# ─── Scene ───
scene = Scene()
dt = 0.02
scene.set_dt(dt)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.05,
    kappa=1e9,
    mu_friction=0.2,
    mesh_contact=True,
)

# Cube: ABD trimesh at y=2.5, kappa_affine=1e8 (100 MPa)
T_cube = np.eye(4, dtype=np.float64)
T_cube[1, 3] = 2.5
scene.add_abd_trimesh(
    cube_pos, cube_tris,
    density=1000.0,
    transform=T_cube,
    kappa_affine=1e8,
)

# Board 0: FIXED, at z=2, kappa_affine=1e7 (10 MPa)
T_board0 = np.eye(4, dtype=np.float64)
T_board0[2, 3] = 2.0  # translate z=2
scene.add_abd_body(
    board_pos, board_tets, board_surf_tris, board_surf_edges,
    density=1000.0,
    transform=T_board0,
    is_fixed=True,
    kappa_affine=1e7,
)

# Board 1: FREE, at y=1, z=-0.5, kappa_affine=1e7 (10 MPa)
T_board1 = np.eye(4, dtype=np.float64)
T_board1[1, 3] = 1.0   # y=1
T_board1[2, 3] = -0.5  # z=-0.5
scene.add_abd_body(
    board_pos, board_tets, board_surf_tris, board_surf_edges,
    density=1000.0,
    transform=T_board1,
    kappa_affine=1e7,
)

# Ground at y = -1.0
ground_height = -1.0
scene.add_half_plane(
    origin=np.array([0.0, ground_height, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

state = scene.build()

# ─── Create RotatingMotor for cube (abd_id=0, X-axis, pi rad/s) ───
motor = RotatingMotor(
    state, abd_id=0,
    axis=np.array([1.0, 0.0, 0.0]),
    rot_vel=np.pi,
    strength=100.0,
)

# ─── Create SoftTransformConstraint for board 1 (abd_id=2) ───
# Board 0 is abd_id=1 (fixed), Board 1 is abd_id=2 (free)
stc_board = SoftTransformConstraint(
    state, abd_id=2,
    translation_strength=100.0,
    rotation_strength=100.0,
)

# Finalize STC buffers
setup_stc(state)

config = NewtonConfig()
config.max_iter = 50
config.verbose = True
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")
engine._debug_ccd = True

# ─── Board 1 rest translation for oscillation ───
board1_rest_p = T_board1[:3, 3].copy()  # [0, 1, -0.5]
angular_velocity = np.pi

# ─── Animator callback ───
def animator(frame, state):
    # Rotate cube
    motor.animate(state, state.dt)

    # Oscillate board 1 in Y
    current_t = state.dt * frame
    theta = angular_velocity * current_t
    Y = np.sin(theta) * 0.4
    target_p = board1_rest_p.copy()
    target_p[1] += Y

    stc_board.set_target_transform(
        state,
        rotation=np.eye(3, dtype=np.float64),
        translation=target_p,
    )

# ─── Polyscope GUI ───
import time as _time

proxy_idx = state.abd_proxy_idx.numpy()
cube_p_idx = proxy_idx[0][3]

gui = PolyscopeGUI(scene, state, engine, ground_height=ground_height)
gui.register()
gui.set_edge_width(1)

# Wrap animator to add timing
_orig_animator = animator
def timed_animator(frame, state):
    _orig_animator(frame, state)

gui.set_animator(timed_animator)

# Override show to add per-frame diagnostics
import polyscope as ps
from polyscope import imgui

def on_update():
    if imgui.Button('run & stop'):
        gui._running = not gui._running
    imgui.SameLine()
    imgui.Text(f"Frame: {gui._frame}")
    if gui._running:
        t0 = _time.time()
        print(f"\n--- Frame {gui._frame + 1} starting ---", flush=True)
        result = engine.advance(animator=timed_animator)
        elapsed = _time.time() - t0
        pos = state.positions.numpy()
        c = pos[cube_p_idx]
        print(f"--- Frame {gui._frame + 1}: y={c[1]:+.4f} z={c[2]:+.4f} "
              f"iters={result.iterations} t={elapsed:.2f}s ---", flush=True)
        gui._frame += 1
        gui.update()

ps.set_user_callback(on_update)
ps.show()
