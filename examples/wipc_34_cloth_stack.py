"""
libuipc Sample 34: Cloth Stack

Reproduces: libuipc-samples/python/34_cloth_stack/main.py

Setup:
- 4 cloth layers stacked vertically (gravity along -Y):
  - cloth_large:  grid80x80, scale=0.5, height=0.10, bending=10.0
  - cloth_mid:    grid40x40, scale=0.3, height=0.14, bending=40.0
  - cloth_small:  grid20x20, scale=0.2, height=0.16, bending=40.0
  - cloth_tiny:   grid10x10, scale=0.1, height=0.18, bending=40.0
  All: BWS (60 kPa, nu=0.49), DSB, density=200, thickness=0.001
- 16 fixed ABD cubes (4x4 grid), cube_size=0.05, height=0.025
- Ground plane at y=-0.001
- dt=0.01, d_hat=0.001, friction=0.02, kappa_contact=10 MPa

Coordinate mapping: libuipc uses Z-up gravity, warp_ipc uses Y-up.
We swap Y<->Z so gravity(-Y) corresponds to original gravity(-Z).

Key concepts:
  - Multi-layer cloth self-collision with BSR PCG solver
  - Fixed ABD obstacles as collision geometry
  - Large vertex count (~8800 cloth verts + 1500 ABD verts)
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

# --- Parameters (matching libuipc Example 34) ---
DT = 0.01
D_HAT = 0.001
KAPPA_CONTACT = 10e6       # 10 MPa (contact_tabular default_model)
MU_FRICTION = 0.02
GROUND_HEIGHT = -0.001

# Cloth material
CLOTH_E = 60e3             # 60 kPa
CLOTH_NU = 0.49
CLOTH_DENSITY = 200.0
CLOTH_THICKNESS = 0.001

# ABD cube
CUBE_SIZE = 0.05
CUBE_KAPPA_AFFINE = 100e6  # 100 MPa
CUBE_HEIGHT = 0.02501      # slightly above ground

# --- Asset paths ---
assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
trimesh_path = os.path.join(assets_dir, "trimesh")


def apply_cloth_transform(positions, scale, translate_xz, height):
    """Apply libuipc-style transform to grid mesh, then swap Y<->Z.

    Original grid: x in [-0.5,0.5], y=0, z in [-0.5,0.5] (XZ plane).
    libuipc transform: scale -> rotate(pi/2, X) -> translate(tx,ty,tz).
      rotate(pi/2, X): y'=-z, z'=y -> grid becomes XY plane, z=0.
    Then translate: x+=tx, y+=ty, z+=tz (tz = height in Z-up).

    We map to Y-up by swapping Y<->Z at the end.
    """
    pos = positions.copy()
    # Scale
    pos *= scale
    # Rotate pi/2 around X: (x, y, z) -> (x, -z, y)
    new_y = -pos[:, 2].copy()
    new_z = pos[:, 1].copy()
    pos[:, 1] = new_y
    pos[:, 2] = new_z
    # Translate in libuipc Z-up coords: (tx, ty, height)
    tx, ty = translate_xz
    pos[:, 0] += tx
    pos[:, 1] += ty
    pos[:, 2] += height
    # Swap Y<->Z: libuipc Z-up -> warp_ipc Y-up
    pos[:, [1, 2]] = pos[:, [2, 1]]
    return pos


# --- Scene ---
scene = Scene()
scene.set_dt(DT)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=D_HAT,
    kappa=KAPPA_CONTACT,
    mu_friction=MU_FRICTION,
    mesh_contact=True,
)

# --- Cloth layers ---
cloth_configs = [
    ("cloth_large", "grid80x80.obj", 0.5, (0.5, 0.0), 0.10, 10.0),
    ("cloth_mid",   "grid40x40.obj", 0.3, (0.5, 0.0), 0.14, 40.0),
    ("cloth_small", "grid20x20.obj", 0.2, (0.5, 0.0), 0.16, 40.0),
    ("cloth_tiny",  "grid10x10.obj", 0.1, (0.5, 0.0), 0.18, 40.0),
]

total_cloth_verts = 0
for name, mesh_file, scale, translate_xz, height, bending in cloth_configs:
    pos_raw, tris_raw = load_obj(os.path.join(trimesh_path, mesh_file))
    pos = apply_cloth_transform(pos_raw, scale, translate_xz, height)
    scene.add_shell_mesh(
        positions=pos,
        triangles=tris_raw,
        youngs_modulus=CLOTH_E,
        poissons_ratio=CLOTH_NU,
        density=CLOTH_DENSITY,
        thickness=CLOTH_THICKNESS,
        bending_stiffness=bending,
    )
    total_cloth_verts += len(pos)
    print(f"{name}: {len(pos)} verts, {len(tris_raw)} tris, "
          f"y=[{pos[:,1].min():.3f}, {pos[:,1].max():.3f}]")

# --- Fixed ABD cubes (4x4 grid) ---
cube_pos_raw, cube_tris_raw = load_obj(os.path.join(trimesh_path, "cube.obj"))
cube_pos_scaled = cube_pos_raw * CUBE_SIZE

grid_spacing = 0.15
n_cubes = 0
for i in range(4):
    for j in range(4):
        # libuipc Z-up: x=(i+1.7)*spacing, y=(j-1.5)*spacing, z=cube_height
        x = (i + 1.7) * grid_spacing
        y = (j - 1.5) * grid_spacing
        z_up = CUBE_HEIGHT
        # Swap Y<->Z for warp_ipc Y-up convention
        T = np.eye(4, dtype=np.float64)
        T[0, 3] = x
        T[1, 3] = z_up   # libuipc Z -> warp_ipc Y
        T[2, 3] = y       # libuipc Y -> warp_ipc Z
        scene.add_abd_trimesh(
            cube_pos_scaled.copy(), cube_tris_raw.copy(),
            density=1000.0,
            transform=T,
            is_fixed=True,
            kappa_affine=CUBE_KAPPA_AFFINE,
        )
        n_cubes += 1

print(f"\nTotal cloth: {total_cloth_verts} verts")
print(f"Fixed cubes: {n_cubes}")

# --- Ground plane ---
scene.add_half_plane(
    origin=np.array([0.0, GROUND_HEIGHT, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# --- Build ---
state = scene.build()

# --- Engine ---
config = NewtonConfig()
config.max_iter = 1024
config.velocity_tol = 0.5
config.transrate_tol = 10.0
config.verbose = True
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")

print(f"\nTotal vertices: {state.n_verts}")
print(f"Shell tris: {state.n_shell_tris}, Hinges: {state.n_hinges}")
print(f"ABD bodies: {state.n_abd_bodies}")

# --- Headless or GUI ---
headless = "--headless" in sys.argv
if headless:
    import time
    n_frames = 10
    if len(sys.argv) > sys.argv.index("--headless") + 1:
        n_frames = int(sys.argv[sys.argv.index("--headless") + 1])
    print(f"\n--- Running {n_frames} frames headless ---")
    t0 = time.time()
    for frame in range(1, n_frames + 1):
        tf = time.perf_counter()
        result = engine.advance()
        tf1 = time.perf_counter()
        print(f"Frame {frame:3d}: Newton {result.iterations:2d} it, "
              f"{(tf1-tf)*1000:.0f}ms", flush=True)
    elapsed = time.time() - t0
    print(f"\nTotal: {elapsed:.1f}s, {elapsed/n_frames:.2f}s/frame")
else:
    gui = PolyscopeGUI(scene, state, engine, ground_height=GROUND_HEIGHT)
    gui.register()
    gui.set_edge_width(1)
    gui.show()
