"""
libuipc Sample 11: Bunny + Cloth — BWS membrane + DSB bending on a cloth sheet
falling onto a fixed ABD bunny.

Reproduces: libuipc-samples/python/11_bunny_cloth/main.py

Setup:
- Cloth: grid20x20.obj scaled 2x, positions += 1.0
  BWS (StrainLimitingBaraffWitkinShell) with E=5 MPa, nu=0.4
  DSB (DiscreteShellBending) with kappa_bend=0.006
  density=200 kg/m^3, thickness=0.001 m
- Bunny: bunny0.msh translated by (1, 0, 1), ABD fixed, 100 MPa
- dt=0.01, d_hat=0.001, ground at y=-1

Expected: Cloth drapes over the fixed bunny under gravity.
"""

import os
import sys
import numpy as np
import warp as wp

wp.init()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_ipc.io.mesh_loader import load_obj, load_msh
from warp_ipc.engine.scene import Scene
from warp_ipc.engine.ipc_engine import IPCEngine
from warp_ipc.solver.newton import NewtonConfig
from warp_ipc.render.polyscope_gui import PolyscopeGUI

# --- Parameters (matching libuipc Example 11) ---
dt = 0.01
D_HAT = 0.001
GROUND_HEIGHT = -1.0

# Cloth material
CLOTH_E = 5e6       # 5 MPa
CLOTH_NU = 0.4
CLOTH_DENSITY = 200.0
CLOTH_THICKNESS = 0.001
CLOTH_KAPPA_BEND = 0.006

# Bunny material
BUNNY_E_PA = 100e6  # 100 MPa

# --- Load meshes ---
assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
trimesh_path = os.path.join(assets_dir, "trimesh")
tetmesh_path = os.path.join(assets_dir, "tetmesh")

# Cloth: grid20x20.obj scaled 2x, translated +1 in all directions
cloth_pos, cloth_tris = load_obj(os.path.join(trimesh_path, "grid20x20.obj"))
cloth_pos = cloth_pos * 2.0   # scale 2x
cloth_pos += 1.0              # translate +1 in all directions

# Bunny: bunny0.msh translated by (1, 0, 1)
bunny_pos, bunny_tets, bunny_surf_tris, bunny_surf_edges = load_msh(
    os.path.join(tetmesh_path, "bunny0.msh"))
bunny_pos[:, 0] += 1.0  # +X
bunny_pos[:, 2] += 1.0  # +Z

print(f"Cloth: {len(cloth_pos)} verts, {len(cloth_tris)} tris")
print(f"Bunny: {len(bunny_pos)} verts, {len(bunny_surf_tris)} surf tris")

# --- Scene ---
scene = Scene()
scene.set_dt(dt)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=D_HAT,
    kappa=1e9,        # libuipc default init_kappa = 1 GPa
    mu_friction=0.5,  # libuipc default friction_rate = 0.5 (contact_tabular.cpp:41)
    mesh_contact=True,
)

# Add cloth (shell mesh with BWS + DSB)
scene.add_shell_mesh(
    cloth_pos, cloth_tris,
    youngs_modulus=CLOTH_E,
    poissons_ratio=CLOTH_NU,
    density=CLOTH_DENSITY,
    thickness=CLOTH_THICKNESS,
    bending_stiffness=CLOTH_KAPPA_BEND,
)

# Add bunny (ABD, fixed)
scene.add_abd_trimesh(
    bunny_pos, bunny_surf_tris,
    density=1000.0,
    is_fixed=True,
)

# No ground half-plane (libuipc example doesn't have one;
# ps.set_ground_plane_height is only for rendering)

state = scene.build()

config = NewtonConfig()
config.max_iter = 1024
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")

print(f"Total vertices: {state.n_verts}")
print(f"Shell tris: {state.n_shell_tris}, Hinges: {state.n_hinges}")
print(f"ABD bodies: {state.n_abd_bodies}")

# --- Headless or GUI ---
headless = "--headless" in sys.argv
if headless:
    n_frames = int(sys.argv[sys.argv.index("--headless") + 1]) if len(sys.argv) > sys.argv.index("--headless") + 1 else 10
    print(f"\n--- Running {n_frames} frames headless ---")
    import time
    t0 = time.time()
    for frame in range(1, n_frames + 1):
        result = engine.advance()
        pos = state.get_positions_numpy()
        # Report cloth vertex y-range
        cloth_n = len(cloth_pos)
        cloth_y = pos[:cloth_n, 1]
        print(f"Frame {frame:3d}: Newton {result.iterations:2d} it, "
              f"cloth y=[{cloth_y.min():.4f}, {cloth_y.max():.4f}]")
    elapsed = time.time() - t0
    print(f"\nTotal: {elapsed:.1f}s, {elapsed/n_frames:.2f}s/frame")
else:
    gui = PolyscopeGUI(scene, state, engine, ground_height=GROUND_HEIGHT)
    gui.register()
    gui.set_edge_width(1)
    gui.show()
