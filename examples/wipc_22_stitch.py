"""
libuipc Sample 22: Soft Vertex Stitch — ABD (fixed) + FEM stitched.

Reproduces: libuipc-samples/python/22_soft_vertex_stitch/main.py

Setup:
- ABD cube at x=1.05, y=1.05, FIXED (10 MPa)
- FEM cube at origin (SNH default)
- Stitch: ABD vertex 4 ↔ FEM vertex 1
- Ground half-plane at y=-2
- Friction=0.5, resistance=1 GPa
- dt = 0.02

Expected: FEM cube hangs from fixed ABD cube via stitch.
"""

import os
import sys
import numpy as np
import warp as wp

wp.init()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_ipc.io.mesh_loader import load_msh
from warp_ipc.engine.scene import Scene
from warp_ipc.engine.ipc_engine import IPCEngine
from warp_ipc.solver.newton import NewtonConfig
from warp_ipc.render.polyscope_gui import PolyscopeGUI

# ─── Load cube.msh ───
assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
tetmesh_path = os.path.join(assets_dir, "tetmesh")

pos, tets, surf_tris, surf_edges = load_msh(os.path.join(tetmesh_path, "cube.msh"))
print(f"Cube: {len(pos)} verts, {len(tets)} tets")

# ─── Scene ───
scene = Scene()
scene.set_dt(0.02)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.01,
    kappa=1e9,
    mu_friction=0.5,
    mesh_contact=True,
)
scene.set_abd_kappa_affine(1e7)  # 10 MPa

# Ground at y = -2
scene.add_half_plane(
    origin=np.array([0.0, -2.0, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# ABD cube at x=1.05, y=1.05, FIXED
T_abd = np.eye(4, dtype=np.float64)
T_abd[0, 3] = 1.05
T_abd[1, 3] = 1.05
abd_id = scene.add_abd_body(
    pos, tets, surf_tris, surf_edges,
    density=1000.0,
    transform=T_abd,
    is_fixed=True,
)

# FEM cube at origin
fem_vert_offset = 0  # FEM mesh is added first in global vertex array
scene.add_tet_mesh(
    pos, tets, surf_tris, surf_edges,
    youngs_modulus=1e5,
    poissons_ratio=0.49,
    density=1000.0,
)

state = scene.build()

# ─── Stitch: ABD vertex 4 ↔ FEM vertex 1 ───
# In libuipc: stitch_Vs = [[4, 1]] (abd_geo_slot vert 4, fem_geo_slot vert 1)
# In warp_ipc: need global indices
# FEM mesh: verts 0..n_fem-1 (added first)
# ABD mesh: proxies at n_fem..n_fem+3, mesh at n_fem+4..n_fem+4+n_abd-1
n_fem_verts = len(pos)
abd_info = state.abd_body_info[0]
abd_mesh_start = abd_info['mesh_start']

# libuipc stitch: ABD local vert 4 = global abd_mesh_start + 4
# libuipc stitch: FEM local vert 1 = global 1
stitch_edges = np.array([[abd_mesh_start + 4, 1]], dtype=np.int32)

# Stitch stiffness: libuipc default kappa=1e6, energy scaled by dt^2 in libuipc.
# warp_ipc stitch kernel uses E = 0.5 * kappa_eff * ||x_i - x_j||^2 (no dt^2 in kernel)
# So kappa_eff = kappa * dt^2 = 1e6 * 0.02^2 = 400.0
dt = 0.02
stitch_kappas = np.array([1e6 * dt * dt], dtype=np.float64)
state.set_stitches(stitch_edges, stitch_kappas)

config = NewtonConfig()
config.max_iter = 1024
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")

# ─── Polyscope GUI ───
gui = PolyscopeGUI(scene, state, engine, ground_height=-2.0)
gui.register()
gui.set_edge_width(1)
gui.show()
