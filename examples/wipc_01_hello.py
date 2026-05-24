"""
libuipc Sample 1: Hello libuipc — Two ABD tetrahedra with gravity.

Reproduces: libuipc-samples/python/1_hello_libuipc/main.py

Setup:
- Two regular tetrahedra (ABD, 100 MPa stiffness)
- Upper tet at y=+1.5, free to fall
- Lower tet at origin, fixed
- Gravity = [0, -9.8, 0]
- Contact: friction=0.5, resistance=1e9 (1 GPa)
- Ground half-plane at y=-2
- dt = 0.02

Expected: Upper tet falls under gravity, contacts lower tet and ground.
"""

import os
import sys
import numpy as np
import warp as wp

wp.init()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_ipc.io.mesh_loader import _extract_surface
from warp_ipc.engine.scene import Scene
from warp_ipc.engine.ipc_engine import IPCEngine
from warp_ipc.solver.newton import NewtonConfig
from warp_ipc.render.polyscope_gui import PolyscopeGUI

# ─── Mesh: regular tetrahedron (matching libuipc sample 1) ───
Vs = np.array([
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [-np.sqrt(3) / 2, 0.0, -0.5],
    [np.sqrt(3) / 2, 0.0, -0.5],
], dtype=np.float64)
Ts = np.array([[0, 1, 2, 3]], dtype=np.int32)
surf_tris, surf_edges = _extract_surface(Ts, len(Vs))

# ─── Scene setup ───
scene = Scene()
scene.set_dt(0.02)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.01,
    kappa=1e9,
    mu_friction=0.5,
    mesh_contact=True,
)
scene.set_abd_kappa_affine(1e8)  # 100 MPa (matching libuipc)

# Ground half-plane at y = -2
scene.add_half_plane(
    origin=np.array([0.0, -2.0, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# Upper tet: translate y = +1.5
T_upper = np.eye(4, dtype=np.float64)
T_upper[1, 3] = 1.5
scene.add_abd_body(Vs, Ts, surf_tris, surf_edges,
                   density=1000.0, transform=T_upper)

# Lower tet: at origin, fixed
scene.add_abd_body(Vs, Ts, surf_tris, surf_edges,
                   density=1000.0, is_fixed=True)

state = scene.build()

# Newton config
config = NewtonConfig()
config.max_iter = 50
config.verbose = False

# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")

# ─── Polyscope GUI ───
gui = PolyscopeGUI(scene, state, engine, ground_height=-2.0)
gui.register()
gui.set_edge_width(1)
gui.show()
