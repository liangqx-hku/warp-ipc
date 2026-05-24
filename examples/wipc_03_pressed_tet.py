"""
libuipc Sample 3: Periodically Pressed Tetrahedron.

Reproduces: libuipc-samples/python/3_periodically_pressed_tetrahedron/main.py

Setup:
- Single FEM tet (SNH, E=0.1 MPa, nu=0.49)
- SPC on vertex 0 with strength=100, periodically pushed down
- Ground half-plane at y=-0.5
- Friction=0.1, resistance=1e9
- dt = 0.02

Expected: Tet deforms as vertex 0 oscillates up/down.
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

# ─── Mesh: same regular tetrahedron as libuipc ───
Vs = np.array([
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [-np.sqrt(3) / 2, 0.0, -0.5],
    [np.sqrt(3) / 2, 0.0, -0.5],
], dtype=np.float64)
Ts = np.array([[0, 1, 2, 3]], dtype=np.int32)
surf_tris, surf_edges = _extract_surface(Ts, len(Vs))

# ─── Scene ───
dt = 0.02
scene = Scene()
scene.set_dt(dt)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.01,
    kappa=1e9,
    mu_friction=0.1,
)

# Ground at y = -0.5
scene.add_half_plane(
    origin=np.array([0.0, -0.5, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# FEM tet: SNH, E=0.1 MPa = 1e5 Pa, nu=0.49
scene.add_tet_mesh(
    Vs, Ts, surf_tris, surf_edges,
    youngs_modulus=0.1e6,
    poissons_ratio=0.49,
    density=1000.0,
)

state = scene.build()
rest_positions = state.get_positions_numpy().copy()

config = NewtonConfig()
config.max_iter = 50
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")

# ─── Animator: SPC on vertex 0, oscillating ───
def animator(frame, sim_state):
    t = dt * frame
    theta = np.pi * t
    y_offset = -np.sin(theta)

    target_pos = rest_positions[0].copy()
    target_pos[1] += y_offset

    sim_state.set_kinematic_targets(
        vertex_indices=np.array([0], dtype=np.int32),
        target_positions=target_pos.reshape(1, 3),
        strength=100.0,
    )

# ─── Polyscope GUI ───
gui = PolyscopeGUI(scene, state, engine, ground_height=-0.5)
gui.set_animator(animator)
gui.register()
gui.set_edge_width(1)
gui.show()
