"""
libuipc Sample 23: Kirchhoff Rod Bending — 6 rods with increasing bending stiffness.

Reproduces: libuipc-samples/python/23_kirchoff_rod_bending/main.py

Setup:
- 6 rods, each 8 vertices along z-axis (spacing 0.03), offset in x by 0.04
- First 2 vertices of each rod are fixed
- HookeanSpring: kappa = 40 kPa, thickness = 0.01
- KirchhoffRodBending: stiffness = (i+1) * 1e5 for rod i
- Ground at y = -0.1
- Friction = 0.05, resistance = 1 GPa
- dt = 0.01

Expected: Rods droop under gravity, stiffer rods droop less.
"""

import os
import sys
import numpy as np
import warp as wp

wp.init()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_ipc.engine.scene import Scene
from warp_ipc.engine.ipc_engine import IPCEngine
from warp_ipc.solver.newton import NewtonConfig
from warp_ipc.render.polyscope_gui import PolyscopeGUI

# --- Rod geometry ---
n = 8
Vs_base = np.zeros((n, 3), dtype=np.float64)
for i in range(n):
    Vs_base[i, 2] = i * 0.03  # z-spacing
Vs_base[:, 1] += 0.1  # move up a bit

Es = np.zeros((n - 1, 2), dtype=np.int32)
for i in range(n - 1):
    Es[i] = [i, i + 1]

# --- Scene ---
scene = Scene()
scene.set_dt(0.01)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.01,
    kappa=1e9,
    mu_friction=0.05,
)

# Ground at y = -0.1
ground_height = -0.1
scene.add_half_plane(
    origin=np.array([0.0, ground_height, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# Add 6 rods with increasing bending stiffness
n_rods = 6
for i in range(n_rods):
    Vs = Vs_base.copy()
    Vs[:, 0] += (i + 1) * 0.04  # offset in x
    scene.add_rod_mesh(
        positions=Vs,
        edges=Es,
        spring_kappa=40.0e3,       # 40 kPa (HookeanSpring stiffness)
        bending_stiffness=(i + 1) * 1e5,  # increasing bending stiffness
        density=1000.0,
        thickness=0.01,
        fixed_vertices=np.array([0, 1]),  # fix first 2 vertices
    )

state = scene.build()

config = NewtonConfig()
config.max_iter = 1024
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")

print(f"Rods: {n_rods}, {n} verts each, {n-1} edges each")
print(f"Springs: {state.n_springs}, KRB hinges: {state.n_krb_hinges}")

# --- Polyscope GUI ---
gui = PolyscopeGUI(scene, state, engine, ground_height=ground_height)
gui.register()
gui.set_edge_width(1)
gui.show()
