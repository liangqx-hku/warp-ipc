"""
libuipc Sample 12: Soft Transform Constraint — ABD + STC + ground + friction.

Reproduces: libuipc-samples/python/12_soft_transform_constraint/main.py

Setup:
- Cube (cube.msh): ABD, kappa_affine=10 MPa, STC(100, 100)
- Ground at y=-2.0
- Friction: mu=0.5, kappa=1e9 (1 GPa), dt=0.02
- STC animation: translate + rotate
  - translate: 0.5 * sin(pi*t) * Y
  - rotate: pi*t around Z-axis

Expected: Cube oscillates up/down while spinning, interacts with ground via friction.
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
from warp_ipc.engine.rotating_motor import SoftTransformConstraint, setup_stc, _rotation_matrix
from warp_ipc.solver.newton import NewtonConfig
from warp_ipc.render.polyscope_gui import PolyscopeGUI

# ─── Load cube.msh ───
assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
tetmesh_path = os.path.join(assets_dir, "tetmesh")

pos, tets, surf_tris, surf_edges = load_msh(os.path.join(tetmesh_path, "cube.msh"))
print(f"Cube: {len(pos)} verts, {len(tets)} tets")

# ─── Scene ───
scene = Scene()
dt = 0.02
scene.set_dt(dt)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.01,
    kappa=1e9,  # 1 GPa
    mu_friction=0.5,
    mesh_contact=False,  # only half-plane contact
)

# Cube: ABD, kappa_affine=10 MPa
scene.add_abd_body(
    pos, tets, surf_tris, surf_edges,
    density=1000.0,
    kappa_affine=1e7,  # 10 MPa
)

# Ground at y = -2.0
ground_height = -2.0
scene.add_half_plane(
    origin=np.array([0.0, ground_height, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

state = scene.build()

# ─── Create SoftTransformConstraint for cube (abd_id=0) ───
stc = SoftTransformConstraint(
    state, abd_id=0,
    translation_strength=100.0,
    rotation_strength=100.0,
)

# Finalize STC buffers
setup_stc(state)

config = NewtonConfig()
config.max_iter = 50
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")


# ─── Animator callback ───
def animator(frame, state):
    time = state.dt * frame

    # Translation: oscillate in Y
    translation = np.array([0.0, 0.5 * np.sin(np.pi * time), 0.0])

    # Rotation: spin around Z-axis
    angle = time * np.pi
    rotation = _rotation_matrix(np.array([0.0, 0.0, 1.0]), angle)

    stc.set_target_transform(
        state,
        rotation=rotation,
        translation=translation,
    )

# ─── Polyscope GUI ───
gui = PolyscopeGUI(scene, state, engine, ground_height=ground_height)
gui.register()
gui.set_edge_width(1)
gui.set_animator(animator)
gui.show()
