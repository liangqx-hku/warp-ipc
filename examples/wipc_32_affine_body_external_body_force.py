"""
libuipc Sample 32: Affine Body External Body Force — apply time-varying forces to ABD.

Reproduces: libuipc-samples/python/32_affine_body_external_body_force/main.py

Setup:
- One ABD cube (0.2 scale) at y=0.2
- No gravity, no contact
- External rotating force in XZ plane: f = 10 * [-cos(theta), 0, cos(theta)]
- ABD 1e8 stiffness, dt = 0.005

Key concept: AffineBodyExternalBodyForce applies a 12-DOF force vector
[f_a1(3), f_a2(3), f_a3(3), f_p(3)] to ABD proxy DOFs each frame.
Only f_p (translation force) is used here; f_a* (affine column forces) are zero.
The force direction rotates over time, creating orbital motion.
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


# --- Paths ---
tetmesh_path = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data", "tetmesh")

# --- Load cube mesh ---
cube_pos, cube_tets, cube_surf_tris, cube_surf_edges = load_msh(
    os.path.join(tetmesh_path, "cube.msh"))
cube_pos = cube_pos * 0.2  # Scale by 0.2
print(f"Cube: {len(cube_pos)} verts, {len(cube_surf_tris)} surf tris")

# --- Scene ---
scene = Scene()
scene.set_dt(0.005)
scene.set_gravity([0.0, 0.0, 0.0])  # No gravity
scene.set_contact_params(
    d_hat=0.01,
    kappa=1e9,
    mu_friction=0.5,
)

# ABD cube at y=0.2
abd_pos = cube_pos.copy()
abd_pos[:, 1] += 0.2
scene.add_abd_trimesh(
    positions=abd_pos,
    surf_tris=cube_surf_tris,
    density=1000.0,
    kappa_affine=1e8,
    tet_indices=cube_tets,
)

state = scene.build()

# --- Engine ---
config = NewtonConfig()
config.max_iter = 1024
config.verbose = False
engine = IPCEngine(state, newton_config=config)


# --- Animator: apply rotating force each frame ---
def animator(frame, st):
    t = st.dt * frame
    force_magnitude = 10.0  # N
    theta = np.pi * t
    force_direction = np.array([-np.cos(theta), 0.0, np.cos(theta)])
    force_3d = force_direction * force_magnitude

    # 12-DOF force: [f_a1(3), f_a2(3), f_a3(3), f_p(3)]
    # Only translation (f_p) is set
    force_12d = np.zeros(12)
    force_12d[9:12] = force_3d  # f_p = last 3 DOFs

    st.set_abd_external_force(0, force_12d)


# --- Polyscope GUI ---
gui = PolyscopeGUI(scene, state, engine, ground_height=0.0)
gui.register()
gui.set_edge_width(1)
gui.set_animator(animator)
gui.show()
