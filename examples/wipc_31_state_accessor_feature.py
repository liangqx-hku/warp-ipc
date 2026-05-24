"""
libuipc Sample 31: State Accessor Feature — runtime state inspection.

Reproduces: libuipc-samples/python/31_state_accessor_feature/main.py

Setup:
- One FEM cube (SNH, E=20kPa, nu=0.49) at origin
- One ABD cube (1 MPa) translated +1.2 in Y
- Ground at y = -0.6

Key concept: libuipc provides StateAccessorFeature API for reading/writing
ABD transforms and FEM positions at runtime. In warp_ipc, state arrays
(positions, velocities) are directly accessible on the SimState object.

Note: libuipc's dump/recover/SanityChecker are engine-specific features
not reproduced here.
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

# --- Load cube tetmesh ---
cube_pos, cube_tets, cube_surf_tris, cube_surf_edges = load_msh(
    os.path.join(tetmesh_path, "cube.msh"))
print(f"Cube: {len(cube_pos)} verts, {len(cube_tets)} tets, "
      f"{len(cube_surf_tris)} surf tris")

# --- Scene ---
scene = Scene()
scene.set_dt(0.01)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.01,
    kappa=1e9,
    mu_friction=0.5,
    mesh_contact=True,
)

# Ground at y = -0.6
scene.add_half_plane(
    origin=np.array([0.0, -0.6, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# FEM cube at origin: SNH, E=20kPa, nu=0.49
scene.add_tet_mesh(
    positions=cube_pos.copy(),
    tet_indices=cube_tets,
    surf_tris=cube_surf_tris,
    surf_edges=cube_surf_edges,
    density=1000.0,
    youngs_modulus=20e3,  # 20 kPa
    poissons_ratio=0.49,
)

# ABD cube translated +1.2 in Y: 1 MPa
abd_pos = cube_pos.copy()
abd_pos[:, 1] += 1.2
scene.add_abd_trimesh(
    positions=abd_pos,
    surf_tris=cube_surf_tris,
    density=1000.0,
    kappa_affine=1e6,  # 1 MPa
)

state = scene.build()

# --- Identify FEM and ABD vertex ranges ---
# FEM mesh is added first -> body_vert_ranges[0]
# ABD mesh is added second -> body_vert_ranges[1]
fem_range = state.body_vert_ranges[0]  # (start, end)
fem_n_verts = fem_range[1] - fem_range[0]

# --- Engine ---
config = NewtonConfig()
config.max_iter = 1024
config.verbose = False
engine = IPCEngine(state, newton_config=config)


# --- State Inspector Callback ---
def state_inspector():
    from polyscope import imgui

    pos_np = state.positions.numpy().reshape(-1, 3)
    vel_np = state.velocities.numpy().reshape(-1, 3)

    if imgui.CollapsingHeader('State Accessor Data'):
        # --- ABD State ---
        n_abd = state.n_abd_bodies
        imgui.Text(f'ABD instances: {n_abd}')
        if n_abd > 0 and imgui.TreeNode('ABD transforms & velocities'):
            for abd_id, info in enumerate(state.abd_body_info):
                ps = info['proxy_start']
                if imgui.TreeNode(f'ABD instance {abd_id}'):
                    # Proxy DOFs: a1(3), a2(3), a3(3), p(3) -> 4x3 matrix
                    a1 = pos_np[ps]
                    a2 = pos_np[ps + 1]
                    a3 = pos_np[ps + 2]
                    p = pos_np[ps + 3]
                    # Display as 4x4 affine transform matrix
                    imgui.Text('Transform (columns: a1,a2,a3; translation: p):')
                    imgui.Text(f'  [{a1[0]:+8.4f} {a2[0]:+8.4f} {a3[0]:+8.4f} {p[0]:+8.4f}]')
                    imgui.Text(f'  [{a1[1]:+8.4f} {a2[1]:+8.4f} {a3[1]:+8.4f} {p[1]:+8.4f}]')
                    imgui.Text(f'  [{a1[2]:+8.4f} {a2[2]:+8.4f} {a3[2]:+8.4f} {p[2]:+8.4f}]')
                    imgui.Text(f'  [{0.0:+8.4f} {0.0:+8.4f} {0.0:+8.4f} {1.0:+8.4f}]')

                    # Velocity
                    va1 = vel_np[ps]
                    va2 = vel_np[ps + 1]
                    va3 = vel_np[ps + 2]
                    vp = vel_np[ps + 3]
                    imgui.Text('Velocity (columns: va1,va2,va3; translation: vp):')
                    imgui.Text(f'  [{va1[0]:+8.4f} {va2[0]:+8.4f} {va3[0]:+8.4f} {vp[0]:+8.4f}]')
                    imgui.Text(f'  [{va1[1]:+8.4f} {va2[1]:+8.4f} {va3[1]:+8.4f} {vp[1]:+8.4f}]')
                    imgui.Text(f'  [{va1[2]:+8.4f} {va2[2]:+8.4f} {va3[2]:+8.4f} {vp[2]:+8.4f}]')
                    imgui.TreePop()
            imgui.TreePop()

        imgui.Separator()

        # --- FEM State ---
        imgui.Text(f'FEM vertices: {fem_n_verts}')
        if imgui.TreeNode('FEM positions & velocities'):
            v_start = fem_range[0]
            for i in range(fem_n_verts):
                vi = v_start + i
                if imgui.TreeNode(f'FEM vertex {i}'):
                    px, py, pz = pos_np[vi]
                    imgui.Text(f'position: ({px:+.6f}, {py:+.6f}, {pz:+.6f})')
                    vx, vy, vz = vel_np[vi]
                    imgui.Text(f'velocity: ({vx:+.6f}, {vy:+.6f}, {vz:+.6f})')
                    imgui.TreePop()
            imgui.TreePop()


# --- Polyscope GUI ---
gui = PolyscopeGUI(scene, state, engine, ground_height=-0.6)
gui.register()
gui.set_edge_width(1)
gui.set_callback(state_inspector)
gui.show()
