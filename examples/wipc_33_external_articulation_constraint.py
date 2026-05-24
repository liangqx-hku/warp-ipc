"""
libuipc Sample 33: External Articulation Constraint

Reproduces: libuipc-samples/python/33_external_articulation_constraint/main.py

Setup:
- 3 ABD cubes (0.4 scale, 100 MPa):
  - Instance 0: at z=-0.8, FIXED
  - Instance 1: at z=0.0, free
  - Instance 2: at z=0.8, free
- Revolute joint between instance 0 and 1 (axis at z=-0.4, along X)
- Prismatic joint between instance 1 and 2 (axis along Z)
- ExternalArticulationConstraint coupling both joints:
  - Joint-space mass matrix and delta_theta_tilde control
  - external_kinetic disables standard kinetic, articulation provides inertia
- Cloth (NeoHookeanShell + DSB) above the system
- Interactive GUI sliders for joint velocities and mass

Key concepts:
  - Prismatic joint: constrains perpendicular displacement, allows axial sliding
  - Articulation constraint: joint-space inertia with user-controlled target velocities
  - DeltaTheta: rotation angle change (revolute) or displacement change (prismatic)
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

# --- Parameters ---
DT = 0.01
SCALE = 0.4
KAPPA_AFFINE = 100e6   # 100 MPa
KAPPA_CONTACT = 1e9    # 1 GPa
D_HAT = 0.001

# --- Load mesh ---
assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "sim_data")
trimesh_path = os.path.join(assets_dir, "trimesh")
cube_pos_raw, cube_tris_raw = load_obj(os.path.join(trimesh_path, "cube.obj"))
cube_pos_scaled = cube_pos_raw * SCALE

# --- Scene ---
scene = Scene()
scene.set_dt(DT)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=D_HAT,
    kappa=KAPPA_CONTACT,
    mu_friction=0.05,
    mesh_contact=True,
)
scene.set_abd_kappa_affine(KAPPA_AFFINE)

# --- 3 ABD cube instances ---
# Instance 0: at z=-0.8, FIXED
T0 = np.eye(4, dtype=np.float64)
T0[2, 3] = -0.8
body_0 = scene.add_abd_trimesh(
    cube_pos_scaled.copy(), cube_tris_raw.copy(),
    density=1000.0, transform=T0, is_fixed=True,
)

# Instance 1: at z=0.0
T1 = np.eye(4, dtype=np.float64)
body_1 = scene.add_abd_trimesh(
    cube_pos_scaled.copy(), cube_tris_raw.copy(),
    density=1000.0, transform=T1,
)

# Instance 2: at z=0.8
T2 = np.eye(4, dtype=np.float64)
T2[2, 3] = 0.8
body_2 = scene.add_abd_trimesh(
    cube_pos_scaled.copy(), cube_tris_raw.copy(),
    density=1000.0, transform=T2,
)

# --- Revolute joint: instance 0 <-> instance 1, axis at z=-0.4 along X ---
# The joint axis is along X at the midpoint between instance 0 and 1
rj_idx = len(scene._revolute_joints)
scene.add_revolute_joint(
    body_a=body_0, body_b=body_1,
    axis_points=np.array([[-0.5, 0.0, -0.4], [0.5, 0.0, -0.4]]),
    strength_ratio=100.0,
)

# --- Prismatic joint: instance 1 <-> instance 2, axis along Z ---
pj_idx = len(scene._prismatic_joints)
scene.add_prismatic_joint(
    body_a=body_1, body_b=body_2,
    axis_points=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.4]]),
    strength_ratio=100.0,
)

# --- Cloth: grid above the articulated system ---
# Load grid mesh for cloth
grid_path = os.path.join(trimesh_path, "grid20x20.obj")
if os.path.exists(grid_path):
    cloth_pos_raw, cloth_tris_raw = load_obj(grid_path)
    cloth_pos = cloth_pos_raw * 2.0  # Scale by 2
    cloth_pos[:, 1] += 1.0  # Move up
    scene.add_shell_mesh(
        positions=cloth_pos,
        triangles=cloth_tris_raw,
        density=200.0,
        youngs_modulus=500e3,  # 500 kPa
        poissons_ratio=0.49,
        thickness=0.001,
        bending_stiffness=1.0,
    )
    print(f"Cloth: {len(cloth_pos)} verts, {len(cloth_tris_raw)} tris")
else:
    print("Warning: grid20x20.obj not found, running without cloth")

# --- External Articulation Constraint ---
mass_00 = 1.2
mass_01 = 1.0
mass_11 = 1.0
mass_matrix = np.array([[mass_00, mass_01], [mass_01, mass_11]])

scene.add_articulation_constraint(
    joints=[('revolute', rj_idx), ('prismatic', pj_idx)],
    mass_matrix=mass_matrix,
    delta_theta_tilde=np.array([0.0, 0.0]),
)

# Enable external kinetic for all ABD instances (disable standard kinetic energy).
# The articulation constraint provides the only joint-space inertia.
scene.set_external_kinetic([body_0, body_1, body_2])

# --- Build ---
state = scene.build()

# --- Engine ---
config = NewtonConfig()
config.max_iter = 1024
config.velocity_tol = 0.1  # Low accuracy for interaction
config.transrate_tol = 10.0  # libuipc example 33: transrate_tol=10
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")


# --- GUI control variables ---
delta_theta_tilde_0 = np.pi / 6.0  # revolute joint angular velocity (reset by GUI each frame)
delta_theta_tilde_1 = 0.0  # prismatic joint linear velocity

# --- Animator ---
def animator(frame, st):
    # Update articulation constraint delta_theta_tilde
    dtt = np.array([delta_theta_tilde_0 * DT, delta_theta_tilde_1 * DT])
    st.set_articulation_delta_theta_tilde(0, dtt)

    # Update mass matrix
    M = np.array([[mass_00, mass_01], [mass_01, mass_11]])
    st.set_articulation_mass(0, M)


print(f"Articulation Constraint: 3 bodies, revolute + prismatic joints")
print(f"  Body 0 (fixed) at z=-0.8, Body 1 at z=0, Body 2 at z=0.8")
print(f"  Revolute: body 0-1, Prismatic: body 1-2")
print(f"  kappa_affine={KAPPA_AFFINE:.0e}, dt={DT}")

# --- Polyscope GUI ---
gui = PolyscopeGUI(scene, state, engine, ground_height=-1.0)
gui.register()
gui.set_edge_width(1)

def custom_gui():
    global delta_theta_tilde_0, delta_theta_tilde_1, mass_00, mass_01, mass_11
    import polyscope
    from polyscope import imgui

    imgui.Separator()
    imgui.Text('External Articulation Control')

    # Clear slider values every frame
    delta_theta_tilde_0 = 0.0
    delta_theta_tilde_1 = 0.0

    changed0, delta_theta_tilde_0 = imgui.SliderFloat(
        'Revolute Joint (rad/s)',
        delta_theta_tilde_0,
        -25 * np.pi * DT,
        25 * np.pi * DT,
    )

    changed1, delta_theta_tilde_1 = imgui.SliderFloat(
        'Prismatic Joint (m/s)',
        delta_theta_tilde_1,
        -25.0 * DT,
        25.0 * DT,
    )

    changed2, mass_00 = imgui.SliderFloat('Mass 00', mass_00, 1e4, 1e5)
    changed3, mass_11 = imgui.SliderFloat('Mass 11', mass_11, 1.0, 5.0)
    changed4, mass_01 = imgui.SliderFloat('Mass 01', mass_01, 1.0, 5.0)

gui.set_callback(custom_gui)
gui.set_animator(animator)
gui.show()
