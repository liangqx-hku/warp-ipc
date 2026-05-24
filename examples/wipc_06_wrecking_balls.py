"""
libuipc Sample 6: Wrecking Balls — Large-scale ABD scene with 574 bodies.

Reproduces: libuipc-samples/python/6_wrecking_balls/main.py

Setup:
- 574 ABD bodies loaded from wrecking_ball.json:
  - 560 cubes (8 verts each, density=1000)
  - 13 chain links (491 verts each, density=1000)
  - 1 wrecking ball (1647 verts, density=1000)
- kappa_affine = 100 MPa, contact kappa = 10 GPa, mu = 0.02
- dt = 0.01, d_hat = 0.01, velocity_tol = 0.4
- Ground at y = -1.0
- First link is fixed (is_dof_fixed=true)
- Mesh-mesh contact enabled

Expected: Chain of links with wrecking ball swings into a wall of cubes.
"""

import os
import sys
import json
import numpy as np
import warp as wp

wp.init()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_ipc.io.mesh_loader import load_msh
from warp_ipc.engine.scene import Scene
from warp_ipc.engine.ipc_engine import IPCEngine
from warp_ipc.solver.newton import NewtonConfig
from warp_ipc.render.polyscope_gui import PolyscopeGUI


def select_device() -> str:
    requested = os.environ.get("WARP_IPC_DEVICE")
    if requested:
        return requested

    if not wp.is_cuda_available():
        return "cpu"

    cuda_device = wp.get_device("cuda:0")
    total_memory_gb = cuda_device.total_memory / (1024 ** 3)
    free_memory_gb = cuda_device.free_memory / (1024 ** 3)

    # This sample builds very large ABD contact caches. On 2 GiB mobile GPUs
    # it reliably runs out of memory during engine initialization.
    if total_memory_gb < 4.0 or free_memory_gb < 1.5:
        print(
            f"Using CPU because cuda:0 has only {free_memory_gb:.2f} GiB free / "
            f"{total_memory_gb:.2f} GiB total memory; this sample exceeds small GPUs."
        )
        return "cpu"

    return "cuda:0"


def euler_to_rotation_matrix(rx_deg, ry_deg, rz_deg):
    """Convert Euler angles (degrees) to 3x3 rotation matrix.

    Convention: Q = Rz * Ry * Rx (extrinsic XYZ), matching libuipc's
    AngleAxis(rz, Z) * AngleAxis(ry, Y) * AngleAxis(rx, X).
    """
    rx = np.radians(rx_deg)
    ry = np.radians(ry_deg)
    rz = np.radians(rz_deg)

    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    # Rz * Ry * Rx
    R = np.array([
        [cz*cy, cz*sy*sx - sz*cx, cz*sy*cx + sz*sx],
        [sz*cy, sz*sy*sx + cz*cx, sz*sy*cx - cz*sx],
        [-sy,   cy*sx,            cy*cx],
    ], dtype=np.float64)
    return R


# ─── Paths ───
script_dir = os.path.dirname(__file__)
assets_dir = os.path.join(script_dir, "..", "assets", "sim_data")
tetmesh_path = os.path.join(assets_dir, "tetmesh")
scene_json_path = os.path.join(script_dir, "..", "assets", "python", "6_wrecking_balls", "wrecking_ball.json")

# ─── Load meshes (once each, reused for all instances) ───
print("Loading meshes...")
mesh_cache = {}
for name in ["cube.msh", "ball.msh", "link.msh"]:
    pos, tets, surf_tris, surf_edges = load_msh(os.path.join(tetmesh_path, name))
    mesh_cache[name] = (pos, tets, surf_tris, surf_edges)
    print(f"  {name}: {len(pos)} verts, {len(tets)} tets")

# ─── Load scene JSON ───
with open(scene_json_path) as f:
    wrecking_ball_scene = json.load(f)

body_limit = int(os.environ.get("WARP_IPC_BODY_LIMIT", "0"))
if body_limit > 0:
    wrecking_ball_scene = wrecking_ball_scene[:body_limit]
    print(f"Limiting scene to first {body_limit} bodies for testing")

print(f"Scene: {len(wrecking_ball_scene)} bodies")

device = select_device()
print(f"Using Warp device: {device}")

# ─── Build scene ───
scene = Scene(device=device)
scene.set_dt(0.01)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.01,
    kappa=10e9,       # 10 GPa
    mu_friction=0.02,
    mesh_contact=True,  # bodies contact each other
)
scene.set_abd_kappa_affine(100e6)  # 100 MPa (default for all bodies)

# Ground at y = -1.0
scene.add_half_plane(
    origin=np.array([0.0, -1.0, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# Add all bodies from JSON
print("Building scene...")
for i, obj in enumerate(wrecking_ball_scene):
    mesh_name = obj['mesh']
    pos, tets, surf_tris, surf_edges = mesh_cache[mesh_name]

    # Build 4x4 transform: translate then rotate
    T = np.eye(4, dtype=np.float64)

    # Rotation from Euler angles
    if 'rotation' in obj:
        rx, ry, rz = obj['rotation']
        R = euler_to_rotation_matrix(rx, ry, rz)
        T[:3, :3] = R

    # Translation
    if 'position' in obj:
        T[:3, 3] = np.array(obj['position'], dtype=np.float64)

    is_fixed = bool(obj.get('is_dof_fixed', False))

    # libuipc uses default density (1000 kg/m^3) — the JSON density field
    # is not used in the original sample script
    scene.add_abd_body(
        pos, tets, surf_tris, surf_edges,
        density=1000.0,
        transform=T,
        is_fixed=is_fixed,
    )

    if (i + 1) % 100 == 0:
        print(f"  Added {i + 1}/{len(wrecking_ball_scene)} bodies")

print(f"  Added all {len(wrecking_ball_scene)} bodies")

# ─── Build state ───
print("Building simulation state...")
state = scene.build()
print(f"Total vertices: {state.n_verts}")
print(f"ABD bodies: {state.n_abd_bodies}")

# ─── Engine ───
config = NewtonConfig()
config.max_iter = 1024
# Match libuipc wrecking balls example exactly:
config.transrate_tol = 10.0   # ABD proxy affine DOF tolerance (libuipc: transrate_tol=10)
config.velocity_tol = 0.4     # Max vertex displacement tolerance (libuipc: velocity_tol=0.4)
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, device=device, solver_mode="unified_pcg")

# ─── Polyscope GUI ───
if os.environ.get("WARP_IPC_HEADLESS", "0") == "1":
    print("Headless mode enabled; engine initialized successfully.")
    sys.exit(0)

gui = PolyscopeGUI(scene, state, engine, ground_height=-1.0)
gui.register()
gui.set_edge_width(1)
gui.show()
