"""
libuipc Sample 24: Sewing Pattern — T-shirt front + back panels stitched together
over a body mesh.

Reproduces: libuipc-samples/python/24_sewing_pattern/main.py

Setup:
- Two shell panels (front, back) with NHS/BWS membrane + DSB bending
  E=100kPa, nu=0.49, thickness=0.2mm, density=100 kg/m^3, bend=10
- SoftVertexStitch between front/back panels (91 stitch pairs from JSON)
- Body mesh: kinematic obstacle (fully constrained via SPC)
- dt = 1/60, d_hat=0.002
- Friction=0.01, resistance=1 GPa
"""

import os
import sys
import json
import numpy as np
import warp as wp

wp.init()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from warp_ipc.io.mesh_loader import load_obj
from warp_ipc.engine.scene import Scene
from warp_ipc.engine.ipc_engine import IPCEngine
from warp_ipc.solver.newton import NewtonConfig
from warp_ipc.render.polyscope_gui import PolyscopeGUI

# --- Contact elements (matching libuipc contact tabular setup) ---
# In libuipc:
#   default_elem = contact_tabular.default_element()  [id 0]
#   t_shirt_front_elem = contact_tabular.create("t_shirt_front")  [id 1]
#   t_shirt_back_elem = contact_tabular.create("t_shirt_back")  [id 2]
#   stitch_front = contact_tabular.create("stitch_front")  [id 3]
#   stitch_back = contact_tabular.create("stitch_back")  [id 4]
#   body_elem = contact_tabular.create("body")  [id 5]
#   insert(stitch_front, stitch_back, 0, 1e9, True)
#   insert(body_elem, body_elem, 0, 0, False)  -- no body self-contact
#   insert(default_elem, body_elem, 0, 0, False)  -- no default-body contact

# --- Paths ---
sample_dir = os.path.join(os.path.dirname(__file__), "..", "assets", "python", "24_sewing_pattern")

# --- Load meshes ---
front_pos, front_tris = load_obj(os.path.join(sample_dir, "output_panel_top_front.obj"))
back_pos, back_tris = load_obj(os.path.join(sample_dir, "output_panel_top_back.obj"))
body_pos, body_tris = load_obj(os.path.join(sample_dir, "body.obj"))
print(f"Front: {len(front_pos)} verts, {len(front_tris)} tris")
print(f"Back:  {len(back_pos)} verts, {len(back_tris)} tris")
print(f"Body:  {len(body_pos)} verts, {len(body_tris)} tris")

# --- Load stitch data ---
json_path = os.path.join(sample_dir, "output_stitch_data_local_indices.json")
with open(json_path, "r") as f:
    all_stitch_data = json.load(f)

indices_front = []
indices_back = []
for entry in all_stitch_data:
    p1 = entry.get("panel_1")
    p2 = entry.get("panel_2")
    if {p1, p2} != {"top_front", "top_back"}:
        continue
    for pair in entry.get("stitch_pairs_by_index", []):
        if p1 == "top_front":
            indices_front.append(pair["vertex_index_panel_1"])
            indices_back.append(pair["vertex_index_panel_2"])
        else:
            indices_front.append(pair["vertex_index_panel_2"])
            indices_back.append(pair["vertex_index_panel_1"])

print(f"Stitch pairs: {len(indices_front)}")

# --- Scene ---
dt = 1.0 / 60.0
scene = Scene()
scene.set_dt(dt)
scene.set_gravity([0.0, -9.8, 0.0])
scene.set_contact_params(
    d_hat=0.002,
    kappa=1e9,
    mu_friction=0.01,
    mesh_contact=True,
)

# Create contact elements (matching libuipc)
t_shirt_front_elem = scene.create_contact_element("t_shirt_front")  # 1
t_shirt_back_elem = scene.create_contact_element("t_shirt_back")    # 2
body_elem = scene.create_contact_element("body")                     # 3
# Disable body self-contact and default-body contact
scene.insert_contact(body_elem, body_elem, mu=0.0, kappa=0, enabled=False)
scene.insert_contact(0, body_elem, mu=0.0, kappa=0, enabled=False)  # default vs body

# Shell panels (BWS membrane + DSB bending)
# libuipc uses NeoHookeanShell; warp_ipc uses BWS (functionally similar)
scene.add_shell_mesh(
    positions=front_pos,
    triangles=front_tris,
    youngs_modulus=1e5,     # 100 kPa
    poissons_ratio=0.49,
    density=100.0,          # kg/m^3
    thickness=0.0002,       # 0.2 mm
    bending_stiffness=10.0,
    contact_element=t_shirt_front_elem,
)

scene.add_shell_mesh(
    positions=back_pos,
    triangles=back_tris,
    youngs_modulus=1e5,
    poissons_ratio=0.49,
    density=100.0,
    thickness=0.0002,
    bending_stiffness=10.0,
    contact_element=t_shirt_back_elem,
)

# Body mesh: kinematic obstacle (no tets, SPC-constrained)
# Extract surface edges from body tris
body_edge_set = set()
for tri in body_tris:
    for i in range(3):
        e = tuple(sorted([int(tri[i]), int(tri[(i + 1) % 3])]))
        body_edge_set.add(e)
body_surf_edges = np.array(list(body_edge_set), dtype=np.int32)

# Small masses for body vertices (kinematic, not dynamic)
body_masses = np.ones(len(body_pos), dtype=np.float64) * 1e-4

scene.add_free_vertices(
    positions=body_pos,
    masses=body_masses,
    surf_edges=body_surf_edges,
    surf_tris=body_tris,
    contact_element=body_elem,
)

state = scene.build()

# --- Fix body vertices via SPC (high strength, no dynamics) ---
n_front = len(front_pos)
n_back = len(back_pos)
# Body vertices start after front + back shell meshes
# Shell meshes are added to _shell_meshes list, regular meshes (body) to _meshes list
# In build(), _meshes are processed first, then _shell_meshes
# So body free vertices are at offset 0, front shell at n_body, back shell at n_body + n_front
n_body = len(body_pos)
body_start = 0  # free vertices (meshes) are processed first
front_start = n_body
back_start = n_body + n_front

# SPC strength must dominate kinetic energy to simulate is_dynamic=0
# In libuipc: spc.apply_to(body, 1000), is_dynamic=0 → no kinetic energy
# Here: strength * mass >> mass, so strength >> 1
body_indices = np.arange(body_start, body_start + n_body)
state.set_constraint(body_indices, 1e8)

# --- Stitch constraints ---
# Map local stitch indices to global indices
stitch_edges = np.array([
    [front_start + indices_front[i], back_start + indices_back[i]]
    for i in range(len(indices_front))
], dtype=np.int32)

# Stitch stiffness: libuipc uses kappa=1000, scaled by dt^2 in kernel
stitch_kappas = np.full(len(stitch_edges), 1000.0 * dt * dt, dtype=np.float64)
state.set_stitches(stitch_edges, stitch_kappas)

print(f"Body verts: [{body_start}, {body_start + n_body})")
print(f"Front shell verts: [{front_start}, {front_start + n_front})")
print(f"Back shell verts: [{back_start}, {back_start + n_back})")
print(f"Stitch edges: {len(stitch_edges)}")

# --- Engine ---
config = NewtonConfig()
config.max_iter = 1024
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")

# --- Polyscope GUI ---
gui = PolyscopeGUI(scene, state, engine, ground_height=-5.0)
gui.register()
gui.set_edge_width(1)
gui.show()
