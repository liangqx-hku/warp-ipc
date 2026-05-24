"""
libuipc Sample 20: Contact System Feature — ABD + FEM cubes stacking.

Reproduces: libuipc-samples/python/20_contact_system_feature/main.py

Setup:
- ABD cube at y=1.1, (10 MPa)
- FEM cube at origin (SNH, density 1000)
- Ground half-plane at y=-1.5
- Friction=0.5, resistance=1 GPa
- dt = 0.02

The libuipc version demonstrates the ContactSystemFeature API for inspecting
contact primitives (PH, PP, PE, PT, EE); here we just simulate the same scene.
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

# Ground at y = -1.5
ground_height = -1.5
scene.add_half_plane(
    origin=np.array([0.0, ground_height, 0.0]),
    normal=np.array([0.0, 1.0, 0.0]),
)

# ABD cube at y=1.1, kappa_affine = 10 MPa
T_abd = np.eye(4, dtype=np.float64)
T_abd[1, 3] = 1.1
scene.add_abd_body(
    pos, tets, surf_tris, surf_edges,
    density=1000.0,
    transform=T_abd,
    kappa_affine=10e6,  # 10 MPa
)

# FEM cube at origin
scene.add_tet_mesh(
    pos, tets, surf_tris, surf_edges,
    youngs_modulus=1e5,  # SNH default
    poissons_ratio=0.49,
    density=1000.0,
)

state = scene.build()

config = NewtonConfig()
config.max_iter = 1024
config.verbose = False
# engine = IPCEngine(state, newton_config=config)
engine = IPCEngine(state, newton_config=config, solver_mode="unified_pcg")


print(f"PT: {engine._n_pt_candidates}, EE: {engine._n_ee_candidates}, "
      f"PE: {engine._n_pe_candidates}, PP: {engine._n_pp_candidates}")

# ─── Contact info callback (matching libuipc ContactSystemFeature display) ───
def contact_info_ui():
    from polyscope import imgui

    # Half-plane contacts (PH)
    total_ph = sum(engine._hp_n_contacts.values())
    if total_ph > 0:
        ph_energy = sum(
            float(engine._hp_energy_buf[hp_idx].numpy().sum())
            for hp_idx in engine._hp_n_contacts
            if engine._hp_n_contacts[hp_idx] > 0
        )
        imgui.Text(f"[PH+N] Contact Count: {total_ph}, Energy: {ph_energy:.6e}")
        if hasattr(engine, '_hp_friction_energy_buf') and engine._hp_friction_energy_buf:
            ph_fric_energy = sum(
                float(engine._hp_friction_energy_buf[hp_idx].numpy().sum())
                for hp_idx in engine._hp_friction_energy_buf
                if hp_idx in engine._hp_n_contacts and engine._hp_n_contacts[hp_idx] > 0
            )
            imgui.Text(f"[PH+F] Friction Energy: {ph_fric_energy:.6e}")
    else:
        imgui.Text("[PH] No half-plane contacts")
    imgui.Separator()

    # Mesh contact primitives: PT, EE, PE, PP
    for name, n_cand, active_attr, energy_attr, fric_energy_attr in [
        ("PT", engine._n_pt_candidates, "_pt_active", "_pt_energy_buf", "_pt_friction_energy_buf"),
        ("EE", engine._n_ee_candidates, "_ee_active", "_ee_energy_buf", "_ee_friction_energy_buf"),
        ("PE", engine._n_pe_candidates, "_pe_active", "_pe_energy_buf", "_pe_friction_energy_buf"),
        ("PP", engine._n_pp_candidates, "_pp_active", "_pp_energy_buf", "_pp_friction_energy_buf"),
    ]:
        if n_cand > 0 and hasattr(engine, active_attr):
            n_active = int(getattr(engine, active_attr).numpy().sum())
            energy = float(getattr(engine, energy_attr).numpy().sum())
            imgui.Text(f"[{name}+N] Candidates: {n_cand}, Active: {n_active}, Energy: {energy:.6e}")
            if hasattr(engine, fric_energy_attr):
                fric_energy = float(getattr(engine, fric_energy_attr).numpy().sum())
                imgui.Text(f"[{name}+F] Friction Energy: {fric_energy:.6e}")
        else:
            imgui.Text(f"[{name}] No candidates")
        imgui.Separator()

# ─── Polyscope GUI ───
gui = PolyscopeGUI(scene, state, engine, ground_height=ground_height)
gui.register()
gui.set_edge_width(1)
gui.set_callback(contact_info_ui)
gui.show()
