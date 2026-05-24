"""
Polyscope-based GUI for warp_ipc simulations.

Provides an interactive polyscope window with run/stop control,
similar to libuipc's SceneGUI pattern.

Usage:
    gui = PolyscopeGUI(scene, state, engine)
    gui.register()
    gui.show()  # blocking: runs polyscope event loop
"""

import sys
import numpy as np

MESH_COLORS = [
    (0.4, 0.6, 0.9),   # Blue
    (0.9, 0.4, 0.3),   # Red
    (0.3, 0.8, 0.4),   # Green
    (0.9, 0.7, 0.2),   # Yellow
    (0.7, 0.4, 0.8),   # Purple
    (0.2, 0.8, 0.8),   # Cyan
    (0.8, 0.5, 0.3),   # Orange
    (0.5, 0.7, 0.5),   # Sage
]


class BodyMeshInfo:
    """Stores per-body surface mesh info for polyscope rendering."""
    def __init__(self, name, vert_offset, n_verts, surf_tris_local, surf_edges_local):
        self.name = name
        self.vert_offset = vert_offset
        self.n_verts = n_verts
        self.surf_tris_local = surf_tris_local  # (N, 3) indices LOCAL to this body
        self.surf_edges_local = surf_edges_local  # (N, 2) indices LOCAL to this body
        self.ps_mesh = None
        self.ps_curve = None
        self.ps_points = None


class PolyscopeGUI:
    """Interactive polyscope visualization for warp_ipc.

    Args:
        scene: warp_ipc Scene (before or after build)
        state: SimState from scene.build()
        engine: IPCEngine instance
        ground_height: optional ground plane height for polyscope display
        window_size: (width, height) tuple
    """

    def __init__(self, scene, state, engine,
                 ground_height=None, window_size=(1600, 1280)):
        self._scene = scene
        self._state = state
        self._engine = engine
        self._ground_height = ground_height
        self._window_size = window_size
        self._body_infos = []
        self._running = False
        self._frame = 0
        self._animator = None
        self._extra_callback = None
        self._edge_width = 1.0

        self._build_body_infos()

    def _build_body_infos(self):
        """Extract per-body surface mesh info from the scene."""
        scene = self._scene
        state = self._state

        # Get global surface arrays
        all_surf_tris = state.surf_tris.numpy() if hasattr(state, 'surf_tris') and state.surf_tris is not None else np.zeros((0, 3), dtype=np.int32)
        all_surf_edges = state.surf_edges.numpy() if hasattr(state, 'surf_edges') and state.surf_edges is not None else np.zeros((0, 2), dtype=np.int32)

        # Build body ranges from scene
        body_ranges = getattr(state, 'body_vert_ranges', [])
        if not body_ranges:
            # Fallback: single body with all vertices
            body_ranges = [(0, state.n_verts)]

        for i, (v_start, v_end) in enumerate(body_ranges):
            # Find surface triangles belonging to this body
            mask_t = np.all((all_surf_tris >= v_start) & (all_surf_tris < v_end), axis=1)
            body_tris = all_surf_tris[mask_t] - v_start  # make local

            mask_e = np.all((all_surf_edges >= v_start) & (all_surf_edges < v_end), axis=1)
            body_edges = all_surf_edges[mask_e] - v_start

            # Skip ABD proxy vertices (they are internal, not rendered)
            # ABD bodies have particle_affine == -2 for proxies
            is_abd_body = False
            if hasattr(state, 'particle_affine') and state.particle_affine is not None:
                pa = state.particle_affine.numpy()
                if v_start < len(pa) and pa[v_start] == -2:
                    is_abd_body = True

            if is_abd_body:
                # For ABD body: proxies are at v_start..v_start+3, mesh at v_start+4..v_end
                # Surface tris reference mesh verts (v_start+4..v_end global)
                # We need to extract just the mesh part
                proxy_count = 4
                mesh_start = v_start + proxy_count
                mesh_n = v_end - mesh_start

                mask_t2 = np.all((all_surf_tris >= mesh_start) & (all_surf_tris < v_end), axis=1)
                body_tris = all_surf_tris[mask_t2] - mesh_start

                mask_e2 = np.all((all_surf_edges >= mesh_start) & (all_surf_edges < v_end), axis=1)
                body_edges = all_surf_edges[mask_e2] - mesh_start

                info = BodyMeshInfo(
                    name=f"body_{i}",
                    vert_offset=mesh_start,
                    n_verts=mesh_n,
                    surf_tris_local=body_tris,
                    surf_edges_local=body_edges,
                )
            else:
                info = BodyMeshInfo(
                    name=f"body_{i}",
                    vert_offset=v_start,
                    n_verts=v_end - v_start,
                    surf_tris_local=body_tris,
                    surf_edges_local=body_edges,
                )

            if len(body_tris) > 0 or len(body_edges) > 0 or info.n_verts > 0:
                self._body_infos.append(info)

    def register(self):
        """Initialize polyscope and register all surface meshes."""
        import polyscope as ps

        ps.init()
        ps.set_window_size(*self._window_size)

        if self._ground_height is not None:
            ps.set_ground_plane_height(self._ground_height)

        pos_np = self._state.get_positions_numpy()

        for i, info in enumerate(self._body_infos):
            body_pos = pos_np[info.vert_offset:info.vert_offset + info.n_verts]
            color = MESH_COLORS[i % len(MESH_COLORS)]

            if len(info.surf_tris_local) > 0:
                info.ps_mesh = ps.register_surface_mesh(
                    info.name, body_pos, info.surf_tris_local
                )
                info.ps_mesh.set_color(color)
                info.ps_mesh.set_edge_width(self._edge_width)
                info.ps_mesh.set_smooth_shade(True)
            elif len(info.surf_edges_local) > 0:
                info.ps_curve = ps.register_curve_network(
                    info.name, body_pos, info.surf_edges_local
                )
                info.ps_curve.set_color(color)
                info.ps_curve.set_radius(0.02)
            elif info.n_verts > 0:
                info.ps_points = ps.register_point_cloud(
                    info.name, body_pos
                )
                info.ps_points.set_color(color)
                info.ps_points.set_radius(0.02)

    def set_edge_width(self, width):
        self._edge_width = width
        for info in self._body_infos:
            if info.ps_mesh is not None:
                info.ps_mesh.set_edge_width(width)

    def update(self):
        """Update polyscope meshes with current state positions."""
        pos_np = self._state.get_positions_numpy()
        for info in self._body_infos:
            body_pos = pos_np[info.vert_offset:info.vert_offset + info.n_verts]
            if info.ps_mesh is not None:
                info.ps_mesh.update_vertex_positions(body_pos)
            if hasattr(info, 'ps_curve') and info.ps_curve is not None:
                info.ps_curve.update_node_positions(body_pos)
            if hasattr(info, 'ps_points') and info.ps_points is not None:
                info.ps_points.update_point_positions(body_pos)

    def set_animator(self, animator_fn):
        """Set an animator callback passed to engine.advance().

        animator_fn(frame, state) is called at the start of each step.
        This matches the IPCEngine.advance(animator=fn) signature.
        """
        self._animator = animator_fn

    def set_callback(self, callback_fn):
        """Set an extra imgui callback for custom UI elements."""
        self._extra_callback = callback_fn

    def show(self):
        """Start the polyscope event loop with run/stop control."""
        import polyscope as ps
        from polyscope import imgui
        import time as _time

        def on_update():
            if imgui.Button('run & stop'):
                self._running = not self._running

            imgui.SameLine()
            if hasattr(self, '_last_frame_time') and self._last_frame_time > 0:
                imgui.Text(f"Frame: {self._frame}  ({self._last_frame_time*1000:.0f}ms)")
            else:
                imgui.Text(f"Frame: {self._frame}")

            if self._extra_callback is not None:
                self._extra_callback()

            if self._running:
                t0 = _time.time()
                self._engine.advance(animator=self._animator)
                self._last_frame_time = _time.time() - t0
                self._frame += 1
                self.update()

        self._last_frame_time = 0
        ps.set_user_callback(on_update)
        ps.show()
