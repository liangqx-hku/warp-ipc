"""
Real-time 3D renderer for warp_ipc simulations using Warp's OpenGLRenderer.

Usage:
    from warp_ipc.render import try_create_renderer

    renderer = try_create_renderer(scene, state, title="My Simulation")
    for frame in range(n_frames):
        if renderer is not None and not renderer.is_running():
            break
        engine.advance()
        if renderer is not None:
            renderer.update(state)
    if renderer is not None:
        renderer.save()
"""

import sys
import logging
import numpy as np

logger = logging.getLogger(__name__)

MESH_COLORS = [
    (0.4, 0.6, 0.9),   # Blue
    (0.9, 0.4, 0.3),   # Red
    (0.3, 0.8, 0.4),   # Green
    (0.9, 0.7, 0.2),   # Yellow
    (0.7, 0.4, 0.8),   # Purple
    (0.2, 0.8, 0.8),   # Cyan
]


class SimRenderer:
    """Wraps Warp's OpenGLRenderer for warp_ipc simulations."""

    def __init__(
        self,
        scene,
        state,
        title="warp_ipc",
        camera_pos=None,
        camera_front=None,
        screen_width=1280,
        screen_height=720,
    ):
        import warp.render

        # Extract per-mesh info from scene (before merge)
        self._mesh_infos = []
        vert_offset = 0
        for m in scene._meshes:
            n_v = len(m['positions'])
            self._mesh_infos.append({
                'n_verts': n_v,
                'vert_offset': vert_offset,
                'surf_tris': np.array(m['surf_tris'], dtype=np.int32),
            })
            vert_offset += n_v

        # Compute bounding box for auto camera
        pos = state.get_positions_numpy()
        bb_min = np.min(pos, axis=0)
        bb_max = np.max(pos, axis=0)
        center = (bb_min + bb_max) * 0.5
        extent = bb_max - bb_min
        max_ext = max(float(np.max(extent)), 0.5)

        if camera_pos is None:
            camera_pos = (
                float(center[0]) + max_ext * 1.2,
                float(center[1]) + max_ext * 0.8,
                float(center[2]) + max_ext * 2.5,
            )
        if camera_front is None:
            dx = float(center[0]) - camera_pos[0]
            dy = float(center[1]) - camera_pos[1]
            dz = float(center[2]) - camera_pos[2]
            norm = (dx * dx + dy * dy + dz * dz) ** 0.5
            if norm > 1e-10:
                camera_front = (dx / norm, dy / norm, dz / norm)
            else:
                camera_front = (0.0, -0.2, -1.0)

        has_planes = len(scene._half_planes) > 0

        self._renderer = warp.render.OpenGLRenderer(
            title=title,
            screen_width=screen_width,
            screen_height=screen_height,
            camera_pos=camera_pos,
            camera_front=camera_front,
            far_plane=max_ext * 20,
            near_plane=max(max_ext * 0.005, 0.01),
            up_axis="Y",
            vsync=False,
            draw_grid=not has_planes,
        )

        # Render half-planes as ground surfaces
        for i, (origin, normal) in enumerate(scene._half_planes):
            # Warp render_ground plane convention: (nx, ny, nz, d)
            # where the plane equation is n·x = d
            d = float(np.dot(normal, origin))
            self._renderer.render_ground(
                size=max_ext * 5,
                plane=(float(normal[0]), float(normal[1]), float(normal[2]), d),
            )

        self._sim_time = 0.0
        self._dt = scene._dt

    def update(self, state):
        """Render one frame with current simulation state."""
        pos = state.get_positions_numpy().astype(np.float32)

        self._renderer.begin_frame(self._sim_time)

        for i, info in enumerate(self._mesh_infos):
            offset = info['vert_offset']
            n_v = info['n_verts']
            mesh_pos = pos[offset:offset + n_v]
            color = MESH_COLORS[i % len(MESH_COLORS)]
            self._renderer.render_mesh(
                f"mesh_{i}",
                mesh_pos,
                info['surf_tris'],
                colors=color,
                smooth_shading=True,
            )

        self._renderer.end_frame()
        self._sim_time += self._dt

    def is_running(self):
        """Check if the render window is still open."""
        return self._renderer.is_running()

    def save(self):
        """Keep the window open for interactive viewing after simulation ends."""
        self._renderer.save()

    def clear(self):
        """Release resources and close the window."""
        self._renderer.clear()


def try_create_renderer(scene, state, **kwargs):
    """Try to create a SimRenderer; return None on failure or if --no-gui is set."""
    if '--no-gui' in sys.argv:
        return None
    try:
        return SimRenderer(scene, state, **kwargs)
    except Exception as e:
        logger.warning("  (Rendering disabled: %s)", e)
        return None
