"""
RotatingMotor: ABD constraint that maintains angular velocity.

In libuipc, RotatingMotor uses SoftTransformConstraint with:
  - translation_strength = 0 (free to translate/fall)
  - rotation_strength = strength (constrained rotation)

The STC energy operates on the 12-vector of proxy DOFs:
  E_STC = 0.5 * (q - q_aim)^T * M_stc * (q - q_aim)
where M_stc = M_proxy with blocks scaled by strength ratios.

Usage:
    motor = RotatingMotor(state, abd_id=0, axis=[1,0,0], rot_vel=np.pi, strength=100)
    # In animator callback:
    motor.animate(state, dt)
"""

import numpy as np
import warp as wp
from ..core.types import vec3d, vec4i, mat1212d


def _rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Compute 3x3 rotation matrix from axis-angle (Rodrigues' formula)."""
    axis = axis / np.linalg.norm(axis)
    c = np.cos(angle)
    s = np.sin(angle)
    t = 1.0 - c
    x, y, z = axis
    return np.array([
        [t*x*x + c,   t*x*y - s*z, t*x*z + s*y],
        [t*x*y + s*z, t*y*y + c,   t*y*z - s*x],
        [t*x*z - s*y, t*y*z + s*x, t*z*z + c],
    ], dtype=np.float64)


def setup_stc(state, device="cuda:0"):
    """Initialize STC arrays on SimState. Called once before building IPCEngine.

    After RotatingMotor(s) are created, call this to finalize the STC buffers.
    """
    if not hasattr(state, '_stc_motors') or not state._stc_motors:
        state.stc_enabled = False
        return

    n_abd = state.n_abd_bodies
    state.stc_enabled = True

    # Build combined STC mass array (all-zeros for non-STC bodies)
    stc_mass_np = np.zeros((n_abd, 12, 12), dtype=np.float64)
    for motor in state._stc_motors:
        stc_mass_np[motor.abd_id] = motor._M_stc_np
    state.abd_stc_mass = wp.array(stc_mass_np, dtype=mat1212d, device=device)

    # Build STC aim array (full n_verts, only proxy positions matter)
    aim_np = state.get_positions_numpy().copy()  # Start with current positions
    state.abd_stc_aim = wp.array(aim_np, dtype=vec3d, device=device)


class RotatingMotor:
    """ABD rotating motor constraint via Soft Transform Constraint.

    Constrains ROTATION only (translation_strength=0, rotation_strength=strength).
    The cube can fall freely under gravity while rotating at the target angular velocity.

    Args:
        state: SimState after scene.build()
        abd_id: Index of the ABD body (0-based)
        axis: Rotation axis (3-vector, will be normalized)
        rot_vel: Angular velocity in rad/s
        strength: Rotation constraint strength (default 100, matching libuipc)
    """

    def __init__(self, state, abd_id: int, axis, rot_vel: float, strength: float = 100.0):
        self.abd_id = abd_id
        self.axis = np.asarray(axis, dtype=np.float64).flatten()
        self.axis = self.axis / np.linalg.norm(self.axis)
        self.rot_vel = rot_vel
        self.strength = strength
        self.angle = 0.0
        self._device = state.device

        # Extract proxy info
        self.proxy_idx = state.abd_proxy_idx.numpy()[abd_id]

        # Store initial proxy DOFs
        pos_np = state.get_positions_numpy()
        self.initial_A = np.array([
            pos_np[self.proxy_idx[0]],
            pos_np[self.proxy_idx[1]],
            pos_np[self.proxy_idx[2]],
        ], dtype=np.float64)
        self.initial_p = pos_np[self.proxy_idx[3]].copy()

        # Compute constraint mass matrix: M_proxy scaled by strength ratios
        # warp_ipc proxy order: [a1(0:9), p(9:12)]
        # RotatingMotor: translation_strength=0, rotation_strength=strength
        M_proxy = state.abd_proxy_mass.numpy()[abd_id]
        M_stc = M_proxy.copy()

        trans_strength = 0.0
        rot_strength = strength
        cross_strength = np.sqrt(trans_strength * rot_strength)  # = 0

        M_stc[0:9, 0:9] *= rot_strength
        M_stc[0:9, 9:12] *= cross_strength
        M_stc[9:12, 0:9] *= cross_strength
        M_stc[9:12, 9:12] *= trans_strength

        self._M_stc_np = M_stc

        # Register on state
        if not hasattr(state, '_stc_motors'):
            state._stc_motors = []
        state._stc_motors.append(self)

    def disable(self, state):
        """Disable the motor by zeroing its STC mass matrix."""
        stc_mass_np = state.abd_stc_mass.numpy()
        stc_mass_np[self.abd_id] = 0.0
        state.abd_stc_mass = wp.array(stc_mass_np, dtype=mat1212d, device=self._device)

    def enable(self, state):
        """Re-enable the motor by restoring its STC mass matrix."""
        stc_mass_np = state.abd_stc_mass.numpy()
        stc_mass_np[self.abd_id] = self._M_stc_np
        state.abd_stc_mass = wp.array(stc_mass_np, dtype=mat1212d, device=self._device)

    def animate(self, state, dt: float):
        """Update STC aim proxy DOFs for the next frame.

        Matches libuipc RotatingMotor::animate which uses prerotate on the
        PREVIOUS AIM transform (not the solved state). This means the aim
        accumulates rotation each frame: aim = R^n * T0, regardless of
        whether the solver achieved the target. This builds up STC force
        when the body is stuck in contact.

        The rotation is LEFT-multiplied: A_aim = R @ A_prev_aim
        (matching Eigen Transform::prerotate).
        """
        R = _rotation_matrix(self.axis, self.rot_vel * dt)

        # Read PREVIOUS AIM (not current solved state!)
        # libuipc: transform_view is shared with aim_transform, so animate()
        # reads the previous aim and writes the new aim.
        aim_np = state.abd_stc_aim.numpy()
        A_prev_aim = np.array([
            aim_np[self.proxy_idx[0]],
            aim_np[self.proxy_idx[1]],
            aim_np[self.proxy_idx[2]],
        ], dtype=np.float64)  # shape (3,3), rows = a1, a2, a3

        # Prerotate: A_mat_new = R * A_mat_old (libuipc convention, rows = a_i)
        # Since A_prev_aim has a_i as ROWS: A_aim = R @ A_prev_aim
        A_aim = R @ A_prev_aim

        # Translation: keep current solved position (unconstrained, strength=0)
        pos_np = state.get_positions_numpy()
        p_current = pos_np[self.proxy_idx[3]]

        aim_np[self.proxy_idx[0]] = A_aim[0]
        aim_np[self.proxy_idx[1]] = A_aim[1]
        aim_np[self.proxy_idx[2]] = A_aim[2]
        aim_np[self.proxy_idx[3]] = p_current
        state.abd_stc_aim = wp.array(aim_np, dtype=vec3d, device=self._device)


class SoftTransformConstraint:
    """General ABD Soft Transform Constraint.

    Constrains both translation and rotation with configurable strengths.
    The animator sets the target transform each frame.

    Args:
        state: SimState after scene.build()
        abd_id: Index of the ABD body (0-based)
        translation_strength: Strength for translation constraint
        rotation_strength: Strength for rotation constraint
    """

    def __init__(self, state, abd_id: int,
                 translation_strength: float = 100.0,
                 rotation_strength: float = 100.0):
        self.abd_id = abd_id
        self.translation_strength = translation_strength
        self.rotation_strength = rotation_strength
        self._device = state.device

        # Extract proxy info
        self.proxy_idx = state.abd_proxy_idx.numpy()[abd_id]

        # Store initial proxy DOFs (rest frame)
        pos_np = state.get_positions_numpy()
        self.initial_A = np.array([
            pos_np[self.proxy_idx[0]],
            pos_np[self.proxy_idx[1]],
            pos_np[self.proxy_idx[2]],
        ], dtype=np.float64)
        self.initial_p = pos_np[self.proxy_idx[3]].copy()

        # Compute constraint mass matrix
        M_proxy = state.abd_proxy_mass.numpy()[abd_id]
        M_stc = M_proxy.copy()

        cross_strength = np.sqrt(translation_strength * rotation_strength)

        M_stc[0:9, 0:9] *= rotation_strength
        M_stc[0:9, 9:12] *= cross_strength
        M_stc[9:12, 0:9] *= cross_strength
        M_stc[9:12, 9:12] *= translation_strength

        self._M_stc_np = M_stc

        # Register on state
        if not hasattr(state, '_stc_motors'):
            state._stc_motors = []
        state._stc_motors.append(self)

    def set_target_transform(self, state, rotation: np.ndarray, translation: np.ndarray):
        """Set the STC aim transform.

        Args:
            rotation: 3x3 rotation matrix
            translation: (3,) translation vector
        """
        R = np.asarray(rotation, dtype=np.float64)
        t = np.asarray(translation, dtype=np.float64).flatten()

        # Target proxy DOFs: a1=R[0,:], a2=R[1,:], a3=R[2,:], p=t
        aim_np = state.abd_stc_aim.numpy()
        aim_np[self.proxy_idx[0]] = R[0, :]
        aim_np[self.proxy_idx[1]] = R[1, :]
        aim_np[self.proxy_idx[2]] = R[2, :]
        aim_np[self.proxy_idx[3]] = t
        state.abd_stc_aim = wp.array(aim_np, dtype=vec3d, device=self._device)
