"""
Articulation constraint mixin: revolute joints, prismatic joints,
and external articulation constraints.
"""

import numpy as np
import warp as wp
from ..core.types import vec3d, mat1212d
from ..kernels.joints import (
    revolute_joint_energy_kernel,
    revolute_joint_gradient_kernel,
    prismatic_joint_energy_kernel,
    prismatic_joint_gradient_kernel,
)
from ..kernels.abd import scatter_cross_body_to_bsr_kernel

class ArticulationMixin:
    """Mixin: Articulation constraint mixin: revolute joints, prismatic joints,"""

    def _rj_precompute(self):
        """Precompute constant Hessian blocks and GPU arrays for revolute joints."""
        s = self.state
        n_joints = s.n_revolute_joints
        proxy_idx = s.abd_proxy_idx.numpy()
        device = self.device

        # Precompute H_AA, H_BB, and H_AB for each joint (constant)
        self._rj_hessians = []  # list of (body_id, H_12x12) diagonal blocks
        self._rj_cross_hessians = []  # list of (body_a, body_b, H_ab_12x12)
        # GPU arrays for joint data (avoid CPU roundtrip in energy/gradient)
        body_ids_np = np.zeros(n_joints * 2, dtype=np.int32)
        rest_pts_np = np.zeros((n_joints * 4, 3), dtype=np.float64)
        kappas_np = np.zeros(n_joints, dtype=np.float64)

        for ji in range(n_joints):
            body_a, body_b = s.revolute_joint_body_ids[ji]
            kappa = s.revolute_joint_kappas[ji]
            rest = s.revolute_joint_rest_positions[ji]  # (4, 3)
            r0, r1 = rest[0], rest[1]  # body A rest points
            r2, r3 = rest[2], rest[3]  # body B rest points

            H_aa = kappa * (self._rj_jtj(r0) + self._rj_jtj(r1))
            H_bb = kappa * (self._rj_jtj(r2) + self._rj_jtj(r3))
            self._rj_hessians.append((body_a, H_aa))
            self._rj_hessians.append((body_b, H_bb))

            H_ab = -kappa * (self._rj_jtj_cross(r0, r2) + self._rj_jtj_cross(r1, r3))
            self._rj_cross_hessians.append((body_a, body_b, H_ab))

            # GPU data
            body_ids_np[ji * 2] = body_a
            body_ids_np[ji * 2 + 1] = body_b
            rest_pts_np[ji * 4 + 0] = r0
            rest_pts_np[ji * 4 + 1] = r1
            rest_pts_np[ji * 4 + 2] = r2
            rest_pts_np[ji * 4 + 3] = r3
            kappas_np[ji] = kappa

        # Cache proxy index mapping
        self._rj_proxy_idx = proxy_idx
        # GPU arrays for joint kernels
        self._rj_body_ids_gpu = wp.array(body_ids_np, dtype=wp.int32, device=device)
        self._rj_rest_points_gpu = wp.array(rest_pts_np, dtype=vec3d, device=device)
        self._rj_kappas_gpu = wp.array(kappas_np, dtype=wp.float64, device=device)
        self._rj_energy_gpu = wp.zeros(n_joints, dtype=wp.float64, device=device)

    @staticmethod
    def _make_abd_J(r):
        """Build 3x12 Jacobian: x = [a1.r, a2.r, a3.r] + p."""
        J = np.zeros((3, 12), dtype=np.float64)
        for k in range(3):
            J[k, 3*k:3*k+3] = r
            J[k, 9+k] = 1.0
        return J

    @staticmethod
    def _rj_jtj(r):
        """Compute J^T*J for ABD rest point r (12x12 constant matrix).

        q-ordering: [a1(3), a2(3), a3(3), p(3)]
        """
        H = np.zeros((12, 12), dtype=np.float64)
        rr = np.outer(r, r)
        for m in range(3):
            H[3*m:3*m+3, 3*m:3*m+3] = rr
            for i in range(3):
                H[3*m+i, 9+m] = r[i]
                H[9+m, 3*m+i] = r[i]
        H[9:12, 9:12] = np.eye(3)
        return H

    @staticmethod
    def _rj_jtj_cross(ra, rb):
        """Compute J_a^T * J_b for two different rest positions (cross-body)."""
        J_a = ArticulationMixin._make_abd_J(ra)
        J_b = ArticulationMixin._make_abd_J(rb)
        return J_a.T @ J_b

    def _rj_transform_point(self, pos_np, proxy, r):
        """Compute world position x = [dot(a1,r), dot(a2,r), dot(a3,r)] + p."""
        a1 = pos_np[proxy[0]]
        a2 = pos_np[proxy[1]]
        a3 = pos_np[proxy[2]]
        p = pos_np[proxy[3]]
        return np.array([np.dot(a1, r), np.dot(a2, r), np.dot(a3, r)]) + p

    def _rj_compute_energy(self):
        """Compute total revolute joint energy (CPU)."""
        s = self.state
        pos_np = s.positions.numpy()
        proxy_idx = self._rj_proxy_idx
        total_E = 0.0
        for ji in range(s.n_revolute_joints):
            body_a, body_b = s.revolute_joint_body_ids[ji]
            kappa = s.revolute_joint_kappas[ji]
            rest = s.revolute_joint_rest_positions[ji]
            x0 = self._rj_transform_point(pos_np, proxy_idx[body_a], rest[0])
            x1 = self._rj_transform_point(pos_np, proxy_idx[body_a], rest[1])
            x2 = self._rj_transform_point(pos_np, proxy_idx[body_b], rest[2])
            x3 = self._rj_transform_point(pos_np, proxy_idx[body_b], rest[3])
            d0 = x0 - x2
            d1 = x1 - x3
            total_E += 0.5 * kappa * (np.dot(d0, d0) + np.dot(d1, d1))
        return total_E

    def _add_art_gradient_cpu(self):
        """Add articulation constraint gradient (CPU roundtrip, only for articulation).

        Articulation uses finite-difference Jacobians that can't easily be GPU-ified.
        RJ/PJ now use GPU kernels, so this only downloads/uploads for articulation.
        """
        s = self.state
        pos_np = s.positions.numpy()
        grad_np = self._gradient.numpy()
        self._art_add_gradient_np(pos_np, grad_np)
        self._gradient = wp.array(grad_np, dtype=vec3d, device=self.device)

    def _add_all_joint_gradients_cpu(self):
        """Batch all joint gradient CPU work: ONE download of pos+grad, ONE upload.

        Legacy method kept for backward compatibility. New code uses GPU kernels
        for RJ/PJ and _add_art_gradient_cpu for articulation.
        """
        s = self.state
        pos_np = s.positions.numpy()
        grad_np = self._gradient.numpy()

        if self._rj_enabled:
            self._rj_add_gradient_np(pos_np, grad_np)
        if self._pj_enabled:
            self._pj_add_gradient_np(pos_np, grad_np)
        if self._art_enabled:
            self._art_add_gradient_np(pos_np, grad_np)

        self._gradient = wp.array(grad_np, dtype=vec3d, device=self.device)

    def _rj_compute_energy_np(self, pos_np):
        """Compute revolute joint energy using pre-downloaded positions."""
        s = self.state
        proxy_idx = self._rj_proxy_idx
        total_E = 0.0
        for ji in range(s.n_revolute_joints):
            body_a, body_b = s.revolute_joint_body_ids[ji]
            kappa = s.revolute_joint_kappas[ji]
            rest = s.revolute_joint_rest_positions[ji]
            x0 = self._rj_transform_point(pos_np, proxy_idx[body_a], rest[0])
            x1 = self._rj_transform_point(pos_np, proxy_idx[body_a], rest[1])
            x2 = self._rj_transform_point(pos_np, proxy_idx[body_b], rest[2])
            x3 = self._rj_transform_point(pos_np, proxy_idx[body_b], rest[3])
            d0 = x0 - x2
            d1 = x1 - x3
            total_E += 0.5 * kappa * (np.dot(d0, d0) + np.dot(d1, d1))
        return total_E

    def _rj_add_gradient(self):
        """Add revolute joint gradient to proxy DOFs (CPU, then upload)."""
        s = self.state
        pos_np = s.positions.numpy()
        grad_np = self._gradient.numpy()
        proxy_idx = self._rj_proxy_idx

        for ji in range(s.n_revolute_joints):
            body_a, body_b = s.revolute_joint_body_ids[ji]
            kappa = s.revolute_joint_kappas[ji]
            rest = s.revolute_joint_rest_positions[ji]
            r0, r1, r2, r3 = rest[0], rest[1], rest[2], rest[3]

            x0 = self._rj_transform_point(pos_np, proxy_idx[body_a], r0)
            x1 = self._rj_transform_point(pos_np, proxy_idx[body_a], r1)
            x2 = self._rj_transform_point(pos_np, proxy_idx[body_b], r2)
            x3 = self._rj_transform_point(pos_np, proxy_idx[body_b], r3)
            d0 = x0 - x2
            d1 = x1 - x3

            # Body A gradient: K * (J0^T*d0 + J1^T*d1) → scatter to proxy verts
            pa = proxy_idx[body_a]
            for k in range(3):  # a1, a2, a3
                grad_np[pa[k]] += kappa * (d0[k] * r0 + d1[k] * r1)
            grad_np[pa[3]] += kappa * (d0 + d1)  # p

            # Body B gradient: K * (-J2^T*d0 - J3^T*d1)
            pb = proxy_idx[body_b]
            for k in range(3):
                grad_np[pb[k]] += kappa * (-d0[k] * r2 - d1[k] * r3)
            grad_np[pb[3]] += kappa * (-d0 - d1)

        self._gradient = wp.array(grad_np, dtype=vec3d, device=self.device)

    def _rj_add_gradient_np(self, pos_np, grad_np):
        """Add revolute joint gradient (in-place on pre-downloaded numpy arrays)."""
        s = self.state
        proxy_idx = self._rj_proxy_idx
        for ji in range(s.n_revolute_joints):
            body_a, body_b = s.revolute_joint_body_ids[ji]
            kappa = s.revolute_joint_kappas[ji]
            rest = s.revolute_joint_rest_positions[ji]
            r0, r1, r2, r3 = rest[0], rest[1], rest[2], rest[3]
            x0 = self._rj_transform_point(pos_np, proxy_idx[body_a], r0)
            x1 = self._rj_transform_point(pos_np, proxy_idx[body_a], r1)
            x2 = self._rj_transform_point(pos_np, proxy_idx[body_b], r2)
            x3 = self._rj_transform_point(pos_np, proxy_idx[body_b], r3)
            d0 = x0 - x2
            d1 = x1 - x3
            pa = proxy_idx[body_a]
            for k in range(3):
                grad_np[pa[k]] += kappa * (d0[k] * r0 + d1[k] * r1)
            grad_np[pa[3]] += kappa * (d0 + d1)
            pb = proxy_idx[body_b]
            for k in range(3):
                grad_np[pb[k]] += kappa * (-d0[k] * r2 - d1[k] * r3)
            grad_np[pb[3]] += kappa * (-d0 - d1)

    def _rj_add_hessian(self, combined_np):
        """Add precomputed revolute joint Hessian blocks to combined_hessian (CPU)."""
        for body_id, H in self._rj_hessians:
            combined_np[body_id] += H

    # ─────────────────────────────────────────────────────────────
    # Prismatic Joint (ABPJ) — CPU-side helpers
    # ─────────────────────────────────────────────────────────────

    @staticmethod
    def _pj_jtpj(r, t):
        """Compute J^T * P * J for prismatic joint.

        P = I - t*t^T projects out the axial component.
        Result is J^T*J minus the rank-1 correction v*v^T.
        """
        H = ArticulationMixin._rj_jtj(r)
        v = np.zeros(12, dtype=np.float64)
        for k in range(3):
            v[3*k:3*k+3] = t[k] * r
        v[9:12] = t
        H -= np.outer(v, v)
        return H

    @staticmethod
    def _pj_jtpj_cross(ra, rb, t):
        """Compute J_a^T * P * J_b for prismatic cross-body term.

        P = I - t*t^T projects out the axial component.
        """
        J_a = ArticulationMixin._make_abd_J(ra)
        J_b = ArticulationMixin._make_abd_J(rb)
        P = np.eye(3) - np.outer(t, t)
        return J_a.T @ P @ J_b

    def _pj_precompute(self):
        """Precompute constant Hessian blocks and GPU arrays for prismatic joints."""
        s = self.state
        n_joints = s.n_prismatic_joints
        proxy_idx = s.abd_proxy_idx.numpy()
        device = self.device

        self._pj_hessians = []
        self._pj_cross_hessians = []
        # GPU arrays
        body_ids_np = np.zeros(n_joints * 2, dtype=np.int32)
        rest_pts_np = np.zeros((n_joints * 4, 3), dtype=np.float64)
        kappas_np = np.zeros(n_joints, dtype=np.float64)
        axes_np = np.zeros((n_joints, 3), dtype=np.float64)

        for ji in range(n_joints):
            body_a, body_b = s.prismatic_joint_body_ids[ji]
            kappa = s.prismatic_joint_kappas[ji]
            rest = s.prismatic_joint_rest_positions[ji]
            t_world = s.prismatic_joint_axes[ji]
            c_bar_a, t_bar_a = rest[0], rest[1]
            c_bar_b, t_bar_b = rest[2], rest[3]

            half_len = 0.5
            r0_a = c_bar_a - half_len * t_bar_a
            r1_a = c_bar_a + half_len * t_bar_a
            r0_b = c_bar_b - half_len * t_bar_b
            r1_b = c_bar_b + half_len * t_bar_b

            H_aa = kappa * (self._pj_jtpj(r0_a, t_world) + self._pj_jtpj(r1_a, t_world))
            H_bb = kappa * (self._pj_jtpj(r0_b, t_world) + self._pj_jtpj(r1_b, t_world))
            self._pj_hessians.append((body_a, H_aa))
            self._pj_hessians.append((body_b, H_bb))

            H_ab = -kappa * (self._pj_jtpj_cross(r0_a, r0_b, t_world)
                             + self._pj_jtpj_cross(r1_a, r1_b, t_world))
            self._pj_cross_hessians.append((body_a, body_b, H_ab))

            # GPU data
            body_ids_np[ji * 2] = body_a
            body_ids_np[ji * 2 + 1] = body_b
            rest_pts_np[ji * 4 + 0] = r0_a
            rest_pts_np[ji * 4 + 1] = r1_a
            rest_pts_np[ji * 4 + 2] = r0_b
            rest_pts_np[ji * 4 + 3] = r1_b
            kappas_np[ji] = kappa
            axes_np[ji] = t_world

        self._pj_proxy_idx = proxy_idx
        # GPU arrays for joint kernels
        self._pj_body_ids_gpu = wp.array(body_ids_np, dtype=wp.int32, device=device)
        self._pj_rest_points_gpu = wp.array(rest_pts_np, dtype=vec3d, device=device)
        self._pj_kappas_gpu = wp.array(kappas_np, dtype=wp.float64, device=device)
        self._pj_axes_gpu = wp.array(axes_np, dtype=vec3d, device=device)
        self._pj_energy_gpu = wp.zeros(n_joints, dtype=wp.float64, device=device)

    def _pj_transform_point(self, pos_np, proxy, r):
        """Compute world position x = [dot(a1,r), dot(a2,r), dot(a3,r)] + p."""
        a1 = pos_np[proxy[0]]
        a2 = pos_np[proxy[1]]
        a3 = pos_np[proxy[2]]
        p = pos_np[proxy[3]]
        return np.array([np.dot(a1, r), np.dot(a2, r), np.dot(a3, r)]) + p

    def _pj_compute_energy(self):
        """Compute total prismatic joint energy (CPU)."""
        s = self.state
        pos_np = s.positions.numpy()
        proxy_idx = self._pj_proxy_idx
        total_E = 0.0
        for ji in range(s.n_prismatic_joints):
            body_a, body_b = s.prismatic_joint_body_ids[ji]
            kappa = s.prismatic_joint_kappas[ji]
            rest = s.prismatic_joint_rest_positions[ji]
            t_world = s.prismatic_joint_axes[ji]
            c_bar_a, t_bar_a = rest[0], rest[1]
            c_bar_b, t_bar_b = rest[2], rest[3]
            half_len = 0.5
            r0_a = c_bar_a - half_len * t_bar_a
            r1_a = c_bar_a + half_len * t_bar_a
            r0_b = c_bar_b - half_len * t_bar_b
            r1_b = c_bar_b + half_len * t_bar_b

            x0 = self._pj_transform_point(pos_np, proxy_idx[body_a], r0_a)
            x1 = self._pj_transform_point(pos_np, proxy_idx[body_a], r1_a)
            x2 = self._pj_transform_point(pos_np, proxy_idx[body_b], r0_b)
            x3 = self._pj_transform_point(pos_np, proxy_idx[body_b], r1_b)
            d0 = x0 - x2
            d1 = x1 - x3
            # Project out axial component: d_perp = d - (d·t)*t
            d0_perp = d0 - np.dot(d0, t_world) * t_world
            d1_perp = d1 - np.dot(d1, t_world) * t_world
            total_E += 0.5 * kappa * (np.dot(d0_perp, d0_perp) + np.dot(d1_perp, d1_perp))
        return total_E

    def _pj_compute_energy_np(self, pos_np):
        """Compute prismatic joint energy using pre-downloaded positions."""
        s = self.state
        proxy_idx = self._pj_proxy_idx
        total_E = 0.0
        for ji in range(s.n_prismatic_joints):
            body_a, body_b = s.prismatic_joint_body_ids[ji]
            kappa = s.prismatic_joint_kappas[ji]
            rest = s.prismatic_joint_rest_positions[ji]
            t_world = s.prismatic_joint_axes[ji]
            c_bar_a, t_bar_a = rest[0], rest[1]
            c_bar_b, t_bar_b = rest[2], rest[3]
            half_len = 0.5
            r0_a = c_bar_a - half_len * t_bar_a
            r1_a = c_bar_a + half_len * t_bar_a
            r0_b = c_bar_b - half_len * t_bar_b
            r1_b = c_bar_b + half_len * t_bar_b
            x0 = self._pj_transform_point(pos_np, proxy_idx[body_a], r0_a)
            x1 = self._pj_transform_point(pos_np, proxy_idx[body_a], r1_a)
            x2 = self._pj_transform_point(pos_np, proxy_idx[body_b], r0_b)
            x3 = self._pj_transform_point(pos_np, proxy_idx[body_b], r1_b)
            d0 = x0 - x2
            d1 = x1 - x3
            d0_perp = d0 - np.dot(d0, t_world) * t_world
            d1_perp = d1 - np.dot(d1, t_world) * t_world
            total_E += 0.5 * kappa * (np.dot(d0_perp, d0_perp) + np.dot(d1_perp, d1_perp))
        return total_E

    def _pj_add_gradient(self):
        """Add prismatic joint gradient to proxy DOFs (CPU, then upload)."""
        s = self.state
        pos_np = s.positions.numpy()
        grad_np = self._gradient.numpy()
        proxy_idx = self._pj_proxy_idx

        for ji in range(s.n_prismatic_joints):
            body_a, body_b = s.prismatic_joint_body_ids[ji]
            kappa = s.prismatic_joint_kappas[ji]
            rest = s.prismatic_joint_rest_positions[ji]
            t_world = s.prismatic_joint_axes[ji]
            c_bar_a, t_bar_a = rest[0], rest[1]
            c_bar_b, t_bar_b = rest[2], rest[3]
            half_len = 0.5
            r0_a = c_bar_a - half_len * t_bar_a
            r1_a = c_bar_a + half_len * t_bar_a
            r0_b = c_bar_b - half_len * t_bar_b
            r1_b = c_bar_b + half_len * t_bar_b

            x0 = self._pj_transform_point(pos_np, proxy_idx[body_a], r0_a)
            x1 = self._pj_transform_point(pos_np, proxy_idx[body_a], r1_a)
            x2 = self._pj_transform_point(pos_np, proxy_idx[body_b], r0_b)
            x3 = self._pj_transform_point(pos_np, proxy_idx[body_b], r1_b)
            d0 = x0 - x2
            d1 = x1 - x3
            d0_perp = d0 - np.dot(d0, t_world) * t_world
            d1_perp = d1 - np.dot(d1, t_world) * t_world

            # Body A gradient
            pa = proxy_idx[body_a]
            for k in range(3):
                grad_np[pa[k]] += kappa * (d0_perp[k] * r0_a + d1_perp[k] * r1_a)
            grad_np[pa[3]] += kappa * (d0_perp + d1_perp)

            # Body B gradient
            pb = proxy_idx[body_b]
            for k in range(3):
                grad_np[pb[k]] += kappa * (-d0_perp[k] * r0_b - d1_perp[k] * r1_b)
            grad_np[pb[3]] += kappa * (-d0_perp - d1_perp)

        self._gradient = wp.array(grad_np, dtype=vec3d, device=self.device)

    def _pj_add_gradient_np(self, pos_np, grad_np):
        """Add prismatic joint gradient (in-place on pre-downloaded numpy arrays)."""
        s = self.state
        proxy_idx = self._pj_proxy_idx
        for ji in range(s.n_prismatic_joints):
            body_a, body_b = s.prismatic_joint_body_ids[ji]
            kappa = s.prismatic_joint_kappas[ji]
            rest = s.prismatic_joint_rest_positions[ji]
            t_world = s.prismatic_joint_axes[ji]
            c_bar_a, t_bar_a = rest[0], rest[1]
            c_bar_b, t_bar_b = rest[2], rest[3]
            half_len = 0.5
            r0_a = c_bar_a - half_len * t_bar_a
            r1_a = c_bar_a + half_len * t_bar_a
            r0_b = c_bar_b - half_len * t_bar_b
            r1_b = c_bar_b + half_len * t_bar_b
            x0 = self._pj_transform_point(pos_np, proxy_idx[body_a], r0_a)
            x1 = self._pj_transform_point(pos_np, proxy_idx[body_a], r1_a)
            x2 = self._pj_transform_point(pos_np, proxy_idx[body_b], r0_b)
            x3 = self._pj_transform_point(pos_np, proxy_idx[body_b], r1_b)
            d0 = x0 - x2
            d1 = x1 - x3
            d0_perp = d0 - np.dot(d0, t_world) * t_world
            d1_perp = d1 - np.dot(d1, t_world) * t_world
            pa = proxy_idx[body_a]
            for k in range(3):
                grad_np[pa[k]] += kappa * (d0_perp[k] * r0_a + d1_perp[k] * r1_a)
            grad_np[pa[3]] += kappa * (d0_perp + d1_perp)
            pb = proxy_idx[body_b]
            for k in range(3):
                grad_np[pb[k]] += kappa * (-d0_perp[k] * r0_b - d1_perp[k] * r1_b)
            grad_np[pb[3]] += kappa * (-d0_perp - d1_perp)

    def _pj_add_hessian(self, combined_np):
        """Add precomputed prismatic joint Hessian blocks to combined_hessian (CPU)."""
        for body_id, H in self._pj_hessians:
            combined_np[body_id] += H

    # ─────────────────────────────────────────────────────────────
    # External Articulation Constraint — CPU-side
    # ─────────────────────────────────────────────────────────────

    def _art_precompute(self):
        """Precompute articulation constraint data."""
        s = self.state
        self._art_proxy_idx = s.abd_proxy_idx.numpy()
        # Store q_prev for each body involved in articulations
        self._art_q_prev = {}  # body_id -> q_prev (12-vector)

    def _art_get_q(self, pos_np, proxy_idx, body_id):
        """Get the 12-DOF q vector [a1(3), a2(3), a3(3), p(3)] for a body."""
        p = proxy_idx[body_id]
        q = np.zeros(12, dtype=np.float64)
        q[0:3] = pos_np[p[0]]   # a1
        q[3:6] = pos_np[p[1]]   # a2
        q[6:9] = pos_np[p[2]]   # a3
        q[9:12] = pos_np[p[3]]  # p
        return q

    def _art_revolute_delta_theta(self, q_k, q_prev_k, basis_k, q_l, q_prev_l, basis_l):
        """Compute DeltaTheta for revolute joint (rotation angle change).

        basis_k = [b_bar_k(3), n_bar_k(3)]
        Uses atan2 to avoid zero-derivative at zero rotation:
          sin_alpha = 0.5*(n_k·b_l - b_k·n_l)
          cos_alpha = 0.5*(b_k·b_l + n_k·n_l)
          DeltaTheta = atan2(sin, cos)|curr - atan2(sin, cos)|prev
        """
        b_bar_k, n_bar_k = basis_k[:3], basis_k[3:6]
        b_bar_l, n_bar_l = basis_l[:3], basis_l[3:6]

        def _get_world_dirs(q, b_bar, n_bar):
            A = q[:9].reshape(3, 3)  # a1, a2, a3 as rows
            b_world = A @ b_bar
            n_world = A @ n_bar
            return b_world, n_world

        def _angle(b_k, n_k, b_l, n_l):
            cos_a = 0.5 * (np.dot(b_k, b_l) + np.dot(n_k, n_l))
            sin_a = 0.5 * (np.dot(n_k, b_l) - np.dot(b_k, n_l))
            return np.arctan2(sin_a, cos_a)

        b_k, n_k = _get_world_dirs(q_k, b_bar_k, n_bar_k)
        b_l, n_l = _get_world_dirs(q_l, b_bar_l, n_bar_l)
        b_k_prev, n_k_prev = _get_world_dirs(q_prev_k, b_bar_k, n_bar_k)
        b_l_prev, n_l_prev = _get_world_dirs(q_prev_l, b_bar_l, n_bar_l)

        alpha = _angle(b_k, n_k, b_l, n_l)
        alpha_prev = _angle(b_k_prev, n_k_prev, b_l_prev, n_l_prev)
        return alpha - alpha_prev

    def _art_prismatic_delta_theta(self, q_k, q_prev_k, basis_k, q_l, q_prev_l, basis_l):
        """Compute DeltaTheta for prismatic joint (displacement along axis).

        basis_k = [c_bar_k(3), t_bar_k(3)]
        DeltaTheta = (d_mid · t_avg) - (d_mid_prev · t_avg_prev)
        """
        c_bar_k, t_bar_k = basis_k[:3], basis_k[3:6]
        c_bar_l, t_bar_l = basis_l[:3], basis_l[3:6]

        def _get_ct(q, c_bar, t_bar):
            A = q[:9].reshape(3, 3)
            p = q[9:12]
            c_world = A @ c_bar + p
            t_world = A @ t_bar
            return c_world, t_world

        c_k, t_k = _get_ct(q_k, c_bar_k, t_bar_k)
        c_l, t_l = _get_ct(q_l, c_bar_l, t_bar_l)
        c_k_prev, t_k_prev = _get_ct(q_prev_k, c_bar_k, t_bar_k)
        c_l_prev, t_l_prev = _get_ct(q_prev_l, c_bar_l, t_bar_l)

        d_mid = 0.5 * (c_l - c_k)
        t_avg = t_k + t_l
        d_mid_prev = 0.5 * (c_l_prev - c_k_prev)
        t_avg_prev = t_k_prev + t_l_prev

        theta = np.dot(d_mid, t_avg)
        theta_prev = np.dot(d_mid_prev, t_avg_prev)
        return theta - theta_prev

    def _art_revolute_d_delta_theta_dq(self, q_k, q_prev_k, basis_k, q_l, q_prev_l, basis_l):
        """Compute gradient of DeltaTheta w.r.t. q = [q_k(12), q_l(12)] for revolute joint.

        Uses numerical differentiation for simplicity.
        """
        eps = 1e-7
        q_full = np.concatenate([q_k, q_l])
        q_prev_full = np.concatenate([q_prev_k, q_prev_l])
        grad = np.zeros(24, dtype=np.float64)
        for i in range(24):
            q_plus = q_full.copy()
            q_plus[i] += eps
            if i < 12:
                dt_plus = self._art_revolute_delta_theta(q_plus[:12], q_prev_k, basis_k, q_plus[12:], q_prev_l, basis_l)
            else:
                dt_plus = self._art_revolute_delta_theta(q_plus[:12], q_prev_k, basis_k, q_plus[12:], q_prev_l, basis_l)
            q_minus = q_full.copy()
            q_minus[i] -= eps
            if i < 12:
                dt_minus = self._art_revolute_delta_theta(q_minus[:12], q_prev_k, basis_k, q_minus[12:], q_prev_l, basis_l)
            else:
                dt_minus = self._art_revolute_delta_theta(q_minus[:12], q_prev_k, basis_k, q_minus[12:], q_prev_l, basis_l)
            grad[i] = (dt_plus - dt_minus) / (2 * eps)
        return grad

    def _art_prismatic_d_delta_theta_dq(self, q_k, q_prev_k, basis_k, q_l, q_prev_l, basis_l):
        """Compute gradient of DeltaTheta w.r.t. q = [q_k(12), q_l(12)] for prismatic joint."""
        eps = 1e-7
        q_full = np.concatenate([q_k, q_l])
        grad = np.zeros(24, dtype=np.float64)
        for i in range(24):
            q_plus = q_full.copy()
            q_plus[i] += eps
            dt_plus = self._art_prismatic_delta_theta(q_plus[:12], q_prev_k, basis_k, q_plus[12:], q_prev_l, basis_l)
            q_minus = q_full.copy()
            q_minus[i] -= eps
            dt_minus = self._art_prismatic_delta_theta(q_minus[:12], q_prev_k, basis_k, q_minus[12:], q_prev_l, basis_l)
            grad[i] = (dt_plus - dt_minus) / (2 * eps)
        return grad

    def _art_compute_delta_theta(self, jnt, pos_np, proxy_idx, q_prevs):
        """Compute DeltaTheta for a single joint."""
        body_a, body_b = jnt['body_a'], jnt['body_b']
        q_k = self._art_get_q(pos_np, proxy_idx, body_a)
        q_l = self._art_get_q(pos_np, proxy_idx, body_b)
        q_prev_k = q_prevs.get(body_a, q_k.copy())
        q_prev_l = q_prevs.get(body_b, q_l.copy())

        if jnt['type'] == 'revolute':
            return self._art_revolute_delta_theta(q_k, q_prev_k, jnt['L_basis'], q_l, q_prev_l, jnt['R_basis'])
        else:  # prismatic
            return self._art_prismatic_delta_theta(q_k, q_prev_k, jnt['L_basis'], q_l, q_prev_l, jnt['R_basis'])

    def _art_compute_d_delta_theta_dq(self, jnt, pos_np, proxy_idx, q_prevs):
        """Compute dDeltaTheta/dQ for a single joint. Returns (24,) gradient."""
        body_a, body_b = jnt['body_a'], jnt['body_b']
        q_k = self._art_get_q(pos_np, proxy_idx, body_a)
        q_l = self._art_get_q(pos_np, proxy_idx, body_b)
        q_prev_k = q_prevs.get(body_a, q_k.copy())
        q_prev_l = q_prevs.get(body_b, q_l.copy())

        if jnt['type'] == 'revolute':
            return self._art_revolute_d_delta_theta_dq(q_k, q_prev_k, jnt['L_basis'], q_l, q_prev_l, jnt['R_basis'])
        else:  # prismatic
            return self._art_prismatic_d_delta_theta_dq(q_k, q_prev_k, jnt['L_basis'], q_l, q_prev_l, jnt['R_basis'])

    def _art_compute_energy(self):
        """Compute total articulation constraint energy (CPU)."""
        s = self.state
        pos_np = s.positions.numpy()
        proxy_idx = self._art_proxy_idx
        total_E = 0.0

        for art in s.articulation_constraints:
            joints = art['joints']
            M = art['mass_matrix']
            dtt = art['delta_theta_tilde']
            n = len(joints)

            # Compute DeltaTheta for each joint
            delta_thetas = np.zeros(n, dtype=np.float64)
            for i, jnt in enumerate(joints):
                delta_thetas[i] = self._art_compute_delta_theta(jnt, pos_np, proxy_idx, self._art_q_prev)

            # E = 0.5 * sum_ij (dt_i - dtt_i) * M_ij * (dt_j - dtt_j)
            diff = delta_thetas - dtt
            total_E += 0.5 * diff @ M @ diff

        return total_E

    def _art_compute_energy_np(self, pos_np):
        """Compute articulation constraint energy using pre-downloaded positions."""
        s = self.state
        proxy_idx = self._art_proxy_idx
        total_E = 0.0
        for art in s.articulation_constraints:
            joints = art['joints']
            M = art['mass_matrix']
            dtt = art['delta_theta_tilde']
            n = len(joints)
            delta_thetas = np.zeros(n, dtype=np.float64)
            for i, jnt in enumerate(joints):
                delta_thetas[i] = self._art_compute_delta_theta(jnt, pos_np, proxy_idx, self._art_q_prev)
            diff = delta_thetas - dtt
            total_E += 0.5 * diff @ M @ diff
        return total_E

    def _art_add_gradient(self):
        """Add articulation constraint gradient (CPU)."""
        s = self.state
        pos_np = s.positions.numpy()
        grad_np = self._gradient.numpy()
        proxy_idx = self._art_proxy_idx

        for art in s.articulation_constraints:
            joints = art['joints']
            M = art['mass_matrix']
            dtt = art['delta_theta_tilde']
            n = len(joints)

            # Compute DeltaTheta and G_theta for each joint
            delta_thetas = np.zeros(n, dtype=np.float64)
            for i, jnt in enumerate(joints):
                delta_thetas[i] = self._art_compute_delta_theta(jnt, pos_np, proxy_idx, self._art_q_prev)

            diff = delta_thetas - dtt
            G_theta = M @ diff  # (n,) — G_theta_i = sum_j M_ij * (dt_j - dtt_j)

            # Chain rule: dE/dq = sum_i G_theta_i * dDeltaTheta_i/dq
            for i, jnt in enumerate(joints):
                if abs(G_theta[i]) < 1e-15:
                    continue
                ddt_dq = self._art_compute_d_delta_theta_dq(jnt, pos_np, proxy_idx, self._art_q_prev)
                body_a, body_b = jnt['body_a'], jnt['body_b']

                # ddt_dq is [ddt/dq_k(12), ddt/dq_l(12)]
                g_k = G_theta[i] * ddt_dq[:12]  # gradient w.r.t. body A q
                g_l = G_theta[i] * ddt_dq[12:]  # gradient w.r.t. body B q

                # Scatter to proxy DOFs
                pa = proxy_idx[body_a]
                for k in range(4):
                    grad_np[pa[k]] += g_k[3*k:3*k+3]

                pb = proxy_idx[body_b]
                for k in range(4):
                    grad_np[pb[k]] += g_l[3*k:3*k+3]

        self._gradient = wp.array(grad_np, dtype=vec3d, device=self.device)

    def _art_add_gradient_np(self, pos_np, grad_np):
        """Add articulation constraint gradient (in-place on pre-downloaded numpy arrays)."""
        s = self.state
        proxy_idx = self._art_proxy_idx
        for art in s.articulation_constraints:
            joints = art['joints']
            M = art['mass_matrix']
            dtt = art['delta_theta_tilde']
            n = len(joints)
            delta_thetas = np.zeros(n, dtype=np.float64)
            for i, jnt in enumerate(joints):
                delta_thetas[i] = self._art_compute_delta_theta(jnt, pos_np, proxy_idx, self._art_q_prev)
            diff = delta_thetas - dtt
            G_theta = M @ diff
            for i, jnt in enumerate(joints):
                if abs(G_theta[i]) < 1e-15:
                    continue
                ddt_dq = self._art_compute_d_delta_theta_dq(jnt, pos_np, proxy_idx, self._art_q_prev)
                body_a, body_b = jnt['body_a'], jnt['body_b']
                g_k = G_theta[i] * ddt_dq[:12]
                g_l = G_theta[i] * ddt_dq[12:]
                pa = proxy_idx[body_a]
                for k in range(4):
                    grad_np[pa[k]] += g_k[3*k:3*k+3]
                pb = proxy_idx[body_b]
                for k in range(4):
                    grad_np[pb[k]] += g_l[3*k:3*k+3]

    def _art_add_hessian(self, combined_np, cross_blocks):
        """Add articulation constraint Hessian (Gauss-Newton approximation, CPU).

        Args:
            combined_np: per-body 12x12 diagonal blocks (modified in-place)
            cross_blocks: list to append (body_a, body_b, H_12x12) cross-body blocks
        """
        s = self.state
        pos_np = s.positions.numpy()
        proxy_idx = self._art_proxy_idx

        for art in s.articulation_constraints:
            joints = art['joints']
            M = art['mass_matrix']
            n = len(joints)

            # Compute dDeltaTheta/dQ for each joint
            ddt_dqs = []
            for jnt in joints:
                ddt_dqs.append(self._art_compute_d_delta_theta_dq(jnt, pos_np, proxy_idx, self._art_q_prev))

            # Gauss-Newton Hessian: H = sum_ij M_ij * ddt_i/dQ * ddt_j/dQ^T
            for i, jnt_i in enumerate(joints):
                for j, jnt_j in enumerate(joints):
                    m_ij = M[i, j]
                    if abs(m_ij) < 1e-15:
                        continue

                    ddt_i = ddt_dqs[i]  # (24,): [body_a_i(12), body_b_i(12)]
                    ddt_j = ddt_dqs[j]  # (24,): [body_a_j(12), body_b_j(12)]

                    bodies_i = [jnt_i['body_a'], jnt_i['body_b']]
                    bodies_j = [jnt_j['body_a'], jnt_j['body_b']]

                    for bi_idx, body_i in enumerate(bodies_i):
                        for bj_idx, body_j in enumerate(bodies_j):
                            gi = ddt_i[12*bi_idx:12*bi_idx+12]
                            gj = ddt_j[12*bj_idx:12*bj_idx+12]
                            H_block = m_ij * np.outer(gi, gj)
                            if body_i == body_j:
                                combined_np[body_i] += H_block
                            elif body_i < body_j:
                                # Only emit upper-triangle direction (a<b).
                                # The full (i,j)+(j,i) double loop with symmetric M
                                # already accumulates all contributions to H[a,b] in
                                # upper-triangle iterations. Lower-triangle entries
                                # are H[b,a]=H[a,b]^T by symmetry — skip them and
                                # let the caller add transpose downstream.
                                cross_blocks.append((body_i, body_j, H_block))

    def _art_update_q_prev(self):
        """Store current q as q_prev for next frame's DeltaTheta computation."""
        s = self.state
        pos_np = s.positions.numpy()
        proxy_idx = self._art_proxy_idx
        for art in s.articulation_constraints:
            for jnt in art['joints']:
                for body_id in [jnt['body_a'], jnt['body_b']]:
                    self._art_q_prev[body_id] = self._art_get_q(pos_np, proxy_idx, body_id)

    def _scatter_cross_body_hessian_to_bsr(self, H_bsr, cross_blocks):
        """Scatter cross-body 12x12 Hessian blocks to BSR matrix (GPU kernel).

        For each (body_a, body_b, H_12x12), writes the 4x4 grid of 3x3
        sub-blocks to BSR entries at (proxy_a[i], proxy_b[j]).

        Uses a GPU kernel with pre-cached BSR entry indices (sparsity pattern
        is fixed). No full BSR values download/upload needed.

        Args:
            H_bsr: warp BsrMatrix with offsets/columns/values on GPU
            cross_blocks: list of (body_a, body_b, H_12x12_numpy)
        """
        if not cross_blocks:
            return

        # Build cached BSR entry index map on first call
        if not hasattr(self, '_cross_body_bsr_cache'):
            self._cross_body_bsr_cache = {}
            proxy_idx_np = self._cached_abd_proxy_idx_np
            offsets_np = H_bsr.offsets.numpy()
            columns_np = H_bsr.columns.numpy()
            joint_body_pairs = set()
            s = self.state
            for rj in getattr(s, 'revolute_joints', []):
                joint_body_pairs.add((rj['body_a'], rj['body_b']))
            for pj in getattr(s, 'prismatic_joints', []):
                joint_body_pairs.add((pj['body_a'], pj['body_b']))
            for art in getattr(s, 'articulation_constraints', []):
                for jnt in art['joints']:
                    joint_body_pairs.add((jnt['body_a'], jnt['body_b']))
            for (ba, bb) in joint_body_pairs:
                # Cache both (a,b) and (b,a) directions for symmetric scatter
                for (src, dst) in [(ba, bb), (bb, ba)]:
                    if (src, dst) in self._cross_body_bsr_cache:
                        continue
                    ps = proxy_idx_np[src]
                    pd = proxy_idx_np[dst]
                    indices = np.zeros(16, dtype=np.int32)
                    for bi in range(4):
                        vi = ps[bi]
                        row_start = offsets_np[vi]
                        row_end = offsets_np[vi + 1]
                        row_cols = columns_np[row_start:row_end]
                        for bj in range(4):
                            vj = pd[bj]
                            local_idx = np.searchsorted(row_cols, vj)
                            if local_idx < len(row_cols) and row_cols[local_idx] == vj:
                                indices[bi * 4 + bj] = row_start + local_idx
                            else:
                                indices[bi * 4 + bj] = -1
                    self._cross_body_bsr_cache[(src, dst)] = indices

        # Build flat index + hessian arrays for GPU kernel
        # Include both (a,b) and (b,a) transpose for BSR symmetry
        sym_blocks = []
        for (body_a, body_b, H_12x12) in cross_blocks:
            sym_blocks.append((body_a, body_b, H_12x12))
            sym_blocks.append((body_b, body_a, H_12x12.T))

        n_pairs = len(sym_blocks)
        all_indices = np.empty(n_pairs * 16, dtype=np.int32)
        all_hessians = np.empty((n_pairs, 12, 12), dtype=np.float64)

        for i, (ba, bb, H_12x12) in enumerate(sym_blocks):
            cached = self._cross_body_bsr_cache.get((ba, bb))
            if cached is not None:
                all_indices[i * 16:(i + 1) * 16] = cached
            else:
                all_indices[i * 16:(i + 1) * 16] = -1
            all_hessians[i] = H_12x12

        # Upload small arrays and run GPU scatter
        idx_gpu = wp.array(all_indices, dtype=wp.int32, device=self.device)
        hess_gpu = wp.array(all_hessians, dtype=mat1212d, device=self.device)

        wp.launch(
            scatter_cross_body_to_bsr_kernel, dim=n_pairs,
            inputs=[H_bsr.values, idx_gpu, hess_gpu],
            device=self.device,
        )

