"""
ds_controller.py -- Step 6: DS -> joint velocities for the Panda.

At every control step (x = measured TCP position, q = measured joint angles):

  1. x_dot   = M(x) f(x)                                  modulated DS (modulation3d.py)
  2. x_dot  <- x_dot * min(1, v_lim / ||x_dot||)           Cartesian speed limit, direction kept, with
                                                           v_lim = min(v_max, ||x_dot_prev|| + a_max dt)
                                                           (speed can rise by at most a_max per second)
  3. q_dot   = J_p^+(q) x_dot                               PRIMARY task: the brief's  q_dot = J^+ x_dot_mod
             + (J_o N_p)^+ (w_des - J_o J_p^+ x_dot)       secondary: keep the gripper orientation
             + N_po k_post (q_rest - q)                     tertiary: comfortable posture (redundancy)
  4. q_dot  <- q_dot * min(1, min_i qd_max_i / |q_dot_i|)   joint speed limits, direction kept
  5. joint position limits: a joint moving towards a limit is slowed down to zero inside a margin

J_p^+ is a damped pseudoinverse with damping that grows only near singularities
(Chiaverini/Nakamura), so far from singularities it is the exact pseudoinverse.
N_p = I - J_p^+ J_p is the null-space projector of the position task: the secondary and tertiary
tasks never disturb the end-effector velocity (7 joints - 3 position DOF = 4 redundant DOF).

Uniform scalings (steps 2 and 4, and the acceleration limit) multiply x_dot by a positive scalar: the end-effector follows the
same path, just slower. Obstacle avoidance (n^T x_dot = 0 on the surface) and convergence are kept.
"""
from __future__ import annotations

import numpy as np


def damped_pinv(J, eps=0.04, lam_max=0.05):
    """J^+ with adaptive damping: lambda^2 = lam_max^2 (1 - (s_min/eps)^2) if s_min < eps, else 0."""
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    s_min = S[-1]
    lam2 = lam_max ** 2 * (1 - (s_min / eps) ** 2) if s_min < eps else 0.0
    return Vt.T @ np.diag(S / (S ** 2 + lam2)) @ U.T, s_min


def orientation_error(R_des, R):
    """Rotation vector (world frame) that takes R to R_des (exact log map)."""
    Re = R_des @ R.T
    c = np.clip((np.trace(Re) - 1) / 2, -1, 1)
    th = np.arccos(c)
    v = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return v if th < 1e-6 else v * th / np.sin(th)


def gripper_down(yaw):
    """Hand orientation: z-axis pointing down, rotated by `yaw` about the vertical axis."""
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return Rz @ np.diag([1.0, -1.0, -1.0])


class DSController:
    def __init__(self, f_mod, q_min, q_max, qd_max, v_max=1.7, a_max=13.0, dt=0.002, R_des=None, q_rest=None,
                 k_ori=4.0, k_post=1.0, limit_margin=0.15, ori_eps=0.3, ori_lam=0.15):
        self.f_mod = f_mod
        self.q_min, self.q_max = np.asarray(q_min, float), np.asarray(q_max, float)
        self.qd_max = np.asarray(qd_max, float)
        self.v_max, self.R_des, self.k_ori, self.k_post = v_max, R_des, k_ori, k_post
        self.q_rest = None if q_rest is None else np.asarray(q_rest, float)
        self.margin = limit_margin
        self.ori_eps, self.ori_lam = ori_eps, ori_lam
        self.a_max, self.dt = a_max, dt
        self.reset()

    def reset(self):
        """Call at the start of every run (the robot starts at rest)."""
        self.prev_speed = 0.0

    def __call__(self, x, R, Jp, Jr, q):
        """x, R: measured TCP position and hand orientation; Jp, Jr: 3x7 Jacobians; q: joint angles."""
        n = len(q)
        # 1-2: modulated DS + Cartesian speed limit
        xd_mod = self.f_mod(x)
        speed = np.linalg.norm(xd_mod)
        v_lim = min(self.v_max, self.prev_speed + self.a_max * self.dt)
        s_cart = min(1.0, v_lim / speed) if speed > 0 else 1.0
        xd = s_cart * xd_mod
        # 3: task-priority inverse kinematics
        Jp_pinv, s_min = damped_pinv(Jp)
        qd = Jp_pinv @ xd
        Np = np.eye(n) - Jp_pinv @ Jp
        if self.R_des is not None:
            w = self.k_ori * orientation_error(self.R_des, R)
            JoN = Jr @ Np
            # damped early: near an algorithmic singularity (position + orientation not both feasible)
            # the orientation gives way a little instead of demanding huge joint speeds
            JoN_pinv, _ = damped_pinv(JoN, eps=self.ori_eps, lam_max=self.ori_lam)
            qd = qd + JoN_pinv @ (w - Jr @ qd)
            Npo = Np @ (np.eye(n) - JoN_pinv @ JoN)
        else:
            Npo = Np
        if self.q_rest is not None:
            qd = qd + Npo @ (self.k_post * (self.q_rest - q))
        # 4: joint speed limits (uniform scaling)
        ratio = np.max(np.abs(qd) / self.qd_max)
        s_joint = 1.0 / ratio if ratio > 1 else 1.0
        qd = s_joint * qd
        # 5: joint position limits: slow a joint down to 0 inside the margin when it moves outwards
        lo = np.clip((q - self.q_min) / self.margin, 0, 1)
        hi = np.clip((self.q_max - q) / self.margin, 0, 1)
        qd = np.where(qd < 0, qd * lo, qd * hi)
        self.prev_speed = s_joint * np.linalg.norm(xd)          # TCP speed actually commanded
        return qd, dict(xd_mod=xd_mod, xd_cmd=xd, s_cart=s_cart, s_joint=s_joint, sigma_min=s_min)
