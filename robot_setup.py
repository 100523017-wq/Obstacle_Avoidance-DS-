"""
robot_setup.py -- Step 5: put the 3D DS, the attractor and the obstacle inside the Panda's workspace.

The DS lives in "DS units" (the GUI coordinates of Exercise 1). It is mapped to the robot base frame
(metres) by a similarity transform

    x_r = x*_r + s R (x_ds - x*_ds)          (s: scale, R: rotation about the vertical axis)
    f_r(x_r) = s R f_ds( x*_ds + R^T (x_r - x*_r) / s )

so the attractor moves to x*_r and the learned shape is kept. Stability is preserved:
V_r(x_r) = (x_r - x*_r)^T (R P R^T / s^2) (x_r - x*_r) satisfies V_r_dot = V_dot < 0.

The obstacle is defined directly in the robot frame (metres) with modulation3d.Obstacle3D.
"""
from __future__ import annotations

import os

import numpy as np

from ds3d import LiftedLPVDS, find_common_lyapunov_P
from lpv_ds import LPVDS, simulate
from modulation3d import Obstacle3D, make_modulated_ds, rpy_to_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, 'models', 'franka_emika_panda')

# =============================================================================
# CONFIG (robot frame, metres) -- edit here
# =============================================================================
REF_FILE = os.path.join(HERE, 'lpvds_matlab_ref.mat')
Z_STAR_DS, ALPHA_Z = 0.0, 2.0           # same lifted DS as step 4

ATTRACTOR_ROBOT = np.array([0.62, -0.05, 0.30])  # x*_r: where the end-effector must stop [m]
SCALE = 0.25                            # 1 DS unit = 0.25 m
YAW = np.pi / 2                         # DS x-axis -> robot y-axis (motion sweeps left-right in front)

OBSTACLE_RADIUS = 0.06                  # [m] the real obstacle: a ball
OBSTACLE_SF = 1.0                       # safety factor, only used when SAFETY_ENVELOPE = False
# Gripper-aware avoidance (step 6). The TCP is a point, but the hand, fingers and wrist hang above it.
# True: the TCP avoids the "configuration-space obstacle" = the set of TCP positions at which the
# gripper would touch the ball (ball grown by the gripper shape + SAFETY_MARGIN), approximated by the
# smallest enclosing ellipsoid. False: the TCP avoids the ball itself (step 4/5 behaviour).
SAFETY_ENVELOPE = True
SAFETY_MARGIN = 0.01                    # [m] extra clearance between the gripper and the ball
GRIPPER_YAW = None                      # [rad] hand rotation about the vertical; None -> narrow side
                                        # of the hand facing the attractor (smallest envelope there)
OBSTACLE_CENTER = None                  # None -> automatically on the nominal path (like step 4)
PATH_FRACTION = 0.55
CENTER_Z_OFFSET = 0.0125                # [m] (= the 0.05 DS units of step 4)
START_OFFSET = 0.12                     # [m] distance of above/below/side starts from the path
START_MIN_GAMMA = 1.3                   # start points are pushed out until Gamma >= this value
START_MIN_CLEARANCE = 0.02              # [m] ... and until the whole arm, in the start pose, clears the ball

JOINT_MARGIN = 0.10                     # [rad] required distance to the joint limits
# Franka Panda joint velocity limits [rad/s] (datasheet)
QD_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])


# =============================================================================
class TaskSpaceMap:
    def __init__(self, att_ds, att_robot, scale, yaw):
        self.att_ds, self.att_r = np.asarray(att_ds, float), np.asarray(att_robot, float)
        self.s = float(scale)
        self.R = rpy_to_matrix([0, 0, yaw])

    def to_robot(self, X):
        X = np.asarray(X, float)
        sh = X.shape; X = X.reshape(3, -1)
        return (self.att_r[:, None] + self.s * self.R @ (X - self.att_ds[:, None])).reshape(sh)

    def to_ds(self, X):
        X = np.asarray(X, float)
        sh = X.shape; X = X.reshape(3, -1)
        return (self.att_ds[:, None] + self.R.T @ (X - self.att_r[:, None]) / self.s).reshape(sh)


class RobotFrameDS:
    """f_r(x_r) = s R f_ds(map^-1(x_r)); same column convention as lpv_ds.py."""

    def __init__(self, ds, tmap: TaskSpaceMap):
        self.ds, self.map = ds, tmap
        self.att = tmap.att_r.copy()
        self.P = tmap.R @ ds.P @ tmap.R.T / tmap.s ** 2

    def __call__(self, X):
        X = np.asarray(X, float)
        single = X.ndim == 1
        F = self.map.s * self.map.R @ self.ds(self.map.to_ds(X.reshape(3, -1)))
        return F[:, 0] if single else F


def build_ds_3d():
    ds2 = LPVDS.from_mat(REF_FILE)
    if not ds2.check_stability_conditions()['all_negative_definite']:
        ds2.P, _ = find_common_lyapunov_P(ds2.A_k)
    return LiftedLPVDS(ds2, z_star=Z_STAR_DS, alpha=ALPHA_Z), ds2


def gripper_envelope(ball: Obstacle3D, yaw: float, margin: float = SAFETY_MARGIN, n_dirs=300, n_pts=8000):
    """Smallest ellipsoid (axes aligned with the hand: across, along, vertical) that contains every
    TCP position at which the hand, the fingers or link7 would come closer than `margin` to the ball,
    with the gripper pointing down at the given yaw. Built from the real collision hulls."""
    from scipy.optimize import minimize
    from collision_geometry import PandaCollisionModel
    from ds_controller import gripper_down
    from panda_kinematics_np import PandaKinematics
    xml = os.path.join(MODEL_DIR, 'panda.xml')
    K, CM = PandaKinematics(xml), PandaCollisionModel(xml)
    q = ik_position(K.fk, K.q_home, ATTRACTOR_ROBOT, K.q_min, K.q_max, q_rest=K.q_home, R_target=gripper_down(yaw))[0]
    x = K.fk(q)[0]
    poses = K.body_poses(q, 0.0)
    V = np.vstack([poses[b][0] + (poses[b][1] @ h[3].T).T - x
                   for b in ('hand', 'left_finger', 'right_finger', 'link7') for h in CM.hulls[b]])
    Rz = rpy_to_matrix([0, 0, yaw])
    Vl = V @ Rz                                              # gripper points relative to the TCP, hand-yaw frame
    rng = np.random.default_rng(0)
    u = rng.normal(size=(n_dirs, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = ball.axes[0] * ball.sf + margin
    P = (-Vl[:, None, :] + r * u[None]).reshape(-1, 3)      # TCP offsets (from the ball centre) touching the ball
    P = P[rng.choice(len(P), min(n_pts, len(P)), replace=False)]

    def g_max(t):
        return np.max(np.sum(((P - t[3:]) / np.exp(np.clip(t[:3], -6, 2))) ** 2, axis=1))
    t0 = np.r_[np.log(np.ptp(P, 0) / 2 * 1.2), P.mean(0)]
    res = minimize(lambda t: np.sum(t[:3]), t0, method='SLSQP', options=dict(maxiter=500),
                   constraints=[dict(type='ineq', fun=lambda t: 1 - g_max(t))])
    axes, c_off = np.exp(res.x[:3]) * 1.002, res.x[3:]
    return Obstacle3D(center=ball.center + Rz @ c_off, axes=axes, rpy=(0, 0, yaw))


def build_task(dt=0.002):
    """Everything in the robot frame: DS, modulated DS, obstacle(s), gripper yaw, start points."""
    ds3, ds2 = build_ds_3d()
    tmap = TaskSpaceMap(ds3.att, ATTRACTOR_ROBOT, SCALE, YAW)
    f_r = RobotFrameDS(ds3, tmap)

    x_demo = tmap.to_robot(np.r_[ds2.x0_all[:, 0], Z_STAR_DS])
    xn, _, _ = simulate(x_demo, f_r, dt=dt, tol=0.005 * SCALE, i_max=30000)
    path = xn[:, :, 0]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=1), axis=0))]
    c = OBSTACLE_CENTER
    if c is None:
        c = path[:, np.searchsorted(arc, PATH_FRACTION * arc[-1])] + [0, 0, CENTER_Z_OFFSET]
    ball = Obstacle3D(center=c, axes=[OBSTACLE_RADIUS] * 3, sf=OBSTACLE_SF)

    yaw = GRIPPER_YAW
    if yaw is None:   # hand's long axis perpendicular to the ball -> attractor direction
        d = f_r.att - ball.center
        yaw = float(np.arctan2(d[1], d[0]))
    obs = gripper_envelope(ball, yaw) if SAFETY_ENVELOPE else ball

    i_up = np.searchsorted(arc, max(PATH_FRACTION - 0.35, 0.0) * arc[-1])
    s = path[:, i_up]
    t_dir = ball.center - s; t_dir /= np.linalg.norm(t_dir)
    side = np.cross(t_dir, [0, 0, 1.0]); side /= np.linalg.norm(side)
    up = np.cross(side, t_dir)
    o = START_OFFSET
    starts = np.column_stack([x_demo, s, s + o * up, s - o * up, s + o * side, s - o * side,
                              s + 0.7 * o * (up + side), s + 0.7 * o * (-up - side)])
    # Push start points outwards (horizontally, away from the ball) until (1) they are outside the
    # modulation obstacle and (2) the robot pose that reaches them (gripper down) is collision-free.
    K, CM, R_g = _arm_models(), _collision_model(), None
    if SAFETY_ENVELOPE:
        from ds_controller import gripper_down
        R_g = gripper_down(yaw)
    start_q, moved = [], []
    for j in range(starts.shape[1]):
        q, shift = K.q_home, 0.0
        for _ in range(60):
            v = starts[:, j] - ball.center; v[2] = 0; v /= np.linalg.norm(v)
            q, _ = ik_position(K.fk, K.q_home, starts[:, j], K.q_min, K.q_max, q_rest=K.q_home, R_target=R_g)
            clear = min(CM.distances(K.body_poses(q, 0.0), ball.center, ball.axes[0]).values())
            if obs.gamma(starts[:, j]) >= START_MIN_GAMMA and clear >= START_MIN_CLEARANCE:
                break
            starts[:, j] += 0.01 * v; shift += 0.01
        start_q.append(q); moved.append(shift)
    labels = ['demo start', 'on path', 'above', 'below', 'side 1', 'side 2', 'above-side', 'below-side']
    return dict(f=f_r, f_mod=make_modulated_ds(f_r, obs), obs=obs, ball=ball, gripper_yaw=yaw,
                starts=starts, labels=labels, start_q=np.array(start_q), start_shift=np.array(moved),
                tmap=tmap, nominal_path=path)


_CACHE = {}


def _arm_models():
    if 'K' not in _CACHE:
        from panda_kinematics_np import PandaKinematics
        _CACHE['K'] = PandaKinematics(os.path.join(MODEL_DIR, 'panda.xml'))
    return _CACHE['K']


def _collision_model():
    if 'CM' not in _CACHE:
        from collision_geometry import PandaCollisionModel
        _CACHE['CM'] = PandaCollisionModel(os.path.join(MODEL_DIR, 'panda.xml'))
    return _CACHE['CM']


# =============================================================================
# Inverse kinematics (works with any fk(q) -> (p, R, Jp, Jr)): numpy model or MuJoCo
# =============================================================================
def ik_position(fk, q0, target, q_min, q_max, q_rest=None, iters=500, tol=1e-5, damping=1e-5,
                k_null=0.05, margin=JOINT_MARGIN, R_target=None, w_rot=0.3):
    """Damped least squares IK for the TCP position (+ optional hand orientation).
    The null space pulls q towards q_rest (keeps a natural posture, away from the limits)."""
    q = np.array(q0, float)
    q_rest = q if q_rest is None else np.asarray(q_rest, float)
    lo, hi = q_min + margin, q_max - margin
    for _ in range(iters):
        p, R, J, Jr = fk(q)
        e = target - p
        if R_target is not None:      # orientation error (axis-angle, small-angle form)
            Re = R_target @ R.T
            eo = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
            e_full = np.r_[e, w_rot * eo]
            J_full = np.vstack([J, w_rot * Jr])
        else:
            e_full, J_full = e, J
        if np.linalg.norm(e) < tol and (R_target is None or np.linalg.norm(eo) < 1e-3):
            break
        JJt = J_full @ J_full.T + damping * np.eye(J_full.shape[0])
        J_pinv = J_full.T @ np.linalg.inv(JJt)
        dq = J_pinv @ e_full + (np.eye(len(q)) - J_pinv @ J_full) @ (k_null * (q_rest - q))
        q = np.clip(q + dq, lo, hi)
    p = fk(q)[0]
    return q, np.linalg.norm(target - p)


def manipulability(J):
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))
