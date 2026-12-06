"""
panda_kinematics_np.py -- Forward kinematics + Jacobian of the Franka Panda in pure numpy,
read directly from the MuJoCo Menagerie MJCF (models/franka_emika_panda/panda.xml).

Used to (1) analyse the workspace without MuJoCo and (2) cross-check MuJoCo's own kinematics
(panda_scene.py prints the difference; it must be ~1e-12).

End-effector (TCP) = point between the fingertips: hand origin + 0.1034 m along the hand z-axis
(Franka's nominal flange-to-TCP offset).
"""
import xml.etree.ElementTree as ET

import numpy as np

EE_OFFSET = np.array([0.0, 0.0, 0.1034])   # TCP in the 'hand' body frame [m]


def quat_to_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class PandaKinematics:
    def __init__(self, mjcf_path):
        root = ET.parse(mjcf_path).getroot()
        wb = root.find('worldbody')
        self.chain = []        # (pos, R, joint_axis or None, joint_range or None, name)
        self.q_min, self.q_max = [], []
        body = wb.find('body')  # link0
        while body is not None:
            pos = np.array([float(v) for v in body.get('pos', '0 0 0').split()])
            R = quat_to_R([float(v) for v in body.get('quat', '1 0 0 0').split()])
            j = body.find('joint')
            axis = rng = None
            if j is not None and j.get('class') != 'finger':
                axis = np.array([float(v) for v in j.get('axis', '0 0 1').split()])
                rng = [float(v) for v in j.get('range', '-2.8973 2.8973').split()]
                self.q_min.append(rng[0]); self.q_max.append(rng[1])
            self.chain.append((pos, R, axis, rng, body.get('name')))
            if body.get('name') == 'hand':
                break
            body = next((b for b in body.findall('body') if 'finger' not in b.get('name', '')), None)
        self.q_min, self.q_max = np.array(self.q_min), np.array(self.q_max)
        self.n = len(self.q_min)
        self.q_home = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])

    @staticmethod
    def _rot(axis, a):
        axis = axis / np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K

    def fk(self, q, with_jacobian=True):
        """Returns TCP position p (3,), hand rotation R (3,3), positional Jacobian Jp (3,7)
        and rotational Jacobian Jr (3,7) (= joint axes in the world frame). Same as mujoco.mj_jac."""
        p, R = np.zeros(3), np.eye(3)
        origins, axes = [], []
        i = 0
        for pos, Rb, axis, _, _ in self.chain:
            p = p + R @ pos
            R = R @ Rb
            if axis is not None:
                origins.append(p.copy()); axes.append(R @ axis)
                R = R @ self._rot(axis, q[i]); i += 1
        tcp = p + R @ EE_OFFSET
        if not with_jacobian:
            return tcp, R
        Jp = np.column_stack([np.cross(a, tcp - o) for a, o in zip(axes, origins)])
        Jr = np.column_stack(axes)
        return tcp, R, Jp, Jr


    def body_poses(self, q, finger=0.0):
        """World pose (p, R) of every link body (link0..link7, hand, left/right finger).
        finger = opening of each finger [m] (0 = closed, 0.04 = fully open)."""
        p, R = np.zeros(3), np.eye(3)
        out, i = {}, 0
        for pos, Rb, axis, _, name in self.chain:
            p = p + R @ pos
            R = R @ Rb
            if axis is not None:
                R = R @ self._rot(axis, q[i]); i += 1
            out[name] = (p.copy(), R.copy())
        ph, Rh = out['hand']
        out['left_finger'] = (ph + Rh @ np.array([0, finger, 0.0584]), Rh.copy())
        Rr = Rh @ np.diag([-1.0, -1.0, 1.0])                      # quat="0 0 0 1": 180 deg about z
        out['right_finger'] = (ph + Rh @ np.array([0, -finger, 0.0584]), Rr)
        return out

