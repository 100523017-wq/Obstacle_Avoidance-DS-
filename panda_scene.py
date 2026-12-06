"""
panda_scene.py -- Step 5: Franka Panda in MuJoCo with the attractor and the obstacle placed
inside its reachable workspace.

    pip install mujoco          (once, in your environment; numpy/scipy/matplotlib already there)
    python panda_scene.py

What it does
  1. Maps your 3D DS into the robot frame (robot_setup.py) and simulates the modulated trajectories.
  2. Writes models/franka_emika_panda/scene_ds.xml = Panda + floor + obstacle (red sphere) +
     attractor (green) + start points + nominal (grey) and modulated (coloured) paths.
  3. Checks MuJoCo's kinematics against the independent numpy model (panda_kinematics_np.py).
  4. Reachability: IK (gripper pointing down) for the attractor, the start points and every
     trajectory -> position error, distance to joint limits, manipulability.
  5. Saves workspace_scene.png and opens the interactive viewer, cycling the arm through the IK
     solutions of the start points and the attractor. Close the window to finish.
"""
import os

import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np

import robot_setup as rs
from lpv_ds import simulate
from ds_controller import gripper_down
from panda_kinematics_np import EE_OFFSET, PandaKinematics
from viewer_utils import FpsMeter, RateLimiter, free_camera

ARM_DOF = 7
# ---- display / video options --------------------------------------------------
VIEWER_FPS = 60          # target frame rate of the interactive viewer
FAST_RENDER = True       # True: no floor reflection and no shadows (much lighter on laptop GPUs)
POSE_TIME = 1.5          # [s] duration of each move between poses
COLORS = plt.cm.tab10(np.arange(10))


# =============================================================================
# Scene
# =============================================================================
def _polyline_geoms(P, rgba, radius, n_seg=60, min_len=1e-3):
    """Path as thin capsules. Points are rounded as written in the XML, and consecutive points closer
    than min_len are merged (near the attractor the trajectory barely moves: MuJoCo rejects
    zero-length capsules)."""
    idx = np.unique(np.linspace(0, P.shape[1] - 1, n_seg + 1).astype(int))
    pts = [np.round(P[:, i], 5) for i in idx]
    kept = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - kept[-1]) >= min_len:
            kept.append(p)
    out = []
    for p, q in zip(kept[:-1], kept[1:]):
        out.append(f'    <geom type="capsule" fromto="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {q[0]:.5f} {q[1]:.5f} {q[2]:.5f}" '
                   f'size="{radius}" rgba="{rgba}" contype="0" conaffinity="0" group="1"/>')
    return out


def write_scene(task, x_nom, x_mod, path=os.path.join(rs.MODEL_DIR, 'scene_ds.xml')):
    obs, ball = task['obs'], task.get('ball', task['obs'])
    g = []
    # the real obstacle (a ball): named "obstacle" (step 6 measures the robot's distance to it)
    g.append(f'    <geom name="obstacle" type="sphere" pos="{ball.center[0]:.5f} {ball.center[1]:.5f} {ball.center[2]:.5f}" '
             f'size="{ball.sf * ball.axes[0]:.5f}" rgba="0.85 0.15 0.15 0.8" contype="0" conaffinity="0"/>')
    if obs is not ball:   # gripper-aware safety ellipsoid avoided by the TCP (translucent)
        e = obs.axes * obs.sf
        g.append(f'    <geom name="safety_envelope" type="ellipsoid" pos="{obs.center[0]:.5f} {obs.center[1]:.5f} {obs.center[2]:.5f}" '
                 f'size="{e[0]:.5f} {e[1]:.5f} {e[2]:.5f}" euler="0 0 {task["gripper_yaw"]:.5f}" '
                 f'rgba="1.0 0.6 0.1 0.15" contype="0" conaffinity="0" group="2"/>')
    a = task['f'].att
    g.append(f'    <geom name="attractor" type="sphere" pos="{a[0]:.5f} {a[1]:.5f} {a[2]:.5f}" size="0.012" '
             f'rgba="0.1 0.85 0.1 1" contype="0" conaffinity="0"/>')
    for j in range(task['starts'].shape[1]):
        c = COLORS[j % 10]
        rgba = f'{c[0]:.2f} {c[1]:.2f} {c[2]:.2f} 1'
        s = task['starts'][:, j]
        g.append(f'    <geom name="start_{j}" type="sphere" pos="{s[0]:.5f} {s[1]:.5f} {s[2]:.5f}" size="0.008" '
                 f'rgba="{rgba}" contype="0" conaffinity="0"/>')
        g += _polyline_geoms(x_nom[:, :, j], '0.5 0.5 0.5 0.35', 0.0015)
        g += _polyline_geoms(x_mod[:, :, j], rgba, 0.0025)
    xml = f'''<mujoco model="panda + DS obstacle avoidance">
  <include file="panda.xml"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="150" elevation="-25" offwidth="1920" offheight="1080"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="{0.0 if FAST_RENDER else 0.2}"/>
  </asset>
  <worldbody>
    <light pos="0 0 2" castshadow="{'false' if FAST_RENDER else 'true'}"/>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true" castshadow="{'false' if FAST_RENDER else 'true'}"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
{chr(10).join(g)}
  </worldbody>
</mujoco>
'''
    with open(path, 'w') as fh:
        fh.write(xml)
    return path


# =============================================================================
# MuJoCo kinematics (same interface as PandaKinematics.fk)
# =============================================================================
class MujocoArm:
    def __init__(self, m):
        self.m, self.d = m, mujoco.MjData(m)
        self.hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'hand')
        key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, 'home')
        mujoco.mj_resetDataKeyframe(m, self.d, key)
        mujoco.mj_forward(m, self.d)
        self.q_home = self.d.qpos[:ARM_DOF].copy()
        self.q_min = m.jnt_range[:ARM_DOF, 0].copy()
        self.q_max = m.jnt_range[:ARM_DOF, 1].copy()
        self.jacp = np.zeros((3, m.nv)); self.jacr = np.zeros((3, m.nv))

    def fk(self, q):
        self.d.qpos[:ARM_DOF] = q
        mujoco.mj_forward(self.m, self.d)
        R = self.d.xmat[self.hand].reshape(3, 3).copy()
        p = self.d.xpos[self.hand] + R @ EE_OFFSET
        mujoco.mj_jac(self.m, self.d, self.jacp, self.jacr, p, self.hand)
        return p.copy(), R, self.jacp[:, :ARM_DOF].copy(), self.jacr[:, :ARM_DOF].copy()


def report(name, ok, msg):
    print(f'  [{"PASS" if ok else "FAIL"}] {name}: {msg}')
    return bool(ok)


# =============================================================================
def main():
    print('Building the task in the robot frame ...')
    task = rs.build_task()
    obs, starts, labels, f = task['obs'], task['starts'], task['labels'], task['f']
    ball = task['ball']
    print(f'  attractor x*_r = {np.round(f.att, 3)} m, ball centre = {np.round(ball.center, 3)} m, '
          f'radius = {ball.axes[0]} m' + (f'; TCP safety ellipsoid semi-axes {np.round(obs.axes, 3)} m, '
          f'gripper yaw {np.degrees(task["gripper_yaw"]):.1f} deg' if obs is not ball else ''))
    x_nom, _, _ = simulate(starts, f, dt=0.002, tol=0.005 * rs.SCALE, i_max=30000)
    x_mod, _, t = simulate(starts, task['f_mod'], dt=0.002, tol=0.005 * rs.SCALE, i_max=30000)

    scene = write_scene(task, x_nom, x_mod)
    print(f'  wrote {scene}')
    m = mujoco.MjModel.from_xml_path(scene)
    arm = MujocoArm(m)
    results = []

    print('\n=== Model checks ===')
    kin = PandaKinematics(os.path.join(rs.MODEL_DIR, 'panda.xml'))
    rng = np.random.default_rng(0)
    dmax = 0.0
    for _ in range(50):
        q = rng.uniform(arm.q_min, arm.q_max)
        a, b = arm.fk(q), kin.fk(q)
        dmax = max(dmax, *(np.abs(x - y).max() for x, y in zip(a, b)))
    results.append(report('K1 MuJoCo FK/Jacobian = numpy model', dmax < 1e-9, f'max difference {dmax:.1e}'))
    results.append(report('K2 joint limits read from the model', np.allclose(arm.q_min, kin.q_min) and np.allclose(arm.q_max, kin.q_max),
                          f'q_min={np.round(arm.q_min, 3)}, q_max={np.round(arm.q_max, 3)}'))

    print('\n=== Workspace / reachability (gripper pointing down) ===')
    R_down = gripper_down(task['gripper_yaw'])
    q_sol = {}
    worst = dict(err=0.0, margin=np.inf, manip=np.inf)
    print(f'  {"point":12s} {"pos err [mm]":>12s} {"joint margin [rad]":>19s} {"manipulability":>15s}')
    for name, target in [('attractor', f.att)] + list(zip(labels, starts.T)):
        q, err = rs.ik_position(arm.fk, arm.q_home, target, arm.q_min, arm.q_max, q_rest=arm.q_home, R_target=R_down)
        _, _, J, _ = arm.fk(q)
        mg = np.min(np.r_[q - arm.q_min, arm.q_max - q]); w = rs.manipulability(J)
        q_sol[name] = q
        print(f'  {name:12s} {1000 * err:12.2f} {mg:19.3f} {w:15.3f}')
    for j in range(x_mod.shape[2]):            # along every modulated trajectory
        q = q_sol[labels[j]]
        for i in range(0, x_mod.shape[1], 10):
            q, err = rs.ik_position(arm.fk, q, x_mod[:, i, j], arm.q_min, arm.q_max, q_rest=arm.q_home,
                                    R_target=R_down, iters=100)
            _, _, J, _ = arm.fk(q)
            worst['err'] = max(worst['err'], err)
            worst['margin'] = min(worst['margin'], np.min(np.r_[q - arm.q_min, arm.q_max - q]))
            worst['manip'] = min(worst['manip'], rs.manipulability(J))
    results.append(report('W1 every trajectory point reachable', worst['err'] < 0.001,
                          f'max IK error {1000 * worst["err"]:.3f} mm'))
    results.append(report('W2 joint limits respected with margin', worst['margin'] > rs.JOINT_MARGIN - 1e-9,
                          f'min distance to a limit {worst["margin"]:.3f} rad (required {rs.JOINT_MARGIN})'))
    results.append(report('W3 away from singularities', worst['manip'] > 0.03, f'min manipulability {worst["manip"]:.3f}'))
    zmin = min(x_mod[2].min(), obs.center[2] - obs.axes[0])
    results.append(report('W4 task above the floor', zmin > 0.05, f'lowest point z = {zmin:.3f} m'))
    gmin = min(obs.gamma_many(x_mod[:, :, j]).min() for j in range(x_mod.shape[2]))
    results.append(report('W5 TCP (point) stays outside the avoided obstacle', gmin > 1, f'min Gamma = {gmin:.3f}'))
    print(f'\n  {sum(results)}/{len(results)} checks passed')

    # ---------------------------------------------------------------- screenshot
    d = arm.d
    d.qpos[:ARM_DOF] = q_sol['attractor']; mujoco.mj_forward(m, d)
    cam = free_camera(0.5 * (f.att + obs.center) + [0, 0, 0.05], distance=1.3)
    try:
        with mujoco.Renderer(m, 1000, 1600) as rnd:
            rnd.update_scene(d, camera=cam)
            plt.imsave('workspace_scene.png', rnd.render())
        print('Saved workspace_scene.png')
    except Exception as e:  # no OpenGL context available
        print(f'(screenshot skipped: {e})')

    # ---------------------------------------------------------------- poses (display only)
    poses = [('home', arm.q_home)] + [(n, q_sol[n]) for n in labels] + [('attractor', q_sol['attractor'])]

    def pose_frames(q0, q1, fps):
        """Smooth joint-space interpolation between two IK poses (display only, not the DS control)."""
        for s in np.linspace(0, 1, max(int(POSE_TIME * fps), 2)):
            yield q0 + (3 * s ** 2 - 2 * s ** 3) * (q1 - q0)

    print('\nViewer: cycling home -> start points -> attractor (close the window to exit)')
    print('  Tab / Shift+Tab hide the left / right panels')
    d.qpos[:ARM_DOF] = arm.q_home; mujoco.mj_forward(m, d)
    rate, meter = RateLimiter(VIEWER_FPS), FpsMeter()
    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:] = cam.lookat; v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.6, 200, -25
        k = 0
        while v.is_running():
            name, q_goal = poses[k % len(poses)]
            for qi in pose_frames(d.qpos[:ARM_DOF].copy(), q_goal, VIEWER_FPS):
                if not v.is_running():
                    break
                d.qpos[:ARM_DOF] = qi
                mujoco.mj_forward(m, d); v.sync(); meter.tick(); rate.sleep()
            print(f'  pose: {name}')
            for _ in range(int(VIEWER_FPS)):            # hold 1 s
                if not v.is_running():
                    break
                v.sync(); meter.tick(); rate.sleep()
            k += 1
    rate.close()


if __name__ == '__main__':
    main()
